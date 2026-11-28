# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loop message controllers, batched over streams.

A controller blends a fp32 message into a fp32 sublayer input `dest`: from
`h = down(rms([dest, message]))` (bf16), `out = (1 - tanh(forget(h))) * dest +
tanh(gain(h)) * message` in fp32, unfused as the reference. The output feeds
the sublayer's RMSNorm, applied in the same kernel.
"""

import os
import torch

from vllm.triton_utils import tl, tldevice, triton

from .norm import rsqrt

_FUSED_LOOP_BLEND = int(os.environ.get("INK2_FUSED_LOOP_BLEND", "0"))


@triton.jit
def _pair_rms_norm_kernel(
    Dest,
    Message,
    Out,
    stride_dest_s,
    T,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
    message = tl.load(Message + (s * T + t) * D + cols, mask, other=0)
    dest_rstd = rsqrt(tl.div_rn(tl.sum(dest * dest), D) + eps)
    message_rstd = rsqrt(tl.div_rn(tl.sum(message * message), D) + eps)
    out = Out + (s * T + t) * (2 * D)
    tl.store(out + cols, (dest * dest_rstd).to(Out.dtype.element_ty), mask)
    tl.store(out + D + cols, (message * message_rstd).to(Out.dtype.element_ty), mask)


@triton.jit
def _pair_rms_norm_split_kernel(
    Dest,
    Message,
    Out,
    stride_dest_s,
    T,
    eps,
    D: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    ma = da < D
    mb = db < D
    d_base = Dest + s * stride_dest_s + t * D
    m_base = Message + (s * T + t) * D
    dest_a = tl.load(d_base + da, ma, other=0.0)
    dest_b = tl.load(d_base + db, mb, other=0.0)
    msg_a = tl.load(m_base + da, ma, other=0.0)
    msg_b = tl.load(m_base + db, mb, other=0.0)
    dest_rstd = rsqrt(tl.div_rn(tl.sum(dest_a * dest_a) + tl.sum(dest_b * dest_b), D) + eps)
    msg_rstd = rsqrt(tl.div_rn(tl.sum(msg_a * msg_a) + tl.sum(msg_b * msg_b), D) + eps)
    out = Out + (s * T + t) * (2 * D)
    tl.store(out + da, (dest_a * dest_rstd).to(Out.dtype.element_ty), ma)
    tl.store(out + db, (dest_b * dest_rstd).to(Out.dtype.element_ty), mb)
    tl.store(out + D + da, (msg_a * msg_rstd).to(Out.dtype.element_ty), ma)
    tl.store(out + D + db, (msg_b * msg_rstd).to(Out.dtype.element_ty), mb)


def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """bf16 `(S, T, 2D)` `[rms(dest), rms(message)]` of fp32 `(S, T, D)`
    inputs, weightless; `dest` may broadcast over streams (stride 0)."""
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert dest.dtype == message.dtype == torch.float32
    out = message.new_empty((num_streams, num_tokens, 2 * d), dtype=torch.bfloat16)
    if num_tokens:
        if _FUSED_LOOP_BLEND >= 1 and num_streams > 1 and (d & (d - 1)) != 0:
            block_a = triton.next_power_of_2(d + 1) // 2
            block_b = max(triton.next_power_of_2(d - block_a), 16)
            _pair_rms_norm_split_kernel[(num_streams, num_tokens)](
                dest,
                message,
                out,
                dest.stride(0),
                num_tokens,
                1e-6,
                D=d,
                BLOCK_A=block_a,
                BLOCK_B=block_b,
                num_warps=8,
            )
        else:
            _pair_rms_norm_kernel[(num_streams, num_tokens)](
                dest,
                message,
                out,
                dest.stride(0),
                num_tokens,
                1e-6,
                D=d,
                BLOCK=triton.next_power_of_2(d),
                num_warps=8,
            )
    return out


@triton.jit
def _blend_rms_norm_kernel(
    Dest,
    Message,
    GainForget,
    NormW,
    Out,
    stride_dest_s,
    stride_w_s,
    T,
    norm_eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    row = s * T + t
    dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
    message = tl.load(Message + row * D + cols, mask, other=0)
    gain = tldevice.tanh(tl.load(GainForget + row * (2 * D) + cols, mask, other=0))
    forget = tldevice.tanh(
        tl.load(GainForget + row * (2 * D) + D + cols, mask, other=0)
    )
    x = (1.0 - forget) * dest + gain * message
    rstd = rsqrt(tl.div_rn(tl.sum(x * x), D) + norm_eps)
    y = x * rstd
    y = y * tl.load(NormW + s * stride_w_s + cols, mask, other=0).to(tl.float32)
    tl.store(Out + row * D + cols, y.to(Out.dtype.element_ty), mask)


@triton.jit
def _blend_rms_norm_split_kernel(
    Dest,
    Message,
    GainForget,
    NormW,
    Out,
    stride_dest_s,
    stride_w_s,
    T,
    norm_eps,
    D: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    row = s * T + t
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    ma = da < D
    mb = db < D
    d_base = Dest + s * stride_dest_s + t * D
    m_base = Message + row * D
    gf_base = GainForget + row * (2 * D)
    dest_a = tl.load(d_base + da, ma, other=0.0)
    dest_b = tl.load(d_base + db, mb, other=0.0)
    msg_a = tl.load(m_base + da, ma, other=0.0)
    msg_b = tl.load(m_base + db, mb, other=0.0)
    ga = tldevice.tanh(tl.load(gf_base + da, ma, other=0.0))
    gb = tldevice.tanh(tl.load(gf_base + db, mb, other=0.0))
    fa = tldevice.tanh(tl.load(gf_base + D + da, ma, other=0.0))
    fb = tldevice.tanh(tl.load(gf_base + D + db, mb, other=0.0))
    xa = (1.0 - fa) * dest_a + ga * msg_a
    xb = (1.0 - fb) * dest_b + gb * msg_b
    rstd = rsqrt(tl.div_rn(tl.sum(xa * xa) + tl.sum(xb * xb), D) + norm_eps)
    wa = tl.load(NormW + s * stride_w_s + da, ma, other=0.0).to(tl.float32)
    wb = tl.load(NormW + s * stride_w_s + db, mb, other=0.0).to(tl.float32)
    tl.store(Out + row * D + da, (xa * rstd * wa).to(Out.dtype.element_ty), ma)
    tl.store(Out + row * D + db, (xb * rstd * wb).to(Out.dtype.element_ty), mb)


@triton.jit
def _fused_up_blend_rms_norm_kernel(
    Dest,
    Message,
    Hidden,
    Wgf,
    NormW,
    Out,
    stride_dest_s,
    stride_w_s,
    T,
    norm_eps,
    D: tl.constexpr,
    R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fuses `gain_forget = bmm(hidden, Wgf^T)` + blend + RMSNorm for small T."""
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    row = s * T + t
    r_idx = tl.arange(0, R)
    d_idx = tl.arange(0, BLOCK_D)
    h = tl.load(Hidden + row * R + r_idx).to(tl.float32)
    w_base = Wgf + s * (2 * D) * R
    d_base = Dest + s * stride_dest_s + t * D
    m_base = Message + row * D

    sum_sq = 0.0
    for d0 in tl.range(0, D, BLOCK_D):
        offs = d0 + d_idx
        mask = offs < D
        wg = tl.load(
            w_base + offs[:, None] * R + r_idx[None, :], mask=mask[:, None], other=0.0
        ).to(tl.float32)
        wf = tl.load(
            w_base + (D + offs)[:, None] * R + r_idx[None, :],
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        g = tldevice.tanh(tl.sum(wg * h[None, :], axis=1))
        f = tldevice.tanh(tl.sum(wf * h[None, :], axis=1))
        dest = tl.load(d_base + offs, mask, other=0.0)
        msg = tl.load(m_base + offs, mask, other=0.0)
        x = (1.0 - f) * dest + g * msg
        sum_sq += tl.sum(x * x)
    rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)

    for d0 in tl.range(0, D, BLOCK_D):
        offs = d0 + d_idx
        mask = offs < D
        wg = tl.load(
            w_base + offs[:, None] * R + r_idx[None, :], mask=mask[:, None], other=0.0
        ).to(tl.float32)
        wf = tl.load(
            w_base + (D + offs)[:, None] * R + r_idx[None, :],
            mask=mask[:, None],
            other=0.0,
        ).to(tl.float32)
        g = tldevice.tanh(tl.sum(wg * h[None, :], axis=1))
        f = tldevice.tanh(tl.sum(wf * h[None, :], axis=1))
        dest = tl.load(d_base + offs, mask, other=0.0)
        msg = tl.load(m_base + offs, mask, other=0.0)
        x = (1.0 - f) * dest + g * msg
        wn = tl.load(NormW + s * stride_w_s + offs, mask, other=0.0).to(tl.float32)
        tl.store(Out + row * D + offs, (x * rstd * wn).to(Out.dtype.element_ty), mask)


def fused_up_blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    hidden: torch.Tensor,
    w_gf: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """Fused up-projection + blend + RMSNorm when R is power-of-2 and T <= 32."""
    num_streams, num_tokens, d = message.shape
    rank = hidden.shape[2]
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    if num_tokens:
        _fused_up_blend_rms_norm_kernel[(num_streams, num_tokens)](
            dest,
            message,
            hidden,
            w_gf,
            norm_weight,
            out,
            dest.stride(0),
            norm_weight.stride(0),
            num_tokens,
            norm_eps,
            D=d,
            R=rank,
            BLOCK_D=64,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


def blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """bf16 `(S, T, D)` RMSNorm (row `s` of `norm_weight` `(S, D)`) of
    `(1 - tanh(forget)) * dest + tanh(gain) * message`, with fp32 `(S, T, D)`
    `dest` (may broadcast over streams) and `message`, and fp32 `(S, T, 2D)`
    `gain_forget` = `[gain, forget]`. `norm_weight` may broadcast too."""
    num_streams, num_tokens, d = message.shape
    assert dest.shape == message.shape and message.is_contiguous()
    assert dest.stride(1) == d and dest.stride(2) == 1
    assert gain_forget.shape == (num_streams, num_tokens, 2 * d)
    assert gain_forget.is_contiguous() and gain_forget.dtype == torch.float32
    assert norm_weight.shape == (num_streams, d) and norm_weight.stride(1) == 1
    out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
    if num_tokens:
        if _FUSED_LOOP_BLEND >= 1 and num_streams > 1 and (d & (d - 1)) != 0:
            block_a = triton.next_power_of_2(d + 1) // 2
            block_b = max(triton.next_power_of_2(d - block_a), 16)
            _blend_rms_norm_split_kernel[(num_streams, num_tokens)](
                dest,
                message,
                gain_forget,
                norm_weight,
                out,
                dest.stride(0),
                norm_weight.stride(0),
                num_tokens,
                norm_eps,
                D=d,
                BLOCK_A=block_a,
                BLOCK_B=block_b,
                num_warps=8,
                enable_fp_fusion=False,
            )
        else:
            _blend_rms_norm_kernel[(num_streams, num_tokens)](
                dest,
                message,
                gain_forget,
                norm_weight,
                out,
                dest.stride(0),
                norm_weight.stride(0),
                num_tokens,
                norm_eps,
                D=d,
                BLOCK=triton.next_power_of_2(d),
                num_warps=8,
                # The blend is unfused (no FMA), as the reference.
                enable_fp_fusion=False,
            )
    return out
