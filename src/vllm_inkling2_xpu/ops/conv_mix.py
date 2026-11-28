# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compose XPU short convolution and attention residual mixing."""

import os
import torch

from vllm.triton_utils import tl, tldevice, triton

from .attn_res import attn_res
from .norm import rsqrt
from .sconv import short_conv

_FUSED_CONV_MIX = os.environ.get("INK2_FUSED_CONV_MIX", "0") == "1"


@triton.jit
def _conv_mix_row_kernel(
    x_ptr,
    cache_ptr,
    weight_ptr,
    conv_out_ptr,
    res_ptr,
    addend_ptr,
    pos_ptr,
    seq_idx_ptr,
    slot_ptr,
    block_table_ptr,
    qstart_ptr,
    stack_ptr,
    last_ptr,
    query_ptr,
    norm_w_ptr,
    out_ptr,
    T,
    stride_x,
    stride_c_blk,
    stride_c_h,
    stride_c_n,
    stride_w0,
    stride_w1,
    stride_bt,
    stride_s,
    max_blocks,
    N,
    scale,
    eps,
    norm_eps,
    D: tl.constexpr,
    W: tl.constexpr,
    OFF: tl.constexpr,
    WS: tl.constexpr,
    H: tl.constexpr,
    N_STACK: tl.constexpr,
    NUM_Q: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    HAS_LAST: tl.constexpr,
    APPLY_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Fused short_conv + attn_res for small decode/verify batches (T <= 32).

    One workgroup per token holds the full row D in registers (BLOCK_A + BLOCK_B),
    performs the causal short conv with scalar tap control (skipping cache reads
    for intra-batch taps), stores `conv_out`, and immediately mixes `[*stack,
    (last +) conv_out]` for all `NUM_Q` queries without reloading `conv_out`.
    """
    t = tl.program_id(0).to(tl.int64)
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    ma = da < D
    mb = db < D

    slot = tl.load(slot_ptr + t)
    valid = slot >= 0
    pos = tl.load(pos_ptr + t)
    req = tl.load(seq_idx_ptr + t).to(tl.int64)
    qstart = tl.load(qstart_ptr + t)

    ca_col = tl.minimum(da // WS, H - 1) * stride_c_h + OFF + da % WS
    cb_col = tl.minimum(db // WS, H - 1) * stride_c_h + OFF + db % WS
    cache_dtype = cache_ptr.dtype.element_ty

    cur_a = tl.load(x_ptr + t * stride_x + da, ma, other=0.0).to(cache_dtype)
    cur_b = tl.load(x_ptr + t * stride_x + db, mb, other=0.0).to(cache_dtype)

    acc_a = tl.zeros((BLOCK_A,), tl.float32)
    acc_b = tl.zeros((BLOCK_B,), tl.float32)
    for k in tl.static_range(W):
        lag = W - 1 - k
        src = pos - lag
        row = t - lag
        wa = (
            tl.load(weight_ptr + da * stride_w0 + k * stride_w1, ma, other=0.0)
            .to(cache_dtype)
            .to(tl.float32)
        )
        wb = (
            tl.load(weight_ptr + db * stride_w0 + k * stride_w1, mb, other=0.0)
            .to(cache_dtype)
            .to(tl.float32)
        )
        if valid and (src >= 0):
            if row >= qstart:
                xa = (
                    tl.load(x_ptr + row * stride_x + da, ma, other=0.0)
                    .to(cache_dtype)
                    .to(tl.float32)
                )
                xb = (
                    tl.load(x_ptr + row * stride_x + db, mb, other=0.0)
                    .to(cache_dtype)
                    .to(tl.float32)
                )
            else:
                lblk = tl.minimum(src // N, max_blocks - 1)
                blk = tl.load(block_table_ptr + req * stride_bt + lblk).to(tl.int64)
                cbase = cache_ptr + blk * stride_c_blk + (src % N) * stride_c_n
                xa = tl.load(cbase + ca_col, ma, other=0.0).to(tl.float32)
                xb = tl.load(cbase + cb_col, mb, other=0.0).to(tl.float32)
            acc_a = tl.fma(xa, wa, acc_a)
            acc_b = tl.fma(xb, wb, acc_b)

    if valid:
        dst_base = (
            cache_ptr
            + (slot // N).to(tl.int64) * stride_c_blk
            + (slot % N) * stride_c_n
        )
        tl.store(dst_base + ca_col, cur_a, ma)
        tl.store(dst_base + cb_col, cur_b, mb)

    out_dtype = conv_out_ptr.dtype.element_ty
    ya = ((acc_a + cur_a.to(tl.float32)) * scale).to(out_dtype)
    yb = ((acc_b + cur_b.to(tl.float32)) * scale).to(out_dtype)
    row_off = t * D
    if HAS_ADDEND:
        aa = tl.load(addend_ptr + row_off + da, ma, other=0.0).to(tl.float32)
        ab = tl.load(addend_ptr + row_off + db, mb, other=0.0).to(tl.float32)
        if HAS_RES:
            aa = tl.load(res_ptr + row_off + da, ma, other=0.0).to(tl.float32) + aa
            ab = tl.load(res_ptr + row_off + db, mb, other=0.0).to(tl.float32) + ab
        ya = (aa + ya.to(tl.float32)).to(out_dtype)
        yb = (ab + yb.to(tl.float32)).to(out_dtype)
    tl.store(conv_out_ptr + row_off + da, ya, ma)
    tl.store(conv_out_ptr + row_off + db, yb, mb)

    la = ya.to(tl.float32)
    lb = yb.to(tl.float32)
    if HAS_LAST:
        la = tl.load(last_ptr + row_off + da, ma, other=0.0).to(tl.float32) + la
        lb = tl.load(last_ptr + row_off + db, mb, other=0.0).to(tl.float32) + lb

    n_idx = tl.arange(0, BLOCK_N)
    if NUM_Q == 1:
        qa = tl.load(query_ptr + da, ma, other=0.0)
        qb = tl.load(query_ptr + db, mb, other=0.0)
        logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
        inv_rms = tl.zeros((BLOCK_N,), tl.float32)
        for n in tl.static_range(N_STACK):
            sa = tl.load(stack_ptr + n * stride_s + row_off + da, ma, other=0.0).to(
                tl.float32
            )
            sb = tl.load(stack_ptr + n * stride_s + row_off + db, mb, other=0.0).to(
                tl.float32
            )
            rstd = rsqrt(tl.fma(tl.sum(sa * sa) + tl.sum(sb * sb), 1.0 / D, eps))
            inv_rms = tl.where(n_idx == n, rstd, inv_rms)
            logits = tl.where(
                n_idx == n, (tl.sum(qa * sa) + tl.sum(qb * sb)) * rstd, logits
            )
        rstd_l = rsqrt(tl.fma(tl.sum(la * la) + tl.sum(lb * lb), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == N_STACK, rstd_l, inv_rms)
        logits = tl.where(
            n_idx == N_STACK, (tl.sum(qa * la) + tl.sum(qb * lb)) * rstd_l, logits
        )

        probs = tldevice.exp(logits - tl.max(logits))
        inv_sum = tl.div_rn(1.0, tl.sum(probs))
        probs = probs * inv_rms

        mix_a = tl.zeros((BLOCK_A,), tl.float32)
        mix_b = tl.zeros((BLOCK_B,), tl.float32)
        for n in tl.static_range(N_STACK):
            p = tl.sum(tl.where(n_idx == n, probs, 0.0))
            sa = tl.load(stack_ptr + n * stride_s + row_off + da, ma, other=0.0).to(
                tl.float32
            )
            sb = tl.load(stack_ptr + n * stride_s + row_off + db, mb, other=0.0).to(
                tl.float32
            )
            mix_a = tl.fma(p, sa, mix_a)
            mix_b = tl.fma(p, sb, mix_b)
        p_l = tl.sum(tl.where(n_idx == N_STACK, probs, 0.0))
        mix_a = tl.fma(p_l, la, mix_a) * inv_sum
        mix_b = tl.fma(p_l, lb, mix_b) * inv_sum

        if APPLY_NORM:
            out_rstd = rsqrt(
                tl.div_rn(tl.sum(mix_a * mix_a) + tl.sum(mix_b * mix_b), D) + norm_eps
            )
            nwa = tl.load(norm_w_ptr + da, ma, other=0.0).to(tl.float32)
            nwb = tl.load(norm_w_ptr + db, mb, other=0.0).to(tl.float32)
            mix_a = mix_a * out_rstd * nwa
            mix_b = mix_b * out_rstd * nwb
        tl.store(out_ptr + row_off + da, mix_a.to(out_ptr.dtype.element_ty), ma)
        tl.store(out_ptr + row_off + db, mix_b.to(out_ptr.dtype.element_ty), mb)
    else:
        inv_rms = tl.zeros((BLOCK_N,), tl.float32)
        for n in tl.static_range(N_STACK):
            sa = tl.load(stack_ptr + n * stride_s + row_off + da, ma, other=0.0).to(
                tl.float32
            )
            sb = tl.load(stack_ptr + n * stride_s + row_off + db, mb, other=0.0).to(
                tl.float32
            )
            rstd = rsqrt(tl.fma(tl.sum(sa * sa) + tl.sum(sb * sb), 1.0 / D, eps))
            inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        rstd_l = rsqrt(tl.fma(tl.sum(la * la) + tl.sum(lb * lb), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == N_STACK, rstd_l, inv_rms)

        for q_i in tl.static_range(NUM_Q):
            q_off = q_i * D
            qa = tl.load(query_ptr + q_off + da, ma, other=0.0)
            qb = tl.load(query_ptr + q_off + db, mb, other=0.0)
            logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
            for n in tl.static_range(N_STACK):
                sa = tl.load(
                    stack_ptr + n * stride_s + row_off + da, ma, other=0.0
                ).to(tl.float32)
                sb = tl.load(
                    stack_ptr + n * stride_s + row_off + db, mb, other=0.0
                ).to(tl.float32)
                rstd_n = tl.sum(tl.where(n_idx == n, inv_rms, 0.0))
                logits = tl.where(
                    n_idx == n, (tl.sum(qa * sa) + tl.sum(qb * sb)) * rstd_n, logits
                )
            logits = tl.where(
                n_idx == N_STACK, (tl.sum(qa * la) + tl.sum(qb * lb)) * rstd_l, logits
            )

            probs = tldevice.exp(logits - tl.max(logits))
            inv_sum = tl.div_rn(1.0, tl.sum(probs))
            probs = probs * inv_rms

            mix_a = tl.zeros((BLOCK_A,), tl.float32)
            mix_b = tl.zeros((BLOCK_B,), tl.float32)
            for n in tl.static_range(N_STACK):
                p = tl.sum(tl.where(n_idx == n, probs, 0.0))
                sa = tl.load(
                    stack_ptr + n * stride_s + row_off + da, ma, other=0.0
                ).to(tl.float32)
                sb = tl.load(
                    stack_ptr + n * stride_s + row_off + db, mb, other=0.0
                ).to(tl.float32)
                mix_a = tl.fma(p, sa, mix_a)
                mix_b = tl.fma(p, sb, mix_b)
            p_l = tl.sum(tl.where(n_idx == N_STACK, probs, 0.0))
            mix_a = tl.fma(p_l, la, mix_a) * inv_sum
            mix_b = tl.fma(p_l, lb, mix_b) * inv_sum

            if APPLY_NORM:
                out_rstd = rsqrt(
                    tl.div_rn(tl.sum(mix_a * mix_a) + tl.sum(mix_b * mix_b), D)
                    + norm_eps
                )
                nwa = tl.load(norm_w_ptr + q_off + da, ma, other=0.0).to(tl.float32)
                nwb = tl.load(norm_w_ptr + q_off + db, mb, other=0.0).to(tl.float32)
                mix_a = mix_a * out_rstd * nwa
                mix_b = mix_b * out_rstd * nwb
            out_base = out_ptr + q_i * T * D + row_off
            tl.store(out_base + da, mix_a.to(out_ptr.dtype.element_ty), ma)
            tl.store(out_base + db, mix_b.to(out_ptr.dtype.element_ty), mb)


def conv_mix(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    cache: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    seq_idx: torch.Tensor,
    slot_mapping: torch.Tensor,
    query_start: torch.Tensor,
    stream_offset: int,
    stream_width: int,
    conv_out: torch.Tensor,
    residual: torch.Tensor | None,
    addend: torch.Tensor | None,
    stack: torch.Tensor,
    last: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply short conv then mix the BF16 rows, preserving residual rounding."""
    num_tokens, d = x.shape
    num_q = queries.shape[0]
    width = conv_weight.shape[1]
    if (
        _FUSED_CONV_MIX
        and 0 < num_tokens <= 32
        and width == 4
        and num_q in (1, 3)
        and x.stride(1) == 1
        and cache.stride(3) == 1
        and conv_out.is_contiguous()
        and queries.is_contiguous()
        and queries.dtype == torch.float32
        and stack.stride(1) == d
        and stack.stride(2) == 1
    ):
        apply_norm = norm_weight is not None
        nw = queries if norm_weight is None else norm_weight
        out_dtype = conv_out.dtype if apply_norm else torch.float32
        out = torch.empty((num_q, num_tokens, d), dtype=out_dtype, device=x.device)
        block_a = triton.next_power_of_2(d + 1) // 2
        block_b = max(triton.next_power_of_2(d - block_a), 16)
        num_stack = stack.shape[0]
        _conv_mix_row_kernel[(num_tokens,)](
            x,
            cache,
            conv_weight,
            conv_out,
            residual if residual is not None else conv_out,
            addend if addend is not None else conv_out,
            positions,
            seq_idx,
            slot_mapping,
            block_table,
            query_start,
            stack,
            last if last is not None else conv_out,
            queries,
            nw,
            out,
            num_tokens,
            x.stride(0),
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            conv_weight.stride(0),
            conv_weight.stride(1),
            block_table.stride(0),
            stack.stride(0),
            block_table.shape[1],
            cache.shape[2],
            (width + 1) ** -0.5,
            eps,
            norm_eps,
            D=d,
            W=width,
            OFF=stream_offset,
            WS=stream_width,
            H=cache.shape[1],
            N_STACK=num_stack,
            NUM_Q=num_q,
            HAS_RES=residual is not None,
            HAS_ADDEND=addend is not None,
            HAS_LAST=last is not None,
            APPLY_NORM=apply_norm,
            BLOCK_N=max(2, triton.next_power_of_2(num_stack + 1)),
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            num_warps=4 if num_q == 1 else 8,
            enable_fp_fusion=False,
        )
        return out

    short_conv(
        x,
        conv_weight,
        cache,
        positions,
        block_table,
        seq_idx,
        slot_mapping,
        query_start,
        stream_offset,
        stream_width,
        addend,
        residual,
        conv_out,
    )
    return attn_res(
        stack,
        conv_out if last is None else last,
        None if last is None else conv_out,
        queries,
        norm_weight,
        norm_eps,
        True,
        eps,
    )
