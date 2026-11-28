# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantized drafter projections (W4A16 group-32 INT4 and W8A16 per-channel FP8)
for Inkling 2 Mini DSpark on Intel Xe2 XPU.

Uses vllm_xpu_kernels oneDNN `int4_gemm_w4a16` / `fp8_gemm_w8a16` for general
projections (528-575 GB/s on B70) and a coalesced Triton W4-g32 GEMV kernel for
the skinny `K=256` Markov fold projection at small batch sizes (M <= 8).
"""

from __future__ import annotations

import torch
import vllm_xpu_kernels._xpu_C  # noqa: F401
from vllm.triton_utils import tl, triton


@triton.jit
def _w4_g32_gemv_k256_kernel(
    X,
    QW_KN,
    SCALES,
    BIAS,
    OUT,
    M,
    N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Coalesced W4-g32 symmetric (zp=8) GEMV for K=256, small M.

    QW_KN: [32, N] int32 contiguous (8 nibbles per int32 along K).
    SCALES: [8, N] bf16 contiguous (group_size=32).
    X: [M, 256] bf16 contiguous.
    OUT: [M, N] bf16 contiguous.
    """
    pid_n = tl.program_id(0)
    m = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    x_row = X + m * 256
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for g in tl.static_range(8):
        sc = tl.load(SCALES + g * N + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        g_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for j in tl.static_range(4):
            packed = tl.load(QW_KN + (g * 4 + j) * N + n_offs, mask=n_mask, other=0)
            k0 = g * 32 + j * 8
            # Unpack 8 unsigned 4-bit nibbles (zero_point = 8)
            for b in tl.static_range(8):
                xv = tl.load(x_row + k0 + b).to(tl.float32)
                nib = ((packed >> (b * 4)) & 0xF) - 8
                g_acc += nib.to(tl.float32) * xv
        acc += g_acc * sc

    if HAS_BIAS:
        acc += tl.load(BIAS + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(OUT + m * N + n_offs, acc.to(tl.bfloat16), mask=n_mask)


def w4_g32_gemv_k256(
    x: torch.Tensor,
    qw_kn: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast coalesced W4-g32 projection for K=256, small M (e.g. Markov fold)."""
    m, k = x.shape
    n = qw_kn.shape[1]
    assert k == 256 and qw_kn.shape == (32, n) and qw_kn.is_contiguous()
    assert scales.shape == (8, n) and scales.is_contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    block_n = 128
    grid = (triton.cdiv(n, block_n), m)
    _w4_g32_gemv_k256_kernel[grid](
        x,
        qw_kn,
        scales,
        bias if bias is not None else out,
        out,
        m,
        N=n,
        HAS_BIAS=bias is not None,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


class QuantizedDraftWeight:
    """Quantized weight container for a single drafter linear projection."""

    def __init__(
        self,
        scheme: str,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        qzeros: torch.Tensor | None = None,
        group_size: int = 32,
        qw_kn: torch.Tensor | None = None,
    ) -> None:
        self.scheme = scheme
        self.qweight = qweight
        self.scales = scales
        self.qzeros = qzeros
        self.group_size = group_size
        self.qw_kn = qw_kn  # Optional [K//8, N] contiguous layout for K=256 GEMV

    @classmethod
    @torch.no_grad()
    def from_bf16(
        cls,
        weight: torch.Tensor,
        scheme: str,
        *,
        group_size: int = 32,
        enable_k256_gemv: bool = False,
    ) -> QuantizedDraftWeight:
        """Quantize `[N, K]` BF16 weight on XPU in bounded chunks."""
        n, k = weight.shape
        device = weight.device
        if scheme == "w4":
            assert k % group_size == 0 and group_size % 8 == 0
            shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=device)
            qw_nk = torch.empty((n, k // 8), dtype=torch.int32, device=device)
            sc_nk = torch.empty((n, k // group_size), dtype=torch.bfloat16, device=device)
            chunk = 8192
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                x = weight[s:e].float().view(e - s, k // group_size, group_size)
                sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
                q_u4 = (torch.clamp(torch.round(x / sc), -7, 7) + 8).to(torch.int32)
                sc_nk[s:e].copy_(sc.squeeze(-1).to(torch.bfloat16))
                q_u4 = q_u4.view(e - s, k // 8, 8)
                qw_nk[s:e].copy_((q_u4 << shifts).sum(dim=-1, dtype=torch.int32))
            scales = sc_nk.t().contiguous()  # [K // group_size, N]
            qzeros = torch.tensor([8], dtype=torch.int8, device=device)
            qw_kn = qw_nk.t().contiguous() if (enable_k256_gemv and k == 256) else None
            return cls("w4", qw_nk.t(), scales, qzeros, group_size, qw_kn=qw_kn)
        if scheme == "w8":
            q_nk = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=device)
            sc_n = torch.empty((n, 1), dtype=torch.float32, device=device)
            chunk = 8192
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                x = weight[s:e].float()
                sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
                q_nk[s:e].copy_((x / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                sc_n[s:e].copy_(sc)
            return cls("w8", q_nk.t(), sc_n.t().contiguous())
        raise ValueError(f"Unsupported drafter quantization scheme: {scheme!r}")

    def apply(
        self, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        if self.scheme == "w4":
            if self.qw_kn is not None and x2d.shape[0] <= 2:
                out = w4_g32_gemv_k256(x2d, self.qw_kn, self.scales, bias)
            else:
                out = torch.ops._xpu_C.int4_gemm_w4a16(
                    x2d,
                    self.qweight,
                    bias,
                    self.scales,
                    self.qzeros,
                    self.group_size,
                    None,
                )
        else:
            out = torch.ops._xpu_C.fp8_gemm_w8a16(x2d, self.qweight, self.scales, bias)
        return out.reshape(*orig_shape[:-1], out.shape[-1])
