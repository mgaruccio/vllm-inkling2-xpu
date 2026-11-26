# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Materialize one page-aligned FP8 KV window for hybrid flash SDPA."""

import torch

from vllm.triton_utils import tl, triton


def gather_prefix_kv_torch(
    kv_fp8: torch.Tensor,
    pages: torch.Tensor,
    sk: torch.Tensor,
    sv: torch.Tensor,
) -> None:
    """Stock gather and strided FP8-to-BF16 copies into the K/V scratch."""
    active = pages.to(torch.int64)
    kv_h, page = kv_fp8.shape[1:3]
    d = sk.shape[-1]
    for s in range(0, active.numel(), 128):
        e = min(s + 128, active.numel())
        sel = kv_fp8.index_select(0, active[s:e])
        lo_tok, hi_tok = s * page, e * page
        shape = (kv_h, e - s, page, d)
        sk[:, lo_tok:hi_tok].view(shape).copy_(sel[..., :d].transpose(0, 1))
        sv[:, lo_tok:hi_tok].view(shape).copy_(sel[..., d:].transpose(0, 1))


@triton.jit
def _e4m3fn_to_fp32(raw):
    # Match c10::Float8_e4m3fn::operator float (including both signed zeros
    # and NaN bits). Rebase normals; the seven nonzero subnormals are exact
    # multiples of 2^-9. No intermediate subnormal in FP32/BF16.
    u = raw.to(tl.uint32)
    mag = u & 0x7F
    normal = (mag << 20) + 0x3C000000  # exponent bias 127 - 7
    small = (mag.to(tl.float32) * 0.001953125).to(tl.uint32, bitcast=True)
    bits = tl.where(mag < 8, small, normal)
    bits = tl.where(mag == 0x7F, 0x7FF00000, bits) | ((u & 0x80) << 24)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _gather_prefix_kv_kernel(
    Cache,
    Pages,
    Scratch,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    TILE_TOKENS: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    SRC_PAGE: tl.constexpr,
    SRC_HEAD: tl.constexpr,
    SRC_TOKEN: tl.constexpr,
    DST_KV: tl.constexpr,
    DST_HEAD: tl.constexpr,
):
    tile, logical_page, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    phys = tl.load(Pages + logical_page * TABLE_STRIDE).to(tl.int64)
    # Columns run through K and V in one coalesced load, then split by
    # address into the existing (2, heads, window, D) scratch.
    lane = tl.arange(0, TILE_TOKENS * 2 * D)
    tok = tile * TILE_TOKENS + lane // (2 * D)
    col = lane % (2 * D)
    src = Cache + phys * SRC_PAGE + head * SRC_HEAD
    raw = tl.load(src + tok * SRC_TOKEN + col)
    # Use the XPU RTNE FP32->BF16 conversion after matching c10's FP32 bits.
    values = _e4m3fn_to_fp32(raw).to(tl.bfloat16, fp_downcast_rounding="rtne")
    dst = head * DST_HEAD + (logical_page * PAGE + tok) * D
    tl.store(Scratch + dst + (col // D) * DST_KV + col % D, values)


def gather_prefix_kv_xpu(
    kv_fp8: torch.Tensor, pages: torch.Tensor, scratch: torch.Tensor
) -> None:
    """Gather full pages in one launch, overwriting only the active window.

    The caller supplies valid device page IDs and contiguous BF16 scratch.
    The cache's interleaved K/V columns have stride 1; outer strides may vary.
    As in the other paged kernels the scheduler owns the page IDs/lifetime.
    """
    _, kv_h, page, _ = kv_fp8.shape
    tile_tokens = 8  # hybrid prefill only admits pages divisible by 16
    _gather_prefix_kv_kernel[(page // tile_tokens, pages.numel(), kv_h)](
        kv_fp8.view(torch.uint8),
        pages,
        scratch,
        page,
        scratch.shape[-1],
        tile_tokens,
        pages.stride(0),
        *kv_fp8.stride()[:3],
        scratch.stride(0),
        scratch.stride(1),
        num_warps=4,
    )
