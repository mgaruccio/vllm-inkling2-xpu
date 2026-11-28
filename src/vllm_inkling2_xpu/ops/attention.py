# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 split-KV attention, gate/sink and log-scaling kernels for XPU."""

import os
import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.platform_utils import num_compute_units

from .attention_triton import MODE_GATED, MODE_PARTIAL, rel_attention

_VERIFY_ATTN_FA2 = os.environ.get("INK2_VERIFY_ATTN_FA2", "0") == "1"
_VERIFY_ATTN_VARIANT = int(os.environ.get("INK2_VERIFY_ATTN_VARIANT", "1"))
_VERIFY_ATTN_DIAG = os.environ.get("INK2_VERIFY_ATTN_DIAG", "0") == "1"
_VERIFY_DIAG_SEEN: set[tuple] = set()
_VERIFY_ONES_SCALE: dict[torch.device, torch.Tensor] = {}
_VERIFY_CU_Q1: dict[tuple[torch.device, int], torch.Tensor] = {}


@triton.jit
def _sigmoid(x):
    return tl.sigmoid(x)


@triton.jit
def _gate_sink_kernel(
    X,
    Gate,
    LSE,
    Sink,
    Y,
    stride_x,
    stride_gate,
    stride_lse_t,
    stride_lse_h,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H * D
    head = col // D
    x = tl.load(X + row * stride_x + col, mask, other=0)
    gate = tl.load(Gate + row * stride_gate + col, mask, other=0).to(tl.float32)
    lse = tl.load(LSE + row * stride_lse_t + head * stride_lse_h, mask, other=0)
    sink = tl.load(Sink + row * stride_sink + head, mask, other=0).to(tl.float32)
    result = x.to(tl.float32) * _sigmoid(gate)
    result = result * _sigmoid(lse.to(tl.float32) - sink)
    tl.store(Y + row * H * D + col, result, mask)


def gate_sink(
    output: torch.Tensor,
    gate: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    result: torch.Tensor,
) -> None:
    """Write bf16 `output * sigmoid(gate) * sigmoid(lse - sink)` per head to
    `result`.

    `gate` and `result` are `(T, H * D)`, `sinks` and `lse` are
    `(T, H)` and `output` is `(T, H, D)`.
    """
    num_tokens, num_heads = sinks.shape
    assert lse.shape == (num_tokens, num_heads)
    assert output.shape[1] == num_heads and output.is_contiguous()
    assert gate.stride(1) == sinks.stride(1) == 1
    assert result.shape == gate.shape and result.is_contiguous()
    width = gate.shape[1]
    _gate_sink_kernel[(num_tokens, triton.cdiv(width, 512))](
        output,
        gate,
        lse,
        sinks,
        result,
        output.stride(0),
        gate.stride(0),
        lse.stride(0),
        lse.stride(1),
        sinks.stride(0),
        num_heads,
        width // num_heads,
        512,
        enable_fp_fusion=False,
    )


@triton.jit
def _log_scaling_tau_kernel(
    Pos,
    Out,
    n,
    FLOOR: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = tl.load(Pos + i, i < n, other=0)
    ratio = tl.maximum((pos + 1).to(tl.float32) * (1.0 / FLOOR), 1.0)
    tau = 1.0 + ALPHA * tldevice.log(ratio)
    tl.store(Out + i, tau, i < n)


def compute_log_scaling_tau(
    positions: torch.Tensor, n_floor: int, alpha: float
) -> torch.Tensor:
    """Return fp32 `1 + alpha * log(max((positions + 1) / n_floor, 1))`."""
    output = torch.empty(positions.shape, device=positions.device, dtype=torch.float32)
    n = positions.numel()
    _log_scaling_tau_kernel[(triton.cdiv(n, 256),)](
        positions, output, n, n_floor, alpha, 256, enable_fp_fusion=False
    )
    return output


# Block size used by the sheared relative logits (not the XPU dot tile).
_REL_BLOCK_N = 128
_DECODE_BLOCK_M = 64


def plan_decode_attention(
    is_local: bool,
    num_reqs: int,
    max_query_len: int,
    num_heads: int,
    num_kv_heads: int,
    rel_extent: int,
) -> int:
    """Pick a split count independent of the KV lengths for graph replay.

    Returns:
        The number of KV splits, or zero for the prefill path.

    """
    if max_query_len > _DECODE_BLOCK_M // (num_heads // num_kv_heads):
        return 0
    work = num_reqs * num_kv_heads
    units = num_compute_units()
    if is_local:
        if work <= (16 if max_query_len <= 2 else 8):
            return triton.cdiv(rel_extent - 1, _REL_BLOCK_N) + 1
        return 5 if work <= 16 else 3 if work <= 32 else 2 if work <= 64 else 1
    return max(units // work, min(units // 8, 6 * units // work))


@triton.jit
def _rel_decode_combine_kernel(
    OPart,
    LsePart,
    Gate,
    Sink,
    Y,
    num_tokens,
    num_actual_tokens,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GATED: tl.constexpr,
):
    """Merge the split partials, then apply the output gate and attention sink
    if `GATED`."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_d = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    if GATED:
        gate = tl.load(Gate + row * stride_gate + head * D + offs_d).to(tl.float32)
        sink = tl.load(Sink + row * stride_sink + head).to(tl.float32)
    y_ptrs = Y + row * H * D + head * D + offs_d
    if row >= num_actual_tokens:
        tl.store(y_ptrs, tl.zeros([BLOCK_D], tl.float32))
        return
    splits = tl.arange(0, BLOCK_S)
    part = (splits * num_tokens + row) * H + head
    lse_s = tl.load(LsePart + part, mask=splits < NUM_SPLITS, other=float("-inf"))
    lse_max = tl.max(lse_s)
    lse_max = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    w = tl.exp2(lse_s - lse_max)
    w_sum = tl.sum(w)
    o_s = tl.load(
        OPart + part[:, None] * D + offs_d[None, :],
        mask=(w > 0.0)[:, None],
        other=0.0,
    )
    # Requests without keys (padding) come out zero.
    o = tl.sum(o_s * (w / tl.where(w_sum == 0.0, 1.0, w_sum))[:, None], 0)
    if GATED:
        lse = (tl.log2(w_sum) + lse_max) * 0.6931471805599453
        o = o * _sigmoid(gate)
        o = o * _sigmoid(lse - sink)
    tl.store(y_ptrs, o)


def rel_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    is_local: bool,
    num_splits: int,
) -> None:
    """Write the gated bf16 `(T, H * D)` attention output for small batches.

    Each split reads the sheared relative logits. If there is more than one
    split, a second launch merges the FP32 partials and applies the gate and
    sink. Padding after `num_actual_tokens` is zeroed.
    """
    num_tokens, num_heads = q.shape[:2]
    extent_pad = rel_logits.shape[2]
    extent = extent_pad - 2 * _REL_BLOCK_N
    assert rel_logits.shape[0] >= num_tokens and rel_logits.shape[1] == num_heads
    assert rel_logits.stride(1) == extent_pad and rel_logits.stride(2) == 1
    assert extent % _REL_BLOCK_N == 0
    assert gate.stride(1) == sinks.stride(1) == 1
    _decode_attention(
        q,
        key_cache,
        value_cache,
        out,
        (rel_logits, gate, sinks),
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        max_query_len,
        num_actual_tokens,
        softmax_scale,
        extent if is_local else 0,
        num_splits,
    )


def block_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    block: int,
    window: int,
    num_splits: int,
) -> None:
    """Write the bf16 `(T, H * D)` attention of each `block`-token request
    to `out`: every query sees the request's keys up to its last one, or the
    last `window` of them if `window` (the DSpark draft block attention).

    Uses the same split-KV kernel without relative logits, gate or sink.
    """
    _decode_attention(
        q,
        key_cache,
        value_cache,
        out,
        None,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        block,
        q.shape[0],
        q.shape[2] ** -0.5,
        window,
        num_splits,
    )


@triton.jit
def _rel_tail_split_bn32_kernel(
    Q,
    K,
    V,
    Rel,
    BlockTable,
    SeqLens,
    PrefixLens,
    CuSeqlensQ,
    OPart,
    LsePart,
    softmax_scale,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_kv_blk,
    stride_kv_slot,
    stride_kv_h,
    stride_rel_t,
    stride_bt,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Split-KV relative-bias tail `[k_prefix, seqlen_k)` paired with CUTLASS prefix."""
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634

    kv_head = tl.program_id(0) // num_splits
    split = tl.program_id(0) % num_splits
    req = tl.program_id(1)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    seqlen_k = tl.load(SeqLens + req)
    k_prefix = tl.load(PrefixLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = rows // G
    g_idx = rows % G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + g_idx
    token = (q_start + tok).to(tl.int64)
    pos = past + tok

    n_lo = k_prefix // BLOCK_N
    n_hi = (seqlen_k + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    tile_end = tl.minimum((tok // 128 + 1) * 128, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h

    for i in range(num_iters):
        n = n_lo + split + i * num_splits
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = (keys >= k_prefix) & (keys < seqlen_k)
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(
            K + kv_ptrs[None, :] + offs_d[:, None],
            mask=key_valid[None, :],
            other=0.0,
        ).to(q.dtype)
        s = tl.dot(q, k) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        in_extent = visible & (dist < E) & row_valid[:, None]
        bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
        s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + kv_ptrs[:, None] + offs_d[None, :],
            mask=key_valid[:, None],
            other=0.0,
        ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    part = (split * num_tokens + token) * H + head
    tl.store(LsePart + part, lse2, mask=row_valid)
    tl.store(OPart + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])


@triton.jit
def _combine_prefix_and_tail_kernel(
    OPart,
    LsePart,
    PrefixOut,
    PrefixLse,
    PrefixLens,
    CuSeqlensQ,
    Gate,
    Sink,
    Y,
    num_tokens,
    num_actual_tokens,
    num_reqs,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    KV_H: tl.constexpr,
    G: tl.constexpr,
    Q_LEN_MAX: tl.constexpr,
    D: tl.constexpr,
    TAIL_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Merge TAIL_SPLITS FP32 tail partials + CUTLASS prefix (FP32 out + nat-log LSE) + gate & sink."""
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_d = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    y_ptrs = Y + row * H * D + head * D + offs_d
    last_tok = tl.load(CuSeqlensQ + num_reqs)
    if (row >= num_actual_tokens) or (row >= last_tok):
        tl.store(y_ptrs, tl.zeros([BLOCK_D], tl.float32))
        return

    # Binary search cu_seqlens_q for arbitrary variable q_len (up to 64 reqs).
    lo = 0
    hi = num_reqs
    for _ in tl.static_range(6):
        mid = (lo + hi) >> 1
        in_range = mid < num_reqs
        end_mid = tl.load(CuSeqlensQ + mid + 1, mask=in_range, other=2147483647)
        cond = in_range & (end_mid <= row)
        lo = tl.where(cond, mid + 1, lo)
        hi = tl.where(cond, hi, mid)
    req = lo
    q_start = tl.load(CuSeqlensQ + req)
    tok = (row - q_start).to(tl.int32)

    kv_head = head // G
    g_idx = head % G
    k_prefix = tl.load(PrefixLens + req)

    splits = tl.arange(0, BLOCK_S)
    part = (splits * num_tokens + row) * H + head
    lse_tail = tl.load(LsePart + part, mask=splits < TAIL_SPLITS, other=float("-inf"))

    p_head = kv_head * (Q_LEN_MAX * G) + tok * G + g_idx
    lse_pre = tl.where(
        k_prefix > 0,
        tl.load(
            PrefixLse + p_head.to(tl.int64) * num_reqs + req,
            mask=k_prefix > 0,
            other=float("-inf"),
        )
        * LOG2E,
        float("-inf"),
    )
    lse_max = tl.maximum(tl.max(lse_tail), lse_pre)
    lse_max_safe = tl.where(lse_max == float("-inf"), 0.0, lse_max)

    w_tail = tl.exp2(lse_tail - lse_max_safe)
    w_pre = tl.exp2(lse_pre - lse_max_safe)
    w_sum = tl.sum(w_tail) + w_pre
    w_sum_safe = tl.where(w_sum == 0.0, 1.0, w_sum)

    o_s = tl.load(
        OPart + part[:, None] * D + offs_d[None, :],
        mask=(w_tail > 0.0)[:, None],
        other=0.0,
    )
    o = tl.sum(o_s * (w_tail / w_sum_safe)[:, None], 0)
    if k_prefix > 0:
        o_pre = tl.load(
            PrefixOut
            + (req.to(tl.int64) * (KV_H * Q_LEN_MAX * G) + p_head.to(tl.int64)) * D
            + offs_d
        ).to(tl.float32)
        o += o_pre * (w_pre / w_sum_safe)

    lse_nat = (tl.log2(w_sum) + lse_max_safe) * LN2
    gate = tl.load(Gate + row * stride_gate + head * D + offs_d).to(tl.float32)
    sink = tl.load(Sink + row * stride_sink + head).to(tl.float32)
    o = o * _sigmoid(gate)
    o = o * _sigmoid(lse_nat - sink)
    tl.store(y_ptrs, o)


def _fa2_prefix_rel_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    num_splits: int,
) -> None:
    from . import _inkling_nvfp4_xe2 as ext

    num_tokens, num_heads, head_dim = q.shape
    num_kv_heads = key_cache.shape[2]
    page_size = key_cache.shape[1]
    group = num_heads // num_kv_heads
    num_reqs = cache_seqlens.shape[0]
    rel_extent = rel_logits.shape[2] - 2 * _REL_BLOCK_N
    device = q.device

    ones_scale = _VERIFY_ONES_SCALE.get(device)
    if ones_scale is None:
        ones_scale = torch.ones((1,), dtype=torch.float32, device=device)
        _VERIFY_ONES_SCALE[device] = ones_scale

    cu_q_key = (device, num_reqs)
    cu_q_1 = _VERIFY_CU_Q1.get(cu_q_key)
    if cu_q_1 is None:
        cu_q_1 = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)
        _VERIFY_CU_Q1[cu_q_key] = cu_q_1

    h_packed = num_kv_heads * max_query_len * group
    s_pre = max(2, min(num_splits, 32))
    tail_splits = num_splits
    block_m = 32 if max_query_len * group > 16 else 16

    q_packed = q.new_empty((num_reqs, h_packed, head_dim))
    prefix_lens = cache_seqlens.new_empty((num_reqs,))
    prefix_out = q.new_empty((num_reqs, h_packed, head_dim), dtype=torch.float32)
    prefix_lse = q.new_empty((h_packed, num_reqs), dtype=torch.float32)
    temp_out = q.new_empty((num_reqs, s_pre, h_packed, head_dim), dtype=torch.float32)
    lse_accum = q.new_empty((num_reqs, h_packed, s_pre), dtype=torch.float32)

    ext.fa2_verify_prefix_xe2(
        q,
        key_cache,
        value_cache,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        q_packed,
        prefix_lens,
        cu_q_1,
        prefix_out,
        prefix_lse,
        temp_out,
        lse_accum,
        ones_scale,
        softmax_scale,
        max_query_len,
        rel_extent,
        s_pre,
        _VERIFY_ATTN_VARIANT,
    )

    o_part = q.new_empty((tail_splits, *q.shape), dtype=torch.float32)
    lse_part = q.new_empty((tail_splits, num_tokens, num_heads), dtype=torch.float32)
    _rel_tail_split_bn32_kernel[(num_kv_heads * tail_splits, num_reqs)](
        q,
        key_cache,
        value_cache,
        rel_logits,
        block_table,
        cache_seqlens,
        prefix_lens,
        cu_seqlens_q,
        o_part,
        lse_part,
        softmax_scale,
        num_tokens,
        tail_splits,
        q.stride(0),
        q.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        rel_logits.stride(0),
        block_table.stride(0),
        H=num_heads,
        G=group,
        D=head_dim,
        E=rel_extent,
        PAGE=page_size,
        BLOCK_M=block_m,
        BLOCK_N=32,
        num_warps=4,
        num_stages=2,
    )
    block_d = 32
    _combine_prefix_and_tail_kernel[(num_tokens, num_heads, head_dim // block_d)](
        o_part,
        lse_part,
        prefix_out,
        prefix_lse,
        prefix_lens,
        cu_seqlens_q,
        gate,
        sinks,
        out,
        num_tokens,
        num_actual_tokens,
        num_reqs,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        KV_H=num_kv_heads,
        G=group,
        Q_LEN_MAX=max_query_len,
        D=head_dim,
        TAIL_SPLITS=tail_splits,
        BLOCK_S=triton.next_power_of_2(tail_splits),
        BLOCK_D=block_d,
        num_warps=4,
    )


def _decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    rel_gate_sinks: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
) -> None:
    num_tokens, num_heads, head_dim = q.shape
    num_kv_heads = key_cache.shape[2]
    group = num_heads // num_kv_heads
    draft = rel_gate_sinks is None
    if rel_gate_sinks is None:
        # Unused placeholders keep the launches typed alike.
        rel_logits = gate = sinks = out
    else:
        rel_logits, gate, sinks = rel_gate_sinks
    assert max_query_len <= _DECODE_BLOCK_M // group
    assert key_cache.stride() == value_cache.stride() and key_cache.stride(3) == 1
    assert q.stride(1) == head_dim and q.stride(2) == 1
    assert out.is_contiguous()
    _use_fa2 = (
        _VERIFY_ATTN_FA2
        and not draft
        and window == 0
        and q.device.type == "xpu"
        and q.dtype == torch.bfloat16
        and key_cache.dtype == torch.float8_e4m3fn
        and value_cache.dtype == torch.float8_e4m3fn
        and head_dim == 128
        and key_cache.shape[1] in (64, 128)
        and max_query_len * group <= 32
        and cache_seqlens.shape[0] <= 64
    )
    if _VERIFY_ATTN_DIAG and not draft and window == 0:
        sig = (
            _use_fa2,
            tuple(q.shape),
            tuple(key_cache.shape),
            key_cache.stride(),
            str(key_cache.dtype),
            max_query_len,
            group,
            int(cache_seqlens.shape[0]),
            num_splits,
        )
        if sig not in _VERIFY_DIAG_SEEN:
            _VERIFY_DIAG_SEEN.add(sig)
            print(f"[INK2_VERIFY_ATTN_DIAG] {sig}", flush=True)
    if _use_fa2:
        _fa2_prefix_rel_decode_attention(
            q,
            key_cache,
            value_cache,
            rel_logits,
            gate,
            sinks,
            out,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_query_len=max_query_len,
            num_actual_tokens=num_actual_tokens,
            softmax_scale=softmax_scale,
            num_splits=num_splits,
        )
        return
    # A single split writes the (gated) output itself.
    fuse_gate = num_splits == 1
    o_part = q.new_empty(
        (0 if fuse_gate else num_splits, *q.shape), dtype=torch.float32
    )
    lse_part = q.new_empty(
        (0 if fuse_gate else num_splits, num_tokens, num_heads), dtype=torch.float32
    )
    rel_attention(
        q,
        key_cache,
        value_cache,
        out if fuse_gate else o_part,
        None if fuse_gate else lse_part,
        None if draft else rel_logits,
        gate,
        sinks,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max_query_len,
        softmax_scale=softmax_scale,
        window=window,
        num_splits=num_splits,
        mode=MODE_GATED if fuse_gate else MODE_PARTIAL,
        block_n=32,
        num_warps=8 if window else 4,
    )
    if fuse_gate:
        out[num_actual_tokens:].zero_()
        return
    block_d = 32
    _rel_decode_combine_kernel[(num_tokens, num_heads, head_dim // block_d)](
        o_part,
        lse_part,
        gate,
        sinks,
        out,
        num_tokens,
        num_actual_tokens,
        gate.stride(0),
        sinks.stride(0),
        H=num_heads,
        D=head_dim,
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        BLOCK_D=block_d,
        GATED=not draft,
        num_warps=4,
    )
