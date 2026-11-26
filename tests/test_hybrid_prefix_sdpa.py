# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests and XPU parity checks for hybrid prefix flash SDPA."""

import os
from types import SimpleNamespace

import pytest
import torch

import vllm_inkling2_xpu.attention as attention
from vllm_inkling2_xpu.attention import Inkling2Attention

# Small geometry that keeps every tensor CPU-sized: 24 heads in 8 KV-head
# groups of 3, 64-token pages, a 1024-token relative-bias window.
H, KVH, GRP, D, PAGE, REL = 24, 8, 3, 128, 64, 1024
SCALE = D**-0.5


def _fp8_kv(npages: int) -> torch.Tensor:
    """A (pages, kv_h, page, 2*D) uint8 cache holding valid E4M3 values."""
    bf16 = torch.randn(npages, KVH, PAGE, 2 * D, dtype=torch.bfloat16)
    return bf16.to(torch.float8_e4m3fn).view(torch.uint8)


def _seq_kv(kv: torch.Tensor, block_table: torch.Tensor, seq_len: int):
    """K/V as (kv_h, seq_len, D) bf16 in block-table (logical) order."""
    pages = kv.view(torch.float8_e4m3fn)[block_table.long()].to(torch.bfloat16)
    k = pages[..., :D].permute(1, 0, 2, 3).reshape(KVH, -1, D)
    v = pages[..., D:].permute(1, 0, 2, 3).reshape(KVH, -1, D)
    return k[:, :seq_len], v[:, :seq_len]


def _make_layer() -> Inkling2Attention:
    layer = object.__new__(Inkling2Attention)
    layer.fp8_kv = True
    layer.is_local = False
    layer.sliding_window = 0
    layer.rel_extent = REL
    layer.num_heads = H
    layer.num_kv_heads = KVH
    layer.head_dim = D
    layer.scaling = SCALE
    return layer


def _make_md(seq_len: int, nt: int, block_table: torch.Tensor, cpu_len=True):
    return SimpleNamespace(
        num_actual_tokens=nt,
        num_decode_tokens=0,
        max_query_len=nt,
        query_start_loc=torch.tensor([0, nt], dtype=torch.int32),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32),
        block_table=block_table.unsqueeze(0),
        single_prefill_seq_len=seq_len if cpu_len else None,
    )


def _bias_table() -> torch.Tensor:
    """Deterministic (H, rel_extent) bias for the test's fake tail."""
    return torch.linspace(-1.0, 1.0, H * REL, dtype=torch.float64).view(H, REL)


def _reference(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    seq_len: int,
    nt: int,
):
    """Full attention in fp64: causal + bias for ``dist < rel_extent``.

    Returns ``(out, lse)`` shaped ``(nt, H, D)`` and ``(H, nt)``.
    """
    bias = _bias_table()
    qpos = seq_len - nt + torch.arange(nt)
    dist = qpos[:, None] - torch.arange(seq_len)[None, :]
    causal = dist >= 0
    has_bias = (dist >= 0) & (dist < REL)
    qb = q.permute(1, 0, 2).double()
    kb = k_seq.double().repeat_interleave(GRP, dim=0)
    vb = v_seq.double().repeat_interleave(GRP, dim=0)
    bmat = bias[:, dist.clamp(0, REL - 1).long()] * has_bias.unsqueeze(0)
    scores = qb @ kb.transpose(-1, -2) * SCALE + bmat
    scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
    out = torch.softmax(scores, dim=-1) @ vb
    lse = torch.logsumexp(scores, dim=-1)
    return out.permute(1, 0, 2), lse


def _fake_rel_attention(k_seq, v_seq, seq_len, nt):
    """Stand-in for the Triton tail: biased attention over one key range."""

    def fake(q, k, v, out, lse, rel, **kwargs):
        k_lo = kwargs["k_lo_tok"]
        k_hi = min(kwargs["k_hi_tok"], seq_len)
        rows = q.shape[0]
        bias = _bias_table()
        qpos = seq_len - rows + torch.arange(rows)
        dist = qpos[:, None] - torch.arange(k_lo, k_hi)[None, :]
        causal = (dist >= 0) & (torch.arange(k_lo, k_hi) < seq_len)
        has_bias = causal & (dist < REL)
        qb = q.permute(1, 0, 2).double()
        kb = k_seq[:, k_lo:k_hi].double().repeat_interleave(GRP, dim=0)
        vb = v_seq[:, k_lo:k_hi].double().repeat_interleave(GRP, dim=0)
        bmat = bias[:, dist.clamp(0, REL - 1).long()] * has_bias.unsqueeze(0)
        scores = qb @ kb.transpose(-1, -2) * SCALE + bmat
        scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
        out[:rows] = (torch.softmax(scores, dim=-1) @ vb).permute(1, 0, 2)
        lse[:, :rows] = torch.logsumexp(scores, dim=-1)

    return fake


def _run_prefill(layer, md, kv, nt, monkeypatch, sdpa_calls=None, rel_calls=None):
    """Drive `_prefill_attention` with the Triton tail faked and spies on."""
    seq_len = md.seq_lens[0].item()
    block_table = md.block_table[0]
    k_seq, v_seq = _seq_kv(kv, block_table, seq_len)

    if rel_calls is not None:
        monkeypatch.setattr(
            attention,
            "rel_attention",
            lambda *a, **k: (
                rel_calls.append((k.get("k_lo_tok"), k.get("k_hi_tok"))),
                _fake_rel_attention(k_seq, v_seq, seq_len, nt)(*a, **k),
            )[1],
        )
    if sdpa_calls is not None:
        real = attention._sdpa_flash

        def spy(q, k, v, scale):
            sdpa_calls.append(k.shape[2])
            return real(q, k, v, scale)

        monkeypatch.setattr(attention, "_sdpa_flash", spy)

    q = torch.randn(nt, H, D, dtype=torch.bfloat16)
    rel = torch.zeros((nt + 128, H, REL + 256), dtype=torch.bfloat16)
    out = torch.zeros(nt, H, D, dtype=torch.float32)
    lse = torch.zeros(H, nt, dtype=torch.float32)
    layer._prefill_attention(md, kv, q, rel, out, lse, 0)
    return q, k_seq, v_seq, out, lse


@pytest.mark.parametrize("fuse_out", [False, True])
def test_merge_lse_matches_two_partial_reference(fuse_out, monkeypatch):
    """`_merge_lse` on CPU keeps the stock path even if fusion is requested."""

    def unexpected(*args):
        pytest.fail("fused prefix merge launched on CPU")

    monkeypatch.setattr(attention, "merge_prefix_out_", unexpected)
    torch.manual_seed(3)
    nt, n0, n1 = 8, 48, 32
    q = torch.randn(nt, H, D)
    k = torch.randn(n0 + n1, KVH, D)
    v = torch.randn(n0 + n1, KVH, D)
    kb = k.permute(1, 0, 2).repeat_interleave(GRP, dim=0)
    vb = v.permute(1, 0, 2).repeat_interleave(GRP, dim=0)
    scores = torch.einsum("thd,hkd->htk", q, kb) * SCALE
    s0, s1 = scores[..., :n0], scores[..., n0:]
    l0 = torch.logsumexp(s0, dim=-1)
    l1 = torch.logsumexp(s1, dim=-1)
    o0 = torch.einsum("htk,hkd->thd", torch.softmax(s0, dim=-1), vb[:, :n0])
    o1 = torch.einsum("htk,hkd->thd", torch.softmax(s1, dim=-1), vb[:, n0:])

    out = torch.zeros(nt, H, D)
    lse = torch.zeros(H, nt)
    out[:nt] = o0
    lse[:, :nt] = l0
    attention._merge_lse(out, lse, o1, l1, nt, fuse_out=fuse_out)

    ref = torch.logsumexp(scores, dim=-1)
    ref_o = torch.einsum("htk,hkd->thd", torch.softmax(scores, dim=-1), vb)
    assert torch.allclose(lse[:, :nt], ref, atol=1e-5)
    assert torch.allclose(out[:nt], ref_o, atol=1e-4, rtol=1e-4)


def test_sdpa_prefill_scratch_shared_bounded_and_page_aligned(monkeypatch):
    """One <=16 MiB K/V scratch per page shape, shared by every layer."""
    cpu = torch.device("cpu")
    buf = attention._sdpa_prefill_scratch(cpu, KVH, PAGE, D)
    assert buf is not None
    assert buf.dtype == torch.bfloat16
    assert buf.shape[0] == 2 and buf.shape[1] == KVH and buf.shape[3] == D
    # Window is page-aligned and within the <=16 MiB budget.
    assert buf.shape[2] % PAGE == 0
    assert buf.shape[2] <= 8192
    assert buf.nbytes <= attention._SDPA_PREFILL_SCRATCH_MAX_BYTES
    # K/V at full geometry fill the budget exactly: 4K-token windows.
    assert buf.shape == (2, KVH, 4096, D)
    assert buf.nbytes == 16 * 1024 * 1024
    # Same key -> same buffer; different page shape -> its own buffer.
    assert attention._sdpa_prefill_scratch(cpu, KVH, PAGE, D) is buf
    assert attention._sdpa_prefill_scratch(cpu, 4, PAGE, D) is not buf
    # Misaligned pages and meta devices reserve nothing.
    assert attention._sdpa_prefill_scratch(cpu, KVH, 12, D) is None
    assert attention._sdpa_prefill_scratch(torch.device("meta"), KVH, PAGE, D) is None

    monkeypatch.setattr(attention, "_SDPA_PREFILL_SCRATCH_MAX_BYTES", 1 << 20)
    small = attention._sdpa_prefill_scratch(cpu, 2, PAGE, D)
    assert small.shape == (2, 2, 1024, D)


def test_hybrid_prefix_sdpa_matches_reference_attention(monkeypatch):
    """Chunked bias-free SDPA prefix + biased tail == full reference."""
    torch.manual_seed(11)
    seq_len, nt = 3000, 16
    npages = (seq_len + PAGE - 1) // PAGE + 2
    kv = _fp8_kv(npages)
    block_table = torch.randperm(npages, dtype=torch.int32)[
        : (seq_len + PAGE - 1) // PAGE
    ]
    layer = _make_layer()
    md = _make_md(seq_len, nt, block_table)

    # 4 MiB K/V scratch -> 1024-token (16-page) windows: the 30-page
    # prefix exercises the multi-window merge. Fresh dicts keep window
    # sizes independent of test order.
    monkeypatch.setattr(attention, "_SDPA_PREFILL_SCRATCH", {})
    monkeypatch.setattr(attention, "_SDPA_PREFILL_SCRATCH_MAX_BYTES", 4 << 20)
    monkeypatch.setattr(attention, "_FP8_PREFILL_SCRATCH_MAX_BYTES", 1 << 20)
    monkeypatch.setattr(attention, "_HYBRID_PREFIX_SDPA", True)

    sdpa_calls, rel_calls = [], []
    q, k_seq, v_seq, out, lse = _run_prefill(
        layer, md, kv, nt, monkeypatch, sdpa_calls, rel_calls
    )

    k0_tok = seq_len - nt - REL + 1  # 1961
    sdpa_end = k0_tok // PAGE  # 30 pages
    end_page = (seq_len + PAGE - 1) // PAGE  # 47
    assert sdpa_calls == [16 * PAGE, 14 * PAGE]
    assert rel_calls and rel_calls[0][0] == sdpa_end * PAGE

    out_ref, lse_ref = _reference(q, k_seq, v_seq, seq_len, nt)
    rel_out = (out[:nt].double() - out_ref).norm() / out_ref.norm()
    rel_lse = (lse[:, :nt].double() - lse_ref).norm() / lse_ref.norm()
    assert rel_out < 3e-3
    assert rel_lse < 1e-4
    assert end_page > sdpa_end


def test_flag_off_keeps_byte_identical_stock_path(monkeypatch):
    """Default 0 never touches the SDPA arm or its scratch."""
    torch.manual_seed(5)
    seq_len, nt = 3000, 16
    npages = (seq_len + PAGE - 1) // PAGE + 2
    kv = _fp8_kv(npages)
    block_table = torch.randperm(npages, dtype=torch.int32)[
        : (seq_len + PAGE - 1) // PAGE
    ]
    layer = _make_layer()
    md = _make_md(seq_len, nt, block_table)

    monkeypatch.setattr(attention, "_FP8_PREFILL_SCRATCH_MAX_BYTES", 1 << 20)
    monkeypatch.setattr(attention, "_HYBRID_PREFIX_SDPA", False)

    sdpa_calls, rel_calls = [], []
    _, _, _, out, lse = _run_prefill(
        layer, md, kv, nt, monkeypatch, sdpa_calls, rel_calls
    )
    end_page = (seq_len + PAGE - 1) // PAGE
    # Stock: the whole page range runs through rel_attention chunks.
    assert sdpa_calls == []
    assert rel_calls[0] == (0, min(4, end_page) * PAGE)


def test_hybrid_disabled_without_cpu_metadata_seq_len(monkeypatch):
    """The SDPA arm only engages on CPU-metadata seq len (zero .item())."""
    torch.manual_seed(7)
    seq_len, nt = 3000, 16
    npages = (seq_len + PAGE - 1) // PAGE + 2
    kv = _fp8_kv(npages)
    block_table = torch.randperm(npages, dtype=torch.int32)[
        : (seq_len + PAGE - 1) // PAGE
    ]
    layer = _make_layer()
    md = _make_md(seq_len, nt, block_table, cpu_len=False)

    monkeypatch.setattr(attention, "_FP8_PREFILL_SCRATCH_MAX_BYTES", 1 << 20)
    monkeypatch.setattr(attention, "_HYBRID_PREFIX_SDPA", True)

    sdpa_calls, rel_calls = [], []
    _run_prefill(layer, md, kv, nt, monkeypatch, sdpa_calls, rel_calls)
    # seq len arrived via the device fallback -> stock chunked arm, no SDPA.
    assert sdpa_calls == []
    assert rel_calls and rel_calls[0] == (0, 4 * PAGE)


def test_hybrid_skipped_when_prefix_shorter_than_rel_extent(monkeypatch):
    """k0 <= 0 (no bias-free keys) leaves the stock path untouched."""
    torch.manual_seed(13)
    seq_len, nt = 400, 16  # 400 - 16 - 1024 + 1 < 0
    npages = (seq_len + PAGE - 1) // PAGE + 2
    kv = _fp8_kv(npages)
    block_table = torch.arange(npages, dtype=torch.int32)[
        : (seq_len + PAGE - 1) // PAGE
    ]
    layer = _make_layer()
    md = _make_md(seq_len, nt, block_table)

    monkeypatch.setattr(attention, "_FP8_PREFILL_SCRATCH_MAX_BYTES", 1 << 20)
    monkeypatch.setattr(attention, "_HYBRID_PREFIX_SDPA", True)

    sdpa_calls, rel_calls = [], []
    _run_prefill(layer, md, kv, nt, monkeypatch, sdpa_calls, rel_calls)
    assert sdpa_calls == []
    end_page = (seq_len + PAGE - 1) // PAGE
    assert rel_calls == [(0, 4 * PAGE), (4 * PAGE, end_page * PAGE)]


def test_window_gather_and_merge_use_reserved_scratch(monkeypatch):
    """SDPA windows read slices of the one reserved buffer (no per-window
    allocations) and the gather lands pages in block-table order."""
    torch.manual_seed(17)
    seq_len, nt = 2000, 8
    npages = (seq_len + PAGE - 1) // PAGE + 2
    kv = _fp8_kv(npages)
    block_table = torch.randperm(npages, dtype=torch.int32)[
        : (seq_len + PAGE - 1) // PAGE
    ]
    layer = _make_layer()
    md = _make_md(seq_len, nt, block_table)

    # A 2 MiB scratch = 512-token (8-page) windows over the 15-page
    # prefix: 512-token then 448-token windows exercise the merge.
    monkeypatch.setattr(attention, "_SDPA_PREFILL_SCRATCH", {})
    monkeypatch.setattr(attention, "_SDPA_PREFILL_SCRATCH_MAX_BYTES", 2 << 20)
    monkeypatch.setattr(attention, "_FP8_PREFILL_SCRATCH_MAX_BYTES", 1 << 20)
    monkeypatch.setattr(attention, "_HYBRID_PREFIX_SDPA", True)

    buf = attention._sdpa_prefill_scratch(torch.device("cpu"), KVH, PAGE, D)
    real = attention._sdpa_flash
    seen = []

    def spy(q, k, v, scale):
        seen.append(k.untyped_storage().data_ptr())
        return real(q, k, v, scale)

    monkeypatch.setattr(attention, "_sdpa_flash", spy)
    monkeypatch.setattr(
        attention,
        "rel_attention",
        lambda *a, **k: None,
    )

    q = torch.randn(nt, H, D, dtype=torch.bfloat16)
    rel = torch.zeros((nt + 128, H, REL + 256), dtype=torch.bfloat16)
    out = torch.zeros(nt, H, D, dtype=torch.float32)
    lse = torch.zeros(H, nt, dtype=torch.float32)
    layer._prefill_attention(md, kv, q, rel, out, lse, 0)

    k0_tok = seq_len - nt - REL + 1  # 969
    sdpa_end = k0_tok // PAGE  # 15 pages -> 512+448 tokens
    assert seen and len(set(seen)) == 1
    assert seen[0] == buf[0].untyped_storage().data_ptr()

    # Gather landed the right K values per logical page. Each window
    # reuses the scratch from offset 0, so the buffer's front holds the
    # second window (pages 8..14) and the tail of window 1 follows.
    def gather(page_idx):
        return (
            kv.view(torch.float8_e4m3fn)[block_table[page_idx].long()]
            .to(torch.bfloat16)[..., :D]
            .permute(1, 0, 2, 3)
            .reshape(KVH, -1, D)
        )

    assert torch.equal(buf[0][:, :448], gather(range(8, sdpa_end)))
    assert torch.equal(buf[0][:, 448:512], gather(range(0, 8))[:, 448:512])


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires Intel XPU")
@pytest.mark.parametrize("page,cnt,padded", [(64, 3, False), (16, 129, True)])
@torch.inference_mode()
def test_xpu_fused_prefix_gather_fp8_bits(page, cnt, padded):
    """Exercise all E4M3FN codes and keep the inactive scratch suffix intact."""
    dev = torch.device("xpu", torch.xpu.current_device())
    rng = torch.Generator().manual_seed(791 + page)
    nphys = cnt + 29
    step, width = (2, 2 * D + 16) if padded else (1, 2 * D)
    raw = torch.randint(
        256, (step * nphys, KVH, page, width), generator=rng, dtype=torch.uint8
    )
    raw[0, 0, 0, : 2 * D] = torch.arange(256, dtype=torch.uint8)
    kv = raw.to(dev)[::step, :, :, : 2 * D].view(torch.float8_e4m3fn)
    p_lo = torch.randint(1, 30, (), generator=rng).item()
    table = torch.full((2 * (p_lo + cnt + 1),), -1, dtype=torch.int32)
    table[2 * p_lo : 2 * (p_lo + cnt) : 2] = (
        1 + torch.randperm(nphys - 1, dtype=torch.int32, generator=rng)[:cnt]
    )
    table[2 * (p_lo + cnt - 1)] = 0  # select the page with all FP8 codes
    pages = table.to(dev)[2 * p_lo : 2 * (p_lo + cnt) : 2]

    ref = torch.full(
        (2, KVH, (cnt + 2) * page, D), -123, dtype=torch.bfloat16, device=dev
    )
    got = torch.full_like(ref, -123)
    attention.gather_prefix_kv_torch(kv, pages, ref[0], ref[1])
    attention.gather_prefix_kv_xpu(kv, pages, got)
    # Compare raw bits including NaN payloads and signed zero. The extra
    # pages in the destination detect writes beyond the active segment end.
    assert torch.equal(got.view(torch.int16).cpu(), ref.view(torch.int16).cpu())


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires Intel XPU")
@pytest.mark.parametrize(
    "offset,nt,full_windows",
    [
        pytest.param(-1, 129, 1, id="-1"),
        pytest.param(1, 129, 1, id="1"),
        pytest.param(1, 2048, 2, id="serving-chunk"),
    ],
)
@torch.inference_mode()
def test_xpu_hybrid_prefix_sdpa_page_boundary(monkeypatch, offset, nt, full_windows):
    """Run real gather, flash, merge and biased-tail kernels under all flag pairs."""
    from test_attention import shear_rel_logits

    dev = torch.device("xpu", torch.xpu.current_device())
    window = min(
        attention._SDPA_WIN_MAX_TOKENS,
        attention._SDPA_PREFILL_SCRATCH_MAX_BYTES // (4 * KVH * D),
    )
    prefix_end = full_windows * window + PAGE + offset
    seq_len = prefix_end + nt + REL - 1
    pages = (seq_len + PAGE - 1) // PAGE
    rng = torch.Generator().manual_seed(841)
    block_table = torch.randperm(pages, generator=rng, dtype=torch.int32).to(dev)
    kv = (
        torch.randn(pages, KVH, PAGE, 2 * D, generator=rng)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .to(dev)
    )
    q = torch.randn(nt, H, D, generator=rng).mul_(0.5).to(dev, torch.bfloat16)
    bias = torch.randn(nt, H, REL, generator=rng).mul_(0.25).to(torch.bfloat16)
    rel = shear_rel_logits(bias, [(nt, seq_len)], 128, is_local=False).to(dev)
    md = _make_md(seq_len, nt, block_table)
    md.query_start_loc = md.query_start_loc.to(dev)
    md.seq_lens = md.seq_lens.to(dev)
    layer = _make_layer()

    # Limit test VRAM without changing the SDPA window geometry.
    monkeypatch.setattr(attention, "_FP8_PREFILL_SCRATCH", {})
    monkeypatch.setattr(attention, "_FP8_PREFILL_SCRATCH_MAX_BYTES", 16 << 20)
    monkeypatch.setattr(attention, "_SDPA_PREFILL_SCRATCH", {})
    dispatch, calls = [], []
    flash = attention._sdpa_flash

    def record_flash(query, key, value, scale):
        dispatch.append(("_sdpa_flash", key.shape[2]))
        out, lse = flash(query, key, value, scale)
        calls.append(
            tuple(
                (t.shape, t.stride(), t.contiguous().view(torch.uint8).cpu())
                for t in (query, key, value, out, lse)
            )
        )
        return out, lse

    def spy(name, describe):
        real = getattr(attention, name)

        def wrapped(*args, **kwargs):
            dispatch.append((name, describe(*args, **kwargs)))
            return real(*args, **kwargs)

        monkeypatch.setattr(attention, name, wrapped)

    monkeypatch.setattr(attention, "_sdpa_flash", record_flash)
    spy("gather_prefix_kv_torch", lambda cache, ids, *scratch: ids.numel())
    spy("gather_prefix_kv_xpu", lambda cache, ids, scratch: ids.numel())
    spy("_merge_lse", lambda *args, fuse_out=False: fuse_out)
    spy("merge_prefix_out_", lambda out, *args: out.shape[0])
    spy("rel_attention", lambda *a, k_lo_tok, k_hi_tok, **kw: (k_lo_tok, k_hi_tok))

    def run(hybrid, *, gather, merge):
        dispatch.clear()
        calls.clear()
        monkeypatch.setattr(attention, "_HYBRID_PREFIX_SDPA", hybrid)
        monkeypatch.setattr(attention, "_FUSED_PREFIX_KV_GATHER", gather)
        monkeypatch.setattr(attention, "_FUSED_PREFIX_MERGE", merge)
        out = torch.full((nt + 7, H, D), torch.nan, device=dev, dtype=torch.float32)
        lse = torch.full((H, nt + 7), torch.nan, device=dev, dtype=torch.float32)
        layer._prefill_attention(md, kv, q, rel, out, lse, 0)
        return out.cpu(), lse.cpu()

    # The opt-ins must not affect the non-hybrid (entirely Triton) reference.
    stock_out, stock_lse = run(False, gather=True, merge=True)
    assert dispatch and all(
        name == "rel_attention" or (name, arg) == ("_merge_lse", False)
        for name, arg in dispatch
    )

    windows = [window] * full_windows + ([PAGE] if offset > 0 else [])

    def check_dispatch(gather, merge):
        gather_name = "gather_prefix_kv_xpu" if gather else "gather_prefix_kv_torch"
        expected = []
        for i, tokens in enumerate(windows):
            expected.extend([(gather_name, tokens // PAGE), ("_sdpa_flash", tokens)])
            if i:
                expected.append(("_merge_lse", merge))
                if merge:
                    expected.append(("merge_prefix_out_", nt))
        # The biased tail always runs Triton relative attention and stock merge.
        expected.extend(
            [("rel_attention", (sum(windows), pages * PAGE)), ("_merge_lse", False)]
        )
        assert dispatch == expected, f"gather={gather}, merge={merge}"

    ref_out, ref_lse = run(True, gather=False, merge=False)
    check_dispatch(False, False)
    torch.testing.assert_close(ref_lse, stock_lse, atol=2e-3, rtol=1e-5)
    torch.testing.assert_close(ref_out, stock_out, atol=3e-4, rtol=1e-2)
    ref_calls = calls.copy()

    for gather, merge in ((True, False), (False, True), (True, True)):
        out, lse = run(True, gather=gather, merge=merge)
        check_dispatch(gather, merge)
        label = f"gather={gather}, merge={merge}"
        for got_call, ref_call in zip(calls, ref_calls, strict=True):
            for got, ref in zip(got_call, ref_call, strict=True):
                assert got[:2] == ref[:2], label  # SDPA shape and strides
                assert torch.equal(got[2], ref[2]), label  # SDPA input/output bits
        assert torch.equal(out.view(torch.int32), ref_out.view(torch.int32)), label
        assert torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32)), label


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires Intel XPU")
@torch.inference_mode()
def test_xpu_fused_prefix_merge_fp_edges():
    """Compare output, LSE, and untouched padding as bits, not float equality."""
    dev = torch.device("xpu", torch.xpu.current_device())
    nt, h = 11, 3  # Non-power-of-two head count and a masked final kernel tile.
    values = [
        0x00000000,
        0x80000000,  # signed zero
        0x00000001,
        0x807FFFFF,  # smallest positive / largest negative subnormal
        0x00800000,
        0x80800000,  # smallest normals
        0x3F800001,
        0xBF800001,  # near cancellation / rounding boundaries
        0x7F7FFFFF,
        0xFF7FFFFF,  # maximum magnitudes
        0x7F800000,
        0xFF800000,  # infinities
        0x7FC00001,
        0xFFC00002,
        0x7F800003,  # distinct NaNs (including signaling)
    ]
    bits = torch.tensor(values, dtype=torch.int64).to(torch.int32)
    t, head, d = torch.meshgrid(
        torch.arange(nt + 4), torch.arange(h), torch.arange(D), indexing="ij"
    )
    out = bits[(t + head + d) % len(values)].view(torch.float32).to(dev)
    other = bits[(t + 2 * head - d) % len(values)].view(torch.float32).to(dev)
    inf, nan = float("inf"), float("nan")
    lse_pairs = [
        (-inf, -inf),
        (-inf, 0),
        (0, -inf),
        (0, 0),
        (0, -1.25),
        (0, -87.5),
        (-103.0, 0),
        (-104.0, 0),
        (inf, 0),
        (inf, inf),
        (nan, 0),
    ]
    lse = torch.full((h, nt + 4), -99.0, device=dev, dtype=torch.float32)
    other_lse = lse.clone()
    l0, l1 = torch.tensor(lse_pairs, dtype=torch.float32, device=dev).unbind(1)
    for j in range(h):
        lse[j, :nt], other_lse[j, :nt] = l0.roll(j), l1.roll(j)
    ref_out, ref_lse = out.clone(), lse.clone()
    assert attention.supports_fused_prefix_merge(out, other, nt)
    attention._merge_lse(ref_out, ref_lse, other, other_lse, nt)
    attention._merge_lse(out, lse, other, other_lse, nt, fuse_out=True)
    assert torch.equal(out.view(torch.int32), ref_out.view(torch.int32))
    assert torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32))


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires Intel XPU")
@torch.inference_mode()
def test_xpu_fused_prefix_merge_does_not_contract():
    dev = torch.device("xpu", torch.xpu.current_device())
    out = torch.full((1, 1, D), 1 + 2**-23, device=dev, dtype=torch.float32)
    other = -out
    w = torch.full((1, 1), 0.5 - 2**-25, device=dev, dtype=torch.float32)
    assert attention.supports_fused_prefix_merge(out, other, 1)
    # Both products separately round to +/- 0.5. Fusing either product into
    # the add preserves its residual, so the result is no longer +0.
    attention.merge_prefix_out_(out, other, w, w)
    assert out.view(torch.int32).count_nonzero().item() == 0


@pytest.mark.parametrize(
    ("env", "attr"),
    [
        ("INK2_HYBRID_PREFIX_SDPA", "_HYBRID_PREFIX_SDPA"),
        ("INK2_FUSED_PREFIX_MERGE", "_FUSED_PREFIX_MERGE"),
        ("INK2_FUSED_PREFIX_KV_GATHER", "_FUSED_PREFIX_KV_GATHER"),
    ],
)
def test_env_flag_defaults_to_off(env, attr):
    if os.environ.get(env) == "1":
        pytest.skip("test env has the flag enabled")
    assert getattr(attention, attr) is False
