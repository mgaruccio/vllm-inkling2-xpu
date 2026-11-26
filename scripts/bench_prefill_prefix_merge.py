# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bitwise-check and time the hybrid prefix blend on the pinned XPU runtime.

Use the candidate plugin on PYTHONPATH and one idle XPU. SDPA runs outside
measurement, with the same Q and K/V strides as serving. Each timed window
includes the unchanged BF16->FP32/LSE copies and the complete merge, not the
SDPA or KV gather. Results are synchronized eager wall times, not TTFT.
"""

import argparse
import json
from statistics import median
from time import perf_counter_ns

import torch

from vllm_inkling2_xpu import attention

H, KVH, D, PAGE = 24, 8, 128, 64


def _native_partials(nt, device):
    rng = torch.Generator().manual_seed(8902 + nt)

    def rand(*shape):
        return torch.randn(shape, generator=rng).to(device, torch.bfloat16)

    q = rand(nt, H, D).permute(1, 0, 2).view(KVH, H // KVH, nt, D)
    kv = attention._sdpa_prefill_scratch(device, KVH, PAGE, D)
    window = kv.shape[2]
    assert window == 4096
    for nk in (window, window, PAGE):
        kv[:, :, :nk].copy_(rand(2, KVH, nk, D))
        k, v = kv[:, :, :nk].unsqueeze(2).unbind(0)
        o5, l5 = attention._sdpa_flash(q, k, v, D**-0.5)
        assert o5.dtype == torch.bfloat16 and l5.dtype == torch.float32
        yield o5, l5


def _copy_partial(out, lse, partial, nt):
    o5, l5 = partial
    out[:nt].copy_(o5.reshape(H, nt, D).permute(1, 0, 2))
    lse[:, :nt].copy_(l5.reshape(H, nt))


def _assert_same_bits(actual, expected, label):
    a, b = actual.view(torch.int32), expected.view(torch.int32)
    if not torch.equal(a, b):
        i = tuple((a != b).nonzero()[0].tolist())
        raise AssertionError(
            f"{label}: bit mismatch at {i}: "
            f"0x{a[i].item() & 0xFFFFFFFF:08x} != 0x{b[i].item() & 0xFFFFFFFF:08x}"
        )


def _fixture(nt, device, args):
    first, repeat, boundary = list(_native_partials(nt, device))
    parts = [repeat, first] * (args.merges // 2)
    parts = parts[: args.merges - 1] + [boundary]
    padded = nt + 7 if nt < 2048 else nt
    out = torch.full((padded, H, D), -1.0, dtype=torch.float32, device=device)
    lse = torch.full((H, padded), -2.0, dtype=torch.float32, device=device)
    other, other_lse = torch.empty_like(out), torch.empty_like(lse)

    if not attention.supports_fused_prefix_merge(out, other, nt):
        raise RuntimeError(
            "fused blend ineligible; check XPU layout and fast-math flags"
        )
    _copy_partial(out, lse, first, nt)
    ref_out, ref_lse = out.clone(), lse.clone()
    for i, part in enumerate(parts):
        _copy_partial(other, other_lse, part, nt)
        attention._merge_lse(ref_out, ref_lse, other, other_lse, nt)
        attention._merge_lse(out, lse, other, other_lse, nt, fuse_out=True)
        _assert_same_bits(out, ref_out, f"nt={nt}, merge {i}, output including padding")
        _assert_same_bits(lse, ref_lse, f"nt={nt}, merge {i}, LSE including padding")
    del ref_out, ref_lse

    def run(fused):
        _copy_partial(out, lse, first, nt)
        torch.xpu.synchronize(device)
        start = perf_counter_ns()
        for part in parts:
            _copy_partial(other, other_lse, part, nt)
            attention._merge_lse(out, lse, other, other_lse, nt, fuse_out=fused)
        torch.xpu.synchronize(device)
        return (perf_counter_ns() - start) / (1000 * len(parts))

    if nt == 2048 and args.trace:
        from torch.profiler import ProfilerActivity, profile, record_function

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as p:
            for name, fused in (
                ("stock_prefix_merge", False),
                ("fused_prefix_merge", True),
            ):
                _copy_partial(out, lse, first, nt)
                _copy_partial(other, other_lse, repeat, nt)
                torch.xpu.synchronize(device)
                with record_function(name):
                    attention._merge_lse(out, lse, other, other_lse, nt, fuse_out=fused)
                    torch.xpu.synchronize(device)
        p.export_chrome_trace(args.trace)

    for _ in range(args.warmup):
        run(False)
        run(True)
    samples = {name: [] for name in ("off1", "on", "off2")}
    for _ in range(args.samples):
        for name, fused in (("off1", False), ("on", True), ("off2", False)):
            samples[name].append(run(fused))
    medians = {name: median(times) for name, times in samples.items()}
    return {
        "nt": nt,
        "merges_per_trial": len(parts),
        "native_out_stride": first[0].stride(),
        "native_lse_stride": first[1].stride(),
        "acc_out_stride": out.stride(),
        "acc_lse_stride": lse.stride(),
        "bitwise": True,
        "wall_us_per_window": samples,
        "medians_us_per_window": medians,
        "beats_both_controls": medians["on"] < min(medians["off1"], medians["off2"]),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nt", type=int, nargs="+", default=(127, 129, 2048))
    parser.add_argument("--merges", type=int, default=28)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument(
        "--trace", help="optional Chrome trace of one merge per arm at nt=2048"
    )
    args = parser.parse_args()
    if min(*args.nt, args.merges, args.samples) < 1 or args.warmup < 0:
        parser.error("nt, merges and samples must be positive; warmup nonnegative")
    if not torch.xpu.is_available():
        parser.error("requires Intel XPU")
    dev = torch.device("xpu", torch.xpu.current_device())
    for nt in args.nt:
        print(json.dumps(_fixture(nt, dev, args)), flush=True)


if __name__ == "__main__":
    main()
