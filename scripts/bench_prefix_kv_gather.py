# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the two hybrid prefix KV gathers on Intel XPU (no SDPA timing).

Set PYTHONPATH to the plugin's src directory or use the installed plugin.
Times are stream-event medians for eager launches over rotating page slices.
The byte counts describe cache/scratch/temporary tensor traffic, not DRAM
counter values. Use --trace to capture the per-window launches and ATen ops.
"""

import argparse
import json
from pathlib import Path
from statistics import median


PAGE, KVH, D = 64, 8, 128
NPHYS = 131072 // PAGE
WINDOW = 4096
WINDOWS = (WINDOW, 3072, 1024)


def _bench(args):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    if not torch.xpu.is_available():
        raise SystemExit("requires Intel XPU")

    from vllm_inkling2_xpu.ops.prefix_kv import (
        gather_prefix_kv_torch,
        gather_prefix_kv_xpu,
    )

    dev = torch.device("xpu", torch.xpu.current_device())
    rng = torch.Generator().manual_seed(24609)
    raw = torch.randint(
        256, (NPHYS, KVH, PAGE, 2 * D), generator=rng, dtype=torch.uint8
    )
    cache = raw.to(dev).view(torch.float8_e4m3fn)
    table = torch.randperm(NPHYS, generator=rng, dtype=torch.int32).to(dev)
    scratch = torch.empty((2, KVH, WINDOW, D), device=dev, dtype=torch.bfloat16)
    sk, sv = scratch[0], scratch[1]

    def stock(ids):
        gather_prefix_kv_torch(cache, ids, sk, sv)

    def fused(ids):
        gather_prefix_kv_xpu(cache, ids, scratch)

    def timed(run, slices):
        start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
        start.record()
        for ids in slices:
            run(ids)
        end.record()
        end.synchronize()
        return 1000 * start.elapsed_time(end) / len(slices)

    with torch.inference_mode():
        for nt in WINDOWS:
            n = nt // PAGE
            # Visit the same random physical pages in the same order in each arm.
            slices = table[: (NPHYS // n) * n].split(n)
            scratch.fill_(-123)
            stock(slices[-1])
            ref = scratch.view(torch.int16).cpu()
            scratch.fill_(-123)
            fused(slices[-1])
            if not torch.equal(ref, scratch.view(torch.int16).cpu()):
                raise RuntimeError(
                    f"gather bit mismatch at {nt} tokens (or scratch overrun)"
                )
            timed(stock, slices)
            timed(fused, slices)
            samples = [
                (timed(stock, slices), timed(fused, slices))
                for _ in range(args.repeats)
            ]
            kv_bytes = nt * KVH * 2 * D
            print(
                json.dumps(
                    {
                        "window_tokens": nt,
                        "torch_us": median(a for a, _ in samples),
                        "fused_us": median(b for _, b in samples),
                        "torch_logical_bytes": 5 * kv_bytes,
                        "fused_logical_bytes": 3 * kv_bytes,
                    }
                ),
                flush=True,
            )

        if args.trace is not None:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]
            ) as prof:
                for nt in WINDOWS:
                    ids = table[: nt // PAGE]
                    for name, run in (("torch", stock), ("fused", fused)):
                        with record_function(f"prefix_kv_gather/{name}/{nt}"):
                            run(ids)
                            torch.xpu.synchronize()
            prof.export_chrome_trace(str(args.trace))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--trace", type=Path, help="optional XPU profiler Chrome trace")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    _bench(args)


if __name__ == "__main__":
    main()
