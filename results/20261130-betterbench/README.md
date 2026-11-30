# Inkling 2 Mini 409K — BetterBench and repeat checks

2026-11-30, one 32 GB Arc Pro B70 at 275 W. Three sequential full-suite arms on the same card: previous 409K configuration → [Track 1](../../README.md#optional-track-1-recipe-for-single-stream-and-long-context) → previous 409K configuration. This is a server-level A/B/A comparison, not BetterBench's request-level two-endpoint A/B. Both configurations used [the same model revision](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7), 409,000 max length, FP8 KV, C32 scheduler cap, native prefix caching, and probabilistic DSpark. The launch flags and software pins are in the [original comparison](https://github.com/mgaruccio/b70-inference/tree/3a9702483e877eabb2eb5e21e6d3f76e769ee6ae/results/20261128-inkling2-c1-final). The benchmark read the promoted Track 1 staging tree; it did not change production settings.

## Full BetterBench

[BetterBench 0.4.0 at `1de941d`](https://github.com/GGZ14/BetterBench/tree/1de941d256ddd633a8c117963ba72aebe4b4d5e4), corpus v1 (`e332dceff176d033`), `run --greedy --seed 42 --passes 20 --warmup 3` with all phases enabled. Each arm completed all 160 measured single-stream requests (20 × 8 categories), 48 requests per concurrency level (1/2/4/8/16), and eight measured prefill requests at each of five depths. Single-stream throughput below is the median across the 160 requests, not BetterBench's weighted score. IQR bounds and coefficient of variation summarize dispersion across mixed workloads, not repeatability of a fixed workload.

| Metric | Control before | Track 1 | Control after |
|---|---:|---:|---:|
| Single-stream decode median (tok/s) | 110.40 | **124.54** | 111.52 |
| Single-stream decode IQR bounds (tok/s) | 84.53–131.72 | 100.26–142.01 | 86.63–131.19 |
| Single-stream decode coefficient of variation | 28.3% | 25.4% | 29.3% |
| C2 aggregate output (tok/s) | 150.16 | **170.36** | 152.91 |
| C16 aggregate output (tok/s) | 416.84 | **438.62** | 419.92 |
| Prefill median at nominal 64K (prompt tok/s) | 3435.68 | **3654.23** | 3438.50 |
| Draft tokens proposed / accepted, entire suite | 343081 / 117488 | 309801 / 116285 | 344266 / 117383 |
| Preemptions, entire suite | 0 | 0 | 0 |

Track 1's pooled-request median decode was **12.2% higher** than the mean of the neighboring control medians. Full request metrics (hostname and loopback endpoint omitted): [control before](control-before.json.gz), [Track 1](track1.json.gz), [control after](control-after.json.gz).

## Checks outside BetterBench

- **Synthetic C2 still regressed.** In `vllm bench serve` (random 512 input / 128 output, three trials per arm), C2 median output throughput was `123.34 → 108.76 → 122.09 tok/s` (**−11.4%** against the mean of the control medians). This is a different workload from BetterBench C2. See [all vLLM sweep trials and repeat checks](checks.json).
- **Greedy divergence reproduced.** The final control matched all eight 64-token checks against the initial control. Track 1 matched six. Both 32,771-token checks (cold and warm) shared the first 35 output tokens before divergence. This is an exactness check, not a task-quality evaluation; no general quality parity is claimed.
- **Long-context retrieval passed.** Track 1 returned all three exact codes at 207,257 and 388,513 input tokens. The 375K cold decode/TTFT measurements in the main README come from the separate [November 28 sweep](https://github.com/mgaruccio/b70-inference/tree/3a9702483e877eabb2eb5e21e6d3f76e769ee6ae/results/20261128-inkling2-c1-final).
- **Production restored.** The service passed an authenticated smoke test and unauthenticated model listing remained blocked.
