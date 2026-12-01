# Track 1 paired answer-quality evaluation

Development-tier check on one 32 GB Arc Pro B70: stock → full Track 1 → stock, **752 cases per arm**. Stock is the previous 409K/C32 DSpark setup used in the [BetterBench comparison](../20261130-betterbench/README.md); the candidate is the [current Track 1 recipe](../../README.md#optional-track-1-recipe-for-single-stream-and-long-context). Both used model revision `ed40e7da625f594fc9c4990f5f66be24873c22d7` and the same chat template and request order: concurrency 1, temperature 0, seed 42, low reasoning effort, a 4,096-token cap for standard tasks, 1,024 for retrieval, and 512 per tool-call turn. Stock was repeated to measure run-to-run differences. Full Track 1 remained deployed; the service passed authenticated smoke after restoration.

| Task | Stock before | Track 1 | Stock after |
|---|---:|---:|---:|
| GSM8K | 96/100 | **96/100** | 96/100 |
| IFEval, strict prompt-level | 85/100 | **90/100** | 87/100 |
| IFEval, loose prompt-level | 87/100 | **91/100** | 89/100 |
| HumanEval+, base and extra tests | 150/164 | **153/164** | 150/164 |
| MBPP+, base and extra tests | 303/378 | **304/378** | 303/378 |
| Three-code retrieval | 6/6 | **6/6** | 6/6 |
| Tool-call round trip | 4/4 | **4/4** | 4/4 |

No suite-level score fell on this panel. The improvements are not statistically established: each two-sided exact McNemar comparison was `p ≥ 0.1797` (rounded). This is not a noninferiority test or a claim of bit-exact greedy output.

## Discordant cases

- **Strict IFEval:** Track 1 gained four cases that both stock runs missed and lost two that both passed (`2250`, `2677`). One loss was an instruction miss; the other hit the answer budget with no final answer. The stock runs disagreed on four cases.
- **HumanEval+:** Track 1 gained four cases and lost two against both controls. `HumanEval/22` passed the base tests but failed the extra tests; `HumanEval/93` failed the base tests. The stock runs disagreed on two cases.
- **MBPP+:** Six wins and six losses against both controls. Two losses (`Mbpp/247`, `Mbpp/641`) hit the token cap with no final answer; the other four returned syntactically valid Python that failed tests. The stock runs disagreed on 14 cases.
- **Retrieval and tools:** Each run retrieved all three codes at each of six measured prompt lengths (33,424–208,426 tokens). All four tool cases checked the function name, exact arguments, and final answer after a canned tool result. There were no regressions on these cases.

## Scoring and evidence

[GSM8K](https://github.com/openai/grade-school-math) and [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) use seed-0 samples of 100 test items each. GSM8K used numeric exact matching (last-number fallback if no labeled answer); IFEval used the official checks. Both code suites were full [EvalPlus](https://github.com/evalplus/evalplus) 0.3.1 datasets: HumanEval+ v0.1.10 and MBPP+ v0.2.0. Generated Python ran in a nonroot, network-disabled container. Truncated responses were kept in the denominators and scored as returned. The fixed manifest SHA-256 was `dd4fdf515babb701f5e0302a0d7d1c80820f7d2599aa7630ebaa0dfa3b9b440e`.

[Paired counts, exact tests, and discordant case IDs](paired.json). The synthetic two-request throughput regression is [a separate performance result](../20261130-betterbench/README.md#checks-outside-betterbench), not covered by this quality panel.
