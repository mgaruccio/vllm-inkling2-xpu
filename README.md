# vllm-inkling2-xpu

Run [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on one Intel Arc Pro B70 (32 GB) with [vLLM](https://github.com/vllm-project/vllm). This out-of-tree plugin uses the checkpoint's native NVFP4/MXFP8 expert weights and supports text, image inputs, and DSpark speculative decoding.

## Performance

The opt-in **[Track 1 recipe](#optional-track-1-recipe-for-single-stream-and-long-context)** reached **125.1 tok/s** on short single-stream chat and **87.45 tok/s** after a cold 375K-token prompt. Paired development measurements on one 32 GB B70 at 275 W, with a 409,000-token text-only cap and FP8 attention KV:

| Workload | Previous 409K recipe | Track 1 | Change |
|---|---:|---:|---:|
| Short single-stream chat decode | 109.2 tok/s | **125.1 tok/s** | **+14.6%** |
| Single-stream chat decode with +30K context | 92.4 tok/s | **106.3 tok/s** | **+15.0%** |
| Decode after a cold 375K-token prompt | 55.64 tok/s | **87.45 tok/s** | **+57.2%** |
| Time to first token, cold 375K-token prompt | 213.96 s | **180.97 s** | **15.4% lower** |

The cold sweep disabled prefix caching (six measured requests per point, 128 output tokens each). W4 applies only to the DSpark drafter; the target weights are unchanged. **6 of 8** greedy outputs matched exactly, synthetic two-request throughput fell **11.2%**, and BetterBench was not run. [Benchmark report and launch configs](https://github.com/mgaruccio/b70-inference/tree/3a9702483e877eabb2eb5e21e6d3f76e769ee6ae/results/20261128-inkling2-c1-final).

## Choose a configuration

- **[Quick start](#quick-start):** use a compatible vLLM XPU install, without core patches or a native extension. Use this for a smoke test or image inputs.
- **[Track 1](#optional-track-1-recipe-for-single-stream-and-long-context):** the measured 409K text-only configuration, tuned for single-stream and long-context serving.
- **[Previous 409K recipe](#optional-409k-text-only-serving-with-dspark-and-sparse-conv-history):** the fallback without W4 drafting, early stop, or the new kernels.

## Quick start

In an XPU environment with vLLM's Inkling 2 support ([#69028](https://github.com/vllm-project/vllm/pull/69028)) and XPU FP32 LM-head fast path ([#69186](https://github.com/vllm-project/vllm/pull/69186)):

```bash
python -m pip install --no-deps \
  'git+https://github.com/mgaruccio/vllm-inkling2-xpu@26cf4460eb60d6f6d9e78db1a580c1aebf532d42'

vllm serve thinkingmachines/Inkling-2-Mini --host 127.0.0.1 \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
  --language-model-only --dtype bfloat16 \
  --max-model-len 8192 --max-num-batched-tokens 2048 --max-num-seqs 1 \
  --gpu-memory-utilization 0.93 --block-size 64 --no-enable-prefix-caching \
  -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7}'
```

Remove `--language-model-only` for image requests; the vision encoder uses extra VRAM. For text-only serving without DSpark, omit `--speculative-config`. For containers, see the [Docker walkthrough](https://github.com/mgaruccio/vllm-inkling2-xpu/blob/c3b484025baac0812bab7b0ab1ffe2f6c9c96112/README.md#quick-start-docker).

## Optional: Track 1 recipe for single-stream and long context

Use a separate XPU environment. This vLLM pin includes the FP32 head, sparse conv history, and the Track 1 early-stop patch. Use the [vLLM XPU source-install instructions](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/#intel-xpu) to install from the pinned checkout:

```bash
git clone --branch c1-opt/dspark-early-stop https://github.com/mgaruccio/vllm.git vllm-track1
git -C vllm-track1 checkout --detach d16280ff18c243b73323a361cefab6a5f7164e74
```

With that vLLM environment active, install the pinned plugin and [build its Xe2 extension](#optional-cutlass-xe2-expert-kernel-ink2_cutlass_moe1) from the same checkout. Do not reuse a binary from an older plugin revision. The measured environment used PyTorch `2.15.0+xpu`, Triton `3.9.0+xpu`, `vllm-xpu-kernels` `0.1.17`, and Intel compute-runtime `26.40`.

```bash
git clone https://github.com/mgaruccio/vllm-inkling2-xpu.git
git -C vllm-inkling2-xpu checkout --detach 26cf4460eb60d6f6d9e78db1a580c1aebf532d42
python -m pip install --no-deps ./vllm-inkling2-xpu
```

Serve from the XPU environment in a shell that has **not** sourced oneAPI's `setvars.sh`:

```bash
INK2_SPARSE_CONV_HISTORY=1 INK2_CUTLASS_MOE=1 INK2_HYBRID_PREFIX_SDPA=1 \
INK2_DSPARK_EARLY_STOP=1 \
INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1 INK2_PREFILL_SYCL_SORT=1 INK2_VEC_SWIGLU=1 \
INK2_DRAFT_QUANT=w4 INK2_DRAFT_FOLD_GEMV=1 INK2_DRAFT_FUSED_NORM=1 \
INK2_VERIFY_ATTN_FA2=1 INK2_VERIFY_ATTN_VARIANT=1 \
INK2_SYCL_ROUTER_SORT=1 INK2_FUSED_CONV_MIX=1 INK2_FUSED_LOOP_BLEND=1 \
  vllm serve thinkingmachines/Inkling-2-Mini --host 127.0.0.1 \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
  --language-model-only --dtype bfloat16 --kv-cache-dtype fp8 \
  --max-model-len 409000 --max-num-seqs 32 --max-num-batched-tokens 2048 \
  --block-size 64 --gpu-memory-utilization 0.98 \
  --enable-prefix-caching --no-async-scheduling \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic","num_speculative_tokens_per_batch_size":[[1,2,6],[3,32,3]]}'
```

Keep `num_speculative_tokens` at `7`. The schedule verifies up to 6 drafts with 1–2 active requests and 3 with 3–32. The 32-sequence limit is a scheduler setting, not room for 32 full-length requests. One live request completed with a 408,744-token prompt and 128 output tokens; that is a capacity check, not a quality claim. If the shared KV pool cannot fit 409K on your host, lower `--max-model-len` and leave the sizing checks enabled.

## Optional: 409K text-only serving with DSpark and sparse conv history

For the previous recipe, use a separate environment and the [pinned sparse-history build and launch instructions](https://github.com/mgaruccio/vllm-inkling2-xpu/blob/c3b484025baac0812bab7b0ab1ffe2f6c9c96112/README.md#optional-409k-text-only-serving-with-dspark-and-sparse-conv-history). That recipe uses FP8 KV, native prefix caching, CUTLASS Xe2, and the `[[1,2,7],[3,32,3]]` verification schedule. Do not apply the Track 1 flags to it.

## Optional: CUTLASS Xe2 expert kernel (`INK2_CUTLASS_MOE=1`)

Required by both 409K recipes, not by the quick start. Build from the same plugin checkout you installed into the serving environment. Use Intel oneAPI `icpx` (tested `2026.1.1`), `ocloc` matching your Intel [compute-runtime](https://github.com/intel/compute-runtime/releases), and these header pins:

```bash
git clone https://github.com/intel/sycl-tla.git
git -C sycl-tla checkout --detach 7b56b936b87f799f80dde60c2fd8d11c1128cebb
git clone https://github.com/vllm-project/vllm-xpu-kernels.git
git -C vllm-xpu-kernels checkout --detach e9b6e4b24a69886a8b384edc06e7a631ad282705

(
  source /opt/intel/oneapi/setvars.sh
  PYTHON=/path/to/venv/bin/python SYCL_TLA_DIR="$PWD/sycl-tla" \
    VLLM_XPU_KERNELS_DIR="$PWD/vllm-xpu-kernels" \
    ./vllm-inkling2-xpu/scripts/build-cutlass-xe2.sh
)
```

The subshell keeps the compiler's runtime libraries out of the serving environment. For the fallback recipe, use its pinned plugin checkout in the build command.

## Smoke test

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"thinkingmachines/Inkling-2-Mini","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":2048,"reasoning_effort":"low"}'
```

The reasoning parser returns reasoning separately from `message.content`. If generation runs out of tokens while still reasoning, `content` may be null. Select a card with `ZE_AFFINITY_MASK`. Tensor parallelism, expert parallelism, LoRA, and `torch.compile` are not supported. The 409K results apply to text on a 32 GB B70, not vision or other cards.

[Historical benchmarks and parity checks](results/) · [Apache-2.0 license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Not affiliated with vLLM, Intel, or Thinking Machines.
