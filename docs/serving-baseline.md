# The serving baseline: vLLM on one GPU (T51)

What M8 compares against: **OPT-1.3B in fp16, served by stock vLLM, on one RTX 4090** (secure cloud, RunPod). T54 runs the same script with the ForgeML op in place of OPT's `fc1 -> ReLU` and compares. The comparison itself, run on one pod with repeats, is in [serving-forgeml.md](serving-forgeml.md); this note is the baseline alone, on an earlier pod (24 GB 4090), so its numbers differ by a few percent from the same-pod stock runs there.

## Setup

| | |
|---|---|
| model | `facebook/opt-1.3b`, fp16 (its MLP is `fc1 -> ReLU -> fc2`: the op T52 replaces) |
| stack | vLLM 0.34.0, torch 2.14.0+cu130 (installed in a venv; not the torch 2.8 / Triton 3.4 the kernels of `gpu/` were validated on) |
| GPU | NVIDIA GeForce RTX 4090, 24 GB, driver CUDA 13.2 |
| server | `vllm serve`, `--max-model-len 1024`, `--seed 0`, `--no-enable-prefix-caching`, everything else default (FlashAttention 2, CUDA graphs, torch.compile) |
| load | `vllm bench serve`, random prompts of 128 tokens in and 128 tokens out, seed 0, 200 requests per concurrency, closed loop at the concurrency shown |
| script | [`serving/run_baseline.py`](../serving/run_baseline.py); data in [`docs/data/serving-baseline-facebook-opt-1-3b.json`](data/serving-baseline-facebook-opt-1-3b.json) |

## Result

| concurrency | output tok/s | requests/s | TTFT median (p99) ms | TPOT median (p99) ms |
|---:|---:|---:|---:|---:|
| 1 | 288 | 2.25 | 22.6 (26.3) | 3.32 (3.33) |
| 8 | 1,884 | 14.7 | 51.3 (66.0) | 3.86 (3.90) |
| 32 | 5,015 | 39.2 | 107.4 (165.0) | 5.07 (5.32) |

TTFT is time to the first token, TPOT time per output token after it. All 200 requests completed at every level (0 failed).

## What to take from it

- **Decode at concurrency 1 is at the memory floor.** 3.32 ms per token is about 2.6 GB of fp16 weights (1.3B parameters x 2 bytes: a computed estimate, not read from the model) at 790 GB/s, 86% of the 917 GB/s this card measured on a copy in [gpu-benchmark.md](gpu-benchmark.md). There is almost no room for any kernel to make a single stream faster; `FusedLinear` was at the memory roof on its own shapes too. If T54 shows no change at concurrency 1, that is the expected result, not a failure of the op.
- **Throughput scales with concurrency** (288 to 5,015 tok/s, 17x for 32x the streams) because the weights are read once per step for every stream. TPOT rises from 3.3 to 5.1 ms as the steps get heavier. This is where a faster compute-bound `fc1` could matter, if anywhere.
- **Noise is not measured.** One run per cell. The earlier run with the prefix cache on (below) agrees at concurrency 1 (TPOT 3.32 ms both times, TTFT 23.5 against 22.6 ms), which is a hint of the run-to-run noise there, but it is not a repeat of the same configuration: at 8 and 32 the two runs differ by the cache. T54 needs repeated runs before any difference of a few percent is called a result.

## Mistakes caught on the way

- **Prefix caching.** The first run had it on (vLLM's default). The same seeded prompts are sent at every concurrency, so the 8 and 32 runs were partly served from the cache (25% hit rate): TTFT came out 41.7 and 83.9 ms, against 51.3 and 107.4 ms here. It is now off in the script; the numbers above are the ones to compare with.
- The server logs an `EngineDeadError` when the script stops it at the end of a run. It comes after the "shutdown triggered" lines and every request had completed first; it is shutdown noise.

## Limits

One model, one GPU, one dtype, synthetic random prompts (not a real prompt distribution), a closed-loop client (no request-rate sweep), no repeated runs, no GPU-side profile of where the step time goes. The first server start of a fresh machine also compiles FlashInfer's sampling kernels for a couple of minutes; the benchmark waits for readiness, so this is not in the numbers.

## For T52

vLLM here brings its own torch (2.14, CUDA 13) and Triton, so `FusedLinear` has to be checked on that stack, not only on the torch 2.8 / Triton 3.4 one of the M7 numbers. vLLM runs the model under `torch.compile` and CUDA graphs: the op must work inside both (registered as a custom op, with a fake/meta implementation for shapes).
