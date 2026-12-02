# The fused op inside vLLM: results and limits (M8, T55)

Milestone M8 took the fused linear + ReLU kernel of [M7](gpu-benchmark.md) out of a microbenchmark and put it into a real serving engine, vLLM, to see whether it changes anything there. This page is the short version: what exists, what the results are, how far to trust them, and what they do not show. The full accounts are the [serving baseline](serving-baseline.md) and the [comparison](serving-forgeml.md).

## The answer in one paragraph

**It works, and it does not help.** OPT-1.3B served by vLLM with ForgeML's fused `fc1 + ReLU` generates the same text as stock vLLM on 7 of 8 prompts (the eighth differs at one exact tie), and its throughput and per-token latency are equal to stock within run-to-run noise on one RTX 4090. At 32 concurrent requests the time to the first token looks 15 to 20% worse, in both of the two runs. That is the expected result for this op, not a surprise: single-stream decode reads every weight once per step and is bound by memory bandwidth, the fused kernel was already at the same bandwidth as cuBLAS on its own, and the byte it saves (the `M x N` intermediate) is tiny next to the weights at these batch sizes.

## What exists

| | what | how it is checked |
|---|---|---|
| **Baseline** (T51) | [`serving/run_baseline.py`](../serving/run_baseline.py): starts `vllm serve`, drives `vllm bench serve` at concurrency 1, 8 and 32, writes one JSON | run on a rented 4090; one measurement was thrown away because prefix caching (on by default) served part of the repeated prompts from cache |
| **The op in vLLM** (T52) | [`serving/vllm-plugin/`](../serving/vllm-plugin/forgeml_vllm/__init__.py): a `vllm.general_plugins` entry point that swaps `OPTDecoderLayer.forward` for a copy calling a `torch.library` custom op around the Triton kernel; off unless `FORGEML_OP=1` | a log line at server start; the plugin has **no unit tests**: it is checked by running the model (parity) and by the benchmark |
| **Parity** (T53) | [`serving/parity.py`](../serving/parity.py): greedy generation of 8 prompts, with the margin between the top two tokens at each step | stock against stock must be identical (it is); [data](data/parity-opt-1-3b.json) |
| **Benchmark** (T54) | the same script with `--forgeml`, two runs of each configuration, on one pod | [data](data/) files `serving-samepod-baseline-r*` and `serving-forgeml-r*`; JSON copied back from the pod with a checksum and verified |

## The results

OPT-1.3B, fp16, RTX 4090 (48 GB variant), vLLM 0.34.0 with torch 2.14. 128 prompt and 128 output tokens, 200 requests, two runs of each.

| concurrency | output tok/s, stock | output tok/s, ForgeML | TPOT ms, stock | TPOT ms, ForgeML | TTFT ms, stock | TTFT ms, ForgeML |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 287, 276 | 282, 274 | 3.23, 3.30 | 3.25, 3.28 | 30.6, 32.9 | 32.7, 34.5 |
| 8 | 1,806, 1,802 | 1,751, 1,679 | 3.83, 3.82 | 3.78, 3.86 | 67.5, 71.1 | 69.2, 75.1 |
| 32 | 4,864, 4,709 | 4,777, 4,386 | 5.07, 5.05 | 5.06, 5.40 | 131, 139 | 157, 160 |

![stock vLLM against the ForgeML op: throughput, TPOT and TTFT at three concurrencies](img/serving-forgeml-vs-stock.svg)

Three things to take from them:

1. **Decode is a tie**: TPOT differs by at most 0.04 ms at concurrency 1 and 8, in both directions, and by 0.35 ms at 32 in one of two runs.
2. **Throughput is the same within noise.** The two ForgeML runs at concurrency 32 differ from each other by 8%, as much as ForgeML differs from stock.
3. **The one consistent difference is the time to first token at 32 streams**, +19% and +15% in the two pairs. It is a signal worth chasing, not a result: two runs per cell.

## How far to trust it

- **Same machine, with its own control.** Stock and ForgeML ran on one pod, with the same script, prompts and seed, so the comparison does not depend on the pod. The earlier 24 GB baseline run is on another pod and is not used in it.
- **The op is confirmed active.** The server log shows the tuning line, and ForgeML's tokens differ from stock's at one tie, which a no-op would not do.
- **Mistakes found by looking at the numbers, not by tests.** A prefix cache that flattered the first baseline; a stale compile cache that could hand the ForgeML run the stock graph; a claim about noise that one run could not support. All three are corrected.

What does *not* give them weight: two runs per cell, one model, one GPU, synthetic prompts.

## What the results do not show, by how much each could change the conclusion

1. **Noise is only roughly known.** Two runs per cell give a spread of 2 to 8%; differences under about 5% cannot be separated from it. The TTFT effect at 32 streams needs five or more runs to be called real.
2. **Why TTFT is worse is not known.** A guess is the compute-bound prefill GEMM, where an autotuned Triton tile may lose to cuBLAS. But [the kernel benchmark](gpu-benchmark.md) found parity with cuBLAS at large M on 7B shapes, which argues against it, and the shapes here (8192 x 2048) were not among those. Other candidates: the custom op is opaque to `torch.compile` and the CUDA graphs, and each call allocates its output. I did not profile it, so I do not know.
3. **One model and one op.** OPT-1.3B is small, and its `fc1` is one of several matmuls in a layer. A model that spends more of a step in this op (a larger MLP at large batch) could differ. Llama-style models use SwiGLU rather than ReLU, which this kernel does not implement, so the op cannot go there as it is.
4. **fp16 only**, and the vLLM stack (torch 2.14, its own Triton) is not the one the kernel was validated on (torch 2.8, Triton 3.4). The parity test is the check that the kernel is still right on it.
5. **Parity is 8 prompts of 48 tokens.** It says the kernel agrees except at exact ties; it does not say anything about quality, perplexity or longer outputs.
6. **Synthetic closed-loop load.** Random token prompts, a fixed number in flight; no request-rate sweep, no real prompt distribution, no long contexts where attention, not the MLP, dominates.
7. **The start-up cost is outside the numbers**: about 40 s of autotuning at server start, plus the compile. A deployment would care.

## What went wrong, and what caught it

- **Prefix caching on.** vLLM's default. The same seeded prompts are sent at every concurrency, so later runs were partly cached (25% hit rate) and the first baseline was too good. Seen as a cache hit rate in the server's statistics; the script now turns it off.
- **A folder named like the package.** `serving/forgeml_vllm/` next to the plugin's package made Python import the folder as a namespace package, so the plugin silently did not load. Seen because the log line never appeared; the folder is now `serving/vllm-plugin/`.
- **A stale compile cache.** vLLM keys its cache by config and source, not by a plugin's patch, so a ForgeML run could have used the stock graph. Seen when a run without the patch left a cache behind; each ForgeML run now has a cache of its own and wipes it first.
- **The autotuner in the serving path.** It would have stalled the server at the first request of each new batch size. Fixed by tuning every power of two at start and keying the tuner by a bucket of M, with an error if the first call is inside a graph capture.
- **An overstated noise claim** in the baseline note (one run cannot show noise). Corrected, and the reason the comparison was repeated.
- **Parity was first reported as 361/384 only.** That left open whether the difference was a bug or a tie; recording the top-two margin showed it was an exact tie.

## What would come next

In the order I think each would change what we believe:

1. **More repeats, and a profile.** Five runs per cell, and a GPU trace of one prefill step, to say whether the TTFT effect is real and where the time goes.
2. **A model where the op matters**: a larger MLP, or a ReLU/GELU model at a batch where `fc1` is a bigger part of the step.
3. **Fuse more.** The saved traffic from one elementwise op is small; fusing the layer norm, the bias and residual adds around the two matmuls would save activation traffic at every batch size.
4. **Real prompts and a request-rate sweep** instead of random ones.
5. **Metal.** The Metal half of the M7 validation is blocked upstream (triton-msl against the installed Xcode); the [note](gpu-benchmark.md) has the detail. Nothing here ran on an Apple GPU.

## Reproduce

Needs a CUDA GPU and a Python environment with vLLM 0.34 (the numbers above used a rented RTX 4090).

```bash
pip install -e serving/vllm-plugin
python serving/run_baseline.py                    # stock; writes docs/data/serving-baseline-*.json
python serving/run_baseline.py --forgeml          # with the fused op; label forgeml
python serving/parity.py --out stock.json
FORGEML_OP=1 python serving/parity.py --out forgeml.json
python serving/parity.py --compare stock.json forgeml.json
python serving/chart.py                           # the chart, from the four result files
```
