# The ForgeML op inside vLLM: OPT-1.3B (T52, T53, T54)

OPT's MLP is `fc1 -> ReLU -> fc2`. In stock vLLM the first two are a cuBLAS GEMM and a separate ReLU kernel. Here they are one call of ForgeML's fused Triton kernel ([`gpu/kernels/fused_linear.py`](../gpu/kernels/fused_linear.py)); everything else in vLLM is untouched. Conclusion first: **the op serves OPT-1.3B correctly and does not make it faster.** The numbers are equal to the stock ones within run-to-run noise, with a hint of a small loss at concurrency 32.

## T52: how the op gets in

[`serving/vllm-plugin/`](../serving/vllm-plugin/forgeml_vllm/__init__.py) is a vLLM general plugin (entry point `vllm.general_plugins`, loaded in every vLLM process). With `FORGEML_OP=1` it replaces `OPTDecoderLayer.forward` by a copy whose `fc1 + activation_fn` is `torch.ops.forgeml.fused_linear_relu`; without the variable it does nothing, so both runs use one install.

- The op is a `torch.library.custom_op` with a fake implementation, so `torch.compile` sees one opaque node and CUDA-graph capture works. Layers it cannot serve (not ReLU, no bias, quantized) keep the original forward.
- The autotuner must not run inside a CUDA-graph capture or a serving step, so the first call tunes every power-of-two batch size up to 8192 tokens (~40 s at server start; the log line `ForgeML fused fc1+ReLU: tuned 8192 x 2048 torch.float16 for 1..8192 tokens` proves the op is active). A call inside a capture before that raises instead of stalling.
- vLLM's compile cache is keyed by config and source, not by what a plugin patched in, so a ForgeML run could reuse the stock graph. `run_baseline.py --forgeml` gives it a cache of its own and wipes it first. (This bit once: a stale cache from an unpatched run was reused.)

## T53: output parity

Greedy decoding of 8 fixed prompts, 48 tokens each ([`serving/parity.py`](../serving/parity.py), data [`parity-opt-1-3b.json`](data/parity-opt-1-3b.json)).

- 7 of 8 outputs are identical. One diverges at token 25 (361 of 384 tokens match before the first difference of each prompt).
- Stock against stock is identical (384/384), so the divergence comes from the kernel's different summation order, not from nondeterminism.
- At that step the stock model's top two candidates were **tied to fp16 resolution** (margin 0.000 nats; ForgeML's pick had a margin of 0.008). A tie broken the other way is what a last-bit difference does; it is not a wrong result. One prompt is a small sample, and 48 tokens is short: this says "agrees except at an exact tie here", not "equivalent in general".

## T54: serving benchmark, stock against ForgeML

Same pod, same script, same requests ([`run_baseline.py`](../serving/run_baseline.py): random 128-in/128-out prompts, seed 0, 200 requests, prefix cache off), two runs of each.

| concurrency | | output tok/s | TTFT median ms | TPOT median ms |
|---:|---|---:|---:|---:|
| 1 | stock | 287, 276 | 30.6, 32.9 | 3.23, 3.30 |
| 1 | ForgeML | 282, 274 | 32.7, 34.5 | 3.25, 3.28 |
| 8 | stock | 1,806, 1,802 | 67.5, 71.1 | 3.83, 3.82 |
| 8 | ForgeML | 1,751, 1,679 | 69.2, 75.1 | 3.78, 3.86 |
| 32 | stock | 4,864, 4,709 | 131.4, 139.0 | 5.07, 5.05 |
| 32 | ForgeML | 4,777, 4,386 | 156.8, 159.7 | 5.06, 5.40 |

Data: `docs/data/serving-samepod-baseline-r{1,2}-*.json` and `serving-forgeml-r{1,2}-*.json`. The chart ([`serving/chart.py`](../serving/chart.py)) shows each run as a dot, so the spread between repeats is visible next to the difference between stock and ForgeML.

![stock vLLM against the ForgeML op: throughput, TPOT and TTFT at three concurrencies](img/serving-forgeml-vs-stock.svg)

- **Decode is a tie.** TPOT differs by at most 0.04 ms at concurrency 1 and 8, in both directions. Expected: at these batch sizes `fc1` reads its 8192x2048 fp16 weight (~34 MB per layer) once per step and is memory-bound, and the fused kernel was already at the same bandwidth as cuBLAS on its own ([gpu-benchmark.md](gpu-benchmark.md)). Folding the ReLU in saves one small elementwise pass, which is not visible against a 3.3 ms step.
- **Concurrency 32 looks slightly worse for ForgeML** (throughput 4,386-4,777 against 4,709-4,864; TTFT 157-160 ms against 131-139 ms). The two ranges overlap on throughput and the repeat spread within one configuration is itself up to 8%, so the throughput gap is within noise. The TTFT gap is consistent in both pairs (+15-20%) but two runs are not enough to call it. A hypothesis, not measured: TTFT at 32 streams is dominated by prefill (thousands of tokens per step), a compute-bound GEMM where cuBLAS probably beats an autotuned Triton tile.
- The compile cache and the 40 s tuning only affect server start, which the benchmark waits out; they are not in the numbers.

## Caveats

- The pod for these runs is a different RTX 4090 host (48 GB variant, 128 SMs) from the one in [serving-baseline.md](serving-baseline.md) (24 GB): the stock numbers differ by a few percent between them (e.g. c32 4,864/4,709 here against 5,015). Compare only within this page.
- Two runs per cell; noise across runs is 2-8%, so differences below about 5% are not results.
- One model, one dtype (fp16), one GPU, synthetic prompts, closed-loop client. vLLM runs its own torch 2.14 / Triton, not the torch 2.8 / Triton 3.4 stack of the M7 kernel numbers.
- No GPU profile: where the step time goes (and so exactly how much `fc1` is of it) was not measured here.

## What would be needed for a gain

A step at concurrency 1 is bound by reading all the weights; no single-op fusion changes that. A visible gain would come from either a faster prefill GEMM (large M, compute-bound, where the op currently looks no better than cuBLAS) or fusing across more of the layer (the elementwise ops around attention and layer norm), where the saved traffic is activations rather than weights. Neither is done.
