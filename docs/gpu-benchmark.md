# The fused Triton linear, measured on a GPU (T48, T49)

`relu(x @ w.T + b)` as one Triton kernel ([`gpu/kernels/fused_linear.py`](../gpu/kernels/fused_linear.py)) against eager PyTorch (`F.linear`, then `relu`: cuBLAS and one elementwise kernel), on one **RTX 4090** (secure cloud, RunPod), torch 2.8.0+cu129, Triton 3.4.0. One device model, one stack, one run of each table: read it as a first measurement, not a verdict. The tables were measured on two different machines of the same model (see "Caveats").

## What was checked

- **Correctness (T48, CUDA).** 94 tests pass on the 4090: both T45 and T46 kernels against torch on shapes that do not divide the tile, every tile shape, the autotuned path, half precision, split-K for any split count, and the pure-Python benchmark model. **The Metal half of T48 (and of T45) is blocked, not done:** with Xcode 27.2 and its Metal Toolchain installed, triton-msl 0.3.0 refuses to compile (it rejects the `metal` binary's load command `0x27`, then an ambiguous rpath provider). I did not weaken its checks. Nothing in this document was measured on Metal.
- **A bug the GPU found.** `tl.dot` on an fp32 matmul uses TF32 by default on Ampere and newer (10-bit mantissa), so the T45 matmul was off by 0.016 against torch. It now passes `input_precision="ieee"`, like the fused kernel's `IEEE` mode. The Mac could not have shown this.
- **Timing.** CUDA graphs: `inner` calls recorded once and replayed, so Python launch cost (about 60 us per call for Triton's autotuned launcher, 10 to 15 us per op for torch) is out of the number. A first run without graphs said "fused is 2.3x slower at M=1"; most of that was launch cost. The weight is also cycled through enough copies (192 MiB in all) that none is in the 4090's 72 MB L2 cache when it comes round again: without that, a first fp16 table showed eager reading a 33 MB weight at 1.8 TB/s, twice the card's DRAM bandwidth.
- **Ceilings are measured**, not read off the datasheet: bandwidth from a 256 MiB copy (917 GB/s), FLOP/s from a 4096³ cuBLAS matmul (163 TFLOP/s fp16, 57.7 fp32). "Of roof" is attained over the bound of that row; a few rows read 100 to 102% because the 4096³ matmul is not the very best any shape can do.
- **Bytes** are a model, not a counter: the fused kernel reads x, w, bias once and writes y; eager adds a write and a read of the `M x N` intermediate. I did not check them against a hardware counter.

## fp16 (what an LLM runs in): the layers of a 7B-class model

| M x N x K | eager us | fused us | speedup | FLOP/byte | bound | fused GFLOP/s | of roof |
|---|---:|---:|---:|---:|---|---:|---:|
| 1 x 4096 x 4096 | 40.3 | 38.5 | 1.05x | 1.0 | memory | 872 | 95% |
| 1 x 11008 x 4096 | 100.0 | 99.3 | 1.01x | 1.0 | memory | 908 | 99% |
| 1 x 4096 x 11008 | 101.2 | 99.0 | 1.02x | 1.0 | memory | 911 | 99% |
| 8 x 4096 x 4096 | 40.3 | 38.2 | 1.06x | 8.0 | memory | 7,031 | 96% |
| 8 x 11008 x 4096 | 102.5 | 100.1 | 1.02x | 8.0 | memory | 7,209 | 99% |
| 8 x 4096 x 11008 | 102.9 | 99.7 | 1.03x | 8.0 | memory | 7,239 | 99% |
| 64 x 4096 x 4096 | 44.4 | 39.5 | 1.12x | 62.0 | memory | 54,317 | 96% |
| 64 x 11008 x 4096 | 111.6 | 106.0 | 1.05x | 62.6 | memory | 54,446 | 95% |
| 64 x 4096 x 11008 | 111.4 | 103.2 | 1.08x | 62.7 | memory | 55,927 | 97% |
| 512 x 4096 x 4096 | 112.2 | 108.0 | 1.04x | 409.5 | compute | 159,046 | 97% |
| 512 x 11008 x 4096 | 296.1 | 320.6 | 0.92x | 437.0 | compute | 144,003 | 88% |
| 512 x 4096 x 11008 | 289.7 | 285.1 | 1.02x | 437.0 | compute | 161,935 | 99% |
| 2048 x 4096 x 4096 | 398.0 | 411.3 | 0.97x | 1023.9 | compute | 167,059 | 102% |
| 2048 x 11008 x 4096 | 1,166.1 | 1,129.4 | 1.03x | 1214.5 | compute | 163,518 | 100% |
| 2048 x 4096 x 11008 | 1,104.8 | 1,120.7 | 0.99x | 1214.6 | compute | 164,798 | 101% |

![roofline, fp16](img/gpu-roofline-nvidia-geforce-rtx-4090-f16.svg)

## What the table says

- **Decode shapes (M <= 64) are now at the memory roof**, 95 to 99% of it, and 1.01x to 1.12x of cuBLAS. They were 0.54x to 0.94x before the autotune configs below (the first measurement of this milestone, on the first pod: 1 x 4096 x 11008 took 187.6 us, now 99.0 us). Their time is the weight's read time at 917 GB/s: nothing is left to win on these shapes by any kernel.
- **Compute-bound shapes (M >= 512): parity with cuBLAS**, 0.92x to 1.04x, at 88 to 102% of the matmul ceiling. A hand-written Triton kernel reaching cuBLAS on tensor cores is the good news of this milestone. The one weak row is `512 x 11008 x 4096` (0.92x, 88%); I have not looked into it.
- **The fusion itself did not pay for itself anywhere.** It saves `2 x M x N x 2` bytes (a third of the traffic at M=2048, K=4096), but at M >= 512 the kernel is compute-bound, where the saved bytes are not the limit, and at small M they are under 0.1% of the traffic (the weight is the traffic). The decode wins above come from the tile shape, not from the fusion: a fair summary is "a fused kernel as fast as cuBLAS, with one kernel fewer", not "faster because fused". Differences of a few percent between the two columns are within the run-to-run noise I saw between two machines.

## Decode: what was wrong, and a hypothesis that was wrong

The first table lost on decode shapes (0.54x to 0.94x). My hypothesis was that the kernel had too few programs for the 128 SMs and needed **split-K**. I wrote it (`fused_linear_splitk`: K cut into slices as separate programs, then a reduce kernel for the sum, bias and relu) and swept it, with the plain kernel, over tile `BLOCK_N` in {32, 64, 128}, `BLOCK_K` in {64, 128, 256}, warps {4, 8}, stages {2, 3, 4} and split {1, 2, 4, 8, 16} (`bench/sweep_decode.py`; 210 to 230 combinations that fit in shared memory per shape; M = 1 uses a 16-row tile, M = 64 a 64-row tile):

| M x N x K | eager us | best us | of cuBLAS | winner (BLOCK_N, BLOCK_K, warps, stages, split) |
|---|---:|---:|---:|---|
| 1 x 4096 x 4096 | 40.8 | 38.3 | 1.06x | 32, 256, 4, 2, 1 |
| 1 x 11008 x 4096 | 100.4 | 99.6 | 1.01x | 64, 128, 8, 2, 1 |
| 1 x 4096 x 11008 | 101.7 | 99.4 | 1.02x | 32, 128, 4, 3, 1 |
| 64 x 4096 x 4096 | 44.4 | 39.4 | 1.13x | 32, 128, 4, 3, 1 |
| 64 x 11008 x 4096 | 112.4 | 105.7 | 1.06x | 128, 128, 8, 2, 1 |
| 64 x 4096 x 11008 | 111.7 | 104.0 | 1.07x | 32, 128, 4, 3, 1 |

- **Split-K never appears in any shape's five fastest.** The cause was not too few programs but too few bytes in flight per program: the old configs stopped at `BLOCK_K = 64`, and a memory-bound kernel needs each program to have a lot of the weight in flight (`BLOCK_K` of 128 or 256, narrow `BLOCK_N`). The five fastest per shape are within about 3% of each other, so the exact winner is noise; the region is what matters.
- **What changed in the kernel:** five configs from that region were added to the autotuner (`configs()`), and `fused_linear` is unchanged otherwise. The table above is the real autotuned `fused_linear`. `fused_linear_splitk` stays in the repository, tested, because the sweep uses it and the negative result is reproducible; `fused_linear` does not call it.
- The sweep picks the best of ~220 timings, so its "best" numbers are slightly optimistic; the table above, measured afresh through the autotuner, is the number to quote.

## fp32 (five shapes)

| M x N x K | eager us | fused us | speedup | FLOP/byte | bound | fused GFLOP/s | of roof |
|---|---:|---:|---:|---:|---|---:|---:|
| 1 x 1024 x 1024 | 10.4 | 29.4 | 0.35x | 0.5 | memory | 71 | 16% |
| 16 x 1024 x 1024 | 9.7 | 29.4 | 0.33x | 7.8 | memory | 1,142 | 16% |
| 256 x 1024 x 1024 | 29.5 | 66.3 | 0.45x | 85.3 | compute | 8,099 | 14% |
| 1024 x 1024 x 1024 | 59.2 | 95.9 | 0.62x | 170.6 | compute | 22,386 | 39% |
| 1024 x 4096 x 1024 | 241.9 | 366.2 | 0.66x | 227.5 | compute | 23,456 | 41% |

fp32 is 0.33x to 0.66x: the kernel runs the dot in full IEEE precision on the CUDA cores (so it can be compared with torch to 1e-4), where cuBLAS's `ampere_sgemm` is a better SGEMM than this one. The profile (`--profile`, 512 x 4096 x 4096, fp32 inputs whichever `--dtype` is given) shows `_fused_linear_kernel` at 641 us against `ampere_sgemm_128x64_tn` at 411 us plus a 5.6 us elementwise kernel for the relu. This table was measured **before** the decode configs were added and has not been re-run (the new configs may help the small fp32 shapes). Nobody serves an LLM in fp32; it is here to be complete.

## Caveats

- Two machines: the first fp16 table and the fp32 table are from one RTX 4090 pod, the final fp16 table and the sweep from another (the first pod's host had no free GPU when I came back). Same model, same image; the cuBLAS reference differed by 1 to 3% between them (for example `2048 x 4096 x 4096`: 411 us and 398 us). Treat a difference of less than about 5% as a tie.
- One run per cell, no confidence intervals; the timing is a median of 15 samples of replayed graphs.
- Byte counts are modelled, not measured; there is no Nsight Compute run.
- Not done: Metal (blocked, above), bf16, the generated-kernel stretch (T47), and the `512 x 11008 x 4096` row.

## What this means for M8

- `FusedLinear` can be plugged into vLLM in fp16 at every batch size measured here: decode is at the memory roof and prefill is at cuBLAS's speed or within about 8% of it. The M8 comparison should show no regression from this layer, and also no speedup from fusing it; any gain would have to come from fusing more than `linear + relu`.
- Reproduce on a CUDA machine: `just gpu-bench --dtype f16`, and `python -m bench.sweep_decode` from `gpu/` for the sweep (about 10 minutes). The data is in [`docs/data/gpu-nvidia-geforce-rtx-4090-f16.json`](data/gpu-nvidia-geforce-rtx-4090-f16.json) and the `f32` file beside it.
