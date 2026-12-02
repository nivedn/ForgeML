# The fused Triton linear, measured on a GPU (T48, T49)

`relu(x @ w.T + b)` as one Triton kernel ([`gpu/kernels/fused_linear.py`](../gpu/kernels/fused_linear.py)) against eager PyTorch (`F.linear`, then `relu`: cuBLAS and one elementwise kernel), on one **RTX 4090** (secure cloud, RunPod), torch 2.8.0+cu129, Triton 3.4.0. One device, one stack, one run of each table: read it as a first measurement, not a verdict.

## What was checked

- **Correctness (T48, CUDA).** 53 tests pass on the 4090: both T45 and T46 kernels against torch on shapes that do not divide the tile, every tile shape, the autotuned path, half precision, and the pure-Python benchmark model. **The Metal half of T48 (and of T45) is blocked, not done:** with Xcode 27.2 and its Metal Toolchain installed, triton-msl 0.3.0 refuses to compile (it rejects the `metal` binary's load command `0x27`, then an ambiguous rpath provider). I did not weaken its checks. Nothing in this document was measured on Metal.
- **A bug the GPU found.** `tl.dot` on an fp32 matmul uses TF32 by default on Ampere and newer (10-bit mantissa), so the T45 matmul was off by 0.016 against torch. It now passes `input_precision="ieee"`, like the fused kernel's `IEEE` mode. The Mac could not have shown this.
- **Timing.** CUDA graphs: `inner` calls recorded once and replayed, so Python launch cost (about 60 us per call for Triton's autotuned launcher, 10 to 15 us per op for torch) is out of the number. A first run without graphs said "fused is 2.3x slower at M=1"; most of that was launch cost. The weight is also cycled through enough copies (192 MiB in all) that none is in the 4090's 72 MB L2 cache when it comes round again: without that, the first fp16 table showed eager reading a 33 MB weight at 1.8 TB/s, twice the card's DRAM bandwidth.
- **Ceilings are measured**, not read off the datasheet: bandwidth from a 256 MiB copy (916 GB/s), FLOP/s from a 4096³ cuBLAS matmul (159 TFLOP/s fp16, 57.7 fp32). "Of roof" is attained over the bound of that row; a few rows read 100 to 101% because the 4096³ matmul is not the very best any shape can do.
- **Bytes** are a model, not a counter: the fused kernel reads x, w, bias once and writes y; eager adds a write and a read of the `M x N` intermediate. I did not check them against a hardware counter.

## fp16 (what an LLM runs in): the layers of a 7B-class model

| M x N x K | eager us | fused us | speedup | FLOP/byte | bound | fused GFLOP/s | of roof |
|---|---:|---:|---:|---:|---|---:|---:|
| 1 x 4096 x 4096 | 40.4 | 68.1 | 0.59x | 1.0 | memory | 493 | 54% |
| 1 x 11008 x 4096 | 99.9 | 115.5 | 0.86x | 1.0 | memory | 781 | 85% |
| 1 x 4096 x 11008 | 100.8 | 187.6 | 0.54x | 1.0 | memory | 481 | 53% |
| 8 x 4096 x 4096 | 39.7 | 65.3 | 0.61x | 8.0 | memory | 4,113 | 56% |
| 8 x 11008 x 4096 | 102.8 | 114.9 | 0.89x | 8.0 | memory | 6,278 | 86% |
| 8 x 4096 x 11008 | 101.6 | 187.9 | 0.54x | 8.0 | memory | 3,840 | 53% |
| 64 x 4096 x 4096 | 45.2 | 66.6 | 0.68x | 62.0 | memory | 32,265 | 57% |
| 64 x 11008 x 4096 | 113.1 | 119.8 | 0.94x | 62.6 | memory | 48,177 | 84% |
| 64 x 4096 x 11008 | 111.6 | 193.7 | 0.58x | 62.7 | memory | 29,803 | 52% |
| 512 x 4096 x 4096 | 114.5 | 113.1 | 1.01x | 409.5 | compute | 151,915 | 95% |
| 512 x 11008 x 4096 | 303.4 | 333.8 | 0.91x | 437.0 | compute | 138,302 | 87% |
| 512 x 4096 x 11008 | 295.8 | 298.4 | 0.99x | 437.0 | compute | 154,706 | 97% |
| 2048 x 4096 x 4096 | 411.0 | 430.3 | 0.96x | 1023.9 | compute | 159,694 | 100% |
| 2048 x 11008 x 4096 | 1,216.6 | 1,159.9 | 1.05x | 1214.5 | compute | 159,227 | 100% |
| 2048 x 4096 x 11008 | 1,130.2 | 1,147.9 | 0.98x | 1214.6 | compute | 160,891 | 101% |

![roofline, fp16](img/gpu-roofline-nvidia-geforce-rtx-4090-f16.svg)

## What the table says

- **Compute-bound shapes (M >= 512): parity with cuBLAS**, 0.91x to 1.05x, at 87 to 100% of the matmul ceiling. A hand-written Triton kernel reaching cuBLAS on tensor cores is the good news of this milestone.
- **The fusion did not pay for itself anywhere.** It saves `2 x M x N x 2` bytes (a third of the traffic at M=2048, K=4096), but at M >= 512 the kernel is compute-bound, where the saved bytes are not the limit, and at small M they are under 0.1% of the traffic (the weight is the traffic). The two rows above 1.0x (1.01x and 1.05x) are within what I would expect from noise on a single run.
- **Decode shapes (M <= 64) lose: 0.54x to 0.94x.** Memory-bound, the target is the weight's read time at 916 GB/s, and the fused kernel reaches 52 to 57% of it on the `4096 x 4096` and `4096 x 11008` layers, 84 to 86% on `11008 x 4096`. The worst rows are those with a long K (11008) and a small N (4096). My explanation, **not verified**: the kernel has no split-K, so with a 128-wide N tile there are only 32 programs for 128 SMs, and one program walks the whole K. I did not print which autotune config won, and I did not try one. That is the next experiment, and for M8 it is the shape that matters most: decoding is M of 1 to 64.

## fp32 (five shapes)

| M x N x K | eager us | fused us | speedup | FLOP/byte | bound | fused GFLOP/s | of roof |
|---|---:|---:|---:|---:|---|---:|---:|
| 1 x 1024 x 1024 | 10.4 | 29.4 | 0.35x | 0.5 | memory | 71 | 16% |
| 16 x 1024 x 1024 | 9.7 | 29.4 | 0.33x | 7.8 | memory | 1,142 | 16% |
| 256 x 1024 x 1024 | 29.5 | 66.3 | 0.45x | 85.3 | compute | 8,099 | 14% |
| 1024 x 1024 x 1024 | 59.2 | 95.9 | 0.62x | 170.6 | compute | 22,386 | 39% |
| 1024 x 4096 x 1024 | 241.9 | 366.2 | 0.66x | 227.5 | compute | 23,456 | 41% |

fp32 is 0.33x to 0.66x: the kernel runs the dot in full IEEE precision on the CUDA cores (so it can be compared with torch to 1e-4), where cuBLAS's `ampere_sgemm` is a better SGEMM than this one. The profile (`--profile`, 512 x 4096 x 4096, fp32 inputs whichever `--dtype` is given) shows `_fused_linear_kernel` at 641 us against `ampere_sgemm_128x64_tn` at 411 us plus a 5.6 us elementwise kernel for the relu. Nobody serves an LLM in fp32; this table is here to be complete.

## What this means for the rest of M7 and M8

- `FusedLinear` is safe to plug into vLLM in fp16 for prefill-sized batches (M >= 512): same speed, one kernel fewer. For decode it is **slower** than cuBLAS today, so M8's baseline-against-patched comparison would show a regression until split-K (or another config) is added. I would rather measure that than assume it.
- Not done: the Mac/Metal run (blocked upstream, above), bf16, a hardware byte counter (Nsight Compute), the generated-kernel stretch (T47).
- Reproduce: `just gpu-bench --dtype f16` on a CUDA machine; the data is in [`docs/data/gpu-nvidia-geforce-rtx-4090-f16.json`](data/gpu-nvidia-geforce-rtx-4090-f16.json) and the `f32` file beside it.
