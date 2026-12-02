# Resume bullets and LinkedIn text (T60)

Drafts to edit, not to paste blindly. Every number is in a file under `docs/data` or in the linked document, and each bullet says only what was measured. I cannot update a LinkedIn profile; this is the text to put there. Move this file out of the public repository if you would rather keep it private.

## Project line (resume)

**ForgeML**: an MLIR-based neural-network compiler, with a simulated NPU, a paged KV-cache simulator and Triton GPU kernels inside vLLM (C++, Python, MLIR, Triton, CUDA). [github.com/nivedn/ForgeML](https://github.com/nivedn/ForgeML)

## Bullets (pick four to six; the first line of each is the claim, the rest is the evidence you can defend)

**Compiler**
- Built an MLIR-based compiler from PyTorch and ONNX to LLVM: a custom `forge` dialect with verifiers, fusion, memory-aware tiling, vectorization and a JIT run, checked against PyTorch on a 192-run harness (two front ends, six configurations, four inputs) with CI on every push.
- Raised a 512³ matmul from 3.4 to 48.7 GFLOP/s (14×) through tiling and vectorization, and documented the gap to PyTorch (3% of its speed) rather than hiding it; caught a leak in the lowering that had inflated an early comparison (2.8× against a true 1.55×).

**Memory**
- Wrote a compile-time memory planner (greedy by size, lifetime intervals) that cut peak memory 29 to 68% against one buffer per value and reached the lower bound on all four test models; validated plans by replaying each model in a NaN-filled arena, and measured that the running program used 1.8 to 3.1× the arena because the plan was not yet wired into lowering.
- Implemented a paged KV-cache allocator, scheduler and simulator in C++ (block tables, copy on write, preemption with a safety margin): 95% of memory holding tokens against 20 to 50% for contiguous allocation, 2.0 to 6.4× the sustainable request rate; verified step by step against an independent Python model and by mutation testing, which exposed a scheduler deadlock both implementations shared.

**Hardware targets**
- Designed a simulated NPU target (dialect, SRAM planning with the same planner, double buffering, INT8 path, a cycle-level C++ simulator that equals a Python model op for op): a 512³ matmul dropped from 233,188 to 168,748 cycles with double buffering.

**GPU**
- Wrote a fused linear + bias + ReLU Triton kernel reaching 95 to 99% of measured memory bandwidth at decode shapes on an RTX 4090 (1.01 to 1.12× cuBLAS plus a separate ReLU), with a benchmark that uses CUDA graphs, rotating weights and ceilings measured on the card; disproved my own split-K hypothesis with a sweep and fixed the real cause (bytes in flight per program).
- Integrated the kernel into vLLM as a plugin (a `torch.library` custom op working under `torch.compile` and CUDA graphs) and ran a serving benchmark on OPT-1.3B: matched stock output on all but one exact-tie token and found no throughput or latency gain, which the memory-bound analysis predicted.
- Built `forge-triton`, a generator that emits one Triton kernel per tiled op from the compiler's IR (masks only for ragged tiles, bias and ReLU after the K loop), verified against torch in Triton's interpreter, by PTX compilation and on the GPU.

Choose by the job: compiler roles lead with the first, third and last bullets of the compiler/GPU groups; inference and serving roles lead with the KV cache, the Triton kernel and vLLM bullets.

## What not to claim

- Not "faster than PyTorch": the CPU code is 3 to 25% of its speed, and the vLLM op is not faster than stock.
- Not "a production compiler" or "supports models": it handles `Linear`, `Conv2d`, `ReLU`, float32, static shapes.
- Not "NPU" or "KV cache" without the word *simulated*: the NPU is invented and the KV-cache work is a simulation of allocation.
- Not "runs on Metal": that never ran (blocked upstream).
- Not "served a real workload": the serving benchmark is synthetic prompts on one model.

## LinkedIn

**Headline options** (adapt to the role you want)
- "ML compiler and GPU systems: MLIR, Triton, CUDA, vLLM"
- "Building ML compilers and inference systems (MLIR, Triton, vLLM)"

**About** (a paragraph to add)

I build things to understand how ML systems work, then measure them honestly. My recent project, ForgeML, is a small MLIR-based neural-network compiler (PyTorch and ONNX to LLVM) with a memory planner, tiling and vectorization, a simulated NPU, a paged KV-cache simulator, and Triton GPU kernels that I plugged into vLLM. It is a learning project with its limits written down: the CPU code runs at 3 to 25% of PyTorch's speed, and the vLLM op matches stock output but is not faster. What I care about is the method: verifiers and negative tests, an independent reference to check against, benchmarks with measured ceilings, and a write-up of what went wrong.

**Project entry** (Featured or Projects section)

*ForgeML: an MLIR compiler with GPU and serving experiments.* From PyTorch to LLVM with a custom dialect, fusion, tiling, memory planning and vectorization, checked against PyTorch on 192 runs; a simulated NPU with INT8; a paged KV-cache simulator (95% memory utilisation against 20 to 50% contiguous); and a fused Triton kernel at 95 to 99% of an RTX 4090's memory bandwidth at decode shapes, integrated into vLLM. Includes the failures: a benchmark that measured a leak, a wrong hypothesis, and a result that showed no speedup. Links: the case study page (`docs/case-study.html`), the README status table, two write-ups.

**Featured links:** the repository, `docs/case-study.html` (if served), `docs/serving-writeup.md`, `docs/kv-cache-writeup.md`.

**Skills to list:** MLIR, LLVM, C++, Triton, CUDA, PyTorch, vLLM, performance benchmarking, compilers, GPU programming, systems design, testing (lit, FileCheck, property and mutation testing), CI.

## Thirty seconds, spoken

"I built a small ML compiler on MLIR to learn how they work. It imports a PyTorch model, fuses and tiles it, plans memory, vectorizes it and runs it on the CPU, checked against PyTorch. Around it I built a paged KV-cache simulator, a simulated NPU, and a Triton kernel I plugged into vLLM. The honest results: the CPU code is 3 to 25% of PyTorch's speed, and the vLLM kernel matches stock but is not faster, which I could explain from the memory-bound decode. What I'm proudest of is that every claim is a command you can run, and the failures are written down."
