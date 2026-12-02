# ForgeML

[![ci](https://github.com/nivedn/ForgeML/actions/workflows/ci.yml/badge.svg)](https://github.com/nivedn/ForgeML/actions/workflows/ci.yml)

A small neural-network compiler built on MLIR, written to learn how one works. It takes a PyTorch model (or an ONNX file), turns it into its own `forge` dialect, plans memory, picks tiles, lowers it through upstream MLIR to LLVM, runs it on the CPU, and checks the numbers against PyTorch.

It is a learning project, not a framework. The compiler handles a few operators (`Linear`, `Conv2d`, `ReLU`), `float32` and static shapes, and its CPU code runs at 3 to 25% of the speed of PyTorch's own CPU kernels. Around it sit three smaller pieces built on the same IR or the same ideas: a simulated NPU (with INT8), a paged KV-cache allocator, and, for GPUs, Triton kernels (hand-written and validated on an RTX 4090, put inside vLLM, and generated from tiled forge IR). What each does, it does end to end, and every claim below is checked by a test or a command you can run; the [status table](#status-built-and-not) says which parts are built, how each was checked, and what is not done.

[![Demo video: the pipeline, the memory plan and the generated Triton kernel](docs/demo/forgeml-demo-thumb.png)](docs/demo/forgeml-demo.mp4)

*A short demo (click to play): the CPU pipeline stage by stage, the memory plan, a generated Triton kernel. The screens are the real output of the commands, and the voice is synthetic. [How it was made](docs/demo/storyboard.md).*

## The pipeline

```mermaid
flowchart TD
    A["PyTorch model<br/>or ONNX file"] -->|importer| B["forge dialect<br/>transpose, matmul,<br/>add, relu, conv2d"]
    B -->|"forge-pipeline<br/>im2col, fuse, tile, plan memory"| C["forge dialect<br/>linear + tile sizes<br/>+ buffer offsets"]
    C -->|convert-forge-to-linalg| D["linalg on tensors"]
    D -->|forge-apply-tiling| E["scf.for loops<br/>over tiles"]
    E -->|forge-vectorize| F["vector ops<br/>per tile"]
    F -->|"bufferize, lower<br/>(LLVM's own passes)"| G["LLVM dialect"]
    G -->|JIT| H["CPU result"]
    H -. "compared with" .-> I["PyTorch eager"]

    classDef ours fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef upstream fill:#f1f5f9,stroke:#64748b,color:#0f172a
    class B,C ours
    class D,E,F,G,H upstream
```

Blue is the `forge` dialect, which this repository defines. The importer and every pass from `forge-pipeline` to `forge-vectorize` are written here (the last two call MLIR's own tiling and vectorization utilities); bufferization, the lowering to LLVM and the JIT are upstream. Two other paths leave the fused, tiled `forge` IR: `--forge-npu-pipeline` lowers it to the simulated NPU's `npu` dialect, and `forge-triton` writes Triton kernels from it for a GPU.

## Status: built, and not

| area | state | checked by | not done |
|---|---|---|---|
| PyTorch and ONNX importers | built | pytest; 192 runs of the correctness harness against PyTorch eager | operators beyond `Linear`, `Conv2d`, `ReLU`, `matmul`, `add`, `transpose`; several inputs; dtypes other than `float32`; dynamic shapes |
| `forge` dialect and passes (im2col, fuse, tile, memory plan) | built | lit tests on the IR of every pass (42 files), unit tests of the standalone planner and tile chooser | fusion beyond matmul + add + relu |
| CPU path: lowering, tiling loops, vectorization, JIT | built | the harness above; a latency table | 3 to 25% of PyTorch's speed; partial tiles compile slowly; the memory plan is not used by the CPU program |
| Memory planner | built (standalone C++ and an MLIR pass) | arena equals the lower bound on all four models; replay in a NaN-filled arena | not wired into the CPU lowering |
| Paged KV-cache allocator and simulator | built | an independent Python reference model compared step by step; mutation testing | a **simulation**: no model, no kernel, no GPU; no swapping or prefix cache |
| Simulated NPU, with INT8 | built (dialect, SRAM planning, double buffering, simulator) | the C++ simulator equals a Python model op for op; outputs against PyTorch | the machine is invented; only matmul, add, relu, conv by im2col |
| Hand-written Triton fused linear | built; run on an RTX 4090 | 94 tests on the GPU; a benchmark with measured ceilings | **Metal never ran** (triton-msl 0.3.0 against Xcode 27.2); one GPU; fp16 and fp32 only |
| `forge-triton`: Triton source from tiled IR (T47) | built | text tests, the CPU interpreter, a PTX compile for sm_89, nine small cases on the 4090 | no timing, nothing at realistic sizes, no autotune; `linear` and `matmul` only |
| The op inside vLLM (OPT-1.3B) | built; serves correctly | 361 of 384 greedy tokens match (the one difference is an exact tie); two serving runs of each configuration | **no speedup**: equal within noise, and a time-to-first-token that looks 15 to 20% worse at 32 streams, unexplained; one model, no profile |
| Continuous integration (T62) | written: [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs what `just check` runs, on macOS arm64, for every push and pull request | green on GitHub's macOS arm64 runner (first green run 2026-12-02, about 12 minutes cold); `just check` also passes locally | the GPU, vLLM and Triton numeric tests (they need a CUDA GPU) and the benchmarks are not in CI; two tests that compare trained or float32 results with stored text are skipped on CI, because their last digits depend on the CPU |
| Portfolio (M9) | built: this status table, CI, a [case study page](docs/case-study.html), two draft blog posts ([compiler](docs/blog/compiler-pipeline.md), [memory and KV cache](docs/blog/memory-and-kv-cache.md)), [resume and LinkedIn text](docs/portfolio/resume-and-linkedin.md), a [demo video](docs/demo/forgeml-demo.mp4) with its [storyboard](docs/demo/storyboard.md) and the script that builds it | the numbers in each are the ones in `docs/data` | the demo video has a synthetic voice and screens built from the real command output, not a screen recording of a person; the blog posts are unpublished drafts; mock interviews are not done |

## Try it

You need an Apple Silicon Mac with [Homebrew](https://brew.sh). Other platforms are untried: the build recipe is in [docs/toolchain.md](docs/toolchain.md) and the runner loads `.dylib` files.

```bash
brew install cmake ninja ccache llvm just uv
just configure      # once: configure the C++ build
just build          # builds forge-opt, forge-bench, forge-npu-sim and forge-triton
cd python && uv sync && cd ..
just demo           # the whole pipeline on a small model, one stage at a time
```

`just demo` prints each stage with the command that does it, then runs the compiled model and compares it with PyTorch. Abridged, from a real run:

```text
model: mlp = Linear(32 -> 64), ReLU(), Linear(64 -> 16)
input: [16, 32] float32, seeded random

[1/7] Import the PyTorch model
      ops: forge.const x4, forge.transpose x2, forge.matmul x2, forge.add x2, forge.relu x1

[2/7] Pass pipeline: im2col, fuse, choose tiles, plan memory
      $ forge-opt --forge-pipeline=budget=4096
      ops: forge.const x4, forge.transpose x2, forge.linear x2
      tile [Tm, Tn, Tk] of each matmul: [16, 16, 16]
      all intermediates share one arena of 12288 bytes

[4/7] Tiles become scf.for loops
      3 loops in all
        %3 = scf.for %arg1 = %c0 to %c64 step %c16 iter_args(%arg2 = %2) -> (tensor<16x64xf32>) {

[5/7] Ops of a tile become vector ops
      2 vector.contract (one per tile op)

[7/7] Run on the CPU (mlir-runner JIT) and compare with PyTorch eager
        forge   [ 0.0857   0.01585  0.07583 -0.02213 -0.3772 ]
        PyTorch [ 0.0857   0.01585  0.07583 -0.02213 -0.3772 ]
      worst element uses 0.4% of the tolerance (rtol = atol = 0.0001)
      MATCH
```

Fusion shows in stage 2: two `matmul`s, two `add`s and a `relu` became two `forge.linear` (the weight transposes stay). `just demo --model convnet` does the same for two convolutions, `--out DIR` writes the IR of every stage to files, and `--full` prints it all.

Your own model: `uv run forge-run model.py --input-shape 1,40 --check` (a `.py` file whose first `nn.Module` class is used) or `uv run forge-run model.onnx`, from `python/`. Details in [python/README.md](python/README.md).

## What it shows

**Correct.** `just verify` runs four models through both front ends (PyTorch and ONNX), six compiler configurations and four inputs (random, zeros, large, all negative): 192 runs, each compared with PyTorch eager. All pass, and the worst element uses about 4% of the tolerance (`|got - want| <= 1e-4 + 1e-4 |want|`). The harness is itself tested by feeding it wrong results.

**Memory planning works, but the CPU path does not use it yet.** `just memory` on four models: the planner's arena is 29 to 68% below one buffer per intermediate, equal to the lower bound on all four, and valid when every model is replayed with each intermediate at its planned offset in a NaN-filled arena. The program that really runs peaks at 1.8 to 3.1 times the arena. Fusion cuts the program's peak by 10 to 19% and does not change its speed much; in a linear model most of the planned bytes are transposed copies of the weights. Numbers and caveats in [docs/writeup.md](docs/writeup.md).

**A compiler for a simulated accelerator, checked against PyTorch.** `just npubench`: an invented NPU (1 GHz, 3 MiB of SRAM, 32 bytes per cycle of DMA, a 32 x 32 array of multiply-adds), a dialect for it, a pass that plans its SRAM, one that double-buffers the loads, and a C++ simulator that equals an independent Python model op for op. A `512 x 512 x 512` matmul takes 233,188 cycles with one buffer and 168,748 with two (77.7% of the matrix unit); MLPs from PyTorch run on it with PyTorch's outputs. The machine is invented, so the numbers are about the compiler, not about a chip: [docs/npu-benchmark.md](docs/npu-benchmark.md).

**A paged KV-cache allocator beats contiguous allocation, in a simulator.** `just kvbench`: on a ShareGPT-like workload the paged allocator keeps 95% of the KV-cache memory holding tokens (contiguous allocation: 20% to 50%), batches 34.3 requests against 7.0 to 18.0, and sustains 2.0x to 6.4x the request rate before latency triples. The simulator charges nothing for the paged attention kernel, which the paper measures 20% to 26% slower, so the real advantage is smaller. Tables, charts and every caveat in [docs/kv-cache-benchmark.md](docs/kv-cache-benchmark.md).

**A fused Triton kernel, validated on a GPU: at the memory roof for decode, level with cuBLAS elsewhere.** `just gpu-bench` (RTX 4090, fp16, the layers of a 7B-class model, ceilings measured on the card): at 1 to 64 rows the kernel reaches 95% to 99% of the measured bandwidth and is 1.01x to 1.12x of cuBLAS plus a separate ReLU; at 512 to 2048 rows it is 0.92x to 1.04x, at 88% to 102% of the measured matmul ceiling. The fusion itself did not pay for itself anywhere (the bytes it saves are not the limit), and a split-K variant written to fix decode never won. Not run on Metal. [docs/gpu-benchmark.md](docs/gpu-benchmark.md)

**That kernel inside vLLM works, and does not help.** A vLLM plugin runs OPT-1.3B's `fc1` + ReLU as the fused kernel. Output matches stock vLLM except at one exact tie (361 of 384 greedy tokens before the first difference). Served on one 4090, two runs of each: throughput and time per token equal stock within noise (the repeat spread is 2% to 8%); at 32 concurrent requests the time to the first token looks 15% to 20% worse, and I did not find out why. The result is expected: single-stream decode is bound by reading the weights, which fusion does not change. [docs/case-study.html](docs/case-study.html) the whole project on one page, with diagrams · [docs/serving-writeup.md](docs/serving-writeup.md)

**Triton source from tiled forge IR.** `forge-opt model.mlir --forge-fuse --forge-tile | forge-triton -` writes one kernel per tiled linear or matmul, with masks only where the tile does not divide a dimension and the bias and ReLU after the K loop. It matches torch in Triton's interpreter, lowers to PTX, and passes nine small cases on the 4090. It was not timed. [docs/triton-codegen.md](docs/triton-codegen.md)

**Faster with each step, and still far from a library.** `just bench` (single thread, Apple M5, GFLOP/s):

| | untiled | tiled | vectorized | vectorized, small tiles | PyTorch |
|---|---:|---:|---:|---:|---:|
| matmul 512³ | 3.4 | 7.0 | 31.4 | **48.7** | 1590 |
| matmul 64³ | 6.2 | 7.5 | 40.8 | 52.5 | 248 |
| conv2d 3x3, 1x32x32x32 → 64 | 3.9 | 7.3 | 30.4 | 38.4 | 518 |
| conv2d 3x3, 2x16x16x16 → 32 (direct) | 5.2 | 5.2 | 5.2 | 5.2 | 122 |

Only the kernel is timed, and a time is reported only after the same code's result matches PyTorch's. The tile size the compiler picks by default is about 1.5x slower than 16x16x16 tiles at 256³ and up, and LLVM needs 15 s to compile it against 0.1 s, because it is sized for GPU shared memory, not for a CPU. The last row is never tiled or vectorized. All ten kernels, and what each number says, are in [docs/benchmark.md](docs/benchmark.md).

## How it works

| stage | what happens | where |
|---|---|---|
| import | a `torch.export` graph (or an ONNX graph) becomes `forge` ops, with the model's real weights | [python/README.md](python/README.md) |
| `--forge-im2col` | a single-image convolution becomes a matmul over every sliding window | [docs/pipeline.md](docs/pipeline.md) |
| `--forge-fuse` | `matmul` + `add` + `relu` become one `forge.linear` when that is safe | [docs/pipeline.md](docs/pipeline.md) |
| `--forge-tile` | a tile `[Tm, Tn, Tk]` per matmul from a memory budget (powers of two) | [docs/tiling-design.md](docs/tiling-design.md) |
| `--forge-memory-plan` | every intermediate gets an offset in one shared arena | [docs/memory-planner-design.md](docs/memory-planner-design.md) |
| `--forge-quantize="act-scales=..."` | the matmuls and linears with constant weights run in int8: per-channel weights quantized by the compiler, activation scales from calibration (`forge_importer.quantize`), `forge.quantize` / `qmatmul` / `dequantize` | [docs/npu-design.md](docs/npu-design.md) |
| `--convert-forge-to-linalg` | a dialect conversion to `linalg`, `tensor`, `arith` | [docs/lowering-design.md](docs/lowering-design.md) |
| `--forge-apply-tiling` | tile sizes become `scf.for` loops over `tensor.extract_slice`s | [docs/tiling-design.md](docs/tiling-design.md) |
| `--forge-vectorize` | the ops of a tile become `vector.contract`, masked for partial tiles | [docs/tiling-design.md](docs/tiling-design.md) |
| `forge-triton` (a separate tool, reads tiled IR) | one Triton kernel per tiled `forge.linear` / `forge.matmul`, specialised to its shape and tile, written as a Python module (T47) | [docs/triton-codegen.md](docs/triton-codegen.md) |
| `--npu-verify-sram` | checks that the SRAM buffers of an `npu` program fit and do not overlap (no part of the pipeline yet) | [docs/npu-design.md](docs/npu-design.md) |
| `--npu-plan-sram` | gives the SRAM buffers of an `npu` program offsets with the memory planner, and fails over 3 MiB (no part of the pipeline yet) | [docs/npu-design.md](docs/npu-design.md) |
| `--npu-double-buffer` | moves each step's loads (and the next tile's accumulator) ahead of the previous matmul, so the planner gives them their own addresses; in `--forge-npu-pipeline` | [docs/npu-design.md](docs/npu-design.md) |
| `--convert-forge-to-npu`, `--forge-npu-pipeline` | tiled `forge.linear`, `forge.matmul`, int8 layers (after `--forge-quantize`: i8 tiles into an i32 accumulator, dequantize and requantize on the vector unit) and (after `--forge-im2col`) one-image convolutions become `npu` ops on memrefs (DMA in, matrix unit, vector unit, DMA out; the host builds the im2col matrix); the pipeline also fuses, tiles for the SRAM, plans and checks it | [docs/npu-design.md](docs/npu-design.md) |

**Tiling.** A matmul `C = A · B` is cut into tiles. Loops walk the tiles of `C`, and an inner loop accumulates over `K`. Each tile's matmul is one vector op.

```text
C tile (Tm x Tn)  =  sum over k of  [ A tile (Tm x Tk)  ·  B tile (Tk x Tn) ]

for i in 0..M step Tm:                           # a loop only if Tm < M
  for j in 0..N step Tn:                         # a loop only if Tn < N
    acc = C[i:i+Tm, j:j+Tn]                      # starts as the bias, or zeros
    for k in 0..K step Tk:                       # a loop only if Tk < K
      acc += A[i:i+Tm, k:k+Tk] · B[k:k+Tk, j:j+Tn]    # one vector.contract
    C[i:i+Tm, j:j+Tn] = acc
```

A tile size of 0 (or one that covers the whole dimension) adds no loop, which is why the demo's first layer has two loops and its second has one. The tile sizes are powers of two, from 16 up.

**Memory.** The planner finds when each intermediate value is born and last read, and lets values that are never alive together share bytes. From the demo above:

| value | bytes | offset | alive |
|---|---:|---:|---|
| transposed weight 1 | 8192 | 0 | op 1 to op 2 |
| `forge.linear` 1 | 4096 | 8192 | op 2 to op 4 |
| transposed weight 2 | 4096 | 0 | op 3 to op 4 |
| `forge.linear` 2 (result) | 1024 | 4096 | op 4 to the return |

Separate buffers would be 17,408 bytes; the arena is 12,288. The second weight reuses offset 0, which the first one no longer needs after op 2. Today the plan is advice: the lowering to LLVM does its own bufferization and does not use these offsets yet.

## Commands

| | |
|---|---|
| `just demo` | the tour above (`--model convnet`, `--out DIR`, `--full`) |
| `just check` | everything: build, lint, Python tests, lit tests, standalone tests |
| `just kvcache` | build and test the KV-cache allocator, scheduler and simulator (their comparison with the Python reference model runs in `just check`) |
| `just npubench` | the simulated NPU, measured: the roofline from the simulator and PyTorch models compiled for it, with a chart ([docs/npu-benchmark.md](docs/npu-benchmark.md)) |
| `just npuint8` | int8 against f32 on the simulated NPU: cycles, DMA bytes and accuracy, with a chart ([docs/npu-int8.md](docs/npu-int8.md)) |
| `just kvbench` | the KV-cache benchmark: paged against contiguous allocation, with charts ([docs/kv-cache-benchmark.md](docs/kv-cache-benchmark.md)) |
| `uv run forge-kv-workload` and `build/kv_cache/kv_sim` | write a workload trace, and run it through the KV-cache simulator ([docs/kv-cache-design.md](docs/kv-cache-design.md)) |
| `just verify` | the correctness harness: 192 runs against PyTorch |
| `just memory` | peak memory: the planner's numbers and the program's measured heap, with and without fusion |
| `just bench` | kernel latency on the CPU (a few minutes) |
| `just gpu-test`, `just gpu-bench` | the Triton kernels: tests, and eager PyTorch against the fused kernel (needs `gpu/.venv` and a GPU; [gpu/README.md](gpu/README.md)) |
| `just gpu-codegen` | the generated Triton kernels run against torch (CPU interpreter without a GPU) |
| `python serving/run_baseline.py [--forgeml]` | the vLLM serving benchmark, stock or with the ForgeML op (needs vLLM and a CUDA GPU; [docs/serving-writeup.md](docs/serving-writeup.md)) |
| `uv run forge-run MODEL` | compile and run your own model (`--opt-level`, `--emit forge\|linalg\|llvm`, `--check`) |
| `build/bin/forge-opt model.mlir --forge-pipeline ...` | the compiler driver, for IR in and IR out |
| `FORGE_LOG=info FORGE_LOG_FILE=run.log <any command above>` | log what every stage decided and why a run failed, from C++ and Python alike ([docs/logging.md](docs/logging.md)) |

## Layout

```text
include/Forge/ForgeOps.td   the forge dialect: ops, types, verifiers (ODS/TableGen)
lib/Forge/                  the passes: fuse, tile, memory plan, im2col, lowering, tiling, vectorize
include/Npu/                the npu dialect of the simulated accelerator (T68)
lib/Npu/                    its verifiers, the SRAM passes, and the lowering from forge
tools/forge-opt/            the compiler driver (mlir-opt style)
tools/forge-bench/          C++ timer on MLIR's ExecutionEngine (kernel time only)
tools/forge-npu-sim/        runs an npu program on the simulated NPU: outputs, cycles, DMA bytes (T72)
tools/forge-triton/         Triton source from tiled forge IR (T47)
standalone/memory_planner/  the planner and tile chooser as plain C++, with their own tests
standalone/npu_sim/         the cost model and scoreboard of the simulated NPU as plain C++ (T72)
standalone/kv_cache/        the KV-cache allocators, scheduler and simulator (T39 to T42)
standalone/log/             the C++ logger, one header (the Python side is python/src/forge_importer/log.py)
gpu/                        the Triton kernels, their tests and the GPU benchmark (own Python environment)
serving/                    the vLLM baseline script, the ForgeML plugin, the parity check and the chart
python/                     importers (PyTorch, ONNX), runner, demo, verify and benchmark harnesses
test/Forge/                 lit tests: FileCheck on the IR of every pass
docs/                       design notes, one per area, and the benchmark
```

## Limits

Read these before trusting a number.

- **Operators:** `Linear`, `Conv2d` (no dilation or groups), `ReLU`, `matmul`, `add`, `transpose`. Single input, `float32`, **static shapes**. No pooling, normalization, softmax, attention, flatten or control flow.
- **Convolutions of a batch of two or more** are not rewritten as matmuls, so they are never tiled or vectorized.
- **Partial tiles are slow to compile.** A tile that does not divide a dimension is masked and unrolled: a 40 x 48 x 20 MLP at the default tile takes LLVM about 20 seconds. Peeling is not done. The demo and benchmark use sizes that avoid it, and `docs/tiling-design.md` has the measurement.
- **Weights are transposed at run time.** `nn.Linear` stores `[out, in]`, and the transpose of a constant is not folded yet.
- **The memory plan is not used by the CPU path** (see above): the program frees every buffer at the end of the function, not after its last use. The planner has no notion of parallelism.
- **The KV-cache work is a simulation.** It models allocation and scheduling, not a model, a kernel or a GPU: the allocator is tested and compared with a reference model, but nothing here serves a request.
- **The compiler runs on the CPU:** one thread, macOS arm64. There are no dynamic shapes, and no attention, softmax or normalization. INT8 exists only on the simulated NPU path. The NPU is simulated: its numbers describe an invented machine.
- **The GPU work is beside the compiler, not produced by it.** The hand-written Triton kernel and the vLLM plugin do not go through `forge-opt`; `forge-triton` is the one link, for two op kinds and small sizes. It ran on Linux with CUDA, on rented RTX 4090s, and **never on Metal** (blocked upstream, see [gpu/README.md](gpu/README.md)).
- **The vLLM result is one model, one GPU, fp16, two runs per cell.** It shows the op works there and is not faster; it does not show why the time to first token is worse at 32 streams, and no profile was taken.
- **Output precision:** the runner prints results with about seven digits, so the correctness tolerance is `1e-4`.
- **Machines:** the CPU numbers are from one Apple M5. The GPU numbers are from rented RTX 4090s (two different hosts, whose stock vLLM results differ by a few percent); compare a GPU number only with one from the same page.

## Documentation

[docs/toolchain.md](docs/toolchain.md) the build and the versions · [docs/pipeline.md](docs/pipeline.md) the passes and their order · [docs/memory-planner-design.md](docs/memory-planner-design.md) · [docs/tiling-design.md](docs/tiling-design.md) tiles, loops, vectors, and where they are slow · [docs/lowering-design.md](docs/lowering-design.md) forge to linalg to LLVM · [docs/benchmark.md](docs/benchmark.md) · [docs/writeup.md](docs/writeup.md) memory and speed, what each optimization buys · [docs/kv-cache-design.md](docs/kv-cache-design.md) the design of the KV-cache allocator, scheduler and simulator · [docs/kv-cache-benchmark.md](docs/kv-cache-benchmark.md) paged against contiguous allocation · [docs/kv-cache-writeup.md](docs/kv-cache-writeup.md) the KV-cache milestone in one page: results, limits, what went wrong · [docs/gpu-benchmark.md](docs/gpu-benchmark.md) the fused Triton kernel on an RTX 4090 · [docs/serving-baseline.md](docs/serving-baseline.md) and [docs/serving-forgeml.md](docs/serving-forgeml.md) vLLM serving, stock and with the op · [docs/serving-writeup.md](docs/serving-writeup.md) the fused op inside vLLM in one page: it serves OPT-1.3B correctly and is not faster · [docs/triton-codegen.md](docs/triton-codegen.md) `forge-triton`: Triton kernels generated from tiled forge IR · [docs/logging.md](docs/logging.md) the logs: format, variables, how to read a failed run · [python/README.md](python/README.md) the importers and the command-line tools. · [docs/npu-design.md](docs/npu-design.md) the simulated NPU: design, cost model, and what each task built · [docs/npu-benchmark.md](docs/npu-benchmark.md) the simulated NPU measured: roofline and models, with the caveat that the machine is invented · [docs/npu-int8.md](docs/npu-int8.md) int8 against f32 on it
