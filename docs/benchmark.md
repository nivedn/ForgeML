# CPU kernel benchmark (T66)

`just bench` (or `uv run forge-benchmark` in `python/`) times a matmul, a fused linear layer and a convolution at four compiler configurations and prints GFLOP/s. This page has the numbers, how they are made, and what they say about the compiler. Machine: Apple M5, one thread, LLVM 23.1.3 at -O3.

## Results

GFLOP/s, higher is better (a multiply-add counts as two FLOPs). The untiled and tiled columns repeat to within about 1% between runs; the vectorized columns vary by up to 12% between runs of the same program (measured on the 128³ linear kernel), so do not read the third digit there.

> **Correction (T36).** The first version of this page, from T66, reported the default-tile vectorized matmul at 15 GFLOP/s and the small-tile one at 44, a 3x gap. Those numbers were measured on a program that **never freed its buffers**: the lowering to LLVM left out the pass that frees what bufferization allocates, so every call leaked all its intermediates, and the code that allocates inside the tile loops leaked the most and paid for fresh memory on every call. With the pass added, the default-tile figure is 31 and the small-tile one 49: the gap is 1.5x, not 3x. The table and the text below are the corrected ones. [writeup.md](writeup.md) has the memory measurements that found it.

| kernel | untiled | tiled | vectorized | vec, small tiles | best / untiled | PyTorch |
|---|---:|---:|---:|---:|---:|---:|
| matmul 64³ | 6.2 | 7.5 | 40.8 | 52.5 | 8.4x | 248 |
| matmul 128³ | 5.1 | 7.5 | 31.5 | 52.0 | 10.2x | 770 |
| matmul 256³ | 3.0 | 7.1 | 33.4 | 50.4 | 16.8x | 1278 |
| matmul 512³ | 3.4 | 7.0 | 31.4 | 48.7 | 14.4x | 1590 |
| linear + bias + ReLU 128³ | 5.1 | 7.4 | 28.6 | 45.5 | 9.0x | 362 |
| linear + bias + ReLU 256³ | 3.0 | 7.3 | 30.4 | 46.5 | 15.6x | 829 |
| linear + bias + ReLU 512³ | 3.4 | 7.1 | 30.1 | 47.1 | 13.8x | 1176 |
| conv2d 3x3, 1x16x16x16 → 32 (im2col + matmul) | 4.5 | 6.9 | 4.9 | 26.0 | 5.8x | 106 |
| conv2d 3x3, 1x32x32x32 → 64 (im2col + matmul) | 3.9 | 7.3 | 30.4 | 38.4 | 9.9x | 518 |
| conv2d 3x3, 2x16x16x16 → 32 (direct) | 5.2 | 5.2 | 5.2 | 5.2 | 1.0x | 122 |

The columns:

- **untiled**: `--forge-pipeline` and the lowering, no tile loops. The matmul is three plain loops, which LLVM then optimizes at -O3.
- **tiled**: the tile loops of `--forge-apply-tiling`, at the tile size the compiler picks from the default 48 KiB budget (64 x 128 x 32 for the 256³ matmul, 64 x 64 x 32 for the 64³ one). Inside a tile the ops are still plain loops.
- **vectorized**: `--forge-vectorize` on top, same tiles.
- **vec, small tiles**: the same, with `--budget 4096`, which makes 16 x 16 x 16 tiles, the smallest the tile function makes.
- **PyTorch**: PyTorch's own CPU kernel, one thread. A reference point, not a competitor: it is a tuned library (I did not check which one it dispatches to on this machine, and its matmul speed suggests dedicated matrix hardware).

## What the numbers say

1. **The three steps do what they are for.** On the 256³ and 512³ matmuls the rate goes from 3.0 to 3.4 (untiled) to 7.0 to 7.1 (tiled) to 31 to 33 (vectorized at the default tile) or 49 to 50 (small tiles): 14 to 17x from first to last. The untiled rate falls as the matrices grow (6.2 at 64³, 3.0 at 256³), which is what a loop nest that walks a column of B through memory does when the matrices outgrow the cache; I did not measure cache misses, so that is the likely cause, not a verified one. The tiled rate is flat at 7.0 to 7.5, so tiling removes that dependence on size.
2. **The default tile is not the best size for a CPU, but the gap is 1.5x.** At 256³ and above, small tiles reach 49 to 50 against 31 to 33, and LLVM compiles them in 0.1 s against 15 s (measured on the 256³ matmul). The tile function sizes tiles to fit a 48 KiB budget, which is what a GPU's shared memory wants; a vector op that spans a 64 x 128 x 32 tile (262,144 elements, against 4,096 for 16 x 16 x 16) is far larger than the CPU's register file. (Spilled registers are the likely reason for the speed; not verified.) The compile time is the stronger argument for a CPU tile target, or for a second level that cuts the tile into register-sized pieces.
3. **We are at 3 to 25% of PyTorch** (49 against 1590 at 512³, 3%; 52 against 248 at 64³, 21%; 26 against 106 for the small convolution, 25%). That is the distance between a few vector loops and a tuned library with packed operands and hand-written micro-kernels. It is expected, not a bug, and it says how much of the gap is left for packing, register blocking and a better micro-kernel, none of which exist here.
4. **A convolution that becomes a matmul is as fast as the matmul it becomes, minus the gather.** The 32-channel conv reaches 38 against about 49 for a matmul of similar size: the rest is the im2col, which is a `linalg.generic` that builds its operand element by element with `tensor.extract`. Fusing it into the tiles (T79) would remove that.
5. **The small convolution shows two different costs.** At the default tile it runs at 4.9 GFLOP/s, slower than the plain tiled loops. Its K is 16 x 9 = 144, the tile is 128 x 32 x 32, and 144 is not a multiple of 32, so the last K tile is partial and every tile takes the masked path. The 32-channel convolution has K = 288 = 9 x 32, no partial tile, and reaches 30. With 16 x 16 x 16 tiles nothing is partial (256, 144 and 32 are all multiples of 16) and the small convolution still reaches only 26.0, against about 50 for a matmul: that gap is the gather. The im2col operand has 256 x 144 elements, each built with integer division and `tensor.extract`, which by this arithmetic costs about as much as the 2.4 MFLOP matmul itself (not measured separately). Peeling (so partial tiles are not masked) fixes the first, and fusing the im2col into the tiles (T79) the second.
6. **A batch of two stays a direct convolution, and nothing touches it.** All four columns are the same (5.2): `--forge-apply-tiling` only tiles `linalg.matmul`, so a convolution that the im2col rewrite leaves alone is neither tiled nor vectorized. Known limit, now with a number: it is about 9x slower than the same work as a matmul.

## How it is measured

- **Only the kernel is timed.** `tools/forge-bench` is a small C++ program on MLIR's `ExecutionEngine`. It reads an LLVM-dialect module, JIT-compiles it (outside the clock), calls `run()` three times to warm up, then repeats timed batches (each at least 50 ms, seven times) and reports the fastest per-call time. The import, the passes, the lowering to LLVM and the JIT are never in it. `mlir-runner` could not do this: it compiles, runs once and prints.
- **The optimizer cannot delete the work.** `run()` calls the kernel on a constant input and hands the result to `forge_sink`, a function the tool provides and the compiler cannot see into. And `forge_main` is marked no-inline in the JIT: without that, LLVM inlines the kernel into `run` and may specialize it to its one input (a test pins this, and it fails without the attribute).
- **The code that is timed is checked.** The tool also runs the kernel once with the sink summing the result, and the harness compares two sums with PyTorch's result: of the elements, and of the elements times their position, which catches the right numbers in the wrong places. A mismatch is an error, not a row.
- **FLOPs** are counted from the layer shapes (`2 M N K` for a matmul, plus `2 M N` for the bias and ReLU, `2 B Cout OH OW Cin kh kw` for a convolution) and a test recomputes them from the output shapes.

## Limits

- **One machine, one thread, -O3**, and the benchmark machine was not otherwise idle-controlled beyond running one thing at a time. Do not read the third digit.
- **Allocation is in the time.** Each call allocates its intermediates and the result and frees them (a `malloc` and a `free` per buffer; `forge-bench --memory` counts them). It is part of what the compiled program does, but a kernel with a pre-allocated arena (the memory plan, not yet used by the lowering) would not pay it. Until T36 this was not true: nothing freed, and the numbers above were affected (see the correction at the top).
- **The fused linear still transposes its weight on every call**, because the transpose of a constant is not folded (the deferred weight-prepacking pass). It is O(N²) against O(N³) for the matmul, so about 1% at 128 and less beyond.
- **Square powers of two, and one convolution family**: the sizes avoid partial tiles on purpose (they compile for tens of seconds, `docs/tiling-design.md`), except where a convolution's K = 9 Cin cannot. Ragged shapes, other strides and other layers are not here.
- **Compile time is not measured.** The vectorized kernels at the default tile take LLVM about 15 s each to compile (0.1 s with small tiles); that is why the full run takes several minutes (`--quick` does the four smallest kernels).
- **The `forge-bench` build links the shared LLVM and MLIR libraries only.** Homebrew's are shared, and linking any static copy beside them produces two copies of every dialect and analysis, which crashes at startup in the type uniquer or the pass manager. `tools/forge-bench/CMakeLists.txt` says so where it matters.

## What follows from it

In order of what the numbers say would help most: a CPU tile target or a second tiling level for the vector sizes (2); peeling so partial tiles are not masked (5); tiling direct convolutions (6); fusing the im2col into the tiles (4); then packing and register blocking for the rest of the gap to the library (3).
