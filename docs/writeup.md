# Memory and speed: what each optimization does (T36)

ForgeML's CPU path has four optimizations that can be turned on one at a time: **memory planning**, **fusion**, **tiling** and **vectorization**. This page measures what each one buys, on a few small models, on one machine (Apple M5, one thread, LLVM 23.1.3). Where the numbers disagreed with what I had said earlier, it says so.

Everything here is reproducible: `just memory`, `just bench`, and `cd python && uv run forge-benchmark --ablation`. The method is in [How it was measured](#how-it-was-measured), and the limits are in [What this does not show](#what-this-does-not-show).

## Summary

| | what it did | measured |
|---|---|---|
| **Memory planning** | lets intermediates that are never alive together share bytes | **29 to 68% less** than one buffer per intermediate. The arena **equals the lower bound** in all four models: no allocator could do better on them. Replaying every model with each intermediate at its planned offset gives PyTorch's answer. |
| **...but the CPU path does not use the plan** | | The program that really runs peaks at **1.8 to 3.1x the arena**. Using the plan would cut its peak heap by 44 to 67%. |
| **Fusion** | `matmul` + `add` + `relu` become one `forge.linear` | **Little speed effect**: 0 to +1% for tiled code, up to +4% for vectorized code at 256³ and 512³, and nothing distinguishable elsewhere. It cuts the planned memory by 10 to 35% and the CPU program's peak by 10 to 19%. |
| **Tiling** | tiles become `scf.for` loops | **1.7 to 2.9x** faster than the plain loops (3.0 to 7.1 GFLOP/s on a 256³ matmul). |
| **Vectorization** | the ops of a tile become vector ops | A further **4.2 to 4.7x** over tiling at the default tile size, and **5.3 to 7.1x** with 16x16x16 tiles. Together with tiling: **14 to 17x** over untiled on the large matmuls. |

Two findings that were not the point:

- **Weight copies dominate the plan.** `nn.Linear` stores `[out, in]`, and nothing folds the transpose of a constant, so every layer copies its weight at run time. In `mlp-4` those copies are **86%** of the planned bytes (586 of 683 KiB); in `mlp-2`, 71%. A pass that folds them would help memory more than any allocator.
- **The benchmark was measuring a leak.** Until this task the lowering to LLVM never freed a buffer. The T66 results were measured on a program that leaked every intermediate on every call, which made vectorization at the default tile look 2.8x worse than at small tiles. It is 1.55x. [Details below](#the-leak).

## Memory

Four models (all with seeded weights; `mlp-2` is 32 → 64 → 16 on a batch of 16; `mlp-4` is 64 → 256 → 256 → 256 → 10 on a batch of 32; `convnet-3` is three 3x3 convolutions on a 3x32x32 image). KiB.

| model | no reuse | of it, weight copies | lower bound | **arena** | saved | **CPU peak** | | unfused: no reuse | arena | CPU peak |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| mlp-2 | 17.0 | 12.0 | 12.0 | **12.0** | -29% | **21.3** | | 26.0 | 12.0 | 26.4 |
| mlp-4 | 683.2 | 586.0 | 320.0 | **320.0** | -53% | **779.9** | | 876.5 | 320.0 | 877.4 |
| convnet-3 | 1,131.4 | 111.4 | 360.0 | **360.0** | -68% | **1,107.0** | | 1,259.4 | 360.0 | 1,235.2 |
| convnet-3, batch of 2 | 448.0 | 0.0 | 256.0 | **256.0** | -43% | **701.1** | | 448.0 | 256.0 | 701.1 |

The columns, in the planner's words ([memory-planner-design.md](memory-planner-design.md)):

- **no reuse**: every intermediate in its own buffer, all kept. The planner reports it.
- **lower bound**: the most bytes alive at once. No allocator can use less. The planner reports it.
- **arena**: the size of the one shared buffer the planner's offsets need. The planner reports it.
- **CPU peak**: the peak heap of the program the CPU actually runs, counted by `forge-bench --memory` (it replaces the program's `malloc`, `aligned_alloc` and `free` with counting versions for one call).

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1d4ed8"}}}}%%
xychart-beta
    title "convnet-3: bytes of memory (KiB)"
    x-axis ["no reuse", "CPU peak", "arena", "lower bound"]
    y-axis "KiB" 0 --> 1200
    bar [1131, 1107, 360, 360]
```

What the table says:

1. **Planning works, and is optimal here.** The arena is 29 to 68% below no reuse, and equal to the lower bound in all four models, so the greedy-by-size allocator is not leaving anything on the table for these graphs. It is not optimal in general (the problem is NP-hard); these models are small chains.
2. **The plan is valid, checked with real numbers.** Each model is evaluated by an interpreter that writes every result to its planned offset in an arena filled with NaNs, and reads every operand back from the arena. A plan that let two live values share bytes would corrupt one of them, and a read of bytes never written would give a NaN. All four models, fused and unfused, give PyTorch's output (`tests/test_memory.py`). A test that squashes every offset to 0 shows the check can fail.
3. **The CPU path is at the "no reuse" end, not at the arena.** Its measured peak is 1.8, 2.4, 3.1 and 2.7 times the arena, and within -2% to +56% of no reuse. In all four models **the peak equals the total allocated**: the lowering frees everything at the end of the function, not after each buffer's last use, so nothing is ever freed early. The program also makes buffers the planner does not know about (broadcast biases, padded inputs, tile temporaries), which is why it can exceed no reuse. Making the program use the plan, or even just free early, would cut its peak by 44, 59, 67 and 63%.
4. **Weight copies are most of the planned bytes in a linear model.** 71% in `mlp-2`, 86% in `mlp-4`, 10% in `convnet-3` (a convolution's weight is reshaped to a matrix and transposed). The arena of `mlp-2` is 12.0 KiB, and its two activations come to 5 KiB without the weight copies. These are copies of constants, which never change.
5. **Fusion changes the totals, not the peak.** It removes the intermediates the `add` and the `relu` would have made, so no reuse falls by 35, 22, 10 and 0% (a batch of two stays a direct convolution, with nothing to fuse), and the CPU peak by 19, 11, 10 and 0%. The arena does not move: it is set by the biggest layer, and the extra unfused values are small and short-lived.

## Speed

GFLOP/s, single thread. The full table, with all ten kernels and PyTorch for reference, is in [benchmark.md](benchmark.md). The effect of each step on the large kernels:

| kernel | untiled | + tiling | + vectorization (default tiles) | + vectorization (16x16x16 tiles) | total |
|---|---:|---:|---:|---:|---:|
| matmul 256³ | 3.0 | 7.1 | 33.4 | 50.4 | 16.8x |
| matmul 512³ | 3.4 | 7.0 | 31.4 | 48.7 | 14.4x |
| linear + bias + ReLU 512³ | 3.4 | 7.1 | 30.1 | 47.1 | 13.8x |
| conv2d 1x32x32x32 → 64 (im2col) | 3.9 | 7.3 | 30.4 | 38.4 | 9.9x |

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#1d4ed8"}}}}%%
xychart-beta
    title "matmul 512³: GFLOP/s by step (PyTorch: 1590)"
    x-axis ["untiled", "tiled", "vectorized", "vec, small tiles"]
    y-axis "GFLOP/s" 0 --> 60
    bar [3.4, 7.0, 31.4, 48.7]
```

**Tiling** is worth 2x or more. **Vectorization** is worth another 4.2 to 4.7x at the tile size the compiler picks and 5.3 to 7.1x at 16x16x16 (over the tiled code at the default size). The tile function's default (64 x 128 x 32 at 256³) makes LLVM take 15 s to compile the vectorized code against 0.1 s for 16x16x16 tiles (about 150x), and the code is 1.5x slower, so the default is the wrong size for a CPU. The result is about 3 to 25% of PyTorch's speed; the rest is packing and a real micro-kernel, which this compiler does not have.

### Fusion, one thing at a time

Fusion crossed with the other two steps, all at 16x16x16 tiles so that only one thing changes at a time. Median of three full runs, GFLOP/s; `spread` is the largest difference between the three runs, as a fraction of the median.

| kernel | unfused | + tiling | + vectors | fused | + tiling | + vectors | fusion's effect |
|---|---:|---:|---:|---:|---:|---:|---|
| linear 128³ | 4.9 | 8.8 | 42.7 (spread 17%) | 5.1 | 8.9 | 37.5 (21%) | +4%, +1%, not distinguishable |
| linear 256³ | 3.0 | 8.8 | 44.4 | 3.0 | 8.9 | 46.4 | 0%, +1%, +4% |
| linear 512³ | 3.0 (12%) | 8.8 | 45.4 | 3.2 (11%) | 8.8 | 47.2 | +7% (not distinguishable), 0%, +4% |
| conv2d 1x16x16x16 → 32 | 4.5 | 7.8 | 25.7 | 4.5 | 7.9 | 26.0 | 0%, +1%, +1% |
| conv2d 1x32x32x32 → 64 | 3.9 | 8.4 | 37.7 | 3.9 | 8.4 | 38.4 | 0%, 0%, +2% |

**Fusion makes this CPU code little faster.** For tiled code the fused and unfused columns differ by 0 to 1%. For vectorized code the difference is +4% at 256³ and 512³, where the spread between runs is under 2%, so it may be real, and it is not distinguishable from noise at 128³ (17 to 21%). The untiled +4% and +7% are in columns whose own spread is up to 12%. My guess about why it is so small, not tested: the bias add and the ReLU are O(N²) work next to an O(N³) matmul, on data that is already in cache, so removing their passes saves little. What fusion buys is memory (above), and it would matter more where those passes are not hidden behind a large matmul.

The same table shows tiling and vectorization one at a time: tiling is 1.7 to 2.9x (4.9 to 8.8 at 128³, 3.0 to 8.8 at 256³), and vectorization on top is 3.3 to 5.2x (8.8 to 42.7, 7.8 to 25.7 for the small convolution, whose im2col gather is not vectorized).

## The leak

While building the memory measurement I counted the program's `malloc` and `free` calls: 5 and 0. Nothing freed anything. The lowering ran `--one-shot-bufferize`, which allocates, but not the pass that inserts the frees, so **every call of every compiled model leaked all its intermediates** (21,824 bytes per call for `mlp-2`).

That is not a correctness bug (the answers were right) but it falsified a sentence in [benchmark.md](benchmark.md) ("a `malloc` and `free` per buffer") and distorted every T66 number. The vectorized code at the default tile allocates temporaries inside its tile loops, so it leaked the most and paid the most for fresh memory on every call:

| matmul 512³, GFLOP/s | before the fix (T66) | after |
|---|---:|---:|
| vectorized, default tile | 15.9 | **31.4** |
| vectorized, 16x16x16 tiles | 44.1 | **48.7** |
| gap | 2.8x | **1.55x** |

The fix is `--buffer-deallocation-pipeline`, plus `--convert-bufferization-to-memref` for a leftover `bufferization.clone`, placed right after the vector masks are lowered. Placed earlier, the pass's canonicalizer breaks `vector.mask` regions; placed later, it reports "ops with unknown memory side effects are not supported" or "only structured control-flow loops are supported". `forge-bench` now measures the heap, and a test fails if a program leaks. The README and benchmark.md have the corrected numbers.

## How it was measured

- **Machine and tools.** Apple M5, macOS, one thread, LLVM 23.1.3 at -O3 via MLIR's `ExecutionEngine`.
- **Time.** `forge-bench` JIT-compiles the program, warms up, and times batches of calls of the kernel only (50 ms each, seven of them), reporting the fastest per-call time. Before a time is reported, the result of the same code is compared with PyTorch's. See [benchmark.md](benchmark.md).
- **Memory, planned.** The numbers `--forge-memory-plan` reports. The plan is checked by replay.
- **Memory, measured.** `forge-bench --memory` runs the kernel once with the heap functions replaced by counting versions (only for that call; the timed calls run the originals) and reports the allocations, the bytes allocated, the peak bytes alive at once, and the bytes left alive (a leak).
- **Noise.** The untiled and tiled columns repeat to within about 1%. The vectorized ones vary by up to 21% between runs of the same program on the smallest kernel, which is why the ablation is a median of three and says where the spread is large.

## What this does not show

- **Small models.** The largest here uses about 1 MiB; everything fits in cache, so the memory savings are bytes, not speed. Whether planning changes speed on a model that does not fit is untested.
- **One machine, one thread, a few shapes.** Nothing here says how it behaves on another CPU, with threads, or on ragged shapes (which take LLVM tens of seconds to compile at the default tile, [tiling-design.md](tiling-design.md)).
- **The plan is advice.** The arena column is what a plan-using allocator could reach. No program here uses it, and the savings quoted for it are arithmetic on the measured peaks, not a measurement.
- **Fusion was measured on two layer types**, a linear and an im2col convolution, at sizes where the matmul dominates.
- **Greedy-by-size is optimal here, not in general.**
- **The explanations marked "my guess" or "likely"** (why fusion does not help, why the default tile is slower) were not tested.

## What would help next, in the order the numbers suggest

1. **Fold the weight transposes and reshapes of constants at compile time** (the deferred weight-prepacking pass). It removes 71% and 86% of the planned bytes of the two linear models and the run-time copy that makes them.
2. **Make the program use the plan, or at least free early.** The gap between the CPU peak and the arena is 44 to 67% of the heap.
3. **A CPU tile target** (or a second tiling level for the vector sizes): 1.5x in speed and about 150x in compile time at 256³.
4. **Peel partial tiles** so they are not masked, and **tile direct convolutions**, which today get no tiling or vectorization at all (9x slower than the same work as a matmul).
5. **Fuse the im2col into the tiles**, then packing and register blocking for the rest of the distance to PyTorch.
