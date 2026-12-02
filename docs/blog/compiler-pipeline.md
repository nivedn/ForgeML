# What a small neural-network compiler does, step by step

*Draft, unpublished. Every number is from a file in `docs/data` or a table in the linked documents, and the commands that reproduce them are in the README.*

I wanted to understand what an ML compiler really does between "here is a PyTorch model" and "here is machine code", so I built a small one on MLIR. It handles three operators (`Linear`, `Conv2d`, `ReLU`), `float32` and static shapes, and its CPU code runs at 3 to 25% of PyTorch's own speed. That is the honest summary. This post is about what each step does and what I learned from building it, including what the numbers did not say.

## 1. Import: a graph becomes your own IR

`torch.export` gives a graph of ATen operations. The importer walks it one node at a time and writes one or more `forge.*` operations per node, in a dialect I defined: `const`, `transpose`, `matmul`, `add`, `relu`, `conv2d`. Anything it does not recognise raises an error instead of being guessed at. That rule turned out to matter more than any feature: a compiler that silently handles half of an operator is worse than one that refuses.

One detail pays off later. `nn.Linear` stores its weight as `[out, in]`, so the importer emits a transpose per layer. Nothing folds the transpose of a constant, so every layer copies its weight at run time. In a four-layer MLP those copies are 86% of the bytes the memory planner places. I found this by measuring, not by design.

## 2. Verify early, and test the negative cases

Each op has a verifier: a matmul checks its inner dimensions, an add checks that its shapes broadcast, element types must match. The tests are FileCheck-style (`lit`) files that run a pass and check the IR it prints, and many of them are *negative*: IR that must be rejected, with the message checked. When a later pass has a bug, the verifier is what turns "wrong numbers somewhere" into "this op is malformed here".

## 3. Fusion: legality before profit

`matmul` + `add` (+ `relu`) becomes one `forge.linear`, but only when it is safe: the matmul's result must have no other user, and the bias must be a vector of length N. Otherwise fusing would change what another consumer sees. The speed effect on a CPU is small (0 to 4%), and I reported it as small. What fusion did buy was memory: 10 to 19% less peak on the program that runs. Later, on a GPU, the same fusion also bought nothing at the shapes that matter, for a reason that is the same in both places: the bytes it saves are not the limit.

## 4. Tiling: write the decision down, then act on it

The tiling pass does not emit a single loop. It picks a tile `[Tm, Tn, Tk]` per matmul and records it as an attribute. A later pass reads the attribute and builds the loops. Splitting the decision from the transformation made both testable: the choice is a pure function (shrink the largest side, in powers of two, until the staged slices fit a shared-memory budget and the accumulator fits a register budget), unit-tested with property checks (tiles cover the iteration space exactly; the budget is never exceeded), and the loop builder is checked on thirteen sizes, including tiles that do not divide the dimension.

Ragged edges are real. A tile that does not divide a dimension gives a smaller last tile, handled by masking, never by padding the tensors.

The tile heuristic was written for a GPU's shared memory. On a CPU it is wrong: the default tile is about 1.5× slower than 16×16×16 at 256³ and up, and LLVM needs 15 seconds to compile it against 0.1. The budget in the design is GPU shared memory, so on a CPU it is a mismatch, and the benchmark shows both tile sizes side by side instead of hiding it.

## 5. Loops, then vectors

`--forge-apply-tiling` uses upstream's tiling through `TilingInterface` to produce `scf.for` loops over tiles. One rule is not obvious: bias and ReLU come *after* the K loop. ReLU of a partial sum is wrong, and a test pins it. `--forge-vectorize` then turns each tile's matmul into a `vector.contract`, masked for partial tiles.

Past this point the work is upstream's: bufferization, the lowering to LLVM, the JIT. I wrote the passes up to there; for the CPU I did not write a code generator.

## 6. Check against PyTorch, and measure honestly

A harness runs four models through both front ends (PyTorch and ONNX), six compiler configurations and four inputs (random, zeros, large, all negative): 192 runs, each compared with PyTorch eager at `1e-4`. The harness is itself tested by feeding it wrong results, because a checker that cannot fail is not a checker.

Speed, single thread, Apple M5, a 512³ matmul:

| step | GFLOP/s |
|---|---:|
| untiled loops | 3.4 |
| tiled | 7.0 |
| vectorized, default tile | 31.4 |
| vectorized, 16×16×16 tiles | 48.7 |
| PyTorch | 1,590 |

Each step helps, in the order expected, 14× from first to last. And 3% of a tuned library is what a few vector loops are: no packing, no register blocking, no micro-kernel.

## What I would tell someone starting

1. **Question your benchmark first.** For a while the lowering never freed a buffer. My early results were measured on a program that leaked every intermediate on every call, which made vectorization at the default tile look 2.8× worse than at small tiles. It is 1.55×. I found it only because I was measuring memory for another reason.
2. **Make the decision a value, then act on it.** Tile sizes as attributes, the memory plan as offsets: each can be tested, printed and argued with without running anything.
3. **Write what the compiler does not do.** The README says: three operators, float32, static shapes, no attention, partial tiles compile slowly, the memory plan is not used by the CPU program. Every one of those was found by a test or a measurement, and writing them down is what makes the numbers trustworthy.

The code, the design notes and every benchmark are in the repository; start with `just demo`.
