# Lowering forge to linalg (T32)

`forge-opt --convert-forge-to-linalg` rewrites every op of the `forge` dialect into `linalg`, `tensor` and `arith` ops. After it, no forge op is left and the module is ordinary upstream MLIR that the standard passes can bufferize, tile, vectorize and lower to LLVM.

```bash
build/bin/forge-opt model.mlir --forge-pipeline --convert-forge-to-linalg
```

It is a separate step from `--forge-pipeline`, not part of it: the pipeline rewrites forge IR into better forge IR, and this pass leaves the dialect.

## How

It is a dialect conversion: a `ConversionTarget` that makes the whole forge dialect illegal and `linalg`, `tensor`, `arith` and `func` legal, with one pattern per op, applied by `applyFullConversion`. A forge op that no pattern can lower is an error (`failed to legalize operation`), never left behind.

Everything stays on **tensors**, as values. Turning them into buffers is bufferization, which is done by upstream passes (T33, below).

## What each op becomes

| forge | becomes |
|---|---|
| `const` | `arith.constant` with the same attribute (a splat, written-out values or a `dense_resource`) |
| `matmul` | a tensor of zeros (`tensor.empty`, `linalg.fill`) and `linalg.matmul` accumulating onto it. A leading batch dimension is folded into the rows with `tensor.reshape` and unfolded after |
| `add` | `linalg.generic` with `arith.addf`. Each operand has its own indexing map, so a bias vector (`(d0, d1) -> (d1)`) or a dimension of size 1 (`(d0, d1) -> (d0, 0)`) broadcasts without a copy |
| `relu` | `linalg.generic` with `arith.maximumf(x, 0)`. `maximumf`, not `maxnumf`, so a NaN stays a NaN as in PyTorch |
| `transpose` | `linalg.transpose` with permutation `[1, 0]` |
| `reshape` | `tensor.reshape` with the new shape as a constant tensor |
| `linear` | `linalg.broadcast` of the bias to every row, then `linalg.matmul` **accumulating onto it** (so no separate add), then the relu generic if the op has the `relu` flag |
| `conv2d` | `tensor.pad` with zeros if there is padding, then `linalg.conv_2d_nchw_fchw` with the strides, accumulating onto the bias broadcast to every pixel of its channel (dimensions 0, 2, 3), or onto zeros without a bias. Any batch size works |
| `im2col` | a `linalg.generic` with no inputs that, for each (row, column) of the result, splits the row into (n, oh, ow) and the column into (c, kh, kw) with `linalg.index` and integer arithmetic, and reads the padded input with `tensor.extract` |

`linalg` has no im2col op, which is why that one is a generic. The convolutions that survive the pipeline (a batch of two or more) lower through `linalg.conv_2d_nchw_fchw`; the ones the pipeline rewrote have become matmuls.

## What carries over, and what does not

- **`forge.tile` and `forge.tile_bytes`** move onto the `linalg.matmul` or `linalg.conv_2d_nchw_fchw` that does the work. They are the plan T63 turns into loops.
- **`forge.offset`, `forge.size`, `forge.arena_size`, `forge.arena_alignment`** are dropped with the ops that carried them (the function keeps its own attributes as inert ones). The memory plan is advice until buffers exist, and bufferization does its own allocation.

## Limits

- **Float element types only.** The arithmetic is `addf` and `maximumf`. An integer `forge.add` or `forge.relu` is reported as unlowerable.
- **Static shapes**, as everywhere in the project.
- **Tensors only.** No buffers, no loops, no parallelism, no vectorization yet.
- **Large constants** stay `dense_resource`. How they become memory is up to bufferization; it works today (the numeric tests below use them).

## How it is checked

1. **lit** (`test/Forge/lower_to_linalg.mlir`) pins the structure of each op's lowering: which ops, which maps, which attributes.
2. **Execution** (`python/tests/test_lowering.py`). The lowered module is bufferized, lowered to LLVM and run on the CPU with `mlir-runner` (`forge_importer/execute.py`), and the result is compared with PyTorch for the same models as the pass tests: an MLP, convolutions with padding, strides, a rectangular kernel and a 1 x 1 kernel, with and without a bias, and a batch of two. Each is run both straight from the importer and after `--forge-pipeline`.

The second layer is not optional. The lowering of `im2col` is index arithmetic, and a wrong column order or stride still produces valid IR of the right shape: lit cannot see it, and only running the code does.

## Running it (T33)

Everything after the lowering is upstream, so the last step is only a list of passes (`LOWER_TO_LLVM` in `forge_importer/execute.py`):

1. `--one-shot-bufferize=bufferize-function-boundaries`: tensors become buffers. Function arguments and results too, so `@main` takes and returns memrefs.
2. `--lower-vector-mask`, then `--buffer-deallocation-pipeline` and `--convert-bufferization-to-memref`: **free what step 1 allocated.** Without them every call leaks all its intermediates (T36 found that the CPU path had been doing exactly that). The order is forced, as far as it was tried: before the masks are lowered, the pass's canonicalizer breaks `vector.mask` regions ("expects only one operation to mask"); after `--convert-linalg-to-loops` it reports "ops with unknown memory side effects are not supported", and after the loops become branches "only structured control-flow loops are supported". It frees at the end of the function, not at each buffer's last use, so the peak of the program is the sum of everything it allocated, which is the "no reuse" number of the memory plan (`docs/writeup.md`).
3. The rest of the vector ops go next, in this order: `--lower-vector-multi-reduction`, `--convert-vector-to-scf=full-unroll=true`, `--convert-vector-to-llvm=vector-contract-lowering=outerproduct`. Masks and multi-reductions left over make the LLVM conversion fail.
4. `--convert-linalg-to-loops` (for the ops that were not tiled), then scf to cf, `--expand-strided-metadata`, `--lower-affine`, and the dialect conversions to LLVM (arith, ub, cf, func, memref).

`mlir-runner` JIT-compiles the result. It has no way to pass an input, so the runner (`execute`) wraps the module with a driver `@main` that holds the input as a `dense_resource`, calls the model (renamed `@forge_main`), and prints each result with `printMemrefF32`. The resource goes into the same trailer as the weights (created if the model has none).

`forge-run` (see `python/README.md`) is this chain behind one command, with `--opt-level` choosing how much of `forge-opt` runs first. What it does not do: time anything (the JIT start-up and the printing dominate, T66 measures the kernel itself), run several inputs, or print more than seven digits.
