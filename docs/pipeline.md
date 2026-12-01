# The forge pass pipeline

`forge-opt` runs four rewrites and analyses on `forge`-dialect IR, one function at a time. Each can be run alone, or all four through one named pipeline.

```bash
build/bin/forge-opt model.mlir --forge-pipeline
```

`model.mlir` is the importer's output (`func.func @main(...)` with `forge.*` ops). The importer is in `python/`; see its README.

## What runs, in this order

| step | pass | what it does | writes |
|---|---|---|---|
| 1 | `--forge-im2col` | rewrites each single-image `forge.conv2d` as `forge.im2col` (every sliding window laid out as a row), a matmul with the flattened weight, the bias add, and a layout change back to NCHW | the rewritten ops |
| 2 | `--forge-fuse` | turns `matmul` + `add` (+ `relu`) into one `forge.linear` when it is safe: the matmul result has no other user, and the bias is a vector of length N | the rewritten ops |
| 3 | `--forge-tile` | picks a tile `[Tm, Tn, Tk]` for every `forge.linear` and `forge.matmul` from a memory budget | `forge.tile`, `forge.tile_bytes` |
| 4 | `--forge-memory-plan` | finds each intermediate value's lifetime and gives it an offset in one shared arena | `forge.offset`, `forge.size` on ops; `forge.arena_size`, `forge.arena_alignment` on the function |

Convolutions are rewritten first, so that fusion, tiling and planning all see them as matmuls. Fusion goes next so that tiles and buffers are chosen for the fused ops, not for the three ops they replace. Planning goes last. It does not need the tiles, and it reports the arena size once everything else has settled.

`--forge-pipeline` gives exactly the same result as `--forge-im2col --forge-fuse --forge-tile --forge-memory-plan` one after another. A test checks that.

## After the pipeline

The pipeline stays inside the forge dialect. `--convert-forge-to-linalg` is the next step and leaves it: the result is `linalg`, `tensor` and `arith`, which LLVM's own passes can bufferize and run. See [lowering-design.md](lowering-design.md).

```bash
build/bin/forge-opt model.mlir --forge-pipeline --convert-forge-to-linalg
```

After that, `--forge-apply-tiling` turns each matmul's `forge.tile` into `scf.for` loops (see [tiling-design.md](tiling-design.md)):

```bash
build/bin/forge-opt model.mlir --forge-pipeline --convert-forge-to-linalg --forge-apply-tiling
```

And `--forge-vectorize` turns the ops of each tile into `vector` ops:

```bash
build/bin/forge-opt model.mlir --forge-pipeline --convert-forge-to-linalg --forge-apply-tiling --forge-vectorize
```

## Options

Options go after the pass name. **Several options are separated by spaces, not commas**, and the whole value is quoted:

```bash
build/bin/forge-opt model.mlir --forge-pipeline="alignment=1 stages=1"
```

| option | default | meaning |
|---|---|---|
| `alignment` | 64 | byte alignment of every buffer offset in the arena |
| `budget` | 49152 | bytes of staged input slices per tile (a GPU's shared memory per block) |
| `acc-budget` | 65536 | bytes of the fp32 accumulator tile (registers) |
| `stages` | 2 | input slices kept in flight (double buffering) |

The tile options are described in [tiling-design.md](tiling-design.md), the arena options in [memory-planner-design.md](memory-planner-design.md). The passes also take their own options when run alone (`--forge-tile=stages=1`, `--forge-memory-plan=alignment=1`).

## Example

A two-layer MLP, `Linear(10, 16) → ReLU → Linear(16, 4)` on a batch of 8, straight from the importer (`test/Forge/Inputs/two_layer.mlir`), run with `--forge-pipeline=alignment=1`:

```mlir
%4 = forge.transpose %0 {forge.offset = 0 : i64, forge.size = 640 : i64} : (tensor<16x10xf32>) -> tensor<10x16xf32>
%5 = forge.linear %arg0, %4, %1 {forge.offset = 640 : i64, forge.size = 512 : i64, forge.tile = array<i64: 8, 16, 16>, forge.tile_bytes = array<i64: 3072, 512>, relu} : (tensor<8x10xf32>, tensor<10x16xf32>, tensor<16xf32>) -> tensor<8x16xf32>
%6 = forge.transpose %2 {forge.offset = 0 : i64, forge.size = 256 : i64} : (tensor<4x16xf32>) -> tensor<16x4xf32>
%7 = forge.linear %5, %6, %3 {forge.offset = 256 : i64, forge.size = 128 : i64, forge.tile = array<i64: 8, 4, 16>, forge.tile_bytes = array<i64: 1536, 128>} : (tensor<8x16xf32>, tensor<16x4xf32>, tensor<4xf32>) -> tensor<8x4xf32>
```

and a remark on the function: `arena 1152 bytes (no reuse 1536, lower bound 1152)`.

Reading it: the six ops of the two layers became two `forge.linear` ops (the `relu` flag on the first replaces the separate relu). Each carries its tile and its place in the arena. The second transpose reuses the first one's space (offset 0), because the first is no longer alive by then. The planner reaches the lower bound: 1152 bytes against 1536 if every buffer had its own space.

## What the pipeline does not do

- **It emits no loops and no code.** The attributes are a plan. Turning `forge.tile` into loops, and `forge.offset` into addresses, is the lowering work in M5.
- **Static shapes only.** A dynamic dimension is an error in tiling and planning.
- **Weights are real but untouched.** The importer writes the model's actual values (see `python/README.md`), but none of these passes reads them: only shapes matter here. The weight transposes are still ops, and folding them away at compile time is not done yet.
- **Convolutions cost memory.** The im2col matrix holds every input pixel once per kernel position, so it is `KH x KW` times larger than the input (2304 bytes from 256 in the test network). The arena grows by that much. Tiling it so the matrix never exists in full is T79's job.
- **Only a batch of one is rewritten.** Putting the matmul's result back into NCHW for a batch of two or more needs a permute of a 3-D tensor, which the dialect does not have. Those convolutions stay as `forge.conv2d`, planned but neither fused nor tiled.
- **The weight is reshaped and transposed by ops.** The rewrite emits `forge.reshape` and `forge.transpose` on the weight, so a model with constant weights carries an extra copy. Folding both at compile time is the weight-prepacking pass not yet written.
- **Fusion is narrow.** Only `add(matmul(x, w), bias)` followed by an optional `relu`. The commuted add and other activations are not recognised.
- **No cost model.** Tile sizes come from a fixed heuristic, not from measuring anything.

## Where the tests are

`just check` runs everything: lint, the importer's pytest, the lit tests for each pass and for the pipeline (`test/Forge/`), and the standalone planner and tiling library tests (`standalone/memory_planner/`). The end-to-end pipeline test is `test/Forge/pipeline.mlir`; the importer output it runs on is checked against the real importer by `python/tests`.
