# Tiling pass: design note (T28)

**Status: implemented.** Designed and agreed on 2026-12-01; built as T28 and T29 (the tile algorithm and the `--forge-tile` pass), T63 (loops: `--forge-apply-tiling`) and T64 (vectors: `--forge-vectorize`); see "Applying the tile" and "Vectorizing the tile" below. The tile sizes feed the Triton generator `forge-triton` too ([triton-codegen.md](triton-codegen.md), T47). The first draft of this note was checked against how GPU matmul kernels are really tiled, and decisions D2, D3 and D4 were revised because of that (see "What changed after the real-world check"). The text below is the design as agreed; the worked examples are reproduced by unit tests (T29).

## What problem this solves

A matrix product `[M, K] x [K, N]` is too big to compute in one piece on a GPU. A kernel cuts the output into **tiles**. One thread block computes one `Tm x Tn` output tile, walking along K in steps of `Tk`: each step loads a `Tm x Tk` slice of the input and a `Tk x Tn` slice of the weight into fast on-chip memory, and adds their product into an accumulator.

This pass picks `[Tm, Tn, Tk]` for each `forge.linear` and `forge.matmul`, given the limits of the on-chip memory, and records the choice as an attribute. It does **not** emit loops or change the computation. A later lowering reads the attribute. For a Triton kernel the three numbers are `BLOCK_M`, `BLOCK_N` and `BLOCK_K`.

```
forge.linear %x, %w, %b {forge.tile = array<i64: 64, 128, 32>, ...} : ...
```

This is the same structure real compilers use: IREE keeps tile sizes in a `lowering_config` attribute on the op, chosen per target by a heuristic that autotuning can later override. What is not realistic is the quality of the heuristic: it is a starting point, not a tuned choice (see non-goals).

## The iteration space (decision D1)

| axis | meaning | size |
|---|---|---|
| M | rows of the output | product of all but the last input dimension (leading batch dimensions are folded in) |
| N | columns of the output | last dimension of the weight |
| K | the summed-over dimension | last input dimension = first weight dimension |

**D1: tile `forge.linear` and `forge.matmul` only.** `forge.add`, `forge.relu` and `forge.transpose` get no tile. A `[4, 8, 10]` input is tiled as 32 rows.

## What the budget measures (decision D2, revised)

On a GPU the two big costs live in different memories, so there are two limits:

- **Staged slices live in shared memory.** A kernel normally double-buffers: while one K step is being computed, the next one is being loaded. With `stages` buffers in flight, the shared-memory footprint is

  ```
  staged_bytes = stages * bytes_per_element * (Tm*Tk + Tk*Tn)
  ```

  limited by `budget`, default **49152** (48 KiB, the default shared memory per block on NVIDIA GPUs). `stages` defaults to **2**.
- **The accumulator lives in registers.** It is kept in fp32 even when the inputs are f16, and it stays for the whole K walk:

  ```
  acc_bytes = 4 * Tm * Tn
  ```

  limited by `acc_budget`, default **65536** (64 KiB, a 128 x 128 fp32 tile).

The bias is added once at the end and is not staged, so it is not counted. The same formula therefore applies to `forge.linear` and `forge.matmul`.

**D2: a tile is valid when `staged_bytes <= budget` and `acc_bytes <= acc_budget`.** All three limits are pass options (`--forge-tile="budget=... acc-budget=... stages=..."`). They are plain numbers, not a hardware model. The memory planner's arena is a different resource (whole-program buffers in main memory), and the two passes do not interact.

## Choosing the tile (decision D3, revised)

**D3: shrink from the whole problem, in a fixed order, using powers of two.** Inputs: M, N, K, the element size, and the config (`budget`, `acc_budget`, `stages`, plus two constants: `kstep = 32`, `min_tile = 16`).

Let `np2(x)` be the smallest power of two `>= x`. The floor of an axis is `min(min_tile, np2(dim))`.

1. Start with `Tm = np2(M)`, `Tn = np2(N)`, `Tk = np2(K)`. If the tile is valid, stop: the whole problem is one tile.
2. Otherwise set `Tk = min(np2(K), kstep)`: the output tile stays as big as possible and K is streamed.
3. While the tile is not valid:
   - halve the larger of `Tm` and `Tn` (ties go to M), as long as it is above its floor; if the larger one is at its floor, halve the other one if that is above its floor;
   - otherwise, if `Tk` is above its floor, halve `Tk`;
   - otherwise fail (D6).

Tiles are **powers of two** because Triton requires block sizes to be powers of two, and because tensor-core instructions work in units of 16. They can be bigger than the dimension: `K = 10` gives `Tk = 16`, and the extra six positions are masked off. This rules out tile sizes like 48 or 100, which a real kernel could not use.

Why this order: M and N shrink first because the output tile is the largest term, and splitting K means carrying partial sums. Why not search for the best tile: that needs a cost model, and there is none (non-goals). The rule is deterministic, and monotone in each budget: a looser budget never gives a smaller output tile.

## Ragged edges (decision D4)

**D4: tiles need not divide the dimensions.** The grid has `ceil(dim / T)` tiles along each axis. The last tile has `dim - (count - 1) * T` valid positions, and the rest are masked. This rules out padding the tensors. The invariant that matters (T29) is that the valid positions of all tiles cover the iteration space **exactly**: no gaps, no overlaps, nothing outside it.

## What a tile means when K is split (decision D5)

**D5: when `Tk < K`, partial sums accumulate in the output tile, and the bias and the `relu` flag of a `forge.linear` are applied once, after the last K step.** Applying relu to a partial sum would give a wrong answer. This is the contract any lowering of the attribute must follow. The pass itself changes nothing about the op's meaning.

## Failure (decision D6)

**D6: if even the smallest tile (every axis at its floor) is invalid, the pass fails** with an error on the op that names the smallest tile and what it needs, for example `no tile fits: the smallest tile [16, 16, 16] needs 4096 bytes of staged memory (budget 100) and 1024 bytes of accumulator (limit 65536)`. It never silently emits a tile that does not fit.

## Where the code lives (decision D7)

**D7: the tile-size algorithm goes in the standalone library, next to the planner, not in the MLIR pass.** A pure function takes the three sizes, the element size and the config, and returns a tile or an error. It is unit-tested and property-tested like the planner, with no MLIR in the way. The MLIR pass reads shapes from the op, calls the function, and writes the attributes. This avoids a second copy of the logic inside the compiler, the same arrangement T21 used for liveness. The directory is still called `memory_planner`: a tile is a memory-budget decision, and moving files for one header and one source is not worth it.

## Attributes the pass writes

On each `forge.linear` and `forge.matmul`:

| attribute | type | meaning |
|---|---|---|
| `forge.tile` | `array<i64: Tm, Tn, Tk>` | the chosen tile |
| `forge.tile_bytes` | `array<i64: staged, acc>` | `staged_bytes` and `acc_bytes` of the tile |

## Worked examples

All use `stages = 2`, `kstep = 32`, `min_tile = 16`, and the default budgets unless stated. These numbers come from a throwaway script, not from the future implementation. T28 must reproduce them in unit tests.

| case | M, N, K | element | budgets | tile `[Tm, Tn, Tk]` | staged / acc bytes | grid |
|---|---|---|---|---|---|---|
| fits whole | 8, 32, 10 | f32 | default | `[8, 32, 16]` | 5120 / 1024 | 1 x 1 x 1 |
| big square | 1024, 1024, 1024 | f32 | default | `[64, 128, 32]` | 49152 / 32768 | 16 x 8 x 32 |
| big square, half precision | 1024, 1024, 1024 | f16 | default | `[128, 128, 32]` | 32768 / 65536 | 8 x 8 x 32 |
| skinny (one row) | 1, 4096, 4096 | f32 | default | `[1, 128, 32]` | 33024 / 512 | 1 x 32 x 128 |
| ragged | 100, 70, 50 | f32 | staged 8192, acc 4096 | `[16, 16, 32]` | 8192 / 1024 | 7 x 5 x 2 |
| K must shrink | 100, 70, 50 | f32 | staged 4096, acc 4096 | `[16, 16, 16]` | 4096 / 1024 | 7 x 5 x 4 |
| too small | 64, 64, 64 | f32 | staged 100 | error, smallest tile needs 4096 staged | | |

The `f16` row is the 128 x 128 x 32 tile that CUTLASS and Triton use by default for half-precision GEMMs, which is a useful sanity check on the model.

Trace for the big f32 square, tile after each step: `(1024, 1024, 1024)` is too big, `(1024, 1024, 32)`, then halve the larger of M and N repeatedly: `(512, 1024, 32)`, `(512, 512, 32)`, `(256, 512, 32)`, `(256, 256, 32)`, `(128, 256, 32)`, `(128, 128, 32)` which is still over the staged budget, then `(64, 128, 32)` which fits.

For the ragged case the grid is 7 x 5 x 2, and the last tile along each axis has valid extents 4, 6 and 18 (100 = 6 x 16 + 4, 70 = 4 x 16 + 6, 50 = 32 + 18).

## Invariants (what the tests check)

Each becomes a check in T29, run on the worked examples and on random shapes and budgets.

- **T1, coverage.** Along each axis the valid extents of the tiles add up to exactly the dimension and the tiles are disjoint. Equivalently, the summed valid volumes of all tiles equal `M * N * K`.
- **T2, budget.** The staged bytes are at most `budget`, and the accumulator bytes are at most `acc_budget`.
- **T3, powers of two.** Every `T` is a power of two.
- **T4, bounds.** Every `T` is at least its axis floor and at most `np2(dim)`.
- **T5, whole problem.** If the tile `[np2(M), np2(N), np2(K)]` is valid, it is the result.
- **T6, monotone.** A larger `budget` or `acc_budget` never gives a smaller output tile (`Tm * Tn`).
- **T7, determinism.** The same inputs give the same tile on every run.
- **T8, failure is exact.** The function fails exactly when the smallest tile is invalid, and the numbers in the message are that tile's.

## Edge cases to cover

- A dimension below `min_tile`, including 1 (the floor is `np2(dim)`).
- `K = 1`, `M = 1` and `N = 1`.
- A leading batch dimension folded into M.
- A budget exactly equal to a tile's staged bytes, and one byte less.
- Element sizes other than 4 (f16 is 2).
- `stages = 1`, and a non-positive `stages`, `budget` or `acc_budget` (an option error, not a tile).
- A matmul with no bias gets the same tile as a linear of the same shape.

## What changed after the real-world check

The first draft counted all of `Tm*Tk + Tk*Tn + Tn + Tm*Tn` against one budget and allowed any multiple of 16 as a tile size. Compared with how real GPU kernels are tiled, that had three problems, now fixed:

1. **The accumulator is not in shared memory.** It lives in registers. One shared budget would have shrunk the tiles for the wrong reason. Now there are two limits (D2).
2. **Double buffering was missing.** Real kernels keep `stages` copies of the staged slices in flight, so the shared-memory footprint is `stages` times larger (D2).
3. **Tile sizes like 48 are not legal in Triton.** Block sizes must be powers of two (D3, D4).

This is from knowledge of Triton, CUTLASS and IREE, not measured on this machine. The defaults are common, not tuned.

## Non-goals (deliberately out of scope)

- **Loop emission or codegen.** The pass only records sizes. (Triton source from these sizes is the separate tool `forge-triton`, T47: [triton-codegen.md](triton-codegen.md).)
- **A cost model, autotuning, or a search for the best tile.** The heuristic is fixed. It does not account for tensor-core instruction shapes, warp layout, bank conflicts, occupancy or L2 reuse. Real speed needs an autotuner on top.
- **A hardware model.** The limits are three numbers.
- **Multi-level tiling** (registers, then shared memory, then L2).
- **Padding.** Masked edge tiles are used instead (D4).
- **Interaction with the memory planner's arena.** Separate resources (D2).
- **Dynamic shapes.** Sizes must be static.
- **Tiling ops other than matmul and linear.**

## Mapping to later tasks

| Task | Piece |
|---|---|
| T28 | the tile-size function and its unit tests in the standalone library, then the `--forge-tile` pass that reads shapes and writes the attributes |
| T29 | the invariants T1 to T8 as checks, run on random shapes and budgets, plus lit tests on fused and unfused importer output |

## Open questions

- Are `kstep = 32` and `min_tile = 16` the right constants? They are common, not measured.
- Per-op overrides (an attribute on the op that fixes the tile)? Not in v1.
- Pass order: tile after `--forge-fuse`, so a fused op is tiled once.

## Applying the tile (T63)

`--forge-tile` only writes the numbers. `--forge-apply-tiling` turns them into loops, on the linalg IR that `--convert-forge-to-linalg` produces (the lowering carries `forge.tile` onto each `linalg.matmul`):

```bash
build/bin/forge-opt model.mlir --forge-pipeline --convert-forge-to-linalg --forge-apply-tiling
```

It uses upstream's tiling through `TilingInterface` (`scf::tileConsumerAndFuseProducersUsingSCF` and `scf::tileUsingSCF`) and produces `scf.for` loops over tensors. For each matmul with a tile `[Tm, Tn, Tk]`:

1. **M and N loops** go around the whole epilogue: the matmul, the bias it accumulates onto and the relu after it (a linear). They are tiled by the *last* op of that chain and the earlier ones are fused in.
2. **A K loop** goes around the matmul alone, inside. The matmul accumulates onto the bias, so splitting K is exact, and the relu comes after the K loop: it sees each finished tile, never a partial sum. This is the contract of decision D5 above, now in code.
3. **A tile as big as its dimension gets no loop** (`40` rows in tiles of `64` is one tile). A tile that does not divide the dimension gives a last partial tile, with dynamic slice sizes (`tensor<?x16xf32>`) from an `affine.min`.
4. **The attribute is consumed** (`forge.tile` and `forge.tile_bytes` are removed), so a second run does nothing.

Producers of the matmul's *inputs* are not fused into the loops: the transposed weight and the im2col matrix are computed once, before them. Fused, the weight would be transposed again for every tile of rows. (Fusing im2col on purpose, so the matrix never exists in full, is T79.)

**How the loops are checked.** `test/Forge/tiling_loops.mlir` pins, for thirteen sizes and tiles, which loops exist (one per dimension the tile does not cover, nested M, N, K, each from 0 to the dimension in steps of the tile) and which remainder maps `(d0) -> (-d0 + dimension, tile)` exist (exactly when the tile does not divide the dimension). `python/tests/test_tiling_coverage.py` is the invariant of T29 applied to the emitted IR: it reads the loops and maps back out of the text for 60 random sizes and tiles, replays them, and requires the tiles to be disjoint, in order, and to add up to the whole dimension. `test/Forge/importer_tiling.mlir` does the same on real importer output (a 40 x 40 MLP whose layers leave remainders in different dimensions).

The bias the matmul accumulates onto is copied per tile, inside the loops, from a slice of the bias vector: the full M x N bias tensor is never built, and every tile starts from a tensor of its own (which bufferization needs to write a tile in place).

**Limits.** Only `linalg.matmul` is tiled; a convolution that the pipeline left as `forge.conv2d` (a batch of two or more) has no tile and no loops. There is no interchange and there are no parallel (`scf.forall`) loops.

## Vectorizing the tile (T64)

`--forge-apply-tiling` also tells each op of the tile how big its vectors are (`forge.vector_sizes`: the tile, clamped to the size of the problem), and `--forge-vectorize` turns those ops into `vector` ops with upstream's linalg vectorizer:

```bash
build/bin/forge-opt model.mlir --forge-pipeline --convert-forge-to-linalg --forge-apply-tiling --forge-vectorize
```

- **The matmul** becomes `vector.transfer_read`s of the two input tiles and the accumulator, one `vector.contract` (`vector<16x16xf32>` times `vector<16x16xf32>`) and a `vector.transfer_write`. The vectorizer first emits the contraction over broadcast 3-D vectors; the pass then runs upstream's transfer-permutation and reduction-to-contract patterns, which fold the broadcasts into the contract's indexing maps and leave the contraction of two matrices.
- **The relu and the bias copy** become `arith.maximumf` and a broadcast on `vector<16x16xf32>`.
- **A partial last tile** has dynamic slice sizes, so its transfers and its contraction are wrapped in `vector.mask` with a `vector.create_mask`: the vector has the size of the full tile and the mask says how much is real.
- **Not vectorized:** an op with no hint (a matmul that was never tiled, the im2col gather, the weight transpose). They stay linalg and become scalar loops.

To run it, `python/src/forge_importer/execute.py` lowers vector code to LLVM in this order: `--lower-vector-mask`, `--lower-vector-multi-reduction`, `--convert-vector-to-scf=full-unroll=true`, `--convert-vector-to-llvm=vector-contract-lowering=outerproduct`. Without the first, the masks are left in the IR and LLVM cannot take them.

**Limits.**
- A tiling with a partial tile makes *every* slice of that matmul dynamic, so all its tiles take the masked path, not only the last one. Peeling the loops so the full tiles are static and unmasked would remove that; it is not done.
- The masked matmul still contracts over broadcast 3-D vectors (`vector<16x16x16xf32>`): the permutation patterns do not see through `vector.mask`. It is correct, and it is the slow case: lowering a model with such tiles takes seconds, and without the contract rewriting at all it did not finish in minutes for a 16 x 16 x 40 tile.
- **How slow, measured (T34).** A vector op spans the whole tile, so the size of the generated code grows with the tile's volume. A 40 x 48 x 20 two-layer MLP on a batch of 40, vectorized at the default budget (tiles 64 x 32 x 64, with partial tiles in N), produces 145,000 lines of LLVM IR, and `mlir-runner` needs 18 s to JIT it (`mlir-opt` 4 s). The same problem with the 4096-byte budget (16 x 16 x 16 tiles) takes a second. None of the lowering variants tried helps (`full-unroll=false`, `vector-contract-lowering=dot` or `parallelarith`: 21 to 23 s), because the size is in the vector shapes, not in how they are lowered. Peeling (full tiles static and unmasked) or a second tiling level for the vector sizes would fix it, and neither is done. The correctness harness (`forge-verify`) keeps its models small for this reason, and `forge-run` at its default level `vectorize` is slow on a model of this size: use `--budget` for a smaller tile, or `--opt-level tile`.
- Vector sizes are the tile sizes, which `--forge-tile` always chooses as powers of two; there is no scalable vector support.

