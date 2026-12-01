# Simulated NPU: design note (T67)

**Status: design, with the dialect (T68), the SRAM planning pass (T69), the lowering from `forge` (T70), double buffering (T71), the C++ simulator (T72), the benchmark (T73), convolution (T79) the int8 ops and weight-quantizing pass (T80) the int8 matrix unit (T81) and the int8 comparison (T82) implemented; M10's exit criterion is met (see the end of "T82: what was built"); see "T68" to "T82: what was built" at the end, and [npu-int8.md](npu-int8.md) for T82's measurements, and [npu-benchmark.md](npu-benchmark.md) for the measurements. Nothing else is.** T79 to T82 add convolution and INT8. [`python/tests/npu_reference.py`](../python/tests/npu_reference.py) is the cost model of this note as running code: every number below is printed by it, and `python/tests/test_npu_design.py` fails if a number here and the code disagree.

**The machine is invented.** There is no chip behind it and nothing here was measured on one. The numbers are chosen so that the interesting thing happens: with 3 MiB of SRAM you can pick tiles on both sides of the point where a matmul stops waiting for memory and starts waiting for the multipliers (see "The roofline"). A cycle count from this simulator says what the *model* does, which is useful for comparing compiler choices and wrong as a prediction of any real device.

## What problem this solves

The CPU path of M5 ends at a loop nest that the host runs. An accelerator differs in who moves the data. The CPU has caches that decide what stays near the core. An NPU has a **scratchpad**: a small fast memory with no cache logic, and the *compiler* decides what is in it. It also has a **DMA engine** that copies between the big slow memory (DDR) and the scratchpad while the arithmetic units are busy with something else. A compiler for it has three jobs the CPU path did not have:

1. cut every op into tiles that fit the scratchpad (the tile function of [tiling-design.md](tiling-design.md) already does this; it needs new limits);
2. place every tile buffer at a fixed address (the memory planner of [memory-planner-design.md](memory-planner-design.md) already does this; it needs a capacity);
3. schedule the copies so the multipliers do not wait for them (new: double buffering, T71).

This note fixes the machine those three are aimed at, the cost of every operation on it, and what the first version leaves out.

## The machine (decision D1)

```
              +------------------------- NPU ---------------------------+
   DDR        |                                                         |
 (unbounded)  |   DMA  <------------->  SRAM 3 MiB  <------>  MXU       |
  f32 tensors |  1 channel              flat, 64-byte          32 x 32  |
              |  32 B/cycle             aligned, no cache      MACs     |
              |                              ^                          |
              |                              +--------------->  VPU     |
              |                                               64 lanes  |
              +---------------------------------------------------------+
```

**D1: one DMA channel, one matrix unit (MXU), one vector unit (VPU), one SRAM, one core, 1 GHz.** At 1 GHz a cycle is a nanosecond, so bytes per cycle are GB/s. DDR is only a source and sink of bytes: unbounded, no banks, no refresh, no contention. Instruction fetch and control are free: an op costs what its engine takes, nothing for being issued.

| quantity | value | where it comes from |
|---|---|---|
| SRAM | 3 MiB = 3,145,728 bytes | the task; every buffer is 64-byte aligned |
| DMA bandwidth | 32 bytes per cycle (a 64-byte burst takes 2 cycles) | assumed |
| DMA latency | 100 cycles per transfer | assumed |
| MXU | 32 x 32 MACs, one k step per cycle: 1,024 MACs = **2,048 FLOP per cycle** | assumed |
| MXU drain | 32 cycles after the last k step of an op | assumed (one row of C leaves per cycle) |
| VPU | 64 lanes, one element per lane per cycle, 8 cycles of latency | assumed |
| element | f32, 4 bytes (v1) | INT8 comes at T80 to T82 |

**The ridge.** 2,048 FLOP/cycle against 32 bytes/cycle: a program that does fewer than **64 FLOP per byte of DDR traffic** cannot keep the MXU busy, whatever the schedule. That number is the point of the whole design.

## Time and hazards (decision D2)

**D2: the three engines run their ops in program order, each engine on its own. An op starts when its engine is free and every earlier op that conflicts with it has finished.** Two ops conflict when they touch a common byte (of SRAM or of DDR) and at least one of them writes it: read after write, write after read, write after write. That is a scoreboard, kept by the hardware.

The consequence that matters: **the schedule can change how long a program takes, never what it computes.** The compiler cannot create a race by ordering ops badly, because the hardware makes the later op wait. Double buffering (T71) is then not a synchronisation scheme but a choice of *addresses* and of *order*: a DMA that loads the next slice into a different buffer has no conflict with the matmul still reading the current one, so it starts at once; one that loads into the same buffer waits. The planner picks the addresses from the order of the program, which is why order matters (see "T69: what was built").

The alternative was explicit events (the compiler emits `wait` and `signal`). Real NPUs often do that, and it gives the compiler more control. It also gives it a way to produce a wrong program, and for a learning project whose first goal is "the simulator matches PyTorch" the safe machine is the better first one. Events are listed under "What v1 rules out".

## The operations and what they cost (decision D3)

| op | engine | cycles |
|---|---|---|
| `dma.load`, `dma.store` of `rows` rows of `row_bytes` bytes | DMA | `100 + rows * ceil(row_bytes / 64) * 2` |
| `matmul_tile` C[m,n] (+)= A[m,k] B[k,n] | MXU | `ceil(m/32) * ceil(n/32) * k + 32` |
| `eltwise` over `e` elements (bias add, relu) | VPU | `8 + ceil(e / 64)` |

**DMA.** A transfer is two-dimensional: `rows` rows, each `row_bytes` long, a fixed stride apart in DDR and packed in SRAM. A contiguous block is one row. DDR is read in 64-byte bursts, so a short row still pays for a whole burst. Examples (checked by the tests):

- a 64 x 64 f32 tile out of a larger matrix is 64 rows of 256 bytes: `100 + 64 * 4 * 2 = 612` cycles. The same 16,384 bytes contiguous is one row: `100 + 256 * 2 = 612`. Same cost, because 256 is a multiple of 64.
- the same 4,096 values read **as a column of a transposed matrix** are 4,096 rows of 4 bytes: `100 + 4096 * 1 * 2 = 8,292` cycles, 13.5x as much. The model prices a strided gather at its true cost, which is why a weight that arrives transposed must be transposed *before* the program runs (see "What v1 rules out").

**MXU.** The array holds a 32 x 32 block of C and consumes one k step per cycle, so a block of C takes `k` cycles. An op with `m` or `n` not a multiple of 32 does the whole blocks anyway (the array pads); the 32-cycle drain is paid once per op, not per block. Examples:

- 64 x 64 x 64: `2 * 2 * 64 + 32 = 288` cycles, all useful.
- 16 x 16 x 16: `1 * 1 * 16 + 32 = 48` cycles, of which the array is 25% useful (4,096 multiply-adds of the 16,384 it did).

This is why the tile function's smallest tile has to be 32 on this machine (a tile of 16 leaves three quarters of the array idle), and why a tiny dimension (a layer with 10 outputs) costs as if it were 32.

`accumulate` (adding to the C already in SRAM instead of overwriting it) costs nothing extra: the partial result is read while the first k steps run.

**VPU.** `eltwise` works in place on a contiguous SRAM range. A 64 x 64 ReLU is `8 + 4096 / 64 = 72` cycles. v1 has no fused epilogue: bias and ReLU are separate VPU ops after the last matmul of a tile.

## The counters (decision D4)

Per instruction and summed per `forge` op, the simulator reports: **cycles** (start and end, and the total), **busy cycles per engine**, **DMA bytes** (the bytes the program asked for) and **burst bytes** (what the bus carried, in whole 64-byte bursts), **MACs** (useful and padded), and the **SRAM high-water mark**. `cycles` is the time at which the last op ends.

`MXU utilisation = useful MACs / (total cycles * 1,024)`: how much of the whole run the multipliers did useful work. It is what the roofline write-up (T73) is about.

## Tiling and the SRAM (decision D5)

**D5: reuse `choose_tile` unchanged, with the limits of this machine.** `TileConfig{budget = 1 MiB, acc_budget = 1 MiB, stages = 2, kstep = 32, min_tile = 32}`. The two slices (A and B) of a K step are kept in two copies, the C tile in two copies, and `budget + 2 * acc_budget = 3 MiB` exactly:

```
staged_bytes + 2 * acc_bytes  <=  1 MiB + 2 * 1 MiB  =  SRAM
```

so **any tile the function returns fits when A, B and C are all double buffered**, with nothing to check at run time. (A C tile is held twice so that the store of one output tile overlaps the matmuls of the next.) `tile_test.cpp` checks the sum on 2,000 random shapes and pins the tiles quoted here:

| `[M, N, K]` | tile `[Tm, Tn, Tk]` | staged bytes | accumulator bytes |
|---|---|---:|---:|
| 64, 64, 64 | 64, 64, 64 | 65,536 | 16,384 |
| 256, 256, 256 | 256, 256, 256 | 1,048,576 | 262,144 |
| 512, 512, 512 | 512, 512, 32 | 262,144 | 1,048,576 |
| 4096, 4096, 4096 | 512, 512, 32 | 262,144 | 1,048,576 |
| 100, 10, 784 | 128, 16, 32 | 36,864 | 8,192 |
| 256, 1000, 512 | 256, 1024, 32 | 327,680 | 1,048,576 |

Two things T70 has to do that the pass cannot do yet: `min_tile` is not an option of `--forge-tile` (it is fixed at 16), so it needs one; and a tile the function picks can be larger than the dimension (1024 for N = 1000), which `split_axis` already clips to the real extent.

The loop is **output-stationary**: for each `Tm x Tn` tile of C, walk K in steps of `Tk`, then store C. Every row panel of A is read once per column tile of C and every column panel of B once per row tile of C, so

```
DDR bytes = 4 * (M*K * ceil(N/Tn)  +  K*N * ceil(M/Tm)  +  M*N)
```

The tests check this formula against the bytes the generated programs actually move. Other loop orders (keeping a weight tile in SRAM across many output tiles) are a compiler choice, not a property of the machine, and v1 does not make it.

**SRAM planning (T69)** is `plan_greedy` over the buffers of one layer's program with `alignment = 64`; its `peak` must be at most 3,145,728, and the planner's lower bound is the number to compare it with. Buffers of different tiles that are never live together share bytes, which is what the CPU path's memory plan already does.

## A worked example, by hand

`[64, 128] x [128, 64]`, tile `64 x 64 x 64`, so two K steps. SRAM buffers of 16,384 bytes each. Every transfer is 612 cycles and every matmul `2 * 2 * 64 + 32 = 288`.

**One buffer** for A and for B (the second load must wait for the matmul that reads the first):

| op | engine | start | end |
|---|---|---:|---:|
| load A[0,0,0] | dma | 0 | 612 |
| load B[0,0,0] | dma | 612 | 1224 |
| mm[0,0,0] | mxu | 1224 | 1512 |
| load A[0,0,64] | dma | 1512 | 2124 |
| load B[0,0,64] | dma | 2124 | 2736 |
| mm[0,0,64] | mxu | 2736 | 3024 |
| store C[0,0] | dma | 3024 | 3636 |
| total | | | 3636 |

**Two buffers** (the second pair of loads goes to different addresses, so it starts as soon as the DMA engine is free, while the first matmul runs):

| op | engine | start | end |
|---|---|---:|---:|
| load A[0,0,0] | dma | 0 | 612 |
| load B[0,0,0] | dma | 612 | 1224 |
| mm[0,0,0] | mxu | 1224 | 1512 |
| load A[0,0,64] | dma | 1224 | 1836 |
| load B[0,0,64] | dma | 1836 | 2448 |
| mm[0,0,64] | mxu | 2448 | 2736 |
| store C[0,0] | dma | 2736 | 3348 |
| total | | | 3348 |

The difference is 288 cycles, exactly one matmul: it was hidden behind the loads. Almost nothing else could be, because this program is dominated by the DMA (five transfers of 612 cycles, one engine) and has only 576 cycles of arithmetic. The multipliers are needed for 64 x 64 x 128 = 524,288 multiply-adds, which at 1,024 per cycle is 512 of those 3,348 cycles: 15%.

## The roofline: `512 x 512 x 512`

262,144 x 512 = 134,217,728 multiply-adds = 268,435,456 FLOP. At 2,048 FLOP per cycle that is **131,072 cycles** if the MXU never waits. The DMA lower bound is the DDR bytes over 32 per cycle. One row per tile choice, A and B and C double buffered unless the column says otherwise:

| tile | SRAM MiB | DDR MiB | FLOP/byte | MXU bound | DMA bound | 1 buffer | 2 buffers | MXU use |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 x 64 x 64 | 0.09 | 17.00 | 15.1 | 131072 | 557056 | 813312 | 684288 | 19.2% |
| 128 x 128 x 128 | 0.38 | 9.00 | 28.4 | 131072 | 294912 | 442432 | 342592 | 38.3% |
| 256 x 256 x 256 | 1.50 | 5.00 | 51.2 | 131072 | 163840 | 297168 | 231504 | 56.6% |
| 512 x 512 x 32 | 2.25 | 3.00 | 85.3 | 131072 | 98304 | 233188 | 168748 | 77.7% |

("SRAM MiB" is the double-buffered footprint. "1 buffer" and "2 buffers" are simulated cycles.) What the table says:

1. **The tile size sets which side of the ridge the program is on.** At 64 x 64 the arithmetic intensity is 15 FLOP/byte, a quarter of the ridge, and the run takes 5.2x the MXU bound. Only the last tile (85 FLOP/byte, above 64) is limited by the multipliers rather than the bus. For a large square tile and a long K the intensity approaches `T / 4` FLOP/byte (the traffic of C is what holds it below), so crossing the ridge of 64 takes `T` of 256 or more. A double-buffered 256 x 256 x 256 working set is 1.5 MiB and a 512-wide one 2.25 MiB, so a 3 MiB SRAM is where the tile that crosses the ridge fits with room to spare; that is the reason for the size, not a proof that no smaller memory could.
2. **Double buffering saves 16% to 28% of the cycles here** (684,288 against 813,312 is 16% less; 168,748 against 233,188 is 28% less), and it helps most where the two bounds are close. It cannot move a program below the larger of the two bounds.
3. **Even the best row is 77.7% of the multipliers, not 100%, and the gap is exactly accounted for.** `512 x 512 x 32` is one output tile. Before the first matmul can start, its A slice (512 rows of 128 bytes: 2,148 cycles) and B slice (32 rows of 2,048 bytes: 2,148 cycles) must arrive: 4,296 cycles. After the last matmul the 512 x 512 result must leave: `100 + 512 * 32 * 2 = 32,868` cycles. Neither can overlap anything, because there is no other tile. Sixteen matmuls of `256 * 32 + 32 = 8,224` cycles are 131,584, and `4,296 + 131,584 + 32,868 = 168,748`, the simulated number to the cycle. With a smaller output tile the store of one tile hides behind the matmuls of the next; that is a trade between traffic and exposed ends, and T71 and T73 are where it gets measured.

## Invariants (what the tests check)

On the reference, and on the C++ simulator (T72) to the same cycle.

- **I1, hazards.** For every earlier op that conflicts with a later one, the later one starts no earlier than the earlier one ends.
- **I2, engines.** Two ops on the same engine never overlap and run in program order.
- **I3, bounds on time.** `max over engines of busy cycles <= total cycles <= sum of all op cycles`.
- **I4, the roofline.** Total cycles are at least the MXU bound and at least the DMA bound.
- **I5, byte accounting.** The DMA bytes of a generated matmul program equal the DDR-bytes formula above.
- **I6, the SRAM.** Every SRAM access is inside `[0, 3 MiB)` and 64-byte aligned; a program that is not is rejected before it runs, with the op named.
- **I7, determinism.** The same program gives the same report.
- **I8, double buffering.** On the generated matmul programs, two buffers never take more cycles than one.

## What v1 rules out

Each is a decision with a reason, not an oversight; most are the first thing to add if the project goes further.

- **Only f32.** No f16 or bf16, which is what real NPUs use. INT8 with int32 accumulation is T80 to T82, and every cost above already takes the element size so the INT8 unit only changes numbers.
- **One of each engine.** No second DMA channel, no second core, no MXU that overlaps with the VPU on the same layer, no on-chip second memory level.
- **No DDR model.** Capacity unbounded, bandwidth constant, no contention. A real DDR is the slow part of a real system and varies with access pattern; the strided-DMA cost is the only pattern effect here.
- **No SRAM model beyond size.** No banks, no port limits, no conflicts: the MXU reads its operands at whatever rate it needs.
- **No transposing DMA and no layout engine.** The right operand of a matmul must be `[K, N]` row-major in DDR. A `forge.linear` weight is `[N, K]`, so the transpose has to happen at compile time (a constant fold; the CPU path does not fold it yet, and in `mlp-4` those copies are 86% of its planned bytes, see [writeup.md](writeup.md)). Without that the program pays the 13.5x strided gather priced above. **T70 needs the fold, or the NPU path starts 13x too slow on every weight.**
- **No explicit events.** Hazards are tracked by the hardware (D2). The compiler can neither exploit a dependence it knows is absent nor create a race.
- **No fused epilogue.** Bias add and ReLU are separate VPU ops over SRAM, so each output tile is read from and written to SRAM once more than it would be with a fused unit.
- **Only matmul, add, ReLU and copy.** No softmax, layer norm, exp or division, so attention does not run; the networks of v1 are MLPs and convolutions.
- **Static shapes, one program.** No dynamic shapes, no control flow in the NPU program (the loops are unrolled by the compiler or the host).
- **Convolution is a matmul** (T79): the im2col operand is built in DDR before the NPU runs and costed as DMA bytes. A DMA that gathers the patches itself (overlapping windows are not a 2-D stride) is not in v1.
- **No energy, no clock or voltage model.**

## What later tasks must deliver

| task | piece | how it is checked |
|---|---|---|
| T68 | `npu` dialect: `sram.alloc`, `dma.load`, `dma.store`, `matmul_tile`, `eltwise`, with the fields of `Op` in the reference | **done**: the verifiers reject an SRAM buffer that is out of bounds or misaligned, a DMA window outside its matrix, and a matmul whose buffers do not have the shapes `m*k`, `k*n`, `m*n`; the programs of the reference are accepted with its high-water mark |
| T69 | SRAM planning with `plan_greedy` | **done**: `peak` at most 3 MiB, else a named error; on the programs of the reference the plan has the footprint and, timed on the reference, the cycles of one buffer or two, depending on the order of the program |
| T70 | tiled `forge` to `npu` ops, with the tiles of D5, the weight transpose folded | **done**: the tiles above; the program of `512 x 512 x 512`, executed on numpy and timed on the reference, takes 233,188 cycles (one buffer); MLPs and imported PyTorch models give numpy's and PyTorch's answers |
| T71 | double buffering: issue the loads of the next step before the matmul of this one, so the planner gives them their own addresses | **done**: the worked example's 3,636 becomes 3,348 and the roofline row's 233,188 becomes 168,748, from the compiler's own program; a `forge.matmul` of `1024 x 1024 x 1024` goes from 60.5% to 89.1% of the matrix unit |
| T72 | C++ simulator with the counters of D4 | **done**: equal to the reference, cycle for cycle and op for op, on the tables above and on random programs with overlapping buffers; outputs match PyTorch and numpy to 1e-4. The counters are per instruction, and (T73) summed per `forge` op |
| T73 | validation, benchmark, roofline write-up | **done**: the table above reproduced from the simulator, the counters summed per `forge` op, and models run against PyTorch; [npu-benchmark.md](npu-benchmark.md) says in its first paragraph that the machine is invented |
| T79 | convolution as im2col tiles | **done**: the host builds the im2col matrix in DDR, the NPU loads tiles of it; the bytes appear in the DMA counters and, apart, in a host counter; compiled convolutions equal PyTorch's |
| T80 | `forge.quantize`, `dequantize`, `qmatmul` with verifiers; a pass that quantizes the weights per channel, scales from calibration | **done** (forge level, runs on the CPU path): exact against a numpy reference, within a few per cent of PyTorch |
| T81 | INT8 on the NPU: int8 matrix unit with int32 accumulation, requantize on the vector unit; simulator support | **done**: a quantized MLP on the C++ simulator equals the numpy reference of T80 to the bit and the Python reference to the cycle; the int8 rate (2 k steps a cycle) and the 1-byte element are chosen here (D6 below) |
| T82 | INT8 against FP32: accuracy, cycles, DMA bytes; write-up | **done**: [npu-int8.md](npu-int8.md): 1.76x to 3.27x faster and 0.26 to 0.44 of the DMA bytes on five model runs; 0.03 points of accuracy lost on a synthetic classifier; and an honest split of the speedup into bytes and the rate I chose |

## Open questions

- **Are these numbers the ones you want?** Everything in the first table is a parameter of `NpuConfig`, and the doc and tests are tied to the defaults. A narrower bus (16 bytes/cycle) puts the ridge at 128 FLOP/byte, which no tile that fits in 3 MiB reaches in f32; a 16 x 16 array puts it at 16, where every tile in the table but the smallest is compute-bound and the design question mostly disappears. I chose the numbers that make the choice of tile matter.
- ~~**Who builds the im2col matrix for T79?**~~ Decided in T79: the host, as the default above said; a gathering DMA is not built (see "T79: what was built").
- **f32 or f16?** f32 keeps the simulator comparable with the PyTorch reference to a tolerance and the CPU path. f16 is what the hardware would use and changes the SRAM arithmetic (tiles twice the size) and the ridge.

## T68: what was built

The dialect is `include/Npu/` and `lib/Npu/`; `forge-opt` loads it. A buffer is a `memref` in **memory space 1** (the SRAM); a memref in space 0 (no space written) is DDR. Every memref is static, f32 and row-major in v1.

```
%a = npu.sram.alloc {offset = 0 : i64} : memref<64x64xf32, 1>
npu.dma.load %ddr[%i, %j] to %a : memref<64x128xf32> to memref<64x64xf32, 1>
npu.matmul_tile %a, %b, %c {accumulate} : memref<64x64xf32, 1>, memref<64x64xf32, 1>, memref<64x64xf32, 1>
npu.eltwise bias_add %c, %bias : memref<64x64xf32, 1>, memref<64xf32, 1>
npu.dma.store %c to %out[%i, %j] : memref<64x64xf32, 1> to memref<64x128xf32>
```

| op | what the verifier rejects |
|---|---|
| `npu.sram.alloc` | not in the SRAM, not f32, dynamic shape, rank other than 1 or 2; an `offset` that is negative, not a multiple of 64, or that puts the buffer (size rounded up to 64) past 3,145,728 |
| `npu.dma.load`, `npu.dma.store` | the DDR side not a rank-2 row-major memref in space 0, the SRAM side not in space 1; a window (the shape of the SRAM buffer, placed at `[row, col]`) outside the DDR matrix **when `row` and `col` are constants** |
| `npu.matmul_tile` | any operand not an SRAM matrix; inner dimensions that differ; an output that is not `[m, n]`; the output being the same value as an input |
| `npu.eltwise` | a buffer not an SRAM matrix; `relu` with an operand; `bias_add` without one, or with one that is not a vector (or a single row) of one value per column |

`npu-verify-sram` (`forge-opt --npu-verify-sram`) is the check no single op can make, on one function: the buffers alive at once need at most 3 MiB (a lower bound, so it works before offsets exist); and when every `sram.alloc` has an `offset`, no two buffers alive at the same time share a byte. A buffer is alive from its `sram.alloc` to its last user, as in the memory planner. It reports the **high-water mark** as a remark, which equals `sram_peak` of the reference for every program of the tests.

Decisions this task made that D1 to D5 did not:

- **A DMA is described by the shapes, not by `rows`, `row_bytes` and `stride`.** The rows and the row length come from the SRAM buffer, the stride from the width of the DDR matrix; the cost formula needs nothing else.
- **There is no limit on the extents of a `matmul_tile`.** The unit pads to 32 x 32 blocks, so the only constraints are that the three buffers agree with each other and exist in the SRAM; the "tile shape" of the task is that agreement.
- **Overlapping buffers are an error, but a schedule that is slow is not.** Single and double buffering are both legal programs (the hardware makes the second load wait, D2); the test `test_double_buffering_is_a_timing_choice_not_a_correctness_one` pins this.

What the verifiers **do not** check, and what catches it instead:

- A DMA window whose `row` or `col` is not a constant. The simulator (T72) checks it when it runs ("an index is not a constant"); the verifier cannot.
- A buffer that is read before anything wrote it, and a buffer that is written and never used.
- `sram.alloc` inside a loop or any nested region: the pass rejects it, because T70 has not decided how a loop reuses buffers.
- A DDR matrix too small for the program, or two DDR matrices that overlap: DDR has no allocation in v1.

## T69: what was built

`forge-opt --npu-plan-sram` gives every `npu.sram.alloc` of a function its `offset`, with the memory planner of [memory-planner-design.md](memory-planner-design.md) **unchanged** (`plan_greedy`, alignment 64). The buffers are the values of a planner graph: one graph op per top-level op of the function body, so the position of an op is its time, and a buffer is alive from its `sram.alloc` to its last user (a user inside a nested region counts at the op that contains it). The pass adds the capacity and nothing else: it writes `npu.sram_peak` on the function, reports `SRAM plan N bytes (no reuse T, lower bound L, SRAM 3145728)`, and fails when `N` is over the SRAM. The planner's own checker (`check_plan`) runs on the result first. The pass overwrites any offsets already there, and planning twice gives the same plan.

The error says what it knows. If the planner's lower bound (the most bytes alive at once, which no plan can beat) is over the SRAM, it says that even the best plan does not fit. If only the greedy peak is over, it says that a plan of the lower bound is **not ruled out**, because greedy by size is a heuristic; `test/Npu/plan_sram_errors.mlir` has such a program (greedy 3,538,944 bytes, best possible 2,949,120).

### What this found: the order of the program is the schedule

The planner reuses a dead buffer's bytes at once. In the natural loop each K step allocates and loads **after** the matmul of the step before, so the slices of step 2 are dead-and-reborn at the addresses of step 1: the program has single-buffer addresses and, on this machine, single-buffer time, whatever the intent. Issuing the loads of step 2 before the matmul of step 1 makes the slices alive together, and the planner gives them four addresses. These are the same two programs timed on the reference (`python/tests/npu_programs.py` builds them, the planner places them, `npu_reference.py` times them with the planner's addresses):

| `M x N x K`, tile | plain order: SRAM bytes | plain: cycles | loads ahead: SRAM bytes | loads ahead: cycles | the reference's two-buffer layout, cycles |
|---|---:|---:|---:|---:|---:|
| 64 x 64 x 128, tile 64 x 64 x 64 | 49,152 | 3,636 | 81,920 | 3,348 | 3,348 |
| 100 x 70 x 90, tile 32 x 32 x 32 | 12,288 | 18,832 | 27,136 | 16,658 | 17,296 |
| 256 x 256 x 256, tile 128 x 128 x 64 | 131,072 | 61,456 | 196,608 | 45,616 | 48,784 |
| 512 x 512 x 512, tile 512 x 512 x 32 | 1,179,648 | 233,188 | 1,310,720 | 168,748 | 168,748 |
| 10 x 33 x 7, tile 16 x 16 x 16 | 1,408 | 1,179 | 2,176 | 1,101 | 1,179 |

- The first and fourth rows are the worked example (3,636 and 3,348) and the `512 x 512 x 32` row of the roofline table (233,188 and 168,748), **reached by the planner alone**, from the order of the program. In every row the plain order takes exactly the cycles of the reference's one-buffer layout.
- The loads-ahead order costs SRAM (the second step's slices, plus C), and in the table never more than the 3 MiB.
- Order matters beyond addresses: in the middle rows it is a further 4% and 6% on top of what the addresses give (17,296 to 16,658, and 48,784 to 45,616). Each engine runs its ops in order, so with several output tiles the store of one tile waits at the head of the DMA queue for the last matmul, and the first loads of the next tile queue behind it. With the reference's own two-slot addresses and the loads-ahead order, the cycles are 16,658 and 45,616, the planner's numbers and below the 17,296 and 48,784 of the reference's two-slot layout with the plain order (`test_program_order_matters_beyond_addresses_because_the_queues_are_in_order`). This is why the last column is not the best that two buffers can do here.
- On the last row, the loads-ahead plan (1,101) is slower than the same order with the reference's two C slots (1,062). The planner packs the C tile of one output tile at the address of the previous one's; the two-slot layout does not. A better planner objective (do not reuse the C of the tile that is still being stored) was left for T71; T71 got the same effect from the order of the program instead (it moves the next tile's C ahead too), and the row becomes 1,062.

**T71 therefore changes shape**: it is not "pick two addresses" but "issue the loads of the next step ahead", and the planner follows. A lowering that emits the plain order gets single buffering whatever the planner does.

What this task did not do: no alternative objective for the planner (the same greedy, the same ties), no check that a program is *efficient* (only that it fits), and no planning across functions or inside loops (`sram.alloc` in a nested region is still an error).

## T70: what was built

`forge-opt --forge-npu-pipeline` takes a `forge` function to an `npu` program with the SRAM planned and checked:

```
func.func(forge-fuse, forge-tile{budget=1048576 acc-budget=1048576 min-tile=32}),
convert-forge-to-npu,
func.func(npu-double-buffer, npu-plan-sram, npu-verify-sram)
```

(`npu-double-buffer` was added by T71; as T70 left it the pipeline ran `npu-plan-sram` straight after the lowering and got single buffering.) The tile limits are D5's. The tile pass got one new option, `min-tile` (its default of 16 is unchanged), because the matrix unit works in blocks of 32. `--convert-forge-to-npu` is the new pass, in `lib/Npu/ConvertForgeToNpu.cpp`.

**What it takes**: `forge.linear` and `forge.matmul` on static f32 matrices of rank 2, each with the `forge.tile` the tile pass wrote; weights that are `forge.const`, the `forge.transpose` of one, or any value already in DDR; a bias that is a constant. **What it makes**: straight-line code on memrefs. The function's tensor arguments become memref arguments, each returned tensor an extra memref argument that its matmul writes to, every other result a `memref.alloc`, every constant a `memref.global`. Per output tile: allocate C; for each K step allocate the A and B slices, DMA them in, multiply (accumulating after the first step); then, for a `linear`, DMA the bias row in, `bias_add`, `relu`; then DMA C out. Tiles at the edges are smaller, not padded.

```
%c = npu.sram.alloc : memref<4x2xf32, 1>
%a = npu.sram.alloc : memref<4x3xf32, 1>
%w = npu.sram.alloc : memref<3x2xf32, 1>
npu.dma.load %x[%c0, %c0] to %a : memref<4x3xf32> to memref<4x3xf32, 1>
npu.dma.load %wg[%c0, %c0] to %w : memref<3x2xf32> to memref<3x2xf32, 1>
npu.matmul_tile %a, %w, %c : memref<4x3xf32, 1>, memref<3x2xf32, 1>, memref<4x2xf32, 1>
... bias_add, relu, dma.store
```

Decisions:

- **The weight transpose is folded at compile time**, on the constant's data (a `dense` or a `dense_resource`; a splat stays a splat). This is the fold the note's "What v1 rules out" said T70 needs: without it every weight would be a strided gather at 13.5x. A transpose of a value known only at run time is an error that says so.
- **The loops are unrolled**, as D1 says, and in the order that T69 showed gives single buffering: each K step allocates and loads after the matmul of the step before it. The program is correct and slow on purpose; T71's pass (`--npu-double-buffer`) moves the loads ahead and `--forge-npu-pipeline` runs it. The cost of unrolling is the size of the text: one K step is five ops.
- **A bias is a one-row global** `memref<1xN>`, because a DMA is two-dimensional; this is why `bias_add` takes a single row as well as a vector (T68 widened).
- **DDR buffers are never freed**: DDR is unbounded in v1.

It refuses, with a message that says what to do: a missing `forge.tile`; `forge.add` or `forge.relu` that is not fused into a matmul; the transpose of a run-time value; a rank other than 2 (so convolutions, which T79 does); a bias that is not a constant; a returned value that is not the result of a matmul or linear (an argument, a constant), or the same one returned twice.

### How it is checked

`python/tests/npu_interp.py` is a small interpreter for the text the compiler prints. It runs the program on numpy in one 3 MiB byte array **at the planned offsets**, so two live buffers on the same bytes would give wrong numbers, and it times the same program on `npu_reference.py`. It reads this compiler's output, not MLIR in general, and exists until T72's C++ simulator replaces it; T72's job is to agree with it and with the reference.

- Lowered MLPs of 1 to 3 layers (rows 1 to 64, widths 5 to 70, ReLU on some layers) equal numpy to 1e-4, with the NPU tile limits and with limits small enough to make many tiles, and so do imported PyTorch models with their real weights (the `dense_resource` path).
- The lowered program of a matmul is, op for op, the program that `python/tests/npu_programs.py` generates (allocations, loads, accumulate flags, stores), for four shapes, two of them with partial tiles.
- The `512 x 512 x 512` matmul through the NPU tile limits and the passes up to `--npu-plan-sram` (no `--npu-double-buffer`) is tiled `512 x 512 x 32`, takes **233,188 cycles** with a **1,179,648-byte** SRAM plan, 134,217,728 multiply-adds and the DMA bytes of the reference: the single-buffer row of the roofline table, from a `forge.matmul` rather than from a hand-built program.
- The pipeline is the passes it names with the limits it names (a test compares their output; T71 added `npu-double-buffer` to both).

Not done, and not claimed: the program this pass makes is the slow single-buffered one (T71 speeds it up), the full MLP is not benchmarked (T73), a model that is not an MLP of matmuls does not lower (convolutions are T79), and the unrolled program for a very large layer is large: `4096 x 4096 x 4096` is 8,192 `matmul_tile` ops, a 41,222-line, 3.9 MB text, and 2.2 s to compile (measured once, on this machine).


## T71: what was built

`forge-opt --npu-double-buffer` reorders the straight-line program the lowering writes, before `--npu-plan-sram`. Each `dma.load`, and the `sram.alloc` it loads into, moves to just before the matmul that precedes the op using the loaded buffer; the `sram.alloc` of the next output tile's accumulator moves the same way. Slices of two steps (and two tiles' accumulators) are then alive together, and the planner, unchanged, gives them different addresses. Where an op goes is decided by the op that uses it, so the pass is idempotent. It is in `lib/Npu/NpuDoubleBuffer.cpp`, and `--forge-npu-pipeline` runs it between the lowering and the planner.

What it must not break: a load never moves above a `dma.store` whose DDR window overlaps the load's window (a layer reads what the layer before it stored; windows are compared by constant indices, other DDR memrefs are taken not to alias, which holds for what the lowering makes but is not checked for hand-written programs). Constants and DDR definitions go to the top of the function first. A program that already has offsets, or an op the pass does not know, is an error. Depth is one matmul, i.e. two buffers (`stages = 2`).

| `M x N x K`, tile | plain order: SRAM bytes | plain: cycles | with the pass: SRAM bytes | with the pass: cycles | the reference's two-buffer layout, cycles |
|---|---:|---:|---:|---:|---:|
| 64 x 64 x 128, tile 64 x 64 x 64 | 49,152 | 3,636 | 81,920 | 3,348 | 3,348 |
| 100 x 70 x 90, tile 32 x 32 x 32 | 12,288 | 18,832 | 27,136 | 16,658 | 17,296 |
| 256 x 256 x 256, tile 128 x 128 x 64 | 131,072 | 61,456 | 262,144 | 45,616 | 48,784 |
| 512 x 512 x 512, tile 512 x 512 x 32 | 1,179,648 | 233,188 | 1,310,720 | 168,748 | 168,748 |
| 10 x 33 x 7, tile 16 x 16 x 16 | 1,408 | 1,179 | 2,816 | 1,062 | 1,179 |

The first and fourth rows are the worked example and the roofline row, now from the compiler's own program. The pass is never slower than the loads-ahead program T69 wrote by hand, and equals it on four rows; on the last it is 3.5% faster (1,101 to 1,062) because of the accumulator move. That move is not free: on the third row it adds 65,536 bytes for no change in cycles. I measured it once on larger shapes by switching it off: 1,188,440 against 1,176,656 cycles on `1024^3` (1.0%), for 1,048,576 more bytes of SRAM. D5 reserved that SRAM, so it is kept; it is a small win, not a large one (the switch-off was an experiment, not a kept test; a test pins the 1,062).

`forge.matmul` through the whole pipeline, run on numpy and timed on the reference (MXU use = multiply-adds / (cycles x 1,024)):

| `M x N x K` | one buffer: cycles | MXU use | SRAM bytes | with the pass: cycles | MXU use | SRAM bytes |
|---|---:|---:|---:|---:|---:|---:|
| 100 x 10 x 784 | 20,604 | 3.7% | 18,112 | 16,764 | 4.6% | 32,192 |
| 256 x 1000 x 512 | 248,036 | 51.6% | 1,184,768 | 169,196 | 75.7% | 1,345,536 |
| 1024 x 1024 x 1024 | 1,734,032 | 60.5% | 1,179,648 | 1,176,656 | 89.1% | 2,359,296 |
| 777 x 1313 x 999 | 1,848,450 | 53.8% | 1,179,648 | 1,180,256 | 84.3% | 2,256,896 |

The first row is bound by the bus, not the array: the DMA engine is busy 16,668 of its 16,764 cycles, and `N = 10` fills 10 of the 32 columns. Double buffering cannot fix that (it still saves 18.6%). In `1024^3` the matrix unit is busy 1,052,672 of 1,176,656 cycles; the rest is the first slices and the last store, which no tile can hide.

Checks: the products are **bit-identical** with and without the pass (`np.array_equal`), on matmuls, on MLPs with layers that read each other's output, and on imported models; every step is loaded before the matmul that precedes it; compute order and stores keep their order; running twice changes nothing; lit tests cover the order, a load blocked by an overlapping store, a load moved past a store of other columns, the bias row, and both errors. 300 random linear layers (1 to 3,000 per axis) compiled without an SRAM failure in a one-off sweep (largest plan 2,992,128 of 3,145,728 bytes); 60 of them are a test.

Not done: no look at SRAM pressure (the pass moves regardless and the planner fails with its message if it then does not fit; none did in the sweep), no depth other than one, and the C++ simulator is still T72.

## T72: what was built

Two pieces. **`standalone/npu_sim/`** (`sim.h`, `sim.cpp`) is the cost model of this note as plain C++, with no MLIR in it: what each op costs, the byte ranges it reads and writes, the scoreboard of D2 (each engine in program order; an op waits for the earlier ops it conflicts with), the program verifier of T68, and the matmul arithmetic. It is `npu_reference.py` ported line for line, and its own test (`sim_test.cpp`, `just npusim`) pins the three cost formulas, each kind of hazard, the worked example (3,636 cycles and 49,152 bytes with one buffer, 3,348 and 81,920 with two), the verifier's three errors, and a matmul whose output overlaps its input. **`tools/forge-npu-sim`** reads an `npu` program as `--forge-npu-pipeline` prints it and runs it:

```
forge-npu-sim program.mlir --in x.bin [--in w.bin ...] --out-dir out/
```

The first arguments are inputs (raw little-endian f32), the arguments after them are outputs, written to `out/out<N>.bin`. The ops run in program order on real arithmetic, so the outputs are what the program computes; the timing is the scoreboard. It prints one JSON object: cycles, busy cycles per engine, DMA bytes and burst bytes, useful and padded multiply-adds, the SRAM high-water mark, the matrix-unit utilisation, and, one line per op, its engine, start and end cycle, DMA bytes, multiply-adds and the highest SRAM byte it touches. It refuses a program with an `sram.alloc` that has no offset, input files of the wrong size, a DMA index that is not a constant, and any op it does not know.

### How it is checked

`python/tests/test_npu_sim.py` runs every program through the simulator **and** through the Python reference (`npu_interp.py` executes the printed program on numpy and times it on `npu_reference.py`), and requires the same outputs (to 1e-4, float32 summation order differs) and the **same cycles, counters and start and end cycle of every single op**:

- the five matmul programs of the tables above, with and without `--npu-double-buffer` (3,636 / 3,348 / 233,188 / 168,748 / 1,179 / 1,062 among them), and the worked example's ops against the rows of the table of D2;
- the lowered MLPs of T70 with the NPU tile limits and with small ones, imported PyTorch models (outputs equal PyTorch's), the `512 x 512 x 512` roofline row from a `forge.matmul` (168,748 cycles, 77.7%), and the four larger shapes of T71;
- **thirty random programs** whose buffers sit at random offsets and so lie on each other (a load on bytes a matmul reads, two matmuls writing one C, a store of a buffer still being written), with loads and stores on all three DDR matrices, ops of different groups interleaved at random. A guard test checks that the generator makes ops wait for each other.

Mutation testing (eighteen changes to the simulator and the tool: each hazard kind, each cost, a dropped drain, the burst rounding, the padded count, the bias column, relu, the load column, accumulate, the product written in place, the SRAM peak rounding) killed fourteen. Four survive, and each is **equivalent**, not a gap: the matrix unit reading C when it accumulates (it also writes C, so every conflict it would add is already there), and three on DDR addresses (the address of a load, the stride of a store, the base of each DDR buffer). **DDR ranges never change the timing of this machine**: only the one DMA engine touches DDR and it runs its ops in order, so any hazard on DDR bytes is already implied by the engine order. They would start to matter with a second DMA channel.

A bug found on the way: the tool kept pointers into a `DenseMap` that grew later, so a program with many buffers segfaulted at the end (seen on a `1024^3` matmul and one random program); it keeps the values now.

### What it makes possible, and what it does not do

Measured once on this machine, release build: a `1024^3` `forge.matmul` is 388 ops and 0.4 s to simulate (1,176,656 cycles, 89.1%); `4096^3` is 24,640 ops, **69,231,392 cycles, 96.9% of the matrix unit**, and 5.6 s. The 4096 figure is not cross-checked (the Python reference is too slow for it), only the smaller programs are. The scoreboard compares each op with every earlier one, which is quadratic in the number of ops; fine at this size.

Not done: a DMA index must be a constant; and the arithmetic is float32 in a plain loop, so it agrees with numpy to rounding, not bit for bit. `npu_interp.py` stays as the independent check that the C++ is held to.

## T73: what was built

Three things, and [npu-benchmark.md](npu-benchmark.md) for the results.

**The counters per `forge` op (D4's last promise).** `--convert-forge-to-npu` tags every op that takes time (`dma.load`, `dma.store`, `matmul_tile`, `eltwise`) with `npu.origin = "forge.linear#1"`: the forge op it came from and that op's position among the matmuls and linears of the function. The tag is an ordinary attribute, so `--npu-double-buffer` carries it when it moves an op. `forge-npu-sim` adds a `by_origin` list to its JSON: per forge op, the number of instructions, busy cycles per engine, DMA bytes (asked and carried), multiply-adds (useful and padded), first start, last end and highest SRAM byte. They add up to the totals, and the sums, starts and ends equal the Python reference's, computed from the same program's text (`test_the_counters_per_forge_op_add_up_to_the_totals_and_match_the_python_sums`). The spans of neighbouring ops overlap, which is double buffering showing.

**A benchmark.** `just npubench` (`forge-npu-benchmark`, `python/src/forge_importer/npu_benchmark.py`) compiles with the pipeline and runs on the simulator: the `512^3` roofline at eight tile sizes with and without `--npu-double-buffer`, and three PyTorch models at five batch sizes, each checked against PyTorch's output (the benchmark stops if one is off) and, for the roofline, against the DDR-traffic formula of D5 to the byte. It writes `docs/data/npu-benchmark.json` and `docs/img/npu-roofline.svg`. A test reruns it and requires the stored data and chart to be what it gives now (the simulator is deterministic), and for the roofline rows (all but the 4,096-matmul `32 x 32 x 32` tile, which the Python reference would take minutes on) it requires the Python reference to say the same cycles, bytes and busy time of the same program.

**The design note's roofline table, from the simulator.** The four hand-laid programs of the table above run on the C++ simulator and give the reference's cycles exactly, and those cycles are the ones printed in the table (`test_the_roofline_table_of_the_note_from_the_simulator`).

What this found, in the order of surprise: the compiler's programs beat the note's hand-laid two-buffer layout on every multi-tile row (the `256` tile is 71.9% of the matrix unit, the note's 56.6%), because the note fixed the order and the compiler issues the next step's loads and the next tile's accumulator first; a larger K step on the best tile is slower (`512 x 512 x 64`); and at batch 1 a compiled MLP uses 0.6% of the matrix unit because it streams every weight once, which keeping the weights in the SRAM between calls (not done) would avoid.

Not done at T73 (T79 to T82 did them later): convolutions and INT8, so the exit criterion of M10 was met for f32 matmul and linear only; no comparison with a real accelerator or the CPU path (different machines, and said so in the write-up); the chart was generated and is tested for being reproducible, but I did not look at it rendered.

## T79: what was built

A convolution runs on the NPU as the matmul it is, on an im2col matrix **the host builds in DDR**. That was the default of this note and it is what was built; a DMA that gathers patches itself is not (see the last paragraph).

**Lowering.** `--forge-npu-pipeline` now starts with `--forge-im2col`, so a `forge.conv2d` of one image becomes `forge.im2col`, a `forge.linear` with the flattened weight, and the transpose and reshape that give the NCHW result. `--convert-forge-to-npu` takes it from there:

- `forge.im2col` becomes **`npu.host.im2col`**, a new op that writes the [OH*OW, C*KH*KW] matrix into a DDR buffer. It reads either the function's input image (layout `nchw`: the tensor `[1, C, H, W]` is the DDR matrix `[C*H, W]`) or the `[H*W, C]` matrix the previous convolution's matmul wrote (layout `pixels`), so a chain of convolutions never transposes anything: the matmul computes `[pixels, O]` and the next host im2col reads pixels as rows.
- The weight, `transpose(reshape(const))`, is folded at compile time like any weight.
- A ReLU after a convolution acts on the image, one layout away from the matmul that could do it. It is moved onto the linear (`relu(reshape(transpose(x))) = reshape(transpose(relu(x)))`), so it runs on the vector unit with the bias.
- A returned convolution result gets **`npu.host.to_nchw`**, which lays `[H*W, C]` out as `[C*H, W]`.
- The matmul's counters are tagged `forge.conv2d#k`; the host ops carry the tag of the convolution they serve, and `host.to_nchw`.

**The host ops take no NPU time**, which the simulator models by giving them a fourth engine of zero cycles. They wait for the DMA that wrote what they read and make later DMA wait for what they write, and `npu-double-buffer` does not move a load above the host op that builds its matrix. They report **host bytes** apart from the DMA bytes: the im2col matrix is nine times the image for a 3 x 3 kernel, and the NPU then loads all of it, so those bytes are in the DMA counters; the bytes the host wrote are in `host_bytes`, in total and per `forge` op. The reference and interpreter (`npu_reference.py`, `npu_interp.py`) know the host ops, and the C++ simulator equals them op for op on the models below.

One surprise in the mutation testing: with zero-time host ops, the hazards on what they read and write **do not change any cycle count**, because the DMA engine runs its ops in order and the host op sits between the DMA that wrote and the DMA that reads. The start of a host op is still the end of the last store it depends on (a test checks that), but a wrong range there is invisible in the total. It would matter the day a host op cost time.

Compiled by the pipeline, run on the C++ simulator, equal to PyTorch to 1e-4 and to the Python reference to the cycle (`python/tests/test_npu_conv.py`):

| convolution | image | convs | im2col / image bytes | host bytes | DMA bytes | MACs | cycles | matrix unit |
|---|---|---:|---:|---:|---:|---:|---:|---:|

| 3x3 pad 1, relu | 1 x 8 x 8 | 1 | 9.0x | 3,328 | 3,488 | 2,304 | 700 | 0.3% |
| rectangular, strided | 2 x 9 x 7 | 1 | 2.9x | 1,800 | 1,956 | 1,080 | 556 | 0.2% |
| 1x1 | 5 x 6 x 6 | 1 | 1.0x | 1,728 | 1,896 | 1,260 | 568 | 0.2% |
| no bias | 3 x 7 x 7 | 1 | 4.6x | 3,100 | 3,532 | 2,700 | 563 | 0.5% |
| three in a row | 1 x 12 x 12 | 3 | 9.0x | 9,684 | 13,720 | 11,034 | 2,194 | 0.5% |
| many tiles | 8 x 32 x 32 | 1 | 7.9x | 316,800 | 321,472 | 1,036,800 | 12,374 | 8.2% |

(*im2col / image bytes* is the first convolution's matrix over its input image; the host bytes also count the matrices of later convolutions and the final NCHW layout.)

What the table shows, and does not:

- **The inflation is paid in DMA.** The `3x3 pad 1` image is 256 bytes and its matrix 2,304; the DMA counter is 3,488, of which the matrix is 2,304. A 1 x 1 kernel costs nothing extra, 1.0x.
- **These convolutions are tiny and the numbers are small.** The matrix unit is 0.2% to 0.5% busy on the first five: a 100-cycle DMA descriptor and a 32-cycle drain dominate a few hundred multiply-adds. The last row, 8 channels in and 16 out on a 32 x 32 image, is the first that has work, at 8.2%, and it is held down by the array too: 16 output channels fill half of its 32 columns, and K = 72 is shallow. Convolutions with few channels use this array badly, and an NPU that is good at them needs a different shape of array. That is a property of the invented machine, not a result about convolutions.
- **Not measured: a real CNN.** There is no pooling, no flatten into a linear (a convolution's result can feed another convolution or be returned, nothing else, because the pixels would have to be transposed at run time), no grouped or dilated convolution and no batch above one image. ResNet-sized layers are not run.
- **A gathering DMA is not built.** The patches of one output row are windows of the image that overlap and, with a stride, skip columns; a 2-D DMA descriptor (rows, bytes per row, one stride between rows) cannot describe them, so a gathering engine is a different DMA, with a cost model of its own. It is the realistic design and would remove the host bytes; here the host does it, for free in time, which flatters convolutions. The 9.0x inflation of the DMA bytes is the cost that is modelled.

## T80: what was built

The int8 part of the compiler, at the `forge` level. It has nothing of the NPU in it yet: T81 gives the NPU an int8 matrix unit, and the design choices below are what that unit has to implement. It runs on the CPU path already, which is how it is tested.

**Three ops** (`include/Forge/ForgeOps.td`, verifiers in `lib/Forge/ForgeOps.cpp`):

- `forge.quantize`: f32 to i8, `round(clamp(x / scale, -127, 127))`, **half to even** (like `numpy.rint`), symmetric (zero point 0). One scale for the tensor, or one per index of an `axis`.
- `forge.dequantize`: i8 or i32 to f32, `q * scale`.
- `forge.qmatmul`: i8 x i8 to i32, summed exactly. The verifier refuses an inner dimension above **133,144**: 127 * 127 * 133,144 = 2,147,479,576 is the most that fits in an i32.

The range is [-127, 127], never -128, so a negation cannot overflow and the grid is symmetric. The verifiers refuse a scale that is not finite and positive, a per-channel scale list of the wrong length or with no axis, an axis out of range, and wrong element types.

**The pass** `--forge-quantize="act-scales=s1,s2,..."` (`lib/Forge/ForgeQuantize.cpp`) rewrites each `forge.linear` and each `forge.matmul` whose weight is a constant (a constant, its transpose, or a reshaped and transposed convolution weight):

```
x_q = quantize(x, s_x)                       acc = qmatmul(x_q, W_q)        y = dequantize(acc, s_x * s_w[n])
y = y + bias, then relu if the linear had it
```

- **Weights are quantized by the compiler**, per output channel: `s_w[n] = max over k of |W[k, n]| / 127` (1 for an all-zero channel), `W_q = round(W / s_w)`. No calibration is needed for them. The float weight constant is deleted. Per output channel is better than one scale for the matrix: with channels that differ 100x in size the smallest channel is lost entirely under one scale, and with per-channel scales the error is at most half a step of its own channel (`test_per_channel_weights_are_better_than_one_scale_for_the_whole_matrix`).
- **Activation scales cannot be read off the program.** They come from calibration (`python/src/forge_importer/quantize.py`): run the float model on sample inputs, take the largest |x| each Linear and Conv2d saw, divide by 127. The pass takes them as an option, one per quantizable op **in program order**, and refuses a list of the wrong length. A value larger than the calibrated range is clipped to 127 (the maximum over the samples is the range, so an input the samples did not cover loses its top). That order is the order the model calls its layers, which is the order of the ops for a sequential network; for a model with a more tangled graph the mapping would have to be by name, and is not.
- **A matmul of two activations** is left in float (nothing to quantize ahead of time), and says nothing.
- The bias, the ReLU and the next layer's `quantize` stay in float: what T81 turns into a requantize on the vector unit.

**CPU lowering** (`--convert-forge-to-linalg`): `quantize` and `dequantize` are elementwise `linalg.generic`s in `arith` only (the rounding is the magic-number trick, `(v + 1.5 * 2^23) - 1.5 * 2^23`, correct for |v| <= 127 and so not needing the math dialect); `qmatmul` is a `linalg.matmul` of i8 into i32.

**How it is checked.** `python/tests/test_quantize.py` and `test/Forge/quantize_*.mlir`:

- `quantize`, `dequantize` and `qmatmul` run on the CPU equal numpy **to the bit**, including the ties (0.5, 1.5, 2.5, negatives), the clamp at 1000, a value just under a tie, scales other than 1 and per-channel scales; `qmatmul` is checked as integers by dequantizing with a scale of 1.
- The int8 weights and the dequantize scales the pass writes equal numpy's (`quantize_np(W, weight_scales(W), axis=1)` and `s_x * s_w`) bit for bit, read back from the printed program.
- A quantized MLP of 1 to 3 layers (one with a single output channel) equals the numpy reference to the six digits the runner prints, and stays within 5% of PyTorch's output range (and is not equal to it: int8 loses something). Two convolutions quantized the same way also stay within 5%.
- Mutation testing (15 changes): all but one were caught. The survivor, a clamp of -128 instead of -127 in the *weights'* rounding, cannot matter: a weight divided by its own channel's scale is at most 127 in magnitude. The mutation that rounds half up instead of half to even was **not** caught by the first tests, and a lit case with ties (`quantize_ties.mlir`) was added; it also found a bug: a weight with a single output channel got `dequantize` with one scale and an axis, which the verifier rightly refused.

What T80 did **not** measure: the accuracy of a real model (the numbers above are random MLPs and two small convolutions), calibration with percentiles instead of the maximum (the maximum is sensitive to one outlier), and anything about the NPU. The accuracy comparison is T82's.

## T81: what was built

**Decision D6: the int8 machine.** An int8 element is **one byte**; an accumulator is an **i32** (four). The matrix unit multiplies i8 into i32 at **two k steps per cycle**, so an int8 matmul takes `ceil(m/32) * ceil(n/32) * ceil(k/2) + 32` cycles against `... * k + 32` for f32: twice the multiply-adds a cycle, 2,048 where f32 does 1,024. I chose the 2, it is not a property of any chip, and it is one parameter (`mxu_int8_k` in `NpuConfig`, the simulator and the reference, which a test ties). The vector unit and the DMA are unchanged: a DMA of an i8 matrix costs by its bytes, a quarter of the f32 one's. Utilisation of the matrix unit is now ideal cycles over cycles, with the ideal counting 1,024 f32 multiply-adds or 2,048 int8 ones a cycle.

**In the dialect.** SRAM buffers and DMA windows may be f32, i8 or i32 (a buffer is its element count times 4, 1 or 4 bytes; the planner and verifier use that). `npu.matmul_tile` takes f32 x f32 into f32, or i8 x i8 into an i32 accumulator, and nothing else. Two vector-unit ops: **`npu.dequantize`** (an i32 accumulator times an f32 scale per column, into an f32 buffer) and **`npu.quantize`** (f32 to i8 with a scalar scale, round half to even, clamped to [-127, 127], like `forge.quantize`). Neither works in place, because the element type changes.

**The lowering** (`--convert-forge-to-npu`, so `--forge-npu-pipeline`) takes what `--forge-quantize` leaves: `quantize`, `qmatmul`, `dequantize`, then an optional bias and relu. For each output tile: the int8 tiles of A and of the weight are loaded and multiplied into an i32 accumulator, a row of scales and a row of bias are loaded, and the vector unit dequantizes, adds the bias, applies the relu and, **if the next op is a quantize, quantizes again (the requantize) before the store, so the hidden activation goes to DDR as one byte an element and the f32 result never does**. The model's own input is quantized by a pass on the vector unit of its own, in blocks of rows. The tile pass tiles a `qmatmul` with a 1-byte element and **half the accumulator budget**: the i32 accumulator becomes an f32 copy of its own size, so two accumulators and two copies are alive and the 3 MiB would not hold them at the full budget (`test_a_large_quantized_layer_still_fits_the_sram_because_the_accumulator_is_shared`).

One layer, `64 x 256 x 128`, f32 against int8, from the C++ simulator (the int8 row includes the pass that quantizes the input):

| layer | DMA bytes | matrix unit busy | vector unit busy | cycles | SRAM bytes |
|---|---:|---:|---:|---:|---:|
| f32 | 229,888 | 2,080 | 136 | 9,684 | 229,888 |
| int8 | 164,864 | 1,056 | 536 | 7,212 | 115,712 |

What it says: the matrix unit's time halves (`8 * 256 + 32` against `8 * 128 + 32`), the weights cost a quarter of the bytes (32,768 against 131,072), but the layer is bound by the bus, not the array, so it is 25% faster rather than twice; and the vector unit is four times as busy, because the epilogue has four ops (dequantize, bias, relu) plus the input's quantize where f32 had two. Fusing the epilogue into one vector pass is the obvious next step and is not done.

**How it is checked** (`python/tests/test_npu_int8.py`, `test/Npu/int8_*.mlir`, `standalone/npu_sim/sim_test.cpp`):

- Quantized MLPs (1 to 3 layers, widths from 1 to 70, one with a single output channel) compiled by the pipeline and run on the C++ simulator give the **numpy reference of T80 to the bit** (`atol=0, rtol=0`; the simulator writes raw float32, nothing is rounded by printing), with the NPU tile limits and with tiles small enough that the K loop accumulates in the i32 buffer over many steps and the epilogue runs on partial tiles. The same programs take the Python reference's cycles, counters and every op's start and end. An input far outside the calibrated range is clipped to +-127 on the NPU as numpy clips it.
- The bytes and cycles of the table above are asserted exactly from their formulas, and the table is tied to the simulator by a test. The hidden activation is stored as i8 and the f32 one never appears.
- Mutation testing, sixteen changes (the int8 rate, operand bytes, the int8 MAC count, the accumulate flag, the scale row, the dequantize column, the rounding and clamp of the vector quantize, the epilogue, the shared accumulator budget, the matmul's type rule): fourteen were caught by the first tests; two survived (a clamp at -128 and the shared budget) and tests were added for each.

**Not done.** Convolutions are not int8 on the NPU: the ReLU of a convolution is moved onto its linear for f32 only, and the quantize of an im2col matrix is not tried. The scales and the bias are loaded again for each tile (a 100-cycle descriptor each), where one load per column block would do. The accuracy of int8 against PyTorch, and cycles and DMA bytes on whole models, are T82's.

## T82: what was built

`just npuint8` (`forge-npu-int8`, `python/src/forge_importer/npu_int8.py`) compiles the models of T73 twice for the NPU, as f32 and quantized, runs both on the C++ simulator, and writes `docs/data/npu-int8.json`, `docs/img/npu-int8.svg` and the figures that [npu-int8.md](npu-int8.md) quotes. It also trains a small classifier on a synthetic task to measure accuracy. The write-up is in that file; the findings, in the order of surprise:

- **The int8 rows are bit-exact.** Every int8 simulator run is compared with `reference_mlp`, the numpy version of the arithmetic, and the benchmark stops on one differing bit. So the accuracy, computed on 4,000 test samples with the numpy reference, is what the NPU would compute.
- **Most of the speedup is bytes where the model streams weights, and all of it is the rate I chose where it is compute-bound.** A new flag, `forge-npu-sim --int8-k=N`, runs an int8 program on a matrix unit that takes N k steps a cycle. At `--int8-k=1`, `ffn-1024` at batch 256 is 1.01x faster than f32 (its f32 version is bound by the matrix unit); at the T81 rate of 2 it is 1.85x. At batch 8, `ffn-512` is 3.23x from the bytes alone and 3.27x with the rate.
- **The accuracy cost on the toy task is 0.025 points** (89.025% float, 89.000% int8, 99.675% of predictions equal), and every calibration size from 1 to 1,024 samples is within 0.18 points, though the largest logit error falls from 4.39 to 0.33.

**M10's exit criterion, point by point.** *forge IR lowers to an npu dialect* (T68, T70, T79, T81) and *runs on a cycle-level simulator* (T72) *that matches PyTorch* (every model of T73, T79, T81 and T82 is compared with PyTorch's output; the int8 ones to the accuracy above) *and reports cycles, DMA bytes and SRAM peak per op* (the JSON report has them per instruction, and, since T73, per `forge` op); *conv2d* (T79, one image at a time, the im2col matrix built by the host) *and an INT8 matmul path* (T81, linear layers only) *run on it*. Not claimed: any comparison with real hardware (the machine is invented, and the first paragraph of both write-ups says so), int8 convolutions, a real dataset, and anything about a model with attention.


### Against a direct convolution (an estimate)

T79's task also asked how the im2col convolution compares with a direct one. A direct convolution is not something this NPU can run, so this is an **estimate**, made by building the program such a machine would run in the ops of the reference model (`python/tests/npu_direct_conv.py`) and timing it with the same scoreboard. It assumes two things the NPU does not have: a matrix unit that reads a *shifted window* of an SRAM buffer, so the taps of the kernel all multiply one copy of the input rows, and activations laid out with a pixel per row (`[H*W, C]`, what the previous layer's matmul writes), so the rows an output block needs are one contiguous DMA. Per block of output rows: load the input rows it needs (the padding is not loaded), one instruction that streams all `KH * KW` taps through the array (the same array time as the im2col matmul), bias, relu, store; the weights and bias are loaded once; the next block's rows are loaded first. The last column is the pessimistic variant, one matmul per tap, each paying the 32-cycle drain.

| convolution | im2col, simulated: cycles | DMA bytes | bus bytes | direct, estimated: cycles | DMA bytes | bus bytes | direct, a matmul per tap: cycles |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3x3 pad 1, relu | 700 | 3,488 | 8,832 | 700 | 1,440 | 8,832 | 904 |
| rectangular, strided | 556 | 1,956 | 4,672 | 622 | 1,020 | 6,784 | 724 |
| 1x1 | 568 | 1,896 | 4,992 | 568 | 1,896 | 4,992 | 568 |
| no bias | 563 | 3,532 | 6,528 | 561 | 1,420 | 6,464 | 817 |
| three in a row | 2,194 | 13,720 | 31,488 | 2,364 | 7,624 | 35,136 | 2,817 |
| many tiles | 12,374 | 321,472 | 350,272 | 6,878 | 95,040 | 127,808 | 7,134 |

(*DMA bytes* are the bytes the program asks for, *bus bytes* what the bus carries, in whole 64-byte bursts. For *three in a row* the direct layers are summed, with no overlap between layers, where the simulated run does overlap them.)

- **A direct convolution asks for fewer bytes**: 1,440 against 3,488 for the first, 95,040 against 321,472 for the last. The im2col matrix carries every input value nine times and the direct program loads the image once.
- **It is not faster when the channels are few.** A DMA row costs at least one 64-byte burst, and a pixel of a 1-, 2- or 3-channel image is 4 to 12 bytes: the bus carries 8,832 bytes for both versions of the first convolution, and they take the same 700 cycles. The direct version is *slower* on the strided one (622 against 556), because the image has 63 pixels and the im2col matrix only 30 rows: more rows, more bursts.
- **It is faster when the channels are wide enough to fill a burst.** The last convolution (8 channels in, 16 out) takes 6,878 cycles against 12,374, 1.8x, and 2.7x fewer bus bytes. A 3 x 3 kernel's nine-fold inflation only costs time once the rows are wider than a burst.
- **Streaming the taps matters.** One matmul per tap costs 904 against 700 cycles for the first convolution, because each tap pays the drain; a direct engine that cannot chain taps loses most of what it gains.
- **What it is not.** An estimate of a machine that does not exist, in a cost model I made up, on six small convolutions. It says where the im2col traffic is paid for (convolutions with wide channels) and where it is hidden (narrow ones), not what a real direct-convolution engine would do.
