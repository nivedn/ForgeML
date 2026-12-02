# Memory planner: design note (T15)

**Status: implemented.** Decisions D1 to D4 were confirmed on 2026-11-14; each one says what it rules out. Built as T16 to T20 (standalone C++: liveness, allocator, checks, benchmark) and T21 to T23 (the MLIR analysis and the `--forge-memory-plan` pass). The CPU path does not use the plan yet (see the README's limits).

## What problem this solves

A compiled model computes a chain of intermediate tensors. The naive plan gives every tensor its own buffer, so memory use is the **sum** of all sizes. But a tensor is only needed from the op that produces it to the last op that reads it. After that its bytes are dead, and a later tensor can reuse them.

The planner decides, for every intermediate tensor, a byte **offset** inside one shared arena, so that tensors alive at the same time never overlap. The arena size is the **peak memory**.

```
input -> op0 -> op1 -> op2 -> op3 -> op4 -> output        no reuse: 1200 B
                                                          planned:   900 B
```

## Toy graph IR

The standalone planner (T16) does not use MLIR. Its input is a list of ops in topological order. Each op reads some values and defines one value. Each value has a size in bytes. This is the whole model:

```
value  : name, size_bytes
op     : index (position in topological order), reads [values], defines value
```

Sizes come from static shapes: `product(shape) * bytes_per_dtype`. This matches the importer, which only emits static `f32` shapes.

## Liveness (decision D1)

The time axis is the op index. For each value:

- `def` = index of the op that defines it.
- `last_use` = index of the last op that reads it. A value nobody reads has `last_use = def`.
- The interval is **inclusive**: `[def, last_use]`.

Two values **conflict** when their intervals share at least one index.

Inclusive endpoints mean an op's output never shares space with its own inputs: at the op that reads `A` for the last time, `A` and the op's result are both live. This rules out in-place ops (for example relu writing over its input). That is a deliberate v1 limitation, listed under non-goals.

## What is planned (decisions D2, D4)

- **D2.** Only intermediates live in the arena. Graph inputs and `forge.const` weights are external (owned by the caller or the weight store). Graph outputs are planned, with `last_use` extended to the final op so the result is still there when the program ends.
- **D4.** Sizes are exact bytes. Alignment is a parameter (default 64 bytes in code): every offset is rounded up to a multiple of it, and each size is rounded up too. The worked example below uses alignment 1 so the numbers stay readable.

## Allocator choice (decision D3)

Finding the best offsets is the NP-hard "dynamic storage allocation" problem, so we use a heuristic. Two candidates:

| | Greedy by size | Linear scan |
|---|---|---|
| Order of placement | Largest value first | In time order, by `def` |
| Placement rule | Lowest offset that avoids every already-placed value it conflicts with | Lowest free hole at that moment |
| Sees the whole graph first | Yes | No, decides as time advances |
| Weakness | Needs all intervals up front (fine, we compile ahead of time) | Holes left by dead values can be too small for the next big value |
| Origin | Used by production inference runtimes for arena planning | Register allocation (Poletto and Sarkar) |

**D3: implement greedy by size as the planner (T18). Implement linear scan only as a comparison in T20 if time allows.** Greedy by size can see every interval before it places anything, which is exactly our situation, so it is the better fit. Linear scan earns its place as the "what would the simple approach give" baseline. T20 also compares both against the no-reuse sum.

**Algorithm (greedy by size).**
1. Compute the interval and size of every planned value.
2. Sort by size descending. Ties break on earlier `def` (every value has its own `def`, so this always decides), so the result is deterministic.
3. For each value in that order: collect the already-placed values whose intervals conflict with it, sorted by offset. Start at offset 0 and slide past any conflicting range that blocks it. The first gap big enough is its offset.
4. Peak = the highest `offset + size`.

Cost is O(n²) in the number of values, which is fine for graphs of this size.

## Worked example

Five values, an op chain with a skip connection (`A` is read again by the op that defines `D`):

| op index | defines | reads | size |
|---|---|---|---|
| 0 | A | input | 400 |
| 1 | B | A | 200 |
| 2 | C | B | 100 |
| 3 | D | C, A | 400 |
| 4 | E (output) | D | 100 |

Intervals: `A [0,3]`, `B [1,2]`, `C [2,3]`, `D [3,4]`, `E [4,4]`.

Bytes live at each index: 400, 600, 700, 900, 500. The highest is **900**, so no allocator can do better than 900. That number is the **lower bound**. The no-reuse sum is 1200.

**Greedy by size** (order: A, D, B, C, E) gives A at 0, D at 400, B at 400, C at 800, E at 0. Peak **900**, equal to the lower bound. `D` and `B` share the range 400 to 600 because their intervals do not overlap.

**Linear scan** (order: A, B, C, D, E) gives A at 0, B at 400, C at 600, D at 700, E at 0. Peak **1100**. When `D` arrives, `B` has died and left a 200-byte hole at 400 to 600, which is too small for a 400-byte value, so `D` goes past the end. Greedy by size avoided this by placing the big value `D` early.

These numbers come from a throwaway script, not from the future planner. T17 to T19 must reproduce them in the unit tests.

## Invariants (what the tests check)

Each one becomes a check in T19, run on every test graph and on randomly generated ones.

- **I1, no overlap.** For every pair of conflicting values, their address ranges `[offset, offset + size)` are disjoint.
- **I2, in bounds.** For every value, `offset + size <= peak`.
- **I3, alignment.** Every offset is a multiple of the alignment.
- **I4, lower bound.** `peak >= max over time of (sum of live sizes)`.
- **I5, no worse than no reuse.** `peak <= sum of all sizes`.
- **I6, determinism.** The same graph gives the same plan on every run.
- **I7, liveness is right.** Every read happens at an index in `[def, last_use]`, and `last_use` is exactly the last read (or `def` if there is none).

I1 is the one that matters most: if it fails, two live tensors overwrite each other and the model silently computes wrong numbers.

## Edge cases to cover

- A value that is never read: interval `[def, def]`, still gets space for the op that writes it.
- A graph output also read by a later op: `last_use` is the end of the program either way.
- The same value returned twice (the importer allows it): planned once.
- Zero-size values: skipped, with offset 0.
- Two values of equal size: the earlier `def` is placed first, so the plan is deterministic. (Equal intervals cannot happen: each op defines one value.)
- A single-op graph, and a graph with no intermediates: peak 0.
- Many tiny values mixed with one huge one.

## Non-goals (deliberately out of scope)

- **In-place reuse** (an op overwriting its own input). It needs per-op aliasing information.
- **Views and aliases.** `forge.transpose` is treated as a normal op that produces a new buffer. Real compilers fold or alias it. We do not.
- **Dynamic shapes.** Sizes must be known at compile time.
- **Optimal packing.** We accept a heuristic and report the gap to the lower bound.
- **Multi-device or multi-stream scheduling**, and anything GPU-specific.

## Mapping to later tasks

| Task | Piece |
|---|---|
| T16 | C++ structs for values and ops, and a loader for a toy-graph text file |
| T17 | Liveness (I7) with unit tests, reproducing the intervals above |
| T18 | Greedy-by-size allocator, reproducing 900 for the worked example |
| T19 | Peak calculator and the I1 to I6 checks |
| T20 | Benchmarks on three graphs against the no-reuse sum, plus the linear scan comparison |
| T21 to T23 | The same liveness and allocator over `forge` ops, as an MLIR analysis and pass |

## Open questions

- What is the toy-graph text format? Decided in T16.
- Should constants ever count toward peak memory reporting? Currently no (D2). Revisit in T20 if the write-up wants a "total resident memory" number.
