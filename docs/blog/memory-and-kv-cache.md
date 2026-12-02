# Memory planning at compile time, the KV cache at run time: one idea, two allocators

*Draft, unpublished. The compile-time numbers are from a real compiler on a CPU; the KV-cache numbers are from a simulator, and I say so where it matters.*

A neural network needs memory for values that live a short time, and how you hand that memory out decides how much hardware you need. I built two allocators for two versions of the problem: one that plans at compile time, when every lifetime is known, and one that serves a language model at run time, when nothing is.

## Compile time: when you know everything

Every intermediate value in a graph is born at the op that makes it and dies after its last reader. Draw it with time across and address up: each value is a rectangle whose width is its lifetime and whose height is its size. Values that are never alive together can share bytes. Planning is packing those rectangles into the smallest arena.

The problem is NP-hard in general, so I used a heuristic from production inference runtimes: place values largest first, each at the lowest offset that avoids every already-placed value it overlaps in time. Intervals are inclusive, which means an op's output never shares bytes with its own inputs; that rules out in-place operations, and I listed it as a limitation instead of hiding it.

Results on four small models:

| model | one buffer each (KiB) | arena (KiB) | lower bound (KiB) |
|---|---:|---:|---:|
| mlp-2 | 17.0 | 12.0 | 12.0 |
| mlp-4 | 683.2 | 320.0 | 320.0 |
| convnet-3 | 1,131.4 | 360.0 | 360.0 |

The arena is 29 to 68% smaller and equals the lower bound (the most bytes alive at once, which no allocator can beat) on all four. Those graphs are chains, which is why a greedy heuristic can be exactly optimal; I do not claim it is in general.

Two checks gave the numbers weight. First, each model is replayed in an interpreter that writes every result to its planned offset in an arena filled with NaNs and reads every operand back from it: a plan that let two live values overlap would corrupt one, and a read of bytes never written would give a NaN. All models reproduce PyTorch's answer. Second, the finding I did not expect: the program that actually runs uses 1.8 to 3.1 times the arena, because the lowering to LLVM does its own bufferization and does not consult the plan. **The planner works; the CPU path does not use it yet.** And in a linear model most of the planned bytes are transposed copies of the weights (71 to 86%), so a pass that folds those would help more than any allocator.

## Run time: when you know nothing

A language model keeps a key and a value for every token it has seen, in every layer: the KV cache. It grows one token per step, and how long a request will get is unknown when it starts. Reserve the maximum length for everyone and most of the memory sits empty; reserve exactly and you need the future.

PagedAttention's answer is the one operating systems use for virtual memory. Memory is cut into fixed-size blocks, handed out as a sequence grows, and found through a per-sequence block table. My allocator is a pool with a LIFO free list (deterministic, so the C++ can be checked block for block against a reference), a block table per sequence, reference counts, and fork with copy on write. The waste is bounded: less than one block per sequence, on average `(B - 1) / 2` slots for block size B.

When memory runs out the scheduler preempts the latest arrival, all of its blocks or none, and recomputes it later. Admitting until memory is completely full causes a lot of that, so a small safety margin helps: keeping 4% of the pool free cut preemptions from 1.39 to 0.26 per request on a ShareGPT-like workload, for about 2% of the batch size. I chose 4% as the margin with the smallest worst-case loss across the workloads I tried, which is not the same as a measured optimum.

On that workload, in a simulator, with the memory of the paper's OPT-13B:

| measure | paged | contiguous |
|---|---:|---:|
| memory holding tokens | 95.4% | 19.7% to 50.5% |
| requests batched | 34.3 | 7.0 to 18.0 |
| request rate before latency triples | 2.0× to 6.4× | 1× |

Contiguous allocation holds tokens in at most about half the memory even when it knows every length, because a request holds its whole reservation from the start and the free space is cut into holes.

## The same idea

| | compile time | run time |
|---|---|---|
| lifetimes | known | unknown |
| unit | any size, at an offset | a fixed block, found by a table |
| waste | holes between buffers | under one block per sequence |
| tool | a packing heuristic | a free list and a block table |

Both turn "how long will this live" into a data structure. The planner can use the answer because it is known; the KV cache has to give up the answer and make waste small and bounded instead.

## What went wrong, and what caught it

- **A deadlock in my own design.** The scheduler rejected a request only if it exceeded memory, but with a safety margin the largest admissible request is smaller, so a request in between waited forever. The Python reference model had the same flaw, so comparing the two could not see it. An independent property in the C++ tests (every request must finish or be rejected) did. Two implementations that agree can be wrong together.
- **A claim that was wrong.** The design said a buddy allocator strands more memory than first fit. Measured, it strands less and loses more to rounding every reservation up to a power of two.
- **A cost I did not charge.** The paper measures its paged attention kernel 20 to 26% slower than a contiguous one. The simulator charges nothing for the kernel, so the real advantage is smaller. I do not know by how much, because it depends on how much of a step the kernel is.

## What it does not show

The KV-cache work is a simulation of allocation and scheduling: no model, no kernel, no GPU, time counted in decode iterations. Lengths are log-normal with the paper's means and a spread I chose, and no workload shares prefixes, so the paper's savings from parallel sampling are not reproduced. It says how *allocators* compare, not how a serving system performs. The compile-time planner is on small chains and is not used by the CPU program.

Design notes, benchmarks and every caveat are in the repository: `docs/memory-planner-design.md`, `docs/writeup.md`, `docs/kv-cache-writeup.md`.
