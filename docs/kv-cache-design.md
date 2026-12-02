# KV-cache manager: design (T38)

The design of the paged KV-cache allocator that milestone M6 builds (T39 to T42). The results and their limits are summarized in [kv-cache-writeup.md](kv-cache-writeup.md): a block table, a free list, preemption, fragmentation metrics, and the simulator that compares it with contiguous allocation. The C++ allocator, scheduler and simulator exist (`standalone/kv_cache/`, T39 to T41). This note began as the design and has an **executable reference model** of everything below, in [`python/tests/kv_reference.py`](../python/tests/kv_reference.py), with its tests in [`test_kv_design.py`](../python/tests/test_kv_design.py). Every table in this document is produced by that code, and a test checks each row, so the numbers cannot drift. The C++ implementation is tested against it, step by step.

## Where the facts come from

- **The PagedAttention paper** (Kwon et al., SOSP 2023, arXiv 2309.06180). I read the sections I rely on (2, 4.1 to 4.5, 6.1 to 6.3, 7.2, 7.3, Table 1, Figures 2, 6, 8, 11, 13, 18, 19) directly in the PDF. The one exception is §3 (800 KB per token), which comes from a verbatim reading of the paper's HTML version made by a subagent; I did not re-read it in the PDF. Facts from the paper are marked **[paper §x]**.
- **vLLM's source code** is not part of this: where I recall an implementation detail the paper does not state, it is marked **[recalled]** and is not verified.
- **The study notes (T37) have not been written**, so this design was not checked against them.
- **My own choices** are marked as decisions (D1 to D12), each with the alternatives it was chosen against.

## The problem, and how it relates to the rest of ForgeML

A language model keeps, for every token it has seen, a key and a value vector in every layer: the **KV cache**. It grows by one token per decode step, and **how long a sequence will get is not known when it starts**. That is the opposite of what the memory planner ([memory-planner-design.md](memory-planner-design.md)) deals with: there, every tensor's lifetime is known at compile time and the planner packs them into one arena. Here lifetimes are known only after the fact, so the allocator has to work at run time and cannot plan.

Reserving the maximum length for every sequence wastes most of the memory; the paper measures that only 20.4 to 38.2% of KV-cache memory holds token states in the systems it compares with, and 96.3% in vLLM **[paper §1, Figure 2]**. PagedAttention's answer is the one operating systems use: fixed-size blocks (pages), allocated on demand, found through a per-sequence table **[paper §4.2]**.

## Scope

**In:** the block pool, free list, block tables, reference counts and copy on write; admission and preemption; the fragmentation metrics; contiguous baselines; a trace-driven simulator and the benchmark of paged against contiguous.

**Not in:** an attention kernel (the paper's block-wise computation, §4.1, is a kernel concern), a GPU or NPU, a real model, swapping to CPU memory, prefix caching, multi-GPU. The allocator manages **token slots** as opaque units; `bytes_per_token` only converts to bytes.

## Units

- A **token slot** holds the KV of one token, across all layers and heads. Its size is `2 x hidden x layers x bytes`. For OPT-13B in fp16 that is `2 x 5120 x 40 x 2 = 819,200 B = 800 KiB` **[paper §3]**.
- A **block** holds `B` token slots. A **physical block** is a block of the pool, numbered `0..N-1`; a **logical block** is the `i`-th block of a sequence.
- **Capacity** is `N x B` slots. The paper's OPT-13B on an A100 40GB has 12 GiB for KV cache, which is `12 x 2^30 / 819,200 = 15,728` slots, the "15.7K" of its Table 1. A test checks that arithmetic.

## Decisions

| | decision | alternatives | why |
|---|---|---|---|
| **D1** | Block size `B` is a parameter, default **16** | 1; 32 to 128 | Default 16 in the paper, best performance at 16 to 128 on ShareGPT and 16 to 32 on Alpaca, worse beyond that on short sequences **[paper §7.2, Figure 18b]**. The simulator below shows the memory cost is exactly `(B-1)/2` slots per sequence, so memory alone favours `B = 1`; the paper's other force, kernel efficiency on larger blocks, is not in the simulator. 16 is also the smallest tile the ForgeML tile function makes (`min_tile`), which is a coincidence, not a requirement. |
| **D2** | The allocator manages slots; one block table per sequence, covering all layers and heads | Separate blocks per layer and head | One table is simpler. The paper notes both layouts perform the same and that it chose the other for implementation ease **[paper §4.1, footnote]**; that is a kernel-side layout and does not change the allocator. |
| **D3** | Free list is a **LIFO stack**, initially so that block 0 is handed out first | FIFO queue; a bitmap | O(1), and the order is fully deterministic, which lets the C++ be tested against the reference block for block. FIFO becomes the better choice only with prefix caching (least recently freed first). |
| **D4** | Block table = list of physical block ids + token count. The fill of the last block is derived: `tokens - (blocks - 1) x B` | A `#filled` per block | The paper records `#filled` per entry **[paper §4.2, Figure 6]**; since blocks fill left to right, only the last can be partial, so one count per sequence carries the same information. |
| **D5** | **Reference counts** on blocks, `fork` and **copy on write** at block granularity, in T39 | Add them later | Parallel sampling and beam search share blocks, and a block is copied only when a sequence writes to a shared, non-full block **[paper §4.4, Figures 8 and 9]**. The refcount array costs nothing without sharing. The simulator does not use forks in M6; the allocator tests do. |
| **D6** | **Admission**: first come, first served; admit the head of the queue if `blocks_needed(tokens + 1) <= free - reserve - watermark` | Shortest first; skipping a head that does not fit | FCFS is the paper's policy **[paper §4.5]**. `+1` is the token its prompt phase generates. `reserve` is the blocks the running sequences need this step (see the bug below). `watermark` is a safety margin. |
| **D7** | **Preemption**: while the running sequences' demand for new blocks exceeds the free blocks, preempt the **latest arrival**, **all or nothing** (every block of the victim), and **recompute** it later | Swap to CPU; preempt the largest; preempt part of a sequence | The paper preempts the latest arrivals first, evicts all blocks of a sequence or none because all of a sequence's blocks are needed together, and offers swapping or recomputation **[paper §4.5]**. Recomputation needs no CPU-memory model, and the paper finds the two comparable at block sizes 16 to 64 **[paper §7.3]**. The cost of recomputation is reported as a metric (`recomputed tokens`), not hidden. |
| **D8** | `watermark` is a parameter in blocks. **Default: 4% of the pool, rounded up** (`default_watermark_blocks`: 40 of 983 blocks) | 0; 1%; 5% | The paper does not give one; I recall vLLM having a small default, about 1% **[recalled, unverified]**. Chosen by the study below (T40): the margin with the smallest worst-case loss of throughput across two workloads and every prefill speed tried, **at most 2.7%**; no margin loses up to 20.5%. A default for a saturating load, not a law. |
| **D9** | Contiguous baselines: **max**, **pow2**, **oracle** reservation, placed **first fit with coalescing** | Buddy allocator, as the paper | These are the paper's Orca variants **[paper §6.1]**. The paper's baselines use a buddy allocator. A buddy allocator rounds every reservation up to a power of two, which is more internal fragmentation (T42 measured 26% against 0% for oracle reservation, at a smaller stranded share), so the first-fit baselines are the kinder ones and a paged advantage measured against them is conservative. T42 built the buddy allocator as well and reports both. |
| **D10** | **Simulator**: trace-driven, in C++ next to the allocator; workloads generated in Python | A Python simulator; a C++ generator | The simulator must run the allocator that is tested. A trace file (below) separates the two languages, and the reference model checks the C++ on the same trace. |
| **D11** | **Time** is the decode iteration: a step costs `1 + prefill / phi`, where `prefill` is the prompt-phase tokens it ran (new prompts and recomputed sequences) and `phi` is the number of such tokens that cost as much as one decode iteration. `phi` is a parameter; 0 means prefill is free | A constant cost per recomputed token | `phi` depends on the hardware and the model and is not measured here, so any single value would be invented. Scheduling does not depend on time, so a run records its prefill per step and the elapsed time is computed afterwards for any `phi`: the study sweeps it from 64 to 4096 and free. |
| **D12** | A token's KV is stored for **every** generated token, including the last | Store all but the last | Simpler, and the error is at most one slot per sequence. A request is `prompt + output` slots long, not `prompt + output - 1`. |

## Data structures

```text
 pool (N physical blocks)                     sequence 1                     sequence 2
 +----+----+----+----+----+----+              tokens = 11                    tokens = 6
 | 0  | 1  | 2  | 3  | 4  | 5  | ...         block table [2, 3, 5]          block table [0, 1]
 +----+----+----+----+----+----+                      |  |  |                         |  |
   ^    ^    ^    ^         ^                       logical 0 1 2                   logical 0 1
   |    |    |    +---------+--- seq 1 owns 2, 3, 5                                   (2 of 4 slots used)
   |    +----+--- seq 2 owns 0, 1
   free list (a stack): [4, 6, 7, ...]            ref[b] = how many tables list block b
```

- **Pool**: `N = capacity / B` blocks; `ref[N]`; the free stack.
- **Per sequence**: the block table (physical ids in logical order) and the token count.
- **Contiguous allocator** (baselines): a list of free extents, sorted, with coalescing; one extent per sequence, sized at admission by the policy (max: the model's maximum length; pow2: prompt plus the output rounded up to a power of two; oracle: prompt plus output).

## Operations

`blocks_needed(t) = ceil(t / B)`. A violated precondition is a bug (an assertion), not a status: "no space" is asked through queries, and the scheduler decides.

| operation | what it does |
|---|---|
| `can_admit(tokens, reserve)` | `blocks_needed(tokens) <= free - reserve - watermark` |
| `admit(seq, tokens)` | takes `blocks_needed(tokens)` blocks off the free stack, in order; `ref += 1` |
| `append_cost(seq)` | 1 if the last block is full, or is shared and not full (it must be copied); else 0 |
| `append(seq)` | stores one token: a new block if the last is full, a copy first if the last is shared and not full |
| `fork(parent, child)` | the child's table is the parent's; every block's `ref += 1`; nothing is allocated |
| `release(seq)` | `ref -= 1` on every block of the table; a block whose count reaches 0 goes back on the free stack |
| `blocks_free()`, `allocated(seq)`, `filled(seq)`, `largest_free()` | the accounting the metrics use |

## One step of the scheduler

Each step is one decode iteration. In this order:

1. **Make room.** `demand` = the sum of `append_cost` over the running sequences. While `demand > free`: preempt the latest-arrived running sequence (release all its blocks; it goes back into the waiting queue **in arrival order**).
2. **Admit.** Compute `reserve = demand` of the sequences still running. While the head of the waiting queue fits (`can_admit(length + 1, reserve)`): admit it. A request that was preempted has `length = prompt + generated so far`: its tokens go through the prompt phase again (that is the recomputation).
3. **Decode.** Every running sequence that was not just admitted stores one token. The ones that have generated all their output leave and are released.

A request with `prompt + output` greater than the longest sequence the allocator can ever admit (`max_admissible`: for the paged allocator the pool **less the watermark**, `(N - W) x B`; for the contiguous ones the capacity) or than the maximum length could never be admitted and is **rejected** on arrival. That makes a deadlock unreachable: with nothing running the memory is empty, and every request that was let in fits it. (The first version of this design rejected only above the capacity, so a request between `(N - W) x B` and the capacity waited for ever. The C++ scheduler's tests found it; the reference model had the same flaw, so comparing the two could not.) The check that stops the run with an error if nothing is running and the head cannot be admitted stays, as a guard against an allocator that breaks the promise.

**Property, not a rule:** a step that preempts admits nothing. The victim is the latest arrival, so it heads the queue; it held `b` blocks and had demand `c` (0 or 1); the loop stops as soon as the demand fits, so at most `b + c - 1` blocks are spare; re-admitting it needs `b + c`. Nothing else is ahead of it (FCFS admits in arrival order). A test checks this on random workloads, and the mutation that removes the guard survives for that reason: it is equivalent.

**A bug the reference model found.** My first version admitted waiting requests into whatever was free after step 1, which could take the blocks the running sequences had just been promised, and then a running sequence could not grow. Admission must leave `reserve` free. This is what a watermark approximates in practice, and here it is exact; `test_running_sequences_are_served_before_new_ones` pins it.

## Fragmentation metrics

At the end of a step, in token slots, over the running sequences `s`, with `alloc(s)` the slots allocated to it, `stored(s)` the tokens in it, and `final(s) = prompt + output` (known to the simulator, never to the allocator):

| category | definition |
|---|---|
| **token states** | `sum stored(s)` |
| **reservation** | `sum max(0, min(alloc(s), final(s)) - stored(s))`: allocated slots that this sequence will still fill |
| **internal fragmentation** | `sum max(0, alloc(s) - final(s))`: allocated slots that will never be filled |
| **unallocated** | `capacity - sum alloc(s)`: free |

They sum to the capacity (a test checks it at every step). **External fragmentation** is separate: `free slots - largest free extent`, the free slots that cannot hold a request because they are scattered. It is 0 for fixed-size blocks by construction, since the table maps any free blocks, and it is the thing contiguous allocation suffers.

These are the paper's categories **[paper Figure 2]**, with one difference: the paper's "external fragmentation and others" is here split into `unallocated` and the stranded part of it.

**Averaging.** Only over **saturated** steps, those that end with a request still waiting: memory, not the arrival of requests, was the limit. (If no step is saturated the workload is too small to fill the memory, and asking for the saturated average is an error, not a zero.) The system metrics are the mean batch (running sequences), steps to finish, preemptions per request, and recomputed tokens divided by useful tokens.

**Prediction.** With fixed-size blocks, the unfilled slots of a sequence are the empty part of its last block, `(B - 1) / 2` on average if its fill is uniform, and at most `B - 1` (the paper's "within one block" **[paper §4.3]**). The reference model gives exactly that (below).

## The simulator (T41)

Two programs and a file between them. **`forge-kv-workload`** (Python) writes a workload as a trace file; **`kv_sim`** (C++) reads it and runs the allocator and scheduler above. All the randomness is in the first; the second draws none, so the same trace and options always give byte-identical output. (The C++ standard library's random engines are specified exactly but its distributions are not, which is why the C++ never draws.)

```bash
cd python
uv run forge-kv-workload --preset sharegpt --n 1000 --seed 1 -o sharegpt.trace
../build/kv_cache/kv_sim --trace sharegpt.trace --allocator paged
../build/kv_cache/kv_sim --trace sharegpt.trace --allocator contiguous-max --json --steps steps.csv
```

**The trace file** (`# forge-kv-trace v1`): the first line is exactly that; other `#` lines and blank lines are ignored; every other line is one request, `id,arrival,prompt,output`: four non-negative integers separated by commas (spaces and `\r\n` are fine). `id` is unique, `arrival` is the step the request arrives at, `prompt` and `output` are at least 1. Lines may be in any order: the simulator orders requests by `(arrival, id)`. A bad file is an error that names the line and the problem (`line 4: duplicate id 0`), and the Python and C++ readers give the same message for the same file (a test runs both on fourteen malformed files).

**The generator.** Prompt and output lengths are log-normal with a given mean and shape `sigma`, redrawn if `prompt + output` exceeds the maximum length (2048), so the means come out a little lower than asked. The presets use the means of the paper's datasets **[paper Figure 11]**: ShareGPT 161.31 in and 337.99 out, Alpaca 19.31 and 58.45. The paper's histograms are not available, so `sigma` is my assumption (1.0 and 0.7, ShareGPT being the more variable) and the results depend on it. Without `--rate` all requests arrive at step 0 (a saturating load); with `--rate R` they arrive by a Poisson process of `R` requests per step, as the paper does for its datasets, which have no timestamps **[paper §6.1]**. Arrivals have a random stream of their own, so choosing an arrival process never changes the lengths.

**`kv_sim`** options: `--trace FILE` (`-` for standard input), `--allocator paged|contiguous-max|contiguous-pow2|contiguous-oracle`, `--capacity-tokens N` (default 15,728), `--block-size B` (16; must divide the capacity), `--watermark W|default` (blocks; default is 4% of the pool, D8), `--max-len M` (2048), `--phi P` (the cost model of D11; 0 means prefill is free), `--steps FILE` (one CSV row per step), `--json`, `--check` (verify the allocator's invariants after every step). Exit status 0, 1 for a bad trace file, 2 for a bad option; option errors are reported before any file is read.

**Output.** A summary, as text or JSON: the steps, requests finished and rejected, preemptions, recomputed tokens, tokens generated, elapsed time and throughput under `--phi`, the mean batch and the four memory categories over the saturated steps, and the share of memory stranded in holes. If no step was saturated, they are reported as absent, not as zero: the workload was too small to fill the memory. `--steps` writes `step,batch,filled,reserved,internal,unallocated,external,saturated,prefill,events` per step (events as `admit 3;preempt 5`, or `-`).

**Checked against the reference model**: for the worked example, for random small workloads, and for ShareGPT-like traces on the memory of the paper and Alpaca-like traces with Poisson arrivals, with all four allocators, the per-step table and every total of `kv_sim` equal those of the Python reference exactly (`python/tests/test_kv_scheduler.py`). It does 20,000 requests (183,000 steps) in about 2.4 seconds.

## Worked example

6 blocks of 4 slots (24 slots), three requests arriving at step 0: A (prompt 5, output 5), B (4, 7), C (3, 6). Admission takes `prompt + 1` slots: A needs 2 blocks, B 2, C 1.

| step | events | A | B | C | free stack |
|---|---|---|---|---|---|
| 0 | admit A, B, C | [0, 1] | [2, 3] | [4] | [5] |
| 1 | | [0, 1] | [2, 3] | [4, 5] | [] |
| 2 | | [0, 1] | [2, 3] | [4, 5] | [] |
| 3 | A needs a block, none is free: **preempt C** (the latest) | [0, 1, 5] | [2, 3] | waits | [4] |
| 4 | A finishes | | [2, 3, 4] | waits | [0, 1, 5] |
| 5 | admit C again: its 6 stored tokens are recomputed, it needs `blocks_needed(7) = 2` | | [2, 3, 4] | [5, 1] | [0] |
| 6 | B finishes | | | [5, 1] | [0, 2, 3, 4] |
| 7 | C finishes | | | | all six |

It takes 8 steps, with 1 preemption and 6 recomputed tokens. With max-length reservation each request would reserve all 24 slots, so one runs at a time and the same work takes **18 steps**. After step 2, 21 of the 24 slots hold tokens, 3 are reserved for later (B has 1 and C has 2 unfilled), and none are internal fragmentation or unallocated. A test pins every row.

## What the reference model shows

OPT-13B's memory: 15,728 slots, maximum length 2048, `B = 16` (983 blocks), all requests arriving at step 0, saturated steps only. "Token" is the token-state share of the capacity.

**ShareGPT-like, 1000 requests** (mean 153 in and 298 out after the length cap):

| allocator | batch | steps | token | reservation | internal | unallocated | stranded | preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| contiguous, max | 7.0 | 43,021 | 19.7% | 12.7% | 58.7% | 8.9% | 0.0% | 0 |
| contiguous, pow2 | 13.9 | 22,194 | 38.9% | 25.2% | 20.0% | 15.8% | 10.7% | 0 |
| contiguous, oracle | 18.1 | 17,347 | 50.7% | 32.9% | 0.0% | 16.4% | 12.1% | 0 |
| **paged, B=16** | **34.9** | **9,484** | **97.2%** | 1.6% | 0.0% | 1.1% | 0.0% | 1,318 |

**Alpaca-like, 3000 requests**: batch 7.0, 93.1, 125.8 and **222.8** in the same order; paged has 89.3% token states.

How this compares with the paper, so that the model can be trusted for what it is used for:

| | paper | reference model |
|---|---:|---:|
| Max reservation: requests batched, both datasets (Figure 13) | 7.00 | **7.0** (`15,728 // 2048`) |
| Max: token states / internal / external and others (Figure 2) | 20.4 / 57.3 / 8.9% | 19.7 / 58.7 / 8.9% |
| Paged: token states (Figure 2) | 96.3% | 97.2% |
| Order of batch sizes (Figure 13) | Max < Pow2 < Oracle < vLLM | **the same**, on both datasets |
| vLLM over Max, ShareGPT (Figure 13a) | 4.3x | 5.0x |
| Pow2 and Oracle batch, ShareGPT | 9.81, 13.62 | 13.9, 18.1 |

The model agrees where the comparison is structural (Max is `capacity // max_length` by construction) and where fragmentation is measured. It does **not** reproduce the paper's absolute batch sizes for Pow2, Oracle and vLLM (30.42): the paper's requests arrive at 2 requests per second against a real GPU, mine all at once, and its allocator is a buddy allocator. As designed (D9), my first-fit baselines are the better ones. (T42 added the buddy allocator; with it the baselines batch 10.3 and 13.7 requests against the paper's 9.81 and 13.62, [kv-cache-benchmark.md](kv-cache-benchmark.md).)

**Block size** (ShareGPT-like, memory fixed): the unfilled slots per sequence are exactly `(B-1)/2`.

| B | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| batch | 35.5 | 35.5 | 35.4 | 35.2 | 34.9 | 34.2 | 33.0 | 30.8 | 27.4 |
| token states | 98.9% | 98.8% | 98.6% | 98.1% | 97.2% | 95.5% | 92.4% | 86.7% | 77.0% |
| unfilled per sequence | 0.0 | 0.5 | 1.5 | 3.5 | 7.5 | 15.5 | 31.5 | 63.4 | 128.1 |

Memory alone prefers the smallest block, as predicted (D1). The simulator cannot choose `B`: that needs the kernel's cost, which it does not model.

**Watermark** (ShareGPT-like, `B = 16`), the cost of admitting with no margin:

| watermark | % of pool | batch | steps | preemptions per request | recomputed / useful tokens |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0% | 34.9 | 9,484 | 1.32 | 55.4% |
| 10 | 1.0% | 34.8 | 9,487 | 0.78 | 33.3% |
| 25 | 2.5% | 34.5 | 9,576 | 0.42 | 18.5% |
| **50** | **5.1%** | 33.8 | 9,752 | 0.14 | 7.1% |
| 100 | 10.2% | 32.4 | 10,139 | 0.03 | 1.9% |
| 200 | 20.3% | 29.1 | 11,065 | 0.00 | 0.2% |

With no margin the allocator over-admits and then preempts as the sequences grow, and the recomputed work is more than half the useful work. That table charges recomputation nothing; the next one charges it (D11).

**Choosing the default watermark (T40).** Throughput, in tokens generated per decode iteration of time, by watermark and by `phi` (ShareGPT-like, 1000 requests; the best of each column among these rows in bold). The best margin depends on how expensive recomputation is: about 5% of the pool when prefill is slow, about 1% or none when it is fast.

| watermark | % of pool | phi = 64 | phi = 256 | phi = 1024 | phi = 4096 | prefill free |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0% | 18.93 | 27.00 | 30.22 | 31.15 | **31.47** |
| 10 | 1.0% | 20.99 | 27.97 | **30.51** | **31.22** | 31.46 |
| 25 | 2.5% | 22.51 | 28.43 | 30.43 | 30.98 | 31.17 |
| 50 | 5.1% | **23.62** | **28.50** | 30.05 | 30.46 | 30.60 |
| 100 | 10.2% | 23.58 | 27.72 | 28.99 | 29.32 | 29.44 |
| 200 | 20.3% | 22.17 | 25.59 | 26.61 | 26.88 | 26.97 |

Since `phi` is not known, the default is the watermark that loses least in the worst case. The **regret** of a watermark is the throughput it loses against the best watermark for that workload, seed and `phi`; the table gives the worst regret over `phi` = 64, 128, 256, 512, 1024, 4096 and free, two seeds per workload.

| watermark | % of pool | all workloads | ShareGPT-like | Alpaca-like |
|---:|---:|---:|---:|---:|
| 0 | 0.0% | 20.5% | 20.5% | 10.6% |
| 10 | 1.0% | 11.9% | 11.9% | 3.4% |
| 20 | 2.0% | 6.5% | 6.5% | 1.1% |
| 30 | 3.1% | 3.5% | 3.5% | 1.9% |
| **40** | 4.1% | 2.7% | 2.0% | 2.7% |
| 50 | 5.1% | 3.5% | 2.8% | 3.5% |
| 75 | 7.6% | 5.4% | 4.4% | 5.4% |
| 100 | 10.2% | 7.2% | 7.2% | 7.0% |

**40 blocks (4.1% of the pool) has the smallest worst-case regret, 2.7%**; anything from 3% to 5% stays within 3.5%, and no margin loses up to 20.5%. Limits of this choice: one pool size, a load that arrives all at once, two length shapes, and a `phi` range I picked (I recall a 13B model on an A100 prefilling a few hundred tokens in the time of one decode iteration, which would put `phi` in the low hundreds; **[recalled, unverified]**). The margin stays a parameter.

## Invariants (what the tests check)

The reference model asserts these after every step (`check()`), on random workloads and on the paper-sized ones, and the C++ must as well.

- **I1.** Every block is either free (once, on the stack) or referenced; none is both or neither.
- **I2.** `ref[b]` equals the number of block tables that list `b`.
- **I3.** A sequence has exactly `ceil(tokens / B)` blocks.
- **I4.** `0 <= allocated - filled < B` for every sequence: waste stays within one block.
- **I5.** Contiguous: the free extents and the reserved ones tile the capacity exactly, with no gap and no overlap, and free extents are coalesced.
- **I6.** When every sequence has been released, every block is free and every `ref` is 0.
- **I7.** The four categories sum to the capacity at every step.
- **I8.** A sequence's tokens are `prompt + generated`, also after being preempted and resumed.

## Edge cases

- A request that fits the empty memory but not alongside the others waits (head of the line); one that never fits is rejected.
- A fork whose last block is full needs no copy to grow, only a new block; one whose last block is shared and not full copies it first.
- A preempted request that is also the oldest waiting one resumes first.
- A watermark as large as the pool admits nothing: every request is rejected, nothing hangs. A request longer than `(N - W) x B` is rejected the same way.
- A workload too small to saturate the memory has no saturated average: an error.
- An output of 1 token: admitted, generated at admission, finished in the same step.

## Plan for T39 to T42, with acceptance criteria

| task | builds | done when |
|---|---|---|
| **T39** | `standalone/kv_cache`: pool, free stack, block tables, refcounts, `fork`/copy on write, `release`; tests | I1 to I4 and I6 hold under randomized operation sequences, and the block tables and free stack equal the reference model's, step for step, on the worked example and on random traces |
| **T40** (done) | admission, preemption by recomputation, the watermark, the contiguous baselines, the metrics | the scheduler reproduces the worked example; preempting steps admit nothing; the preemption and recomputation counts equal the reference model's on the same traces; a default watermark is chosen with a stated cost model |
| **T41** (done) | the trace-driven simulator and the workload generator | identical per-step output to the reference model on at least the two datasets-like traces and the example; deterministic; a trace file format with a test |
| **T42** (done) | the benchmark and charts | the table above reproduced by the C++, with Max exactly `capacity // max_length`, paged token states above 95% on the ShareGPT-like trace, the batch order Max < Pow2 < Oracle < paged on both traces, and unfilled slots per sequence within 0.5 of `(B-1)/2` |

## T39: what was built

`standalone/kv_cache/` has the allocator (`block_allocator.h` is its interface), its C++ tests, and `kv_trace`, a tool that replays an operation script and prints the full state after each step. `python/tests/test_kv_allocator.py` runs the **same operations** on the reference model and on `kv_trace` and requires the free stack, every reference count and every block table to be identical after every step. The streams it replays are the real ones: the scheduler of the reference model on the worked example and on a loaded workload (with preemptions), and random streams with forks and copy on write. `just kvcache` builds and tests it, and `just check` runs it before the Python tests.

Where it differs from, or adds to, the design above:

- **`append` returns an `AppendResult`**: the block newly taken and, on a copy on write, the block it was copied from. The design had no return value; a caller that owns the KV data needs it to copy. The reference model returns the same pair and the comparison checks it.
- **`check()` verifies I1 to I3.** I4 (less than a block of waste per sequence) follows from I3, so it cannot fail on its own and has no check of its own.
- **A violated precondition aborts** with the condition printed (`KV_REQUIRE`), as designed; the tests check it in a child process.
- **Admission control, preemption, the watermark policy and the metrics are not here**: that is T40. The allocator only answers `can_admit` and `append_cost`.

## T40: what was built

`standalone/kv_cache/` gained the contiguous baselines (`contiguous_allocator.h`: max, pow2 and oracle reservation, first fit with coalescing), a common interface so one scheduler runs both kinds (`kv_allocator.h`), and the scheduler (`scheduler.h`: `simulate`, which implements the step algorithm above and returns a per-step record and the totals, `SimResult::elapsed(phi)` for the cost model, `default_watermark_blocks`). In T40 a small harness, `kv_sched`, ran it on a script so that `python/tests/test_kv_scheduler.py` could require the output to equal the reference model's, line for line: the worked example, 25 random small workloads on the paged allocator, 45 on the three baselines, and paper-sized runs on 983 blocks of 16 for all four allocators and three watermarks. T41 replaced the harness with the real simulator (above), and the same tests now run through it.

- **A flaw in this design, found and fixed:** the rejection rule (above). It needed `max_admissible()` on the allocator.
- **The deadlock became unreachable**, as argued above; the guard stays and is tested with an allocator that lies.
- **The scheduler was a library**: the program, the trace format and the generator are T41 (above).
- **Not built:** swapping, prefix caching. (Buddy placement for the baselines was built in T42.)

## T41: what was built

`kv_sim` (C++), the trace format with a reader in each language (`trace.h`, `forge_importer/kv_workload.py`), and the seeded generator with its command, `forge-kv-workload`. The generator is now the only source of workloads: the reference model's own `workload()` calls it, so the tables of this document, the differential tests and the files `kv_sim` reads all come from the same code, and the tables did not change when it moved there.

- **`kv_sched` is gone**: the tests that compared the C++ scheduler with the reference now go through `kv_sim` and real trace files, so the file format and the command line are part of what is compared.
- **Found while building it:** `kv_sim` first read the trace before validating its options, so a bad `--allocator` reported "cannot open file"; options are now checked first. And the explicit `\r` removal in the C++ reader was dead code (`strip()` already trims it), which a mutation of it showed, so it was removed.
- **The waiting queue became a deque**, so that taking the front is cheap: a vector erased from the front made the cost grow with the square of the queue.
- **Not built:** open-loop request rates measured in seconds (arrivals are in steps), a closed-loop client, real dataset files (the generator only matches the paper's means), swapping. (Buddy placement was added in T42.)

## T42: what was built

The benchmark ([kv-cache-benchmark.md](kv-cache-benchmark.md)): `forge-kv-benchmark` runs four experiments through `kv_sim` (both datasets with five seeds, the spread `sigma`, a request-rate sweep, the block size), stores the raw results in `docs/data/kv-cache-benchmark.json`, and draws five SVG charts into `docs/img` with a small dependency-free chart library. Every table and chart is computed from the results file, and a test regenerates them and requires them to match, and re-runs the whole benchmark (ten seconds) and requires the same file.

What it added to the simulator, each compared with the reference model like the rest:

- **A buddy allocator** for the baselines (`buddy_allocator.h`), the paper's placement. It strands *less* than first fit but rounds every reservation up to a power of two, which costs more (D9 above says so).
- **Per-request outcomes and latency**: when each request was admitted and finished, how often it was preempted, and the normalized latency the paper reports (`--requests`, and `normalized_latency_mean` and `_p95` in the JSON summary).
- **The waste per sequence** (`unfilled_per_sequence_saturated`), which the design predicts as `(B - 1) / 2`.

All the acceptance criteria above hold on the results, including the one that is thin: with the default margin the paged token-state share is 95.1% to 95.6% over five seeds, just over 95%. The benchmark found two flaws in what came before it: the explanation in D9 of why first fit is the kinder baseline was wrong (corrected above), and the chart library's default ticks on a log axis crashed (fixed).

## Risks and open questions

- **`sigma` is an assumption.** Real ShareGPT lengths are heavier-tailed than log-normal. T42 should report results for several `sigma` and, if the datasets can be used, the real histograms.
- **`phi` is a range, not a measurement.** The default watermark is robust across it, but a real `phi` could be outside it, and the best margin moves with it (above).
- **No prefix caching, no swapping.** Both are in the paper (§4.4 and §4.5); the free list order (D3) and the preemption design (D7) are the two decisions they would change.
- **Questions for you**: (1) is `fork` and copy on write in scope for M6 (the design has it in T39 but the benchmark does not use it)? (2) is a C++ simulator what you want, or is a Python one enough for the benchmark, with C++ only for the allocator? (3) is a default `B = 16` and a starting watermark of 5% acceptable until T40 measures?

## Reproduce

```bash
cd python
uv run python tests/kv_reference.py         # prints the tables of this document (about 5 seconds)
uv run pytest tests/test_kv_design.py       # the tests, which also check every table row here
```
