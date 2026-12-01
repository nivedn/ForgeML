# KV-cache manager: results and limits (M6, T43)

Milestone M6 built a paged KV-cache allocator, in the style of PagedAttention, and benchmarked it against contiguous allocation in a simulator. This page is the short version: what exists, what the results are, how far to trust them, and what they do not show. The full accounts are the [design](kv-cache-design.md) and the [benchmark report](kv-cache-benchmark.md).

## The problem in one paragraph

A language model keeps a key and a value vector for every token it has seen, in every layer: the KV cache. It grows by one token per decode step, and **how long a request will get is not known when it starts**. Reserving the maximum length for everyone wastes most of the memory; reserving the exact length needs the future. PagedAttention's answer is the one operating systems use for virtual memory: fixed-size blocks, allocated on demand, found through a per-request table. This is the dynamic counterpart of the [memory planner](memory-planner-design.md), which can plan because every lifetime is known at compile time.

## What exists

| | what | how it is checked |
|---|---|---|
| **Design** (T38) | decisions with their alternatives, the scheduling algorithm, the metrics, a worked example | an executable reference model in Python; every table of the design is produced by it and a test checks each row |
| **Block allocator** (T39) | pool, free list, block tables, reference counts, fork and copy on write (C++) | its state is compared with the reference model after every operation, on the real operation streams of a scheduler and on random ones |
| **Scheduler and baselines** (T40) | first come first served admission, preemption of the latest arrival, recomputation, a safety margin; contiguous allocation with first fit and with a buddy allocator | compared with the reference model step by step, for every allocator |
| **Simulator and workloads** (T41) | `kv_sim` reads a trace file; `forge-kv-workload` writes seeded workloads | the same comparison, through the real command line and file format; the two readers of the format give the same message on every malformed file tried |
| **Benchmark** (T42) | four experiments, five charts, one results file | the report, the charts and the results file must agree, and a test re-runs the whole benchmark and requires the same file |

## The results

ShareGPT-like and Alpaca-like workloads on the memory of the paper's OPT-13B (15,728 token slots, a maximum length of 2048). "Contiguous" is the range over six allocators: reservation by the maximum length, by a power of two, or exactly (an oracle that knows every length), each placed first fit or by a buddy allocator.

| measure | paged (4% margin) | contiguous | paged is |
|---|---|---|---|
| Memory holding tokens, ShareGPT-like | 95.4% | 19.7% to 50.5% | |
| Requests batched, ShareGPT-like | 34.3 | 7.0 to 18.0 | 1.9x to 4.9x |
| Requests batched, Alpaca-like | 212.3 | 7.0 to 123.0 | 1.7x to 30.3x |
| Request rate sustained (requests per step) | 0.121 | 0.019 to 0.060 | 2.0x to 6.4x |
| Slots wasted per sequence (B = 16) | 7.5 | up to a whole reservation | (B - 1) / 2 |
| Preemptions per request, ShareGPT-like | 0.26 (no margin: 1.39) | none | |

![Where the KV-cache memory is, for each allocator, on two workloads](img/kv-memory-breakdown.svg)

![Latency as the request rate grows, for four allocators](img/kv-latency-vs-rate.svg)

Three things to take from them:

1. **Contiguous allocation holds tokens in at most about half the memory**, even when it knows every length, because a request holds its whole reservation from the start and the free space is cut into holes. Paged allocation wastes less than one block per request, `(B - 1) / 2` slots on average, and strands nothing.
2. **That is worth a batch of 1.7x to 30x more requests, and 2.0x to 6.4x the request rate** before latency triples. The paper reports 2.7x to 8x against its max reservation baseline and 1.7x to 2.7x against its oracle; the numbers here are the same kind, not a reproduction, because the hardware, the model and the lengths differ.
3. **The safety margin is a trade, not a free choice.** Admitting until the memory is full causes preemptions; keeping 4% of the pool free removes most of them, for 2% of the batch size. The 4% default is the one with the smallest worst-case loss over the workloads and prefill speeds tried, not a measured optimum.

## How far to trust it

What gives these numbers weight, in order of strength:

- **Two implementations that agree.** The C++ allocator, scheduler and simulator were written against an independent Python reference model of the design, and every step of every run, for every allocator, is compared with it. A bug would have to be in both.
- **Mutation testing.** Each piece was broken on purpose (a free list in the wrong order, a missing copy on write, an off-by-one in a latency) and the tests had to notice. Several tests were added because a mutation survived; the survivors that remained at the end were each argued to be equivalent (no input can tell them from the original), not just left.
- **Agreement with the paper where the comparison is structural.** Max reservation batches exactly `capacity // max length`, as the paper's does, and the baselines with the paper's buddy placement batch 10.3 and 13.7 requests where the paper reports 9.81 and 13.62. Nothing was tuned to get that.
- **The documents cannot drift.** The tables and charts are generated from one results file and tested against it.

What does *not* give them weight: the workloads are synthetic, and the simulator is not a serving system.

## What the results do not show, by how much each could change the conclusion

1. **The attention kernel is free in the simulator.** The paper measures its paged kernel 20% to 26% slower than a contiguous one (**[paper §7.1]**), and nothing here charges for it. This changes the throughput and latency results, not the memory ones, and in a known direction: the real advantage is smaller. How much smaller depends on how much of a step the attention kernel is, which I do not know, so I cannot say whether the effect is minor or material.
2. **The lengths are log-normal, with the paper's means and a spread I chose.** The spread is varied and the order of the allocators never changes, but the *size* of the advantage over the oracle moves from 1.74x to 2.02x across it, and I do not know how close log-normal is to the real distributions. Real dataset files would settle it.
3. **Prefill cost and the latency threshold are assumed.** 256 prompt tokens cost one decode iteration (the design varies this for the margin but the benchmark does not), and "sustained" means latency below three times a request alone. A different threshold changes the ratios of the request rate; a different prefill cost changes how much preemption hurts.
4. **The main tables use a saturating load** (all requests arrive at once). The load experiment is small: 800 requests, two seeds, an interpolated crossing.
5. **One memory size, one block size in most runs, no sharing.** Fork and copy on write exist and are tested, but no workload uses them, so the paper's savings from parallel sampling, beam search and shared prefixes are not reproduced. There is no swapping and no prefix cache.
6. **It is a simulation.** It models allocation and scheduling; it has no model, no kernel, no GPU and no network, and time is counted in decode iterations. It says how *allocators* compare, not how a serving system performs. The allocator tells a caller which block to copy on a copy on write; nothing in this repository does the copy, because there is no KV data.

## What went wrong, and what caught it

The honest list is more useful than the summary, because several of these were *my* mistakes, in the design, and the process is what found them.

- **The design could deadlock.** It rejected a request only if it exceeded the memory, but with a safety margin the largest request that can ever be admitted is smaller. A request in between waited for ever. The Python reference had the same flaw, so comparing the two could not see it; an independent property in the C++ tests (every request must finish or be rejected) did. Two implementations that agree can be wrong together.
- **A claim in the design was wrong.** It said a buddy allocator strands more memory than first fit. Measured, it strands *less* and loses more to rounding every reservation up to a power of two. Found when the buddy allocator was built and compared.
- **A test helper routed the buddy allocator to first fit**, so the comparison passed by coincidence on easy cases until paper-sized ones failed. A guard now checks that the two baselines really are different runs.
- **Several small ones:** the simulator read the trace file before checking its options; a dead line of code that a mutation exposed; a chart library whose default log-axis ticks crashed; a prose sentence that explained an effect wrongly, and a "51%" that is 50% rounded. Each was caught by a test or by looking at the output.

## What would come next

In the order I think each would change what we believe:

1. **Charge for the kernel.** Measure, or take from the paper, the cost of the paged attention kernel and re-run the throughput and latency results. This is the largest known bias, and the milestones on Triton and vLLM are where a real kernel exists.
2. **Real lengths.** Use the ShareGPT and Alpaca files, or any real request log, instead of log-normal lengths.
3. **Workloads that share.** Parallel sampling, beam search and a shared prefix, with a prefix cache. The allocator already has the reference counts and copy on write; the workloads and the cache are what is missing.
4. **Measure `phi`**, the prefill speed, on real hardware, and re-choose the safety margin with it.
5. **Run the allocator against real memory**: a small attention kernel on the CPU that reads its keys and values through the block table, as the first end-to-end check that the table drives real data.

## Reproduce

```bash
just kvcache     # build and test the allocator, scheduler and simulator
just kvbench     # the benchmark: about 10 seconds; rewrites docs/data and docs/img
```
