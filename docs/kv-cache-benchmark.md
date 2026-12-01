# KV-cache benchmark: paged against contiguous allocation (T42)

The paged allocator of [kv-cache-design.md](kv-cache-design.md) against contiguous allocation, run through the C++ simulator `kv_sim`. The short version, with the limits ranked, is [kv-cache-writeup.md](kv-cache-writeup.md). Every number and chart here is computed from one results file, [data/kv-cache-benchmark.json](data/kv-cache-benchmark.json), and a test regenerates them and requires them to match.

## Summary

| | measured |
|---|---|
| **Memory holding tokens** (ShareGPT-like, while the memory is full) | **95.4%** paged (97.3% with no safety margin), against 20% to 50% for contiguous allocation |
| **Requests batched together** | **34.3** paged, against 7.0 (max reservation), 13.7 (oracle, buddy) and 18.0 (oracle, first fit): 4.9x, 2.5x and 1.9x. On the Alpaca-like workload: 212 against 7, 89 and 123 |
| **Request rate sustained** (latency at most 3x a request alone) | **0.121** requests per step, which is **6.4x** max reservation, **2.9x** oracle with a buddy allocator and **2.0x** oracle with first fit |
| **Waste per sequence** | exactly half a block, `(B - 1) / 2`: 7.5 slots at B = 16 |
| **The safety margin** (4% of the pool kept free) | 1.39 preemptions per request become 0.26, and throughput rises 6%, for 2% of the batch size |

Against the paper's numbers (below) the contiguous baselines with the paper's buddy placement batch 10.3 and 13.7 requests where the paper reports 9.81 and 13.62, and paged sustains 6.4x the request rate of max reservation where the paper reports 2.7x to 8x. The one place the model is more favourable to the paged allocator than reality is stated under [what this does not show](#what-this-does-not-show).

## What was run

- **Workloads**, from `forge-kv-workload`: log-normal prompt and output lengths with the means of the paper's datasets (ShareGPT 161 in and 338 out, Alpaca 19 and 58; **[paper Figure 11]**). The spread `sigma` is **my assumption** (1.0 and 0.7), so one experiment varies it. Requests longer than 2048 tokens are redrawn.
- **Memory**: 15,728 token slots, the KV-cache memory of OPT-13B on an A100 40GB (**[paper Table 1]**), and a maximum sequence length of 2048.
- **Allocators**:
  - **contiguous, first fit**: one extent per sequence, reserved at admission, placed first fit. The reservation is *max* (2048 slots), *pow2* (the prompt plus the output rounded up to a power of two) or *oracle* (the exact length: it needs the future, so it is an upper bound on what a contiguous allocator could do, not a design).
  - **contiguous, buddy**: the same reservations, rounded up to a power of two and placed by a buddy allocator, which is what the paper's baselines use (**[paper §6.1]**).
  - **paged**: blocks of 16 slots, allocated on demand, preemption by recomputation. *No margin* admits until the memory is full; *4% margin* keeps 4% of the pool free for the running sequences (the default of the design, D8).
- **The simulator** runs one decode iteration per step and admits first come, first served. A recomputation or a new prompt costs `tokens / phi` extra iterations, with `phi` = 256 prompt tokens per iteration (**an assumption**; the design's D11 explains why it cannot be measured here).
- **What is averaged**: over the *saturated* steps, those that end with a request still waiting, so that memory and not the arrival of requests is the limit. The main tables use five seeds and say so; the load and `sigma` experiments use two and three.

## Where the memory goes

![Stacked bars of where the KV-cache memory is, for each allocator, on two workloads](img/kv-memory-breakdown.svg)

Shares of the memory, averaged over the saturated steps and five seeds. *Reserved for later* is allocated to a sequence that will still fill it; *internal fragmentation* is allocated and never to be filled; *stranded* is the part of *unallocated* that is in pieces too small to use. Batch is the mean number of requests running, with the range over the seeds; throughput is tokens generated per decode iteration of time.

**ShareGPT-like, 1000 requests**

| allocator | batch (5 seeds) | throughput | token states | reserved for later | internal | unallocated | of which stranded | preemptions per request |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| max, first fit | 7.0 (7.0-7.0) | 6.8 | 19.7% | 13.1% | 58.3% | 8.9% | 0.0% | 0.00 |
| pow2, first fit | 13.8 (13.3-14.7) | 13.0 | 38.6% | 25.7% | 20.0% | 15.7% | 10.6% | 0.00 |
| oracle, first fit | 18.0 (17.1-18.7) | 16.7 | 50.5% | 33.6% | 0.0% | 15.9% | 11.7% | 0.00 |
| max, buddy | 7.0 (7.0-7.0) | 6.8 | 19.7% | 13.1% | 58.3% | 8.9% | 2.3% | 0.00 |
| pow2, buddy | 10.3 (10.2-10.6) | 9.9 | 29.0% | 19.2% | 42.9% | 8.9% | 4.9% | 0.00 |
| oracle, buddy | 13.7 (13.2-14.5) | 12.9 | 38.4% | 25.5% | 26.3% | 9.9% | 6.4% | 0.00 |
| paged, no margin | 35.0 (33.9-36.5) | 27.1 | 97.3% | 1.6% | 0.0% | 1.0% | 0.0% | 1.39 |
| paged, 4% margin | 34.3 (33.2-35.8) | 28.7 | 95.4% | 1.6% | 0.0% | 3.0% | 0.0% | 0.26 |

**Alpaca-like, 3000 requests**

| allocator | batch (5 seeds) | throughput | token states | reserved for later | internal | unallocated | of which stranded | preemptions per request |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| max, first fit | 7.0 (7.0-7.0) | 6.9 | 3.0% | 2.1% | 86.1% | 8.9% | 0.0% | 0.00 |
| pow2, first fit | 89.4 (86.3-93.1) | 73.8 | 37.6% | 26.7% | 23.2% | 12.6% | 11.3% | 0.00 |
| oracle, first fit | 123.0 (118.1-125.8) | 94.1 | 51.2% | 36.7% | 0.0% | 12.1% | 11.1% | 0.00 |
| max, buddy | 7.0 (7.0-7.0) | 6.9 | 3.0% | 2.1% | 86.1% | 8.9% | 2.3% | 0.00 |
| pow2, buddy | 52.5 (50.4-55.1) | 46.9 | 22.2% | 15.7% | 53.1% | 9.0% | 7.6% | 0.00 |
| oracle, buddy | 89.2 (85.4-94.0) | 73.7 | 37.5% | 26.6% | 28.2% | 7.6% | 6.8% | 0.00 |
| paged, no margin | 220.4 (212.5-225.8) | 129.5 | 89.5% | 9.5% | 1.0% | 0.1% | 0.0% | 0.32 |
| paged, 4% margin | 212.3 (204.6-217.5) | 133.7 | 86.4% | 9.1% | 1.0% | 3.5% | 0.0% | 0.06 |

What the tables say:

1. **Contiguous allocation holds tokens in a fifth to a half of the memory.** Max reservation is the extreme: 58% is internal fragmentation, memory reserved for tokens that never come, and token states are 20% (ShareGPT-like) or 3% (Alpaca-like, whose requests are short). Even oracle reservation, which knows every output length, leaves 34% reserved-for-later and 12% to 16% unallocated, because a request holds its whole reservation from the start and the free space is cut into holes.
2. **The buddy allocator is worse than first fit**, as the paper's baselines were, and for a different reason than stranding: it strands *less* (6% against 12% for oracle), but rounding every reservation up to a power of two adds internal fragmentation (26% against 0%), and that costs more than the stranding saves: a batch of 13.7 against 18.0. Max reservation is the same for both, since 2048 is a power of two.
3. **Paged allocation wastes less than a block per sequence.** Token states are 97.3% with no margin and 95.4% with the 4% margin, and nothing is stranded, by construction. On the Alpaca-like workload they are 86% to 90% and 9% is *reserved for later*: its sequences average about 80 tokens, so the unfilled part of a 16-slot block is a larger share.
4. **The first-fit baselines are the kinder ones.** With the paper's buddy placement the batch sizes are lower, so a paged advantage measured against first fit is the conservative one.

## Requests batched together

![Bars of the mean number of requests batched together, for each allocator, on two workloads](img/kv-batch-size.svg)

More tokens held in the same memory means more requests running at once. Max reservation batches exactly `15,728 // 2048 = 7` requests on both workloads: it is a property of the reservation, not of the lengths. On the ShareGPT-like workload paged batches **1.9x** the best contiguous allocator and **4.9x** max reservation; on the Alpaca-like one **1.7x** and **30x**, because its requests are so short that reserving 2048 slots for each is absurd.

## Latency and the request rate a system sustains

![Lines of normalized latency against the request rate for four allocators; each rises steeply once its memory is full](img/kv-latency-vs-rate.svg)

The paper's headline metric (**[paper §6.1, §6.2]**): requests arrive by a Poisson process, and the **normalized latency** of a request is the time from its arrival to its last token divided by its output length. Alone, a request takes one decode iteration per token (plus a little for its prompt), about 1.0; as the load rises, requests queue for memory and the latency climbs. Mean normalized latency, in decode iterations per output token (ShareGPT-like, 800 requests, two seeds; `>100` is off the scale):

| request rate (per step) | max, first fit | oracle, first fit | oracle, buddy | paged, 4% margin |
|---:|---:|---:|---:|---:|
| 0.01 | 1.05 | 1.01 | 1.01 | 1.01 |
| 0.02 | 3.25 | 1.02 | 1.02 | 1.02 |
| 0.03 | 31.81 | 1.03 | 1.11 | 1.02 |
| 0.04 | 58.96 | 1.08 | 2.20 | 1.03 |
| 0.05 | 75.75 | 1.42 | 7.13 | 1.04 |
| 0.06 | 86.96 | 2.99 | 15.30 | 1.05 |
| 0.07 | 94.96 | 6.65 | 22.94 | 1.07 |
| 0.08 | >100 | 11.34 | 28.80 | 1.11 |
| 0.09 | >100 | 16.51 | 33.40 | 1.23 |
| 0.1 | >100 | 19.74 | 36.77 | 1.54 |
| 0.11 | >100 | 22.52 | 39.94 | 2.06 |
| 0.12 | >100 | 25.65 | 42.76 | 2.91 |
| 0.13 | >100 | 27.04 | 44.68 | 4.27 |
| 0.14 | >100 | 29.30 | 46.44 | 5.70 |

The **sustained rate** is where the latency crosses 3 iterations per token, three times what a request takes alone (linear interpolation between the two rates around the crossing; the threshold is my choice):

| | max, first fit | oracle, first fit | oracle, buddy | paged, 4% margin |
|---|---:|---:|---:|---:|
| sustained rate (requests per step) | 0.019 | 0.060 | 0.042 | 0.121 |
| paged vs this allocator | 6.4x | 2.0x | 2.9x | 1.0x |

Compared with the paper, which reports the ratio of the request rate vLLM sustains to that of Orca (Oracle) and Orca (Max) on ShareGPT with three model sizes:

| paged sustains | the paper | here, against buddy | here, against first fit |
|---|---|---:|---:|
| vs oracle | 1.7x to 2.7x | 2.9x | 2.0x |
| vs max | 2.7x to 8x | 6.4x | 6.4x |

The ratio against max reservation is inside the paper's range. Against oracle it is 2.0x with first fit (inside the range) and 2.9x with the paper's buddy placement, slightly above its top end. The hardware, the model and the length distributions differ, so this is agreement in kind, not a reproduction.

## The batch sizes of the paper

The paper's Figure 13a gives the requests batched together for OPT-13B on ShareGPT, at 2 requests per second. Here the memory is saturated by construction (all requests arrive at once), while the paper's is a fixed request rate, so the absolute numbers need not agree, and the paged row in particular depends on the load.

| | the paper | here, buddy (the paper's placement) | here, first fit |
|---|---:|---:|---:|
| max | 7.00 | 7.0 | 7.0 |
| pow2 | 9.81 | 10.3 | 13.8 |
| oracle | 13.62 | 13.7 | 18.0 |
| paged | 30.42 | 34.3 | 34.3 |

With the paper's placement the baselines land close to the paper's numbers (10.3 against 9.81, 13.7 against 13.62). I did not tune anything to get that: the lengths are drawn from the paper's means and the capacity is its Table 1. It is encouraging, and it may be partly coincidence, since the paper's lengths are real ones and mine are log-normal.

## How much this depends on the spread of the lengths

![Lines of mean batch size against sigma for four allocators; the order does not change](img/kv-sigma.svg)

`sigma` is the one thing in the workload I had to assume. It is varied from 0.5 (lengths close to the mean) to 1.5 (a long tail), ShareGPT-like means, three seeds, mean batch:

| sigma | max, first fit | oracle, first fit | oracle, buddy | paged, 4% margin | paged / oracle (first fit) | paged / max |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 7.0 | 23.3 | 17.4 | 40.5 | 1.74x | 5.8x |
| 0.75 | 7.0 | 20.3 | 15.0 | 36.7 | 1.81x | 5.2x |
| 1 | 7.0 | 18.4 | 14.0 | 34.8 | 1.89x | 5.0x |
| 1.25 | 7.0 | 17.4 | 13.3 | 34.0 | 1.96x | 4.9x |
| 1.5 | 7.0 | 16.9 | 13.2 | 34.2 | 2.02x | 4.9x |

The order of the allocators never changes. The paged advantage over oracle *grows* with the spread (1.74x to 2.02x) because the oracle's batch falls faster than paged's (23.3 to 16.9, against 40.5 to 34.2); why I did not measure, and more holes in the free space is the likely reason. The advantage over max shrinks a little (5.8x to 4.9x) only because the paged batch falls while max reservation's, which does not depend on the lengths, stays at 7.

## Block size

![Lines of unfilled slots per sequence against the block size, measured and as (B - 1) / 2](img/kv-block-size.svg)

The slots a sequence has allocated but not yet filled are the empty part of its last block: `(B - 1) / 2` in expectation. Paged, ShareGPT-like, 1000 requests, one seed, the memory rounded down to whole blocks:

| B | batch | token states | unfilled per sequence (measured) | (B - 1) / 2 |
|---:|---:|---:|---:|---:|
| 1 | 34.7 | 96.9% | 0.00 | 0.0 |
| 2 | 34.7 | 96.8% | 0.50 | 0.5 |
| 4 | 34.6 | 96.5% | 1.50 | 1.5 |
| 8 | 34.5 | 96.1% | 3.50 | 3.5 |
| 16 | 34.1 | 95.1% | 7.50 | 7.5 |
| 32 | 33.5 | 93.5% | 15.51 | 15.5 |
| 64 | 32.3 | 90.5% | 31.52 | 31.5 |
| 128 | 30.1 | 84.6% | 63.37 | 63.5 |
| 256 | 26.5 | 74.6% | 127.96 | 127.5 |

The measured waste matches the prediction to within 0.5 slots at every size. **Memory alone prefers the smallest block**: B = 1 batches 34.7 requests and B = 256 batches 26.5. The simulator cannot choose `B` because the other force, the speed of the attention kernel on larger blocks, is not in it; the paper settles on 16 for that reason (**[paper §7.2]**).

## The cost of the safety margin

Admitting until the memory is full means some running sequence will need a block that is not there, and the latest arrival is preempted and recomputed later. From the main table, ShareGPT-like: with **no margin** the allocator preempts 1.39 times per request and recomputes the prompts and outputs it had; with the **4% margin** it preempts 0.26 times per request, the batch falls from 35.0 to 34.3 (2%), and throughput under the `phi` = 256 cost model rises from 27.1 to 28.7 tokens per iteration (6%). On the Alpaca-like workload, whose requests are short and cheap to recompute, the preemptions fall from 0.32 to 0.06 and the throughput is 129.5 and 133.7. The choice of 4% is justified in the design document (D8); this is the same effect seen from the other side.

## Did it meet the criteria of the design?

The acceptance criteria of T42, evaluated on the results above:

| criterion | measured | |
|---|---|---|
| Max reservation batches exactly capacity // max length (ShareGPT-like) | 15728 // 2048 = 7; measured [7] | pass |
| Max reservation batches exactly capacity // max length (Alpaca-like) | 15728 // 2048 = 7; measured [7] | pass |
| Token states are above 95% on the ShareGPT-like trace (paged, no margin) | 97.2% to 97.5% over 5 seeds | pass |
| Token states are above 95% on the ShareGPT-like trace (paged, 4% margin) | 95.1% to 95.6% over 5 seeds | pass |
| Batch order max < pow2 < oracle < paged (ShareGPT-like, contiguous) | 7.0 < 13.8 < 18.0 < 34.3 | pass |
| Batch order max < pow2 < oracle < paged (ShareGPT-like, buddy) | 7.0 < 10.3 < 13.7 < 34.3 | pass |
| Batch order max < pow2 < oracle < paged (Alpaca-like, contiguous) | 7.0 < 89.4 < 123.0 < 212.3 | pass |
| Batch order max < pow2 < oracle < paged (Alpaca-like, buddy) | 7.0 < 52.5 < 89.2 < 212.3 | pass |
| Unfilled slots per sequence are within 0.5 of (B - 1) / 2 for every block size | largest difference 0.46 over B = 1 to 256 | pass |
| Paged sustains a higher request rate than every contiguous allocator | max, first fit 0.019, oracle, first fit 0.060, oracle, buddy 0.042, paged, 4% margin 0.121 | pass |

The margin on the second paged criterion is thin: with the 4% margin the token-state share is 95.1% to 95.6%, only just over 95%. It is the price of the margin, and the table above shows what the margin buys.

## What this does not show

- **The attention kernel is free.** The paper measures its paged kernel 20% to 26% slower than the contiguous one (**[paper §7.1]**) and nothing here charges for it, so the paged results are more favourable than a real system's would be, by some part of that. It does not change the memory results, only the throughput and latency ones.
- **`phi`, `sigma` and the latency threshold are assumptions** (256 prompt tokens per iteration, 1.0 and 0.7, three times a request alone). `sigma` is varied above and the order never changes; `phi` and the threshold are not varied here, and the design document varies `phi` for the margin.
- **One memory size.** 15,728 slots, the paper's; how the advantage changes with more or less memory is not measured.
- **The load experiment is small**: 800 requests per run, two seeds, 14 rates, and the sustained rate is interpolated. I did not measure how stable the ratios (2.0x, 2.9x, 6.4x) are across seeds or run lengths.
- **The simulator is not a serving system.** It has no network, no batching delay and no kernel cost, and time is in decode iterations. It says how the *allocators* compare, not how vLLM performs.
- **The lengths are synthetic** (log-normal with the paper's means), not the real datasets.
- **Fork and copy on write are not benchmarked**: the allocator has them (T39) but the workloads do not use them, so the paper's savings from parallel sampling and beam search are not reproduced.

## Reproduce

```bash
just kvbench            # builds kv_sim, runs everything (about 10 seconds), rewrites the results and the charts
cd python && uv run forge-kv-benchmark --quick    # a small run to look at; writes nothing
```

The results are deterministic: the same command gives the same file. The tests regenerate the tables and the charts from the results file and compare them with this document and with `docs/img`, and re-run the whole benchmark and compare it with the file.
