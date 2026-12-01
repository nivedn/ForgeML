"""The KV-cache design (docs/kv-cache-design.md), checked on its executable reference model.

Nothing here tests the C++ allocator: that does not exist yet. These tests check that the design
is consistent with itself and with the numbers of the PagedAttention paper (Kwon et al., SOSP
2023) that it is built on, and they are what T39 to T41 are tested against.
"""

import random
import re
from pathlib import Path

import pytest
from kv_reference import (
    ContiguousAllocator,
    PagedAllocator,
    Request,
    report,
    simulate,
    workload,
)

# OPT-13B on an A100 40GB (paper, Table 1 and Section 3): 12 GiB of KV cache; a token takes
# 2 (key and value) x 5120 (hidden size) x 40 (layers) x 2 bytes (fp16) = 800 KiB.
BYTES_PER_TOKEN = 2 * 5120 * 40 * 2
CAPACITY_TOKENS = 12 * 2**30 // BYTES_PER_TOKEN
MAX_LEN = 2048
B = 16  # the paper's default block size
SHAREGPT = {
    "mean_prompt": 161.31,
    "mean_output": 337.99,
    "sigma": 1.0,
}  # means: paper, Figure 11
ALPACA = {"mean_prompt": 19.31, "mean_output": 58.45, "sigma": 0.7}

# The worked example of the design document: 6 blocks of 4 slots, three requests (A, B, C).
EXAMPLE = [Request(0, 0, 5, 5), Request(1, 0, 4, 7), Request(2, 0, 3, 6)]


def run(allocator, reqs, **kw):
    return simulate(allocator, reqs, MAX_LEN, **kw)


# ---------------------------------------------------------------- the worked example


def test_the_worked_example_step_by_step():
    trace: list = []
    res = simulate(PagedAllocator(6, 4), EXAMPLE, 24, check=True, trace=trace)
    steps = [(t, ev, tab, free) for t, ev, tab, free in trace]
    assert steps == [
        (0, ["admit 0", "admit 1", "admit 2"], {0: [0, 1], 1: [2, 3], 2: [4]}, [5]),
        (1, [], {0: [0, 1], 1: [2, 3], 2: [4, 5]}, []),
        (2, [], {0: [0, 1], 1: [2, 3], 2: [4, 5]}, []),
        (3, ["preempt 2"], {0: [0, 1, 5], 1: [2, 3]}, [4]),
        (4, ["finish 0"], {1: [2, 3, 4]}, [0, 1, 5]),
        (5, ["admit 2"], {1: [2, 3, 4], 2: [5, 1]}, [0]),
        (6, ["finish 1"], {2: [5, 1]}, [0, 2, 3, 4]),
        (7, ["finish 2"], {}, [0, 2, 3, 5, 1, 4]),
    ]
    assert (res.steps, res.preemptions, res.recomputed, res.finished) == (8, 1, 6, 3)
    assert res.batch == [3, 3, 3, 2, 2, 2, 2, 1]


def test_the_worked_example_against_max_reservation():
    res = simulate(ContiguousAllocator(24, "max", 24), EXAMPLE, 24, check=True)
    assert (
        res.batch == [1] * 18 and res.steps == 18
    )  # each reserves all 24 slots: one at a time


def test_the_worked_example_metrics_when_memory_is_full():
    """After step 2 all 24 slots are allocated: 21 hold tokens, 3 are reserved for later."""
    res = simulate(PagedAllocator(6, 4), EXAMPLE, 24)
    assert res.breakdown[2] == (
        21,
        3,
        0,
        0,
    )  # filled, reserved for later, never used, unallocated


# ---------------------------------------------------------------- the allocator


def test_blocks_come_off_the_free_list_in_order_and_go_back_on_release():
    a = PagedAllocator(4, 4)
    a.admit(7, 5)  # 2 blocks
    assert a.table[7] == [0, 1] and a.free == [3, 2]
    a.release(7)
    assert a.free == [3, 2, 0, 1] and a.ref == [0, 0, 0, 0]
    a.check()


def test_a_block_is_allocated_only_when_the_last_one_is_full():
    a = PagedAllocator(4, 4)
    a.admit(1, 3)
    assert a.append_cost(1) == 0  # 3 of 4 slots used
    a.append(1)  # fills the block
    assert a.append_cost(1) == 1 and len(a.table[1]) == 1
    a.append(1)
    assert len(a.table[1]) == 2 and a.tokens[1] == 5
    a.check()


def test_forking_shares_blocks_and_writing_to_a_shared_block_copies_it():
    a = PagedAllocator(8, 4)
    a.admit(1, 6)  # blocks 0 and 1; block 1 holds 2 of 4
    a.fork(1, 2)
    assert a.table[2] == a.table[1] and a.ref[0] == a.ref[1] == 2 and len(a.free) == 6
    a.append(
        2
    )  # the shared last block is copied: the child gets block 2, the parent keeps 1
    assert (
        a.table[2] == [0, 2]
        and a.table[1] == [0, 1]
        and a.ref[1] == 1
        and a.ref[2] == 1
    )
    assert a.ref[0] == 2  # the full first block is still shared
    a.append(1)  # the parent writes to its own block now: no copy
    assert a.table[1] == [0, 1] and len(a.free) == 5
    a.release(2)
    a.release(1)
    assert a.ref == [0] * 8 and sorted(a.free) == list(range(8))
    a.check()


def test_forking_when_the_last_block_is_full_needs_no_copy_to_grow():
    a = PagedAllocator(8, 4)
    a.admit(1, 4)  # exactly one full block
    a.fork(1, 2)
    a.append(2)  # a new block, not a copy: the shared block is only read
    assert (
        a.table[2][0] == a.table[1][0]
        and len(a.table[2]) == 2
        and a.ref[a.table[1][0]] == 2
    )


@pytest.mark.parametrize("seed", range(6))
def test_invariants_hold_at_every_step_of_random_workloads(seed):
    rng = random.Random(seed)
    reqs = [
        Request(i, rng.randrange(0, 30), rng.randint(1, 30), rng.randint(1, 30))
        for i in range(40)
    ]
    for alloc in (
        PagedAllocator(12, 4, watermark_blocks=rng.randrange(0, 3)),
        ContiguousAllocator(48, "max", 48),
        ContiguousAllocator(48, "pow2", 48),
        ContiguousAllocator(48, "oracle", 48),
    ):
        res = simulate(alloc, reqs, 48, check=True)  # check() runs every step
        assert res.finished + res.rejected == len(reqs)
        assert alloc.free_slots() == alloc.capacity  # everything was released


def test_a_request_that_could_never_finish_is_rejected_not_looped_on():
    res = simulate(PagedAllocator(4, 4), [Request(0, 0, 10, 10)], 16)  # 20 > 16 slots
    assert (res.rejected, res.finished, res.steps) == (
        1,
        0,
        1,
    )  # one empty step, then done


# ---------------------------------------------------------------- scheduling


def test_the_latest_arrival_is_the_one_preempted_and_it_resumes_in_arrival_order():
    trace: list = []
    simulate(PagedAllocator(6, 4), EXAMPLE, 24, trace=trace)
    preempted = [
        ev for _, events, _, _ in trace for ev in events if ev.startswith("preempt")
    ]
    assert preempted == ["preempt 2"]  # C arrived last (same step, highest id)
    admits = [t for t, events, _, _ in trace if "admit 2" in events]
    left = next(t for t, events, _, _ in trace if "preempt 2" in events)
    assert (
        len(admits) == 2 and admits[0] < left < admits[1]
    )  # admitted, preempted, admitted again


@pytest.mark.parametrize("seed", range(8))
def test_a_step_that_preempts_never_admits_anything(seed):
    """Not a rule but a consequence of the rules. The victim is the latest arrival, so it is the
    head of the queue; it held b blocks, the preemption stopped as soon as the demand fitted, so
    at most b + c - 1 blocks are spare (c: the victim's own demand), and re-admitting it needs
    b + c. It cannot come back in the step it left, and nothing waits ahead of it."""
    rng = random.Random(seed)
    reqs = [
        Request(i, rng.randrange(0, 12), rng.randint(1, 25), rng.randint(1, 25))
        for i in range(25)
    ]
    trace: list = []
    res = simulate(
        PagedAllocator(14, 4, watermark_blocks=seed % 3), reqs, 56, trace=trace
    )
    preempting = [
        events
        for _, events, _, _ in trace
        if any(e.startswith("preempt") for e in events)
    ]
    assert res.preemptions > 0 and preempting
    assert not any(e.startswith("admit") for events in preempting for e in events)


def test_a_preempted_request_waits_in_arrival_order_not_behind_later_arrivals():
    """Request 1 (arrived at step 4) is preempted while request 0 (arrived at step 5) waits: when
    memory frees up, 1 comes back first."""
    reqs = [Request(0, 5, 6, 8), Request(1, 4, 2, 6), Request(2, 3, 6, 4)]
    trace: list = []
    simulate(PagedAllocator(4, 4), reqs, 16, trace=trace)
    events = {t: ev for t, ev, _, _ in trace}
    assert "preempt 1" in events[6] and events[7] == ["admit 1", "admit 0"]


def test_a_request_longer_than_the_pool_less_the_watermark_is_rejected_not_deadlocked():
    """With a watermark of W blocks the longest sequence that can ever be admitted is (N - W) x B
    slots, not the capacity. A request between the two used to wait for ever (found by the C++
    scheduler's tests: both implementations had the same flaw, so comparing them could not)."""
    a = PagedAllocator(6, 4, watermark_blocks=2)
    assert a.max_admissible() == 16 and a.capacity == 24
    res = simulate(
        a, [Request(0, 0, 9, 8), Request(1, 0, 9, 7)], 24, check=True
    )  # 17 and 16 slots
    assert (res.rejected, res.finished) == (1, 1)
    # a watermark as large as the pool admits nothing: everything is rejected, nothing hangs
    all_out = simulate(
        PagedAllocator(4, 4, watermark_blocks=4), [Request(0, 0, 3, 3)], 16
    )
    assert (all_out.rejected, all_out.finished) == (1, 0)


def test_the_deadlock_guard_still_fires_for_an_allocator_that_breaks_the_promise():
    """Unreachable with the real allocators; kept as a guard, so test it with one that lies."""

    class Liar(PagedAllocator):
        def can_admit(self, tokens, reserve=0, **kw):
            return (
                False  # says everything fits in max_admissible(), then admits nothing
            )

    with pytest.raises(RuntimeError, match="deadlock"):
        simulate(Liar(4, 4), [Request(0, 0, 3, 3)], 16)


def test_running_sequences_are_served_before_new_ones():
    """Admission must leave room for the blocks the running sequences need this step."""
    a = PagedAllocator(4, 4)
    reqs = [
        Request(0, 0, 7, 8),
        Request(1, 0, 8, 4),
    ]  # A fits in 2 blocks and needs a 3rd at 8
    res = simulate(
        a, reqs, 16, check=True
    )  # no AssertionError: B was not admitted into A's block
    assert res.finished == 2


def test_more_watermark_means_fewer_preemptions():
    reqs = workload(150, **SHAREGPT, max_len=MAX_LEN, seed=3)
    counts = [
        run(
            PagedAllocator(CAPACITY_TOKENS // B, B, watermark_blocks=w), reqs
        ).preemptions
        for w in (0, 25, 100)
    ]
    assert counts[0] > counts[1] > counts[2] >= 0


# ---------------------------------------------------------------- the metrics


def test_the_four_categories_add_up_to_the_capacity_at_every_step():
    reqs = workload(120, **SHAREGPT, max_len=MAX_LEN, seed=2)
    for alloc in (
        PagedAllocator(CAPACITY_TOKENS // B, B),
        ContiguousAllocator(CAPACITY_TOKENS, "pow2", MAX_LEN),
    ):
        res = run(alloc, reqs)
        assert all(sum(row) == alloc.capacity for row in res.breakdown)


def test_paged_wastes_less_than_a_block_per_sequence_and_strands_nothing():
    reqs = workload(150, **SHAREGPT, max_len=MAX_LEN, seed=2)
    res = run(
        PagedAllocator(CAPACITY_TOKENS // B, B), reqs, check=True
    )  # check() asserts < B per sequence
    assert max(res.external) == 0  # fixed-size blocks: no free slot is unusable
    # the expected waste per sequence is half a block: (B - 1) / 2 slots when the last block's fill is uniform
    waste = [
        f + r + i for f, r, i, _ in res.breakdown
    ]  # not used: shown below with the unfilled slots
    unfilled = [r + i for _, r, i, _ in res.breakdown]
    per_seq = [
        u / b
        for u, b, s in zip(unfilled, res.batch, res.saturated, strict=True)
        if s and b
    ]
    assert waste and (B - 1) / 2 - 2 < sum(per_seq) / len(per_seq) < (B - 1) / 2 + 2


def test_contiguous_allocation_strands_free_slots_in_holes():
    reqs = workload(150, **SHAREGPT, max_len=MAX_LEN, seed=2)
    res = run(ContiguousAllocator(CAPACITY_TOKENS, "oracle", MAX_LEN), reqs)
    stranded = [e for e, s in zip(res.external, res.saturated, strict=True) if s]
    assert (
        sum(stranded) / len(stranded) > 0.05 * CAPACITY_TOKENS
    )  # more than 5% of memory, on average


def test_the_runs_are_deterministic():
    reqs = workload(100, **SHAREGPT, max_len=MAX_LEN, seed=5)
    assert reqs == workload(100, **SHAREGPT, max_len=MAX_LEN, seed=5)
    a = run(PagedAllocator(CAPACITY_TOKENS // B, B), reqs)
    b = run(PagedAllocator(CAPACITY_TOKENS // B, B), reqs)
    assert (a.steps, a.batch, a.preemptions, a.breakdown) == (
        b.steps,
        b.batch,
        b.preemptions,
        b.breakdown,
    )


# ---------------------------------------------------------------- consistency with the paper


def test_the_capacity_the_paper_gives_follows_from_the_per_token_size():
    assert BYTES_PER_TOKEN == 800 * 1024  # "800 KB per token" (Section 3)
    assert (
        round(CAPACITY_TOKENS / 1000, 1) == 15.7
    )  # "Max. # KV cache slots: 15.7K" (Table 1)


@pytest.mark.parametrize(
    "dataset", [SHAREGPT, ALPACA], ids=["sharegpt-like", "alpaca-like"]
)
def test_max_reservation_fits_floor_capacity_over_max_length_requests(dataset):
    """Paper, Figure 13: Orca (Max) batches 7.00 requests on both datasets: 15.7K // 2048 = 7."""
    reqs = workload(150, **dataset, max_len=MAX_LEN, seed=1)
    res = run(ContiguousAllocator(CAPACITY_TOKENS, "max", MAX_LEN), reqs)
    assert res.mean_batch() == CAPACITY_TOKENS // MAX_LEN == 7


@pytest.mark.parametrize(
    "dataset", [SHAREGPT, ALPACA], ids=["sharegpt-like", "alpaca-like"]
)
def test_the_allocators_rank_as_in_the_paper(dataset):
    """Max < Pow2 < Oracle < paged in the number of requests batched together (paper, Figure 13)."""
    reqs = workload(
        1500, **dataset, max_len=MAX_LEN, seed=1
    )  # enough to fill the memory even when paged
    batch = {
        name: run(alloc, reqs).mean_batch()
        for name, alloc in {
            "max": ContiguousAllocator(CAPACITY_TOKENS, "max", MAX_LEN),
            "pow2": ContiguousAllocator(CAPACITY_TOKENS, "pow2", MAX_LEN),
            "oracle": ContiguousAllocator(CAPACITY_TOKENS, "oracle", MAX_LEN),
            "paged": PagedAllocator(CAPACITY_TOKENS // B, B),
        }.items()
    }
    assert batch["max"] < batch["pow2"] < batch["oracle"] < batch["paged"]


def test_the_memory_breakdown_is_close_to_the_papers_figure_2():
    """Paper, Figure 2 (token states): Orca (Max) 20.4%, vLLM 96.3%. A different workload and a
    first-fit baseline, so the bands are wide; the point is the order of magnitude and the gap."""
    reqs = workload(300, **SHAREGPT, max_len=MAX_LEN, seed=1)
    mx = run(ContiguousAllocator(CAPACITY_TOKENS, "max", MAX_LEN), reqs).shares()
    pg = run(PagedAllocator(CAPACITY_TOKENS // B, B), reqs).shares()
    assert 0.15 < mx["token states"] < 0.26 and mx["internal fragmentation"] > 0.5
    assert pg["token states"] > 0.93
    # a sequence that ends inside its last block never fills it: small, but not zero
    assert 0 < pg["internal fragmentation"] < 0.01


def test_a_workload_too_small_to_fill_the_memory_is_an_error_not_a_zero():
    res = run(
        PagedAllocator(CAPACITY_TOKENS // B, B),
        workload(20, **ALPACA, max_len=MAX_LEN, seed=1),
    )
    with pytest.raises(ValueError, match="too small"):
        res.mean_batch()
    assert (
        res.mean_batch(saturated_only=False) > 0
    )  # the unrestricted average still exists


def test_an_output_of_one_token_is_generated_at_admission_and_finishes_in_that_step():
    res = simulate(PagedAllocator(4, 4), [Request(0, 0, 3, 1)], 16, check=True)
    assert (res.finished, res.steps, res.tokens_generated) == (1, 1, 1)


# ---------------------------------------------------------------- the document


DOC = Path(__file__).resolve().parents[2] / "docs" / "kv-cache-design.md"


@pytest.mark.skipif(not DOC.exists(), reason="no docs/kv-cache-design.md")
def test_every_table_row_of_the_design_document_is_what_the_model_produces():
    """The document's numbers come from `report()`; this fails if either changes alone."""
    lines = [ln.replace("**", "") for ln in DOC.read_text().splitlines()]
    tables = report()

    for row in tables["sharegpt"] + tables["block size"]:
        assert row in lines, row

    # Alpaca is quoted in a sentence: batch sizes in order, and the paged token share
    alpaca = [row.split("|")[2].strip() for row in tables["alpaca"]]
    text = "\n".join(lines)
    assert f"batch {alpaca[0]}, {alpaca[1]}, {alpaca[2]} and {alpaca[3]}" in text
    assert f"paged has {tables['alpaca'][3].split('|')[4].strip()} token states" in text

    # the watermark study: every row, with the bold markers of the document removed
    for key in ("watermark throughput", "watermark regret"):
        for row in tables[key]:
            assert row.replace("**", "") in lines, row
    assert (
        f"{tables['best watermark'][0]} blocks (4.1% of the pool) has the smallest worst-case regret"
        in text.replace("**", "")
    )

    # the document shows a subset of the watermark sweep: every row it shows must be a real one
    # (the six-column table: the study's tables have seven and five columns and are checked above)
    shown = [
        ln
        for ln in lines
        if re.match(r"^\| \d+ \| [\d.]+% \| ", ln) and ln.count("|") == 7
    ]
    assert len(shown) >= 5 and all(ln in tables["watermark"] for ln in shown)
