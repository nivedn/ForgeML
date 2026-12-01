"""An executable reference model of the KV-cache manager specified in docs/kv-cache-design.md.

It is the specification in code: a paged allocator (block table, free list, reference counts), a
contiguous allocator for the baselines, a scheduler with first-come-first-served admission and
preemption by recomputation, and the fragmentation metrics. It is written to be read, not to be
fast, and it is independent of the C++ implementation that T39 to T41 will build: that one is
tested against this one.
"""

import math
from collections import deque
from dataclasses import dataclass, field
from itertools import pairwise

from forge_importer.kv_workload import generate


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def pow2_ceil(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


@dataclass(frozen=True)
class Request:
    id: int
    arrival: int  # the step at which it arrives
    prompt: int  # prompt length in tokens
    output: int  # number of tokens it will generate (known to the workload, not to the allocator)


class PagedAllocator:
    """Fixed-size blocks, a free list, one block table per sequence, reference counts per block."""

    name = "paged"

    def __init__(self, num_blocks: int, block_size: int, watermark_blocks: int = 0):
        self.n, self.b, self.watermark = num_blocks, block_size, watermark_blocks
        self.free = list(
            range(num_blocks - 1, -1, -1)
        )  # a stack: block 0 is handed out first
        self.ref = [0] * num_blocks
        self.table: dict[
            int, list[int]
        ] = {}  # sequence -> physical block ids, in logical order
        self.tokens: dict[int, int] = {}  # sequence -> tokens stored

    @property
    def capacity(self) -> int:
        return self.n * self.b

    def max_admissible(self) -> int:
        """The longest sequence that can ever be admitted: the pool less the watermark."""
        return max(0, self.n - self.watermark) * self.b

    def blocks_needed(self, tokens: int) -> int:
        return ceil_div(tokens, self.b)

    def can_admit(self, tokens: int, reserve: int = 0, **_) -> bool:
        """`reserve` is the blocks the running sequences still need this step: they come first."""
        return self.blocks_needed(tokens) <= len(self.free) - reserve - self.watermark

    def admit(self, seq: int, tokens: int, **_) -> None:
        assert tokens >= 1 and seq not in self.table
        assert self.blocks_needed(tokens) <= len(self.free)
        blocks = [self.free.pop() for _ in range(self.blocks_needed(tokens))]
        for blk in blocks:
            self.ref[blk] += 1
        self.table[seq], self.tokens[seq] = blocks, tokens

    def append_cost(self, seq: int) -> int:
        """The blocks storing one more token needs: one when the last block is full, or when it
        is shared and must be copied first (copy on write), otherwise none."""
        full = self.tokens[seq] == len(self.table[seq]) * self.b
        return 1 if full or self.ref[self.table[seq][-1]] > 1 else 0

    def blocks_free(self) -> int:
        return len(self.free)

    def append(self, seq: int) -> tuple[int, int]:
        """Stores one more token. Allocates a block when the last is full, and copies a shared
        last block before writing to it (copy on write). Returns (the block newly taken, the
        block it was copied from), each -1 when there is none: the caller that owns the KV data
        copies the second into the first."""
        assert self.append_cost(seq) <= len(self.free)
        table, n = self.table[seq], self.tokens[seq]
        allocated = copied_from = -1
        if n == len(table) * self.b:  # last block full: a new one
            allocated = self.free.pop()
            self.ref[allocated] += 1
            table.append(allocated)
        elif self.ref[table[-1]] > 1:  # shared and not full: copy it, then write
            copied_from = table[-1]
            self.ref[copied_from] -= 1
            allocated = self.free.pop()
            self.ref[allocated] += 1
            table[-1] = allocated
        self.tokens[seq] = n + 1
        return allocated, copied_from

    def fork(self, parent: int, child: int) -> None:
        """The child shares every block of the parent: nothing is copied or allocated."""
        assert child not in self.table
        self.table[child] = list(self.table[parent])
        self.tokens[child] = self.tokens[parent]
        for blk in self.table[child]:
            self.ref[blk] += 1

    def release(self, seq: int) -> None:
        for blk in self.table.pop(seq):
            self.ref[blk] -= 1
            if self.ref[blk] == 0:
                self.free.append(blk)
        del self.tokens[seq]

    # -- accounting, in token slots --
    def allocated(self, seq: int) -> int:
        return len(self.table[seq]) * self.b

    def filled(self, seq: int) -> int:
        return self.tokens[seq]

    def free_slots(self) -> int:
        return len(self.free) * self.b

    def largest_free(self) -> int:
        return (
            self.free_slots()
        )  # any free blocks can serve any request: the table maps them

    def check(self) -> None:
        """The invariants: every block is free or referenced, reference counts match the tables."""
        counted = [0] * self.n
        for blocks in self.table.values():
            for blk in blocks:
                counted[blk] += 1
        assert counted == self.ref
        assert sorted(self.free) == [i for i in range(self.n) if self.ref[i] == 0]
        assert len(set(self.free)) == len(self.free)
        for seq, blocks in self.table.items():
            assert len(blocks) == self.blocks_needed(self.tokens[seq])
            # the waste of a sequence stays within one block (the paper's bound)
            assert 0 <= len(blocks) * self.b - self.tokens[seq] < self.b


class ContiguousAllocator:
    """One contiguous extent per sequence, reserved when it is admitted (first fit, coalescing).
    `policy` is how much it reserves: the model's maximum length ("max"), prompt plus the output
    length rounded up to a power of two ("pow2"), or exactly prompt plus output ("oracle")."""

    def __init__(self, capacity: int, policy: str, max_len: int):
        assert policy in ("max", "pow2", "oracle")
        assert max_len <= capacity, (
            "a sequence of the maximum length must fit the memory"
        )
        self.cap, self.policy, self.max_len = capacity, policy, max_len
        self.name = f"contiguous-{policy}"
        self.extents = [(0, capacity)]  # free extents, sorted by start
        self.where: dict[int, tuple[int, int]] = {}  # sequence -> (start, size)
        self.tokens: dict[int, int] = {}

    @property
    def capacity(self) -> int:
        return self.cap

    def max_admissible(self) -> int:
        return (
            self.cap
        )  # an empty memory is one free extent: any reservation (at most max_len) fits

    def reservation(self, prompt: int, output: int) -> int:
        if self.policy == "max":
            return self.max_len
        if self.policy == "pow2":
            return min(self.max_len, prompt + pow2_ceil(output))
        return prompt + output

    def _fit(self, size: int) -> int | None:
        return next(
            (i for i, (_, length) in enumerate(self.extents) if length >= size), None
        )

    def can_admit(self, tokens: int, prompt: int = 0, output: int = 0, **_) -> bool:
        return self._fit(self.reservation(prompt, output)) is not None

    def admit(
        self, seq: int, tokens: int, prompt: int = 0, output: int = 0, **_
    ) -> None:
        size = self.reservation(prompt, output)
        i = self._fit(size)
        assert i is not None and tokens <= size
        start, length = self.extents[i]
        if length == size:
            del self.extents[i]
        else:
            self.extents[i] = (start + size, length - size)
        self.where[seq], self.tokens[seq] = (start, size), tokens

    def append_cost(self, seq: int) -> int:
        return 0  # the whole reservation is already ours

    def blocks_free(self) -> int:
        return 1 << 60

    def append(self, seq: int) -> None:
        assert self.tokens[seq] < self.where[seq][1], "grew past its reservation"
        self.tokens[seq] += 1

    def release(self, seq: int) -> None:
        start, size = self.where.pop(seq)
        del self.tokens[seq]
        self.extents.append((start, size))
        self.extents.sort()
        merged: list[tuple[int, int]] = []
        for s, length in self.extents:
            if merged and merged[-1][0] + merged[-1][1] == s:
                merged[-1] = (merged[-1][0], merged[-1][1] + length)
            else:
                merged.append((s, length))
        self.extents = merged

    def allocated(self, seq: int) -> int:
        return self.where[seq][1]

    def filled(self, seq: int) -> int:
        return self.tokens[seq]

    def free_slots(self) -> int:
        return sum(length for _, length in self.extents)

    def largest_free(self) -> int:
        return max((length for _, length in self.extents), default=0)

    def check(self) -> None:
        spans = sorted([*self.extents, *self.where.values()])
        assert spans[0][0] == 0 and spans[-1][0] + spans[-1][1] == self.cap
        for (s1, l1), (s2, _) in pairwise(spans):
            assert s1 + l1 == s2, "gap or overlap"


class BuddyAllocator:
    """The contiguous baseline with the paper's placement: a buddy allocator. The reservation of
    `policy` (as ContiguousAllocator) is rounded up to a power of two and placed in an aligned
    block of that size, found by splitting a larger free block; a freed block merges with its
    buddy while that is free. A capacity that is not a power of two is cut into aligned
    power-of-two chunks, largest first, and the largest chunk is the longest reservation."""

    def __init__(self, capacity: int, policy: str, max_len: int):
        assert policy in ("max", "pow2", "oracle")
        self.cap, self.policy, self.max_len = capacity, policy, max_len
        self.name = f"buddy-{policy}"
        self.free: dict[int, set[int]] = {
            k: set() for k in range(63)
        }  # order -> starts
        position, self.largest_chunk = 0, 0
        for k in range(62, -1, -1):
            if capacity & (1 << k):
                self.free[k].add(position)
                position += 1 << k
                self.largest_chunk = self.largest_chunk or 1 << k
        assert pow2_ceil(max_len) <= self.largest_chunk, (
            "a sequence of the maximum length must fit"
        )
        self.where: dict[int, tuple[int, int]] = {}  # sequence -> (start, size)
        self.tokens: dict[int, int] = {}

    @property
    def capacity(self) -> int:
        return self.cap

    def max_admissible(self) -> int:
        return self.largest_chunk

    def reservation(self, prompt: int, output: int) -> int:
        if self.policy == "max":
            size = self.max_len
        elif self.policy == "pow2":
            size = min(self.max_len, prompt + pow2_ceil(output))
        else:
            size = prompt + output
        return min(pow2_ceil(size), self.largest_chunk)

    @staticmethod
    def _order(size: int) -> int:
        return (size - 1).bit_length() if size > 1 else 0

    def _room(self, order: int) -> int | None:
        return next((k for k in range(order, 63) if self.free[k]), None)

    def can_admit(
        self, tokens: int, reserve: int = 0, prompt: int = 0, output: int = 0, **_
    ) -> bool:
        return self._room(self._order(self.reservation(prompt, output))) is not None

    def admit(
        self, seq: int, tokens: int, prompt: int = 0, output: int = 0, **_
    ) -> None:
        assert seq not in self.where
        size = self.reservation(prompt, output)
        assert 1 <= tokens <= size
        want = self._order(size)
        k = self._room(want)
        assert k is not None
        start = min(self.free[k])  # the lowest start: deterministic
        self.free[k].remove(start)
        while k > want:  # split: keep the lower half, the upper half is free
            k -= 1
            self.free[k].add(start + (1 << k))
        self.where[seq], self.tokens[seq] = (start, size), tokens

    def append_cost(self, seq: int) -> int:
        return 0

    def blocks_free(self) -> int:
        return 1 << 60

    def append(self, seq: int) -> tuple[int, int]:
        assert self.tokens[seq] < self.where[seq][1], "grew past its reservation"
        self.tokens[seq] += 1
        return -1, -1

    def release(self, seq: int) -> None:
        start, size = self.where.pop(seq)
        del self.tokens[seq]
        k = self._order(size)
        while k < 62:  # merge with the buddy while it is free
            buddy = start ^ (1 << k)
            if buddy not in self.free[k]:
                break
            self.free[k].remove(buddy)
            start = min(start, buddy)
            k += 1
        self.free[k].add(start)

    def allocated(self, seq: int) -> int:
        return self.where[seq][1]

    def filled(self, seq: int) -> int:
        return self.tokens[seq]

    def free_slots(self) -> int:
        return sum(len(starts) << k for k, starts in self.free.items())

    def largest_free(self) -> int:
        return max((1 << k for k, starts in self.free.items() if starts), default=0)

    def check(self) -> None:
        spans = [(start, 1 << k) for k, starts in self.free.items() for start in starts]
        assert all(start % size == 0 for start, size in spans), (
            "a free block is not aligned"
        )
        for seq, (start, size) in self.where.items():
            assert (
                size == pow2_ceil(size)
                and start % size == 0
                and 1 <= self.tokens[seq] <= size
            )
            spans.append((start, size))
        spans.sort()
        assert spans[0][0] == 0 and spans[-1][0] + spans[-1][1] == self.cap
        for (s1, l1), (s2, _) in pairwise(spans):
            assert s1 + l1 == s2, "gap or overlap"
        for k, starts in self.free.items():
            assert not any(start ^ (1 << k) in starts for start in starts), (
                "buddies not merged"
            )


@dataclass
class Outcome:
    """What happened to one request, in steps; -1: it never happened."""

    id: int
    arrival: int
    prompt: int
    output: int
    first_admit: int = -1
    finish: int = -1
    preemptions: int = 0
    rejected: bool = False


@dataclass
class Result:
    steps: int = 0
    finished: int = 0
    rejected: int = 0
    preemptions: int = 0
    recomputed: int = 0  # tokens run through the prompt phase again after a preemption
    tokens_generated: int = 0
    batch: list[int] = field(default_factory=list)  # running sequences, per step
    # per step, in token slots: filled, reserved-for-later-use, never-to-be-used, unallocated
    breakdown: list[tuple[int, int, int, int]] = field(default_factory=list)
    external: list[int] = field(
        default_factory=list
    )  # free slots that are not in the largest free extent
    saturated: list[bool] = field(
        default_factory=list
    )  # was a request waiting at the end of the step
    prefill: list[int] = field(
        default_factory=list
    )  # tokens run through the prompt phase in the step (new prompts and resumed sequences)
    events: list[list[str]] = field(
        default_factory=list
    )  # "admit 3", "preempt 5", "finish 2"
    outcomes: list[Outcome] = field(
        default_factory=list
    )  # every request, (arrival, id) order

    def elapsed(self, phi: float | None = None) -> float:
        """The time taken, in decode iterations. Each step is one iteration; with `phi` (the
        prompt-phase tokens that cost as much as one iteration) each step also pays
        prefill / phi for the prompts and the recomputations it ran. None: prefill is free."""
        return self.steps + (sum(self.prefill) / phi if phi else 0.0)

    def throughput(self, phi: float | None = None) -> float:
        """Tokens generated per decode iteration of time."""
        return self.tokens_generated / self.elapsed(phi)

    def _normalized_latencies(self, phi: float | None) -> list[float]:
        """(time from the start of the step a request arrived at to the end of the step it
        finished) / its output length, for the finished ones. Time is in decode iterations."""
        after = [0.0]
        for prefill in self.prefill:
            after.append(after[-1] + 1.0 + (prefill / phi if phi else 0.0))
        return [
            (after[o.finish + 1] - after[o.arrival]) / o.output
            for o in self.outcomes
            if o.finish >= 0
        ]

    def mean_normalized_latency(self, phi: float | None = None) -> float | None:
        values = self._normalized_latencies(phi)
        return sum(values) / len(values) if values else None

    def normalized_latency_percentile(
        self, p: float, phi: float | None = None
    ) -> float | None:
        values = sorted(self._normalized_latencies(phi))
        if not values:
            return None
        return values[
            min(max(math.ceil(p * len(values)), 1), len(values)) - 1
        ]  # nearest rank

    def mean_unfilled_per_sequence(self, saturated_only: bool = True) -> float | None:
        """Over the steps with a running sequence: the allocated slots that hold no token yet,
        per running sequence, on average."""
        rows = [
            (reserved + internal) / batch
            for (_, reserved, internal, _), batch, sat in zip(
                self.breakdown, self.batch, self.saturated, strict=True
            )
            if (sat or not saturated_only) and batch > 0
        ]
        return sum(rows) / len(rows) if rows else None

    def _steps(self, saturated_only: bool) -> list[int]:
        """The indexes of the steps to average over. Saturated steps are those that ended with a
        request still waiting: memory, not the arrival of requests, was the limit."""
        steps = [i for i, s in enumerate(self.saturated) if s or not saturated_only]
        if not steps:
            raise ValueError(
                "no step was saturated: the workload is too small to fill the memory"
            )
        return steps

    def mean_batch(self, saturated_only: bool = True) -> float:
        steps = self._steps(saturated_only)
        return sum(self.batch[i] for i in steps) / len(steps)

    def shares(self, saturated_only: bool = True) -> dict[str, float]:
        """Where the slots were, as fractions of the capacity (they sum to 1), averaged over steps."""
        rows = [self.breakdown[i] for i in self._steps(saturated_only)]
        total = [sum(col) for col in zip(*rows, strict=True)]
        names = ("token states", "reservation", "internal fragmentation", "unallocated")
        return {n: t / sum(total) for n, t in zip(names, total, strict=True)}


def simulate(
    allocator,
    requests: list[Request],
    max_len: int,
    check: bool = False,
    trace: list | None = None,
) -> Result:
    """Runs the requests to completion, one decode iteration per step.

    Each step: (1) the running sequences must all be able to store one more token; while the
    blocks that need are more than the free ones, the latest arrival is preempted (recomputation:
    it loses its blocks and goes back into the waiting queue in arrival order); (2) if nothing was
    preempted, waiting requests are admitted first come first served while they fit; (3) every
    running sequence stores one more token, and those that have generated all of theirs leave.
    A request that could never be admitted (prompt + output over what the allocator can ever
    hold, or over max_len) is rejected on arrival. That makes a deadlock unreachable: with
    nothing running the memory is empty, and every request that was let in fits it.
    With a list as `trace`, each step appends (step, events, block tables, free list)."""
    res = Result()
    pending = deque(sorted(requests, key=lambda r: (r.arrival, r.id)))
    waiting: list[Request] = []  # in arrival order
    running: list[Request] = []  # in arrival order
    generated: dict[int, int] = {}
    outcome: dict[int, Outcome] = {}
    limit = min(
        allocator.max_admissible(), max_len
    )  # longer than this could never be admitted
    t = 0
    while pending or waiting or running:
        while pending and pending[0].arrival <= t:
            r = pending.popleft()
            outcome[r.id] = Outcome(r.id, r.arrival, r.prompt, r.output)
            res.outcomes.append(outcome[r.id])
            if r.prompt + r.output > limit:
                res.rejected += 1
                outcome[r.id].rejected = True
            else:
                waiting.append(r)

        events: list[str] = []
        preempted = False
        while (
            sum(allocator.append_cost(r.id) for r in running) > allocator.blocks_free()
        ):
            victim = running.pop()
            events.append(f"preempt {victim.id}")
            outcome[victim.id].preemptions += 1
            allocator.release(victim.id)
            waiting.append(victim)
            waiting.sort(key=lambda w: (w.arrival, w.id))
            res.preemptions += 1
            preempted = True

        reserve = sum(
            allocator.append_cost(r.id) for r in running
        )  # the running ones are served first
        admitted: set[int] = set()
        prefilled = 0
        while waiting and not preempted:
            head = waiting[0]
            length = head.prompt + generated.get(
                head.id, 0
            )  # a resumed sequence recomputes
            hint = {"prompt": head.prompt, "output": head.output, "reserve": reserve}
            if not allocator.can_admit(length + 1, **hint):
                break
            allocator.admit(
                head.id, length + 1, **hint
            )  # its prompt, and the token it generates
            if (
                head.id in generated
            ):  # it was preempted: its tokens go through the prompt phase again
                res.recomputed += length
            prefilled += length
            generated[head.id] = generated.get(head.id, 0) + 1
            res.tokens_generated += 1
            admitted.add(head.id)
            events.append(f"admit {head.id}")
            if outcome[head.id].first_admit < 0:
                outcome[head.id].first_admit = t
            running.append(waiting.pop(0))

        if not running and waiting:
            raise RuntimeError(
                f"deadlock: nothing is running and request {waiting[0].id} cannot be admitted"
            )
        for r in running:
            if r.id not in admitted:
                allocator.append(r.id)
                generated[r.id] += 1
                res.tokens_generated += 1
        if check:
            allocator.check()

        # measure, in token slots, before the finished sequences leave
        filled = reserved = internal = 0
        for r in running:
            alloc, stored, final = (
                allocator.allocated(r.id),
                allocator.filled(r.id),
                r.prompt + r.output,
            )
            filled += stored
            reserved += max(0, min(alloc, final) - stored)
            internal += max(0, alloc - final)
        res.breakdown.append((filled, reserved, internal, allocator.free_slots()))
        res.external.append(allocator.free_slots() - allocator.largest_free())
        res.batch.append(len(running))
        res.saturated.append(bool(waiting))
        res.prefill.append(prefilled)

        for r in list(running):
            if generated[r.id] == r.output:
                events.append(f"finish {r.id}")
                outcome[r.id].finish = t
                allocator.release(r.id)
                running.remove(r)
                res.finished += 1
        res.events.append(events)
        if trace is not None:
            tables = {
                r.id: list(getattr(allocator, "table", {}).get(r.id, []))
                for r in running
            }
            trace.append((t, events, tables, list(getattr(allocator, "free", []))))
        t += 1
        res.steps = t
    return res


def workload(
    n: int,
    mean_prompt: float,
    mean_output: float,
    sigma: float,
    max_len: int,
    seed: int,
) -> list[Request]:
    """`n` requests, all arriving at step 0 (a saturating load), with log-normal prompt and output
    lengths. The generator is the package's (forge_importer.kv_workload): the workloads of the
    reference model and the traces the C++ simulator reads come from the same code."""
    return [
        Request(t.id, t.arrival, t.prompt, t.output)
        for t in generate(n, mean_prompt, mean_output, sigma, max_len, seed)
    ]


# ---------------------------------------------------------------------------------- the report
# The tables of docs/kv-cache-design.md. A test checks that every row of the document is one of
# these, so the numbers cannot drift from the code.

CAPACITY = (
    15728  # token slots: OPT-13B on an A100 40GB, 12 GiB of KV cache (paper, Table 1)
)
MAX_LEN = 2048
BLOCK = 16
SHAREGPT = {
    "mean_prompt": 161.31,
    "mean_output": 337.99,
    "sigma": 1.0,
}  # means: paper, Figure 11
ALPACA = {"mean_prompt": 19.31, "mean_output": 58.45, "sigma": 0.7}


def report() -> dict[str, list[str]]:
    """Markdown table rows for every table of the design document, keyed by table."""

    def allocators() -> dict[str, object]:
        return {
            "contiguous, max": ContiguousAllocator(CAPACITY, "max", MAX_LEN),
            "contiguous, pow2": ContiguousAllocator(CAPACITY, "pow2", MAX_LEN),
            "contiguous, oracle": ContiguousAllocator(CAPACITY, "oracle", MAX_LEN),
            "paged, B=16": PagedAllocator(CAPACITY // BLOCK, BLOCK),
        }

    out: dict[str, list[str]] = {}
    for key, ds, n in (("sharegpt", SHAREGPT, 1000), ("alpaca", ALPACA, 3000)):
        reqs = workload(n, max_len=MAX_LEN, seed=1, **ds)
        rows = []
        for name, alloc in allocators().items():
            r = simulate(alloc, reqs, MAX_LEN)
            sh = r.shares()
            sat = [i for i, s in enumerate(r.saturated) if s]
            stranded = sum(r.external[i] for i in sat) / len(sat) / CAPACITY
            rows.append(
                f"| {name} | {r.mean_batch():.1f} | {r.steps:,} | {sh['token states']:.1%} | "
                f"{sh['reservation']:.1%} | {sh['internal fragmentation']:.1%} | "
                f"{sh['unallocated']:.1%} | {stranded:.1%} | {r.preemptions:,} |"
            )
        out[key] = rows

    reqs = workload(1000, max_len=MAX_LEN, seed=1, **SHAREGPT)
    batch, token, unfilled = [], [], []
    for b in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        r = simulate(PagedAllocator(CAPACITY // b, b), reqs, MAX_LEN)
        per_seq = [
            (rs + it) / bt
            for (_, rs, it, _), bt, s in zip(
                r.breakdown, r.batch, r.saturated, strict=True
            )
            if s and bt
        ]
        batch.append(f"{r.mean_batch():.1f}")
        token.append(f"{r.shares()['token states']:.1%}")
        unfilled.append(f"{sum(per_seq) / len(per_seq):.1f}")
    out["block size"] = [
        "| batch | " + " | ".join(batch) + " |",
        "| token states | " + " | ".join(token) + " |",
        "| unfilled per sequence | " + " | ".join(unfilled) + " |",
    ]

    useful = sum(r.prompt + r.output for r in reqs)
    rows = []
    for wm in (0, 5, 10, 25, 50, 100, 200):
        r = simulate(
            PagedAllocator(CAPACITY // BLOCK, BLOCK, watermark_blocks=wm), reqs, MAX_LEN
        )
        rows.append(
            f"| {wm} | {wm / (CAPACITY // BLOCK):.1%} | {r.mean_batch():.1f} | {r.steps:,} | "
            f"{r.preemptions / len(reqs):.2f} | {r.recomputed / useful:.1%} |"
        )
    out["watermark"] = rows
    out.update(watermark_study())
    return out


# The cost model of D11: a step takes one decode iteration plus prefill / PHI for the prompt-phase
# tokens it ran (new prompts and recomputed sequences). PHI, the prompt-phase tokens that cost as
# much as one decode iteration, is not measured here, so the study covers a range of it.
PHIS: list[float | None] = [
    64,
    128,
    256,
    512,
    1024,
    4096,
    None,
]  # None: prefill is free
STUDY_WATERMARKS = [0, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 200]
STUDY_WORKLOADS = {
    "ShareGPT-like": (SHAREGPT, 1000),
    "Alpaca-like": (ALPACA, 3000),
}


def watermark_study() -> dict[str, list[str]]:
    """Throughput against the watermark for each prefill speed, and the worst-case regret of each
    watermark: the throughput lost against the best watermark for that workload and prefill
    speed. Two seeds per workload."""
    pool = CAPACITY // BLOCK
    runs: dict[tuple[str, int], dict[int, Result]] = {}
    for name, (ds, n) in STUDY_WORKLOADS.items():
        for seed in (1, 2):
            reqs = workload(n, max_len=MAX_LEN, seed=seed, **ds)
            runs[(name, seed)] = {
                wm: simulate(
                    PagedAllocator(pool, BLOCK, watermark_blocks=wm), reqs, MAX_LEN
                )
                for wm in STUDY_WATERMARKS
            }

    def regret(wm: int, keys: list[tuple[str, int]]) -> float:
        worst = 0.0
        for key in keys:
            for phi in PHIS:
                best = max(runs[key][w].throughput(phi) for w in STUDY_WATERMARKS)
                worst = max(worst, 1 - runs[key][wm].throughput(phi) / best)
        return worst

    shown = [0, 10, 25, 50, 100, 200]
    columns = [64, 256, 1024, 4096, None]
    sharegpt = runs[("ShareGPT-like", 1)]
    best = {c: max(sharegpt[w].throughput(c) for w in shown) for c in columns}
    thr = []
    for wm in shown:
        cells = []
        for c in columns:
            v = sharegpt[wm].throughput(c)
            cells.append(f"**{v:.2f}**" if v == best[c] else f"{v:.2f}")
        thr.append(f"| {wm} | {wm / pool:.1%} | " + " | ".join(cells) + " |")

    keys_all = list(runs)
    keys_sg = [k for k in keys_all if k[0] == "ShareGPT-like"]
    keys_al = [k for k in keys_all if k[0] == "Alpaca-like"]
    low = min(STUDY_WATERMARKS, key=lambda w: regret(w, keys_all))
    reg = []
    for wm in (0, 10, 20, 30, 40, 50, 75, 100):
        cells = [f"{regret(wm, k):.1%}" for k in (keys_all, keys_sg, keys_al)]
        row = f"| {wm} | {wm / pool:.1%} | " + " | ".join(cells) + " |"
        reg.append(
            row.replace("| ", "| **", 1).replace(" | ", "** | ", 1)
            if wm == low
            else row
        )
    return {
        "watermark throughput": thr,
        "watermark regret": reg,
        "best watermark": [str(low)],
    }
