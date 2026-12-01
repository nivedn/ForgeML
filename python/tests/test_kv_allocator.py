"""The C++ block allocator (standalone/kv_cache) against the reference model of the design.

`kv_trace` replays a script of operations and prints the whole state after each: the free stack,
every block's reference count, every sequence's token count and block table. The same operations
are run on the Python reference (kv_reference.PagedAllocator), and the two must agree at every
step: the same blocks handed out in the same order. The operation streams are the real ones: what
the scheduler of the reference model does on the worked example and on a loaded workload (with
preemptions), and random streams with forks.

Skipped when kv_trace is not built: `just kvcache`.
"""

import os
import random
import subprocess
from pathlib import Path

import pytest
from kv_reference import PagedAllocator, Request, simulate, workload

ROOT = Path(__file__).resolve().parents[2]
KV_TRACE = Path(os.environ.get("KV_TRACE", ROOT / "build" / "kv_cache" / "kv_trace"))
pytestmark = pytest.mark.skipif(
    not KV_TRACE.exists(), reason="run `just kvcache` first"
)


def state_text(a: PagedAllocator) -> str:
    """The state in the format kv_trace prints."""
    lines = [
        "free" + "".join(f" {b}" for b in a.free),
        "ref" + "".join(f" {c}" for c in a.ref),
    ]
    for seq in sorted(a.table):
        table = "".join(f" {b}" for b in a.table[seq])
        lines.append(f"seq {seq} tokens {a.tokens[seq]} table{table}")
    return "\n".join(lines) + "\n--\n"


class Recording(PagedAllocator):
    """The reference allocator, writing down every operation and query it receives, each with the
    answer the reference gave (the state after a mutation, the value for a query)."""

    def __init__(self, num_blocks: int, block_size: int, watermark_blocks: int = 0):
        super().__init__(num_blocks, block_size, watermark_blocks)
        self.log = [
            (f"init {num_blocks} {block_size} {watermark_blocks}", state_text(self))
        ]

    def _note(self, command: str) -> None:
        self.log.append((command, state_text(self)))

    def can_admit(self, tokens: int, reserve: int = 0, **kw) -> bool:
        answer = super().can_admit(tokens, reserve=reserve, **kw)
        self.log.append((f"can_admit {tokens} {reserve}", f"value {int(answer)}\n--\n"))
        return answer

    def append_cost(self, seq: int) -> int:
        cost = super().append_cost(seq)
        self.log.append((f"cost {seq}", f"value {cost}\n--\n"))
        return cost

    def admit(self, seq: int, tokens: int, **kw) -> None:
        super().admit(seq, tokens, **kw)
        self._note(f"admit {seq} {tokens}")

    def append(self, seq: int) -> tuple[int, int]:
        allocated, copied_from = super().append(seq)
        self.log.append(
            (
                f"append {seq}",
                f"appended {allocated} {copied_from}\n" + state_text(self),
            )
        )
        return allocated, copied_from

    def fork(self, parent: int, child: int) -> None:
        super().fork(parent, child)
        self._note(f"fork {parent} {child}")

    def release(self, seq: int) -> None:
        super().release(seq)
        self._note(f"release {seq}")


def run_cpp(commands: list[str]) -> list[str]:
    done = subprocess.run(
        [str(KV_TRACE)],
        input="\n".join(commands) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return [block + "--\n" for block in done.stdout.split("--\n")[:-1]]


def assert_same(log: list[tuple[str, str]]) -> None:
    got = run_cpp(
        [command for command, _ in log]
    )  # a block: "appended A C" (appends only), then the state
    assert len(got) == len(log)
    for i, ((command, expected), actual) in enumerate(zip(log, got, strict=True)):
        assert actual == expected, (
            f"step {i} ({command}):\n--- reference\n{expected}--- C++\n{actual}"
        )


# ------------------------------------------------------------------ the streams


def test_the_worked_example_of_the_design_step_by_step():
    """Six blocks of four slots, three requests, one preemption: the stream of the design note."""
    a = Recording(6, 4)
    res = simulate(
        a, [Request(0, 0, 5, 5), Request(1, 0, 4, 7), Request(2, 0, 3, 6)], 24
    )
    assert (
        res.preemptions == 1 and len(a.log) > 40
    )  # it does contain a preemption and many steps
    assert_same(a.log)


@pytest.mark.parametrize("watermark", [0, 3])
def test_the_operations_of_a_loaded_scheduler_run_with_preemptions(watermark):
    a = Recording(24, 4, watermark)
    reqs = workload(80, mean_prompt=14, mean_output=22, sigma=0.8, max_len=96, seed=4)
    res = simulate(a, reqs, 96)
    assert res.preemptions > 0 and len(a.log) > 1000
    assert_same(a.log)


def random_stream(seed: int) -> tuple[Recording, int, int]:
    """A random valid stream of operations on the reference, with the number of forks and of
    writes to a shared, not full, last block (the ones that copy) it contains."""
    rng = random.Random(seed)
    block_size = rng.choice([1, 2, 3, 4, 8])
    a = Recording(rng.randint(5, 20), block_size, watermark_blocks=rng.randint(0, 2))
    next_id = forks = copies = 0
    for _ in range(300):
        live = sorted(a.table)
        op = rng.randrange(10)
        if op < 3 or not live:
            tokens = rng.randint(1, 3 * block_size)
            if a.can_admit(tokens, reserve=rng.randint(0, 2)) and a.blocks_needed(
                tokens
            ) <= len(a.free):
                a.admit(next_id, tokens)
                next_id += 1
        elif op < 6:
            seq = rng.choice(live)
            copies += a.ref[a.table[seq][-1]] > 1 and a.tokens[seq] % block_size != 0
            if a.append_cost(seq) <= len(a.free):
                a.append(seq)
        elif op < 7:
            a.fork(rng.choice(live), next_id)
            next_id += 1
            forks += 1
        else:
            a.release(rng.choice(live))
    return a, forks, copies


@pytest.mark.parametrize("seed", range(10))
def test_random_streams_with_forks_and_copy_on_write(seed):
    a, _, _ = random_stream(seed)
    assert_same(a.log)


def test_the_random_streams_really_fork_and_really_copy_on_write():
    """Guards the test above: a stream that never forks or never writes to a shared block proves nothing."""
    totals = [random_stream(seed)[1:] for seed in range(10)]
    assert sum(f for f, _ in totals) >= 20 and sum(c for _, c in totals) >= 10


def test_at_least_one_stream_copies_a_shared_block_on_write():
    """Guards the test above: forks alone prove nothing unless a write to a shared block happens."""
    a = Recording(8, 4)
    a.admit(1, 6)
    a.fork(1, 2)
    a.append(2)  # copies the shared last block
    a.append_cost(1)
    a.append(1)
    a.release(2)
    a.release(1)
    assert a.table == {} and len(a.free) == 8
    assert_same(a.log)


# ------------------------------------------------------------------ the tool itself


def test_the_watermark_and_reserve_decide_can_admit_the_same_way():
    a = Recording(10, 4, watermark_blocks=2)
    for tokens, reserve in [(32, 0), (33, 0), (32, 1), (28, 1)]:
        a.can_admit(tokens, reserve)
    answers = [out for _, out in a.log[1:]]
    assert answers == [
        "value 1\n--\n",
        "value 0\n--\n",
        "value 0\n--\n",
        "value 1\n--\n",
    ]
    assert_same(a.log)


def test_a_violated_precondition_aborts_the_tool_and_says_which():
    done = subprocess.run(
        [str(KV_TRACE)],
        input="init 4 4\nappend 9\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode != 0
    assert "precondition failed" in done.stderr


def test_an_unknown_command_and_a_command_before_init_are_errors():
    for script, message in (
        ("frobnicate 1\n", "before init"),
        ("init 2 2\nfrobnicate 1\n", "unknown command"),
    ):
        done = subprocess.run(
            [str(KV_TRACE)], input=script, capture_output=True, text=True, check=False
        )
        assert done.returncode == 2 and message in done.stderr
