"""The loops that --forge-apply-tiling emits cover the iteration space exactly.

The standalone library checks that a tile size splits M, N and K without a gap or an overlap
(`split_axis`, tile_cover_test). This does the same to the loops in the IR: it reads each
`scf.for` and each remainder map back out of the text, replays them, and requires that

  * the loops are the ones the tile asks for: one per dimension the tile does not already cover,
    nested M, N, K, each from 0 to the dimension in steps of the tile;
  * a remainder map `min(tile, dimension - i)` exists exactly when the tile does not divide;
  * the tiles the loops visit are disjoint, in order, and add up to the whole dimension.

It runs the built compiler and is skipped without it.
"""

import random
import re
import subprocess
from pathlib import Path

import pytest

FORGE_OPT = Path(__file__).resolve().parents[2] / "build" / "bin" / "forge-opt"
pytestmark = pytest.mark.skipif(not FORGE_OPT.exists(), reason="run `just build` first")


def _tiled_ir(m: int, n: int, k: int, tile: tuple[int, int, int], relu: bool) -> str:
    """A matmul (or a linear with a relu) with the given tile, lowered and tiled."""
    if relu:
        op = (
            f"forge.linear %x, %w, %b {{forge.tile = array<i64: {tile[0]}, {tile[1]}, {tile[2]}>, "
            f"forge.tile_bytes = array<i64: 1, 2>, relu}} : (tensor<{m}x{k}xf32>, "
            f"tensor<{k}x{n}xf32>, tensor<{n}xf32>) -> tensor<{m}x{n}xf32>"
        )
        args = f"%x: tensor<{m}x{k}xf32>, %w: tensor<{k}x{n}xf32>, %b: tensor<{n}xf32>"
    else:
        op = (
            f"forge.matmul %x, %w {{forge.tile = array<i64: {tile[0]}, {tile[1]}, {tile[2]}>}} "
            f": (tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32>"
        )
        args = f"%x: tensor<{m}x{k}xf32>, %w: tensor<{k}x{n}xf32>"
    text = f"func.func @main({args}) -> tensor<{m}x{n}xf32> {{\n  %0 = {op}\n  return %0 : tensor<{m}x{n}xf32>\n}}\n"
    done = subprocess.run(
        [FORGE_OPT, "-", "--convert-forge-to-linalg", "--forge-apply-tiling"],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def _loops(ir: str) -> list[tuple[int, int, int | None]]:
    """(upper bound, step, remainder dimension or None) of every scf.for, outermost first.
    The remainder dimension is the one in the loop's `min(tile, dimension - i)` map."""
    constants = {
        name: int(v)
        for name, v in re.findall(r"%(\w+) = arith\.constant (\d+) : index", ir)
    }
    maps = {
        name: (int(dim), int(tile))
        for name, dim, tile in re.findall(
            r"#(\w+) = affine_map<\(d0\) -> \(-d0 \+ (\d+), (\d+)\)>", ir
        )
    }
    uses = {  # induction variable -> map, from `affine.min #map(%iv)`
        iv: maps[name] for name, iv in re.findall(r"affine\.min #(\w+)\(%(\w+)\)", ir)
    }
    loops = []
    for iv, ub, step in re.findall(r"scf\.for %(\w+) = %\w+ to %(\w+) step %(\w+)", ir):
        remainder = uses.get(iv)
        if remainder is not None:
            assert remainder == (constants[ub], constants[step]), (
                "the remainder map is for another loop"
            )
        loops.append(
            (constants[ub], constants[step], remainder[0] if remainder else None)
        )
    return loops


def _verify(
    loops: list[tuple[int, int, int | None]],
    m: int,
    n: int,
    k: int,
    tile: tuple[int, int, int],
) -> None:
    """Raises AssertionError unless `loops` are exactly what `tile` asks for and cover M, N, K."""
    # one loop per dimension the tile does not cover, M outside N outside K
    wanted = [(d, t) for d, t in zip((m, n, k), tile) if t < d]
    assert [(ub, step) for ub, step, _ in loops] == wanted

    for ub, step, remainder in loops:
        # a remainder map exactly when the tile does not divide
        assert (remainder is not None) == (ub % step != 0), (ub, step, remainder)
        # replay the loop: tiles are consecutive, disjoint, and add up to the dimension
        position = 0
        for start in range(0, ub, step):
            assert start == position
            extent = min(step, ub - start) if remainder is not None else step
            assert extent >= 1
            position += extent
        assert position == ub


def _check(m: int, n: int, k: int, tile: tuple[int, int, int], relu: bool) -> None:
    _verify(_loops(_tiled_ir(m, n, k, tile, relu)), m, n, k, tile)


@pytest.mark.parametrize("relu", [False, True], ids=["matmul", "linear-relu"])
@pytest.mark.parametrize(
    ("m", "n", "k", "tile"),
    [
        (48, 48, 48, (16, 16, 16)),
        (40, 48, 40, (16, 16, 16)),
        (7, 11, 9, (3, 5, 4)),
        (40, 64, 50, (8, 32, 32)),
        (100, 8, 8, (64, 8, 8)),
        (3, 2, 2, (1, 1, 1)),
        (8, 16, 10, (8, 16, 10)),
        (8, 16, 10, (64, 64, 64)),
        (6, 40, 10, (16, 16, 16)),
    ],
)
def test_loops_cover_the_iteration_space_exactly(m, n, k, tile, relu):
    _check(m, n, k, tile, relu)


def test_random_sizes_and_tiles():
    """A seeded sweep, tiles of any size (not powers of two), a linear and a plain matmul."""
    rng = random.Random(2024)
    for i in range(60):
        m, n, k = (rng.randint(1, 70) for _ in range(3))
        tile = (rng.randint(1, 80), rng.randint(1, 80), rng.randint(1, 80))
        _check(m, n, k, tile, relu=bool(i % 2))


@pytest.mark.parametrize(
    ("loops", "why"),
    [
        (
            [(32, 16, None), (48, 16, None), (40, 16, 40)],
            "a loop that stops short of the dimension",
        ),
        (
            [(40, 16, None), (48, 16, None), (40, 16, 40)],
            "no remainder map where the tile does not divide",
        ),
        (
            [(40, 16, 40), (48, 16, 48), (40, 16, 40)],
            "a remainder map where the tile divides",
        ),
        ([(48, 16, None), (40, 16, 40), (40, 16, 40)], "loops in the wrong order"),
        ([(40, 16, 40), (48, 16, None)], "a loop missing"),
        ([(40, 8, 40), (48, 16, None), (40, 16, 40)], "the wrong step"),
    ],
)
def test_the_check_can_fail(loops, why):
    """A check that cannot fail proves nothing: hand it loops that are wrong, one way each."""
    # the right answer for 40 x 48 x 40 in 16 x 16 x 16 is [(40, 16, 40), (48, 16, None), (40, 16, 40)]
    _verify([(40, 16, 40), (48, 16, None), (40, 16, 40)], 40, 48, 40, (16, 16, 16))
    with pytest.raises(AssertionError):
        _verify(loops, 40, 48, 40, (16, 16, 16))
