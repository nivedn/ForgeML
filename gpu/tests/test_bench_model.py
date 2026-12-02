"""T49: the arithmetic and the chart of the benchmark: no GPU and no Triton needed."""

import math

import pytest
from bench import model
from bench.svg import roofline_svg


def test_flops_and_the_byte_models():
    assert model.flops(2, 3, 4) == 2 * 2 * 3 * 4
    # x [2,4], w [3,4], bias [3], y [2,3] in 4-byte elements
    assert model.ideal_bytes(2, 3, 4, 4) == (8 + 12 + 3 + 6) * 4
    assert model.ideal_bytes(2, 3, 4, 4, bias=False) == (8 + 12 + 6) * 4
    # eager makes two more passes over y: the relu reads it and writes it again
    assert (
        model.eager_bytes(2, 3, 4, 4) - model.ideal_bytes(2, 3, 4, 4) == 2 * 2 * 3 * 4
    )


def test_the_roofline_has_a_slope_a_ridge_and_a_flat_part():
    peak, bw = 10e12, 500e9
    assert model.ridge(peak, bw) == 20
    assert model.roof(peak, bw, 4) == 2e12  # memory-bound: bandwidth x intensity
    assert model.roof(peak, bw, 20) == peak
    assert model.roof(peak, bw, 400) == peak  # compute-bound: flat
    assert (
        model.bound(peak, bw, 19.9) == "memory"
        and model.bound(peak, bw, 20) == "compute"
    )


def test_a_point_knows_its_attained_rate_intensity_and_efficiency():
    p = model.Point("fused", 100, 200, 300, 1e-3, 1_000_000)
    assert p.flops == 2 * 100 * 200 * 300
    assert p.attained == pytest.approx(p.flops / 1e-3)
    assert p.intensity == pytest.approx(p.flops / 1e6)
    assert model.efficiency(p, 1e15, 1e12) == pytest.approx(
        p.attained / (1e12 * p.intensity)
    )


def test_the_fused_kernel_has_the_higher_intensity_for_the_same_flops():
    eager = model.Point(
        "eager", 64, 4096, 4096, 2e-4, model.eager_bytes(64, 4096, 4096, 4)
    )
    fused = model.Point(
        "fused", 64, 4096, 4096, 1e-4, model.ideal_bytes(64, 4096, 4096, 4)
    )
    assert fused.intensity > eager.intensity
    assert model.speedup(eager, fused) == pytest.approx(2.0)
    with pytest.raises(AssertionError):
        model.speedup(eager, model.Point("fused", 1, 2, 3, 1e-4, 1))


def test_the_shape_lists_are_what_they_say():
    assert (
        len(model.SHAPES_QUICK) == 5
        and len(set(model.SHAPES_LLM)) == len(model.SHAPES_LLM) == 15
    )
    assert {m for m, _, _ in model.SHAPES_LLM} == {1, 8, 64, 512, 2048}


def test_the_table_row_format():
    eager = model.Point("eager", 8, 4096, 4096, 3e-4, 1)
    fused = model.Point(
        "fused", 8, 4096, 4096, 2e-4, model.ideal_bytes(8, 4096, 4096, 4)
    )
    (row,) = model.table([(eager, fused)], peak_flops=1e13, peak_bandwidth=5e11)
    assert row.startswith("| 8 x 4096 x 4096 | 300.0 | 200.0 | 1.50x |")
    assert "| memory |" in row  # intensity ~2 FLOP/byte, far under the ridge of 20


def test_the_roofline_svg_is_deterministic_and_has_a_point_per_measurement():
    points = [
        {"kernel": "eager", "intensity": 2.0, "attained": 3e11},
        {"kernel": "fused", "intensity": 2.5, "attained": 4e11},
        {"kernel": "fused", "intensity": 400.0, "attained": 5e12},
    ]
    a = roofline_svg("a < b & c", 1e13, 5e11, points)
    assert a == roofline_svg("a < b & c", 1e13, 5e11, points)
    assert a.count("<circle") == 3 + 2  # the points, and the two in the legend
    assert "<polyline" in a and "a &lt; b &amp; c" in a
    assert not math.isnan(len(a))
