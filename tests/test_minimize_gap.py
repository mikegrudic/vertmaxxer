"""minimize with a time at a GAP: at least 98% of the budget in grade-adjusted distance, on the offline networks of
test_robustness."""
import numpy as np
import pytest

import vertmaxxer as vm
from test_robustness import M_PER_DEG, offline, osm, run, settings  # noqa: F401
from test_solver import loop as solve_loop, network

GAP = 12.0  # min/mi


def streets(n, step_m, stub_m=0.0):
    """An n x n grid of streets step_m apart (the fake DEM climbs northward), and a start at its south-west corner;
    with stub_m, the start is instead the end of a dead-end street that long south from the bottom row, off any
    loop, so the walk to the grid is charged to the budget."""
    dlat, dlon = step_m / M_PER_DEG, step_m / (M_PER_DEG * np.cos(np.radians(44)))
    st = {"highway": "residential"}
    ways = []
    for i in range(n):
        ways.append((2 * i + 1, [(44 + i * dlat, -72 + j * dlon) for j in range(n)], st))
        ways.append((2 * i + 2, [(44 + j * dlat, -72 + i * dlon) for j in range(n)], st))
    if not stub_m:
        return osm(ways), (44.0, -72.0)
    stub = [(44 - j * 50 / M_PER_DEG, -72 + 2 * dlon) for j in range(int(stub_m / 50) + 1)]
    return osm(ways + [(99, stub, st)]), stub[-1]


def test_floor_is_on_cost_where_edges_have_one():
    """Two triangles of equal length: at a budget that fits the steep one, the gentle one costs under 98% of it."""
    edges = network()
    for e in edges:
        e["cost"] = sum(e["gap"]) / 2
    budget = sum(e["cost"] for e in edges[:3]) + 1
    used, gain = solve_loop(edges, budget, minimize=True, min_length=0.98 * budget)
    assert used == {"AB", "BC", "CA"}
    assert gain == pytest.approx(100)


def in_budget(r, time_h, floor=0.98):
    """Whether the route's grade-adjusted distance is from ``floor`` of the budget to the budget. The solver prices
    each edge at the average of its two directions, rounded to whole meters: allow 0.1% of the budget for the
    rounding, plus half the route's difference from its reverse for the averaging."""
    budget = time_h * 60 / GAP
    fwd, rev = r.flat_mi(), r.flat_mi(True)
    slack = abs(fwd - rev) / 2 + 1e-3 * budget
    return floor * budget - slack <= fwd <= budget + slack


@pytest.mark.parametrize("grid, time_h", [((6, 200.0), 0.3), ((9, 125.0, 300.0), 0.3)], ids=["corner", "stub"])
def test_minimize_takes_a_time_at_a_gap(offline, grid, time_h):
    net, start = streets(*grid)
    offline(net)
    kw = dict(time_h=time_h, gap=GAP, roads_only=True)
    hilly, flat = run(start, None, "loop", **kw), run(start, None, "loop", minimize=True, **kw)
    assert flat.gain_ft < hilly.gain_ft
    assert in_budget(flat, time_h)
    if len(grid) == 3:  # the walk out from the start and back counts toward the floor, as toward the budget
        assert "access path" in flat.details


# find_route(..., minimize=True) on these networks before grade-adjusted floors: distance_mi, gain_ft, points.
BEFORE = [
    ((6, 200.0), "loop", (2.48539577635582, 98.42472121029918, 403)),
    ((6, 200.0), "lollipop", (2.4854385974470534, 65.61708882852678, 404)),
    ((6, 200.0, 300.0), "loop", (1.8640895020087729, 82.02090501941296, 315)),  # floor lowered to a first route
    ((6, 200.0, 300.0), "lollipop", (2.3611558023394053, 114.83036146616733, 395)),
]


@pytest.mark.parametrize("grid, topology, before", BEFORE)
def test_minimize_over_a_distance_is_unchanged(offline, grid, topology, before):
    net, start = streets(*grid)
    offline(net)
    r = run(start, 2.5, topology, roads_only=True, minimize=True)
    assert (r.distance_mi, r.gain_ft, len(r.lat)) == (pytest.approx(before[0], rel=1e-9),
                                                     pytest.approx(before[1], rel=1e-9), before[2])


@pytest.mark.parametrize("kw", [dict(gain_target_ft=500), dict(time_h=1, gap=9, topology="repeat"),
                                dict(distance_mi=3, topology="repeat")])
def test_minimize_still_excludes_gain_targets_and_repeats(kw):
    with pytest.raises(vm.OptionError):
        vm.find_route((44.0, -72.0), minimize=True, **kw)
