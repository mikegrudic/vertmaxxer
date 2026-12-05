"""Ending find_route and spurify early with ``stop``, on the offline networks of test_robustness."""
import threading
import time

import numpy as np
import pytest

import vertmaxxer as vm
from vertmaxxer import core
from test_robustness import M_PER_DEG, PATH, PTS, offline, osm, run, settings, spur_offline  # noqa: F401


def grid(n=8, step_m=200.0):
    """An n x n grid of trails: big enough that a figure-8 isn't proven in seconds."""
    dlat, dlon = step_m / M_PER_DEG, step_m / (M_PER_DEG * np.cos(np.radians(44)))
    ways = []
    for i in range(n):
        ways.append((2 * i + 1, [(44 + i * dlat, -72 + j * dlon) for j in range(n)], {"highway": "path"}))
        ways.append((2 * i + 2, [(44 + j * dlat, -72 + i * dlon) for j in range(n)], {"highway": "path"}))
    return osm(ways)


def set_after_solve(monkeypatch, event):
    """Set ``event`` once a solve returns a route."""
    solve = core.solve

    def solve_then_set(*a, **k):
        out = solve(*a, **k)
        event.set()
        return out
    monkeypatch.setattr(core, "solve", solve_then_set)


def test_stop_after_the_first_route_returns_it_unproven(offline):
    offline(grid())
    stop, routes = threading.Event(), []

    def on_route(edges, m, gain, *a, final=False, **k):
        routes.append(final)
        stop.set()
    t0 = time.time()
    r = run((44.0, -72.0), 5, "figure-8", time_limit_s=300, on_route=on_route, stop=stop.is_set)
    assert time.time() - t0 < 100  # well short of the time limit
    assert r.shape == "figure-8" and not r.proven and r.distance_mi <= 5 + 1e-6
    assert routes[-1] is True  # the stopped route is reported as final, as at a time limit


@pytest.mark.parametrize("kw", [dict(distance_mi=3), dict(distance_mi=3, minimize=True), dict(gain_target_ft=100),
                                dict(distance_mi=3, topology="repeat")])
def test_stop_before_any_route_raises(offline, kw):
    offline(osm([(1, PTS, PATH)]))
    kw.setdefault("topology", "out-and-back")
    with pytest.raises(vm.VertmaxxerError, match="Stopped"):
        run(PTS[0], stop=lambda: True, **kw)


def test_stop_in_a_repeat_search_raises_if_nothing_found(offline):
    offline(osm([(1, PTS, PATH)]))
    calls = []  # the first check comes before the search, the next inside it
    with pytest.raises(vm.VertmaxxerError, match="Stopped"):
        run(PTS[0], 3, "repeat", stop=lambda: calls.append(1) or len(calls) > 1)


@pytest.mark.parametrize("kw", [dict(distance_mi=3, minimize=True), dict(gain_target_ft=100)])
def test_stop_between_solves_returns_the_first_route(offline, monkeypatch, kw):
    """Minimize and gain-target searches solve twice; stopped after the first, its route comes back."""
    offline(osm([(1, PTS, PATH)]))
    stop = threading.Event()
    set_after_solve(monkeypatch, stop)
    r = run(PTS[0], topology="out-and-back", stop=stop.is_set, **kw)
    assert r.shape == "out-and-back" and not r.proven
    if "gain_target_ft" in kw:
        assert r.gain_ft >= 95


def test_stop_none_is_the_default(offline):
    offline(osm([(i + 1, PTS[i * 10:(i + 1) * 10 + 1], PATH) for i in range(10)]))
    a, b = run(PTS[0], 4, "out-and-back"), run(PTS[0], 4, "out-and-back", stop=None)
    assert a.proven and b.proven
    assert a.gain_ft == pytest.approx(b.gain_ft) and a.distance_mi == pytest.approx(b.distance_mi)


def test_spurify_stop(spur_offline):
    with pytest.raises(vm.VertmaxxerError, match="Stopped"):
        vm.spurify(spur_offline, extra_mi=3, time_limit_s=10, workers=2, stop=lambda: True)
    a = vm.spurify(spur_offline, extra_mi=3, time_limit_s=10, workers=2)
    b = vm.spurify(spur_offline, extra_mi=3, time_limit_s=10, workers=2, stop=None)
    assert a.route.gain_ft == pytest.approx(b.route.gain_ft) and len(a.side_trips) == len(b.side_trips)
