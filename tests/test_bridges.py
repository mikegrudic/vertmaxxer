"""Bridges and tunnels: elevation is carried straight across them, whichever way the pieces were merged."""

import numpy as np
import pytest

from vertmaxxer import core

LAT = 41.0
STEP = 0.0005  # degrees of longitude between vertices, about 42 m


class GorgeDEM:
    """Level ground at 50 m, with a 12 m gorge where the bridge is (longitude index 2 to 3)."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, lat, lon):
        x = np.asarray(lon) / STEP
        return 50.0 - 12.0 * np.clip(1 - np.abs(x - 2.5) / 0.5, 0, 1)


def piece(u, v, xs, bridge):
    ll = np.c_[np.full(len(xs), LAT), np.array(xs, float) * STEP]
    return dict(u=u, v=v, latlon=ll, names=np.full(len(ll), "bridge" if bridge else "road", dtype=object),
                roadpt=np.full(len(ll), True), flatpt=np.full(len(ll), bridge), length=1.0, road=True)


def chain(order):
    """Road 0-1-2, a two-point bridge 2-3, road 3-4-5, as pieces listed and oriented per ``order``."""
    pieces = {"west": ("A", "B", [0, 1, 2], False), "bridge": ("B", "C", [2, 3], True), "east": ("C", "D", [3, 4, 5], False)}
    out = []
    for name in order:
        flip = name.startswith("-")
        u, v, xs, bridge = pieces[name.lstrip("-")]
        out.append(piece(v, u, xs[::-1], bridge) if flip else piece(u, v, xs, bridge))
    return out


ORDERS = [("west", "bridge", "east"), ("east", "bridge", "west"), ("bridge", "west", "east"),
          ("-west", "bridge", "-east"), ("west", "-bridge", "east"), ("-east", "-bridge", "-west")]


@pytest.mark.parametrize("order", ORDERS)
def test_a_bridge_merged_with_the_road_either_side_is_carried_across_the_gorge(monkeypatch, order):
    monkeypatch.setattr(core, "DEM", GorgeDEM)
    (e,) = core.contract(chain(order), keep={"A", "D"})
    core.add_elevation([e], 0.0, "3dep")
    x = e["lon"] / STEP
    assert np.ptp(x) == pytest.approx(5.0)
    assert np.allclose(e["z_raw"], 50.0), "the gorge under the bridge shows in the elevation"
    assert set(e["names"][(x > 2.01) & (x < 2.99)]) == {"bridge"}
    assert set(e["names"][(x < 1.99) | (x > 3.01)]) == {"road"}


def test_ground_beside_a_bridge_keeps_its_own_elevation(monkeypatch):
    """Only the bridge is carried across: a dip in the road next to it stays."""

    class DipDEM(GorgeDEM):
        def __call__(self, lat, lon):
            x = np.asarray(lon) / STEP
            return super().__call__(lat, lon) - 6.0 * np.clip(1 - np.abs(x - 4.0) / 0.5, 0, 1)

    monkeypatch.setattr(core, "DEM", DipDEM)
    for order in ORDERS:
        (e,) = core.contract(chain(order), keep={"A", "D"})
        core.add_elevation([e], 0.0, "3dep")
        x = e["lon"] / STEP
        assert e["z_raw"][np.argmin(np.abs(x - 4.0))] == pytest.approx(44.0), order
        assert np.allclose(e["z_raw"][(x > 2.0) & (x < 3.0)], 50.0), order
