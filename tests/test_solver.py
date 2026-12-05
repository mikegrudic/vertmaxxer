"""The solver on a small synthetic network (no downloads): two triangles of trail sharing the start."""
import numpy as np
import pytest

from vertmaxxer import core

# Node: (lat, lon, elevation m). Triangle A-B-C climbs 100 m, A-D-E 50 m; each about 3 km around.
NODES = {"A": (44.0, -72.0, 0.0), "B": (44.009, -72.0, 100.0), "C": (44.0045, -71.989, 0.0),
         "D": (43.991, -72.0, 50.0), "E": (43.9955, -71.989, 0.0)}


def network(road=()):
    edges = []
    for u, v in [("A", "B"), ("B", "C"), ("C", "A"), ("A", "D"), ("D", "E"), ("E", "A")]:
        (la1, lo1, z1), (la2, lo2, z2) = NODES[u], NODES[v]
        lat, lon = np.linspace(la1, la2, 11), np.linspace(lo1, lo2, 11)
        z = np.linspace(z1, z2, 11)
        s = np.r_[0, np.cumsum(core._haversine(lat[:-1], lon[:-1], lat[1:], lon[1:]))]
        edges.append(dict(u=u, v=v, lat=lat, lon=lon, z=z, z_raw=z, s=s, length=float(s[-1]),
                          names=np.full(11, f"{u}{v}", dtype=object), roadpt=np.full(11, (u, v) in road),
                          road=(u, v) in road))
    return core.subdivide(edges, None)


def loop(edges, budget, **kw):
    m, start, end, _ = core.solve(edges, ["A"], None, budget, core.TOPOLOGIES["loop"], 0.0, 10, 1, False, **kw)
    route = core.assemble(edges, m, start, end)
    return {edges[k]["names"][0] for k in np.flatnonzero(m)}, np.sum(np.maximum(0, np.diff(route["z"])))


def test_max_gain_picks_the_higher_triangle():
    used, gain = loop(network(), 3500)
    assert used == {"AB", "BC", "CA"}
    assert gain == pytest.approx(100)


def test_minimize_picks_the_lower_triangle():
    edges = network()
    length = sum(e["length"] for e in edges[3:])
    used, gain = loop(edges, length, minimize=True, min_length=0.98 * length)
    assert used == {"AD", "DE", "EA"}
    assert gain == pytest.approx(50)


def test_road_fraction_keeps_off_roads():
    edges = network(road={("A", "B")})
    assert loop(edges, 3500)[0] == {"AB", "BC", "CA"}
    assert loop(edges, 3500, max_road_frac=0.0)[0] == {"AD", "DE", "EA"}


def test_budget_too_small_raises():
    with pytest.raises(core.VertmaxxerError):
        loop(network(), 1000)


def test_gap_budget_prices_the_climb():
    """Equal-length triangles: at a grade-adjusted budget, the steeper one costs more and no longer fits."""
    edges = network()
    for e in edges:
        e["cost"] = sum(e["gap"]) / 2
    steep, gentle = sum(e["cost"] for e in edges[:3]), sum(e["cost"] for e in edges[3:])
    assert steep > gentle
    assert loop(edges, (steep + gentle) / 2)[0] == {"AD", "DE", "EA"}
    assert loop(edges, steep + 1)[0] == {"AB", "BC", "CA"}


@pytest.mark.parametrize("kw", [dict(), dict(time_h=1), dict(time_h=1, pace=9, gap=9), dict(distance_mi=5, time_h=1),
                                dict(time_h=1, gap=9, minimize=True)])
def test_budget_arguments(kw):
    import vertmaxxer as vm
    with pytest.raises(ValueError):
        vm.find_route((44.0, -72.0), **kw)


# ---------------------------------------------------------------- streets run on both sides

def build(nodes, segs):
    """segs: [(u, v, flags)] between ``nodes`` {name: (lat, lon, z)}, flags e.g. dict(road=True, sides=True)."""
    edges = []
    for u, v, f in segs:
        (la1, lo1, z1), (la2, lo2, z2) = nodes[u], nodes[v]
        lat, lon, z = np.linspace(la1, la2, 11), np.linspace(lo1, lo2, 11), np.linspace(z1, z2, 11)
        s = np.r_[0, np.cumsum(core._haversine(lat[:-1], lon[:-1], lat[1:], lon[1:]))]
        road = f.get("road", False)
        edges.append(dict(u=u, v=v, lat=lat, lon=lon, z=z, z_raw=z, s=s, length=float(s[-1]),
                          names=np.full(11, f"{u}{v}", dtype=object), roadpt=np.full(11, road), road=road,
                          sides=f.get("sides", False)))
    return core.subdivide(edges, None)


def runs(edges, start, budget):
    m, s, t, _ = core.solve(edges, [start], None, budget, core.TOPOLOGIES["loop"], 0.0, 10, 1, False)
    route = core.assemble(edges, m, s, t)
    return ({edges[k]["names"][0]: int(m[k]) for k in np.flatnonzero(m)},
            np.sum(np.maximum(0, np.diff(route["z"]))), route)


# A flat triangle A-D-E at the start; a street E-G to a triangle G-H-I that climbs 100 m; a dead-end street E-K
# that climbs 100 m.
BS = {"A": (44.0, -72.0, 0.0), "D": (44.009, -72.0, 0.0), "E": (44.0045, -71.989, 0.0),
      "G": (44.0045, -71.976, 0.0), "H": (44.0135, -71.976, 100.0), "I": (44.009, -71.965, 0.0),
      "K": (43.9955, -71.978, 100.0), "S": (43.991, -72.0, 0.0)}
TRI = [("A", "D", {}), ("D", "E", {}), ("E", "A", {})]
HILL = [("G", "H", {}), ("H", "I", {}), ("I", "G", {})]
STREET = dict(road=True, sides=True)


def test_street_both_sides_joins_two_loops_into_one():
    """Up the street on one side, round the hilly loop, back down the other side: still one loop."""
    used, gain, _ = runs(build(BS, TRI + HILL + [("E", "G", STREET)]), "A", 12000)
    assert used["EG"] == 2 and {"GH", "HI", "IG"} <= set(used) and gain == pytest.approx(100)
    used, gain, _ = runs(build(BS, TRI + HILL + [("E", "G", dict(road=True))]), "A", 12000)  # without the rule
    assert "EG" not in used and gain == pytest.approx(0)


def test_loop_may_start_at_the_end_of_a_street_run_both_sides():
    used, gain, _ = runs(build(BS, HILL + [("S", "G", STREET)]), "S", 12000)
    assert used["SG"] == 2 and gain == pytest.approx(100)
    with pytest.raises(core.VertmaxxerError):
        runs(build(BS, HILL + [("S", "G", dict(road=True))]), "S", 12000)


def test_no_turning_back_on_a_street_run_both_sides():
    used, gain, _ = runs(build(BS, TRI + [("E", "K", STREET)]), "A", 12000)
    assert "EK" not in used and gain == pytest.approx(0)


def test_streets_run_both_sides_never_lap():
    """Two hilly street loops at the start: running either twice would climb more, but that's a second lap."""
    edges = network(road={("A", "B"), ("B", "C"), ("C", "A"), ("A", "D"), ("D", "E"), ("E", "A")})
    for e in edges:
        e["sides"] = True
    used, gain, _ = runs(edges, "A", 15000)
    assert set(used.values()) == {1} and gain == pytest.approx(100)


def test_walks_turn_back_only_at_dead_ends():
    walk = [("A", "B", 1), ("B", "C", 2), ("C", "B", 2), ("B", "D", 3), ("D", "C", 4), ("C", "E", 5), ("E", "A", 6)]
    out = core._no_uturns(walk)
    assert core._uturns(out) == [] and sorted(e for *_, e in out) == sorted(e for *_, e in walk)
    assert out[0][0] == "A" and out[-1][1] == "A" and all(x[1] == y[0] for x, y in zip(out, out[1:]))
    assert core._no_uturns([("A", "B", 1), ("B", "A", 1)]) == [("A", "B", 1), ("B", "A", 1)]


def test_access_path_edges_stay_out_of_the_route():
    """The walk to a start is run out and back on top of the route, so the route can't run it again."""
    edges = build(BS, TRI + HILL + [("E", "G", STREET)])
    k = next(i for i, e in enumerate(edges) if e["names"][0] == "EG")
    m, *_ = core.solve(edges, ["A"], None, 12000, core.TOPOLOGIES["loop"], 0.0, 10, 1, False, start_avoid=[[k]])
    assert m[k] == 0


def test_gap_factor_eases_steadily_from_the_steepest_descents():
    """Downhill, the effort falls steadily from the steepest grades in the table to the easiest (about -10%)."""
    f = core.gap_factor(np.linspace(-34.5, -12.0, 500))
    assert np.all(np.diff(f) <= 1e-9)


def test_own_gap_table_keeps_its_first_two_columns_and_follows_strava_beyond_its_grades(tmp_path):
    path = tmp_path / "gap.dat"
    path.write_text("# grade factor sd\n10 1.6 0.1\n-10 0.8 0.1\n0 1.0 0.0\n")
    table = core.gap_table(path)
    assert np.allclose(core.gap_factor([-10, -5, 0, 5, 10], table), [0.8, 0.9, 1.0, 1.3, 1.6])
    for end, far in ((10, 30), (-10, -30)):  # Strava's shape, scaled to meet the table's end
        scale = core.gap_factor(end, table) / core.gap_factor(end)
        assert core.gap_factor(far, table) == pytest.approx(scale * core.gap_factor(far))
        assert core.gap_factor(1.02 * end, table) == pytest.approx(core.gap_factor(end, table), rel=0.03)
    assert np.allclose(core.gap_factor([-20, 0, 20]), core.gap_factor([-20, 0, 20], core.gap_table(core.GAP_TABLE)))


def test_gap_factor_continues_in_a_straight_line_past_the_steepest_grades():
    g, f = core.gap_table()
    for end, inner, step in ((g[-1], g[-2], 10.0), (g[0], g[1], -10.0)):
        slope = (core.gap_factor(end) - core.gap_factor(inner)) / (end - inner)
        assert core.gap_factor(end + step) == pytest.approx(core.gap_factor(end) + slope * step)
        assert core.gap_factor(end + step) > core.gap_factor(end)  # steeper still costs more, not the same


@pytest.mark.parametrize("text", ["0 1\n", "-5\n0\n5\n", "-5 0.9\n5 0\n", "5 1.2\n5 1.3\n", "0 1\n5 nan\n", None])
def test_unusable_gap_table_is_an_option_error(tmp_path, text):
    path = tmp_path / "gap.dat"
    if text is not None:
        path.write_text(text)
    with pytest.raises(core.OptionError, match="GAP table"):
        core.gap_table(path)


# ---------------------------------------------------------------- any against the other shapes

def random_network(seed):
    """A 3 x 4 grid of junctions 400 m apart at random heights, some links missing, some diagonals."""
    rng = np.random.default_rng(seed)
    step = 400 / 111195
    name = lambda i, j: f"{i}{j}"
    nodes = {name(i, j): (44 + i * step, -72 + j * step / np.cos(np.radians(44)), float(rng.uniform(0, 60)))
             for i in range(3) for j in range(4)}
    segs = []
    for i in range(3):
        for j in range(4):
            for di, dj, p in ((0, 1, 0.85), (1, 0, 0.85), (1, 1, 0.3)):
                if i + di < 3 and j + dj < 4 and rng.random() < p:
                    segs.append((name(i, j), name(i + di, j + dj), {}))
    return build(nodes, segs)


@pytest.mark.parametrize("seed", range(6))
def test_any_climbs_at_least_as_much_as_every_other_shape(seed):
    """Every other shape is a restriction of any (closed or to the same end), so, both proven, any climbs as much."""
    edges = random_network(seed)
    budget = float(np.random.default_rng(100 + seed).uniform(2500, 6000))
    climb = lambda m: sum(round(10 * e["var"]) * c for e, c in zip(edges, m))  # the solver's own units

    def best(shape, ends=None):
        try:
            m, _, _, proven = core.solve(edges, ["00"], ends, budget, core.TOPOLOGIES[shape], 300.0, 20, 2, False,
                                         min_loop_frac=0.25)
        except core.VertmaxxerError:  # no route of this shape fits
            return None
        return climb(m) if proven else None

    for ends, shapes in ((None, [t for t in core.TOPOLOGIES if t not in ("any", "traverse", "repeat")]),
                         (["23"], ["traverse"])):
        top = best("any", ends)
        assert top is not None
        compared = 0
        for shape in shapes:
            c = best(shape, ends)
            if c is not None:
                assert top >= c, f"{shape} climbs {c / 20:.1f} m, any {top / 20:.1f} m"
                compared += 1
        assert compared >= 1


def test_smoothing_leaves_a_steady_grade_alone():
    """A steady climb stays as it is: a turnaround partway up gets the true elevation there, no more. Bumps are still
    smoothed away."""
    s = np.linspace(0, 300, 31)
    assert np.abs(core._smooth(0.05 * s, s, 50.0) - 0.05 * s).max() < 0.1
    bumpy = 0.05 * s + np.where(np.arange(31) % 2, 1.0, -1.0)
    y = core._smooth(bumpy, s, 50.0)
    assert np.abs(np.diff(y)).sum() < 0.5 * np.abs(np.diff(bumpy)).sum()
