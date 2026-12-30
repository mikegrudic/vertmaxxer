"""find_route, spurify and the CLIs on hand-built OSM data with a fake elevation model (no network)."""
import json
import os
import re
import subprocess
import sys

import networkx as nx
import numpy as np
import pytest

import vertmaxxer as vm
from vertmaxxer import api, cli, core

M_PER_DEG = 111195.0


@pytest.fixture(autouse=True)
def settings(monkeypatch, tmp_path):
    """Each test with its own (empty) saved settings, and imperial output."""
    monkeypatch.setenv("VERTMAXXER_CONFIG", str(tmp_path / "settings.json"))
    monkeypatch.setattr(core, "METRIC", False)


class FakeDEM:  # elevation rises 50 m per km northward
    def __init__(self, *a, **k):
        pass

    def __call__(self, lat, lon):
        return (np.asarray(lat) - 44.0) * M_PER_DEG * 0.05


def osm(ways):
    """ways: [(way_id, [(lat, lon), ...], tags)] -> Overpass-style JSON; shared coordinates share a node."""
    els, nid = [], {}
    for wid, pts, tags in ways:
        ids = []
        for la, lo in pts:
            key = (round(la, 7), round(lo, 7))
            if key not in nid:
                nid[key] = len(nid) + 1
                els.append(dict(type="node", id=nid[key], lat=key[0], lon=key[1]))
            ids.append(nid[key])
        els.append(dict(type="way", id=wid, nodes=ids, tags=tags))
    return dict(elements=els)


def line(lat0, lon0, km, step_m=50, south=False):
    return [(lat0 + (-1 if south else 1) * i * step_m / M_PER_DEG, lon0) for i in range(int(km * 1000 / step_m) + 1)]


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """Serve ``data`` as the OSM download, with the fake DEM and a private cache."""
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(core, "DEM", FakeDEM)

    def serve(data):
        monkeypatch.setattr(core, "fetch_osm", lambda *a, **k: data)
    return serve


def run(start, *a, **k):
    k.setdefault("time_limit_s", 10)
    k.setdefault("workers", 2)
    return vm.find_route(start, *a, **k)


PATH = {"highway": "path", "name": "Long Trail"}
PTS = line(44.0, -72.0, 5)


@pytest.mark.parametrize("ways", [
    [(1, PTS, PATH)],
    [(1, PTS[:21], PATH), (2, PTS[20:], PATH)],
    [(i + 1, PTS[i * 10:(i + 1) * 10 + 1], PATH) for i in range(10)],
])
def test_out_and_back_turns_around_mid_way(offline, ways):
    """However OSM splits the trail into ways, a 4 mi out-and-back runs about 2 mi out and back."""
    offline(osm(ways))
    r = run(PTS[0], 4, "out-and-back")
    assert r.distance_mi > 3.5


def tri_and_approach():
    A = (44.0, -72.0)
    B = (A[0] + 1000 / M_PER_DEG, A[1])
    C = (A[0] + 500 / M_PER_DEG, A[1] + 1000 / (M_PER_DEG * np.cos(np.radians(44))))
    seg = lambda p, q: [(p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])) for f in np.linspace(0, 1, 21)]
    tri = seg(A, B) + seg(B, C)[1:] + seg(C, A)[1:]
    approach = line(*A, 5, south=True)
    return A, approach, osm([(1, tri, {"highway": "path", "name": "Triangle"}),
                             (2, approach, {"highway": "path", "name": "Approach"})])


def test_unreachable_extra_start_is_ignored(offline):
    A, approach, net = tri_and_approach()
    offline(net)
    assert run([A, approach[-1]], 2.5, "loop").shape == "loop"


def grid(with_streets=True):
    hw = [(44.0, -72.0 + i * 0.001) for i in range(-10, 11)]
    st = lambda lon: [(44.0 + j * 0.001, lon) for j in range(-10, 11)]
    ways = [(100, hw, {"highway": "primary", "name": "US 1"})]
    if with_streets:
        ways += [(101, st(-72.005), {"highway": "residential", "name": "West St"}),
                 (102, st(-71.995), {"highway": "residential", "name": "East St"}),
                 (103, [(44.008, -72.005), (44.008, -71.995)], {"highway": "residential", "name": "North St"}),
                 (104, [(43.992, -72.005), (43.992, -71.995)], {"highway": "residential", "name": "South St"})]
    return osm(ways)


def test_roads_only_start_on_a_highway_uses_the_streets(offline):
    offline(grid())
    assert run((44.0001, -72.0), 4, "loop", roads_only=True).shape == "loop"


def test_no_trails_or_streets_is_a_plain_error(offline):
    offline(grid(with_streets=False))
    with pytest.raises(vm.VertmaxxerError):
        run((44.0, -72.0), 2, "loop")


def test_no_qualifying_end_trailhead_is_a_plain_error(offline, monkeypatch):
    offline(osm([(1, PTS, PATH)]))
    monkeypatch.setattr(core, "road_trailheads", lambda *a, **k: {})
    with pytest.raises(vm.VertmaxxerError, match="trailhead"):
        run(PTS[0], 3, "traverse", end_trailheads=True)


def test_included_ways_bypass_tag_filters():
    sidewalk = {"highway": "footway", "footway": "sidewalk"}
    data = osm([(1, PTS[:5], PATH), (2, PTS[4:9], sidewalk)])
    ways = {e["way"] for e in core.build_graph(data, True, None, [PTS[0]])[0]}
    assert 2 not in ways
    ways = {e["way"] for e in core.build_graph(data, True, None, [PTS[0]], include={2})[0]}
    assert 2 in ways


def test_timeout_is_not_reported_as_infeasible():
    assert "time limit" in core._no_route("UNKNOWN", 120)
    assert "time limit" not in core._no_route("INFEASIBLE", 120)


# ---------------------------------------------------------------- downloads

def test_truncated_cache_file_is_refetched(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    (tmp_path / "osm_x.json").write_text('{"elements": [{"ty')
    load, save = (lambda p: json.loads(p.read_text())), (lambda p, d: p.write_text(json.dumps(d)))
    assert core._cached("osm_x.json", lambda: {"elements": []}, load, save) == {"elements": []}
    assert json.loads((tmp_path / "osm_x.json").read_text()) == {"elements": []}


def test_failed_cache_write_leaves_no_file(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)

    def save(p, d):
        p.write_text('{"elem')
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        core._cached("osm_y.json", lambda: {}, json.loads, save)
    assert not (tmp_path / "osm_y.json").exists()


class Reply:
    def __init__(self, data, status=200):
        self.data, self.status_code, self.text = data, status, json.dumps(data)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise core.requests.HTTPError(f"{self.status_code}")

    def json(self):
        return self.data


def test_overpass_runtime_error_is_retried_not_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(core.time, "sleep", lambda s: None)
    replies = [Reply({"elements": [], "remark": "runtime error: Query timed out in \"query\" at line 1"}),
               Reply({"elements": [{"type": "node", "id": 1, "lat": 0, "lon": 0}]})]
    monkeypatch.setattr(core.requests, "post", lambda *a, **k: replies.pop(0))
    assert len(core._overpass("q", "osm")["elements"]) == 1


def test_overpass_keeps_trying_for_minutes(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    slept = []
    monkeypatch.setattr(core.time, "sleep", slept.append)
    monkeypatch.setattr(core.requests, "post", lambda *a, **k: Reply({}, 504))
    with pytest.raises(vm.VertmaxxerError):
        core._overpass("q", "osm")
    assert sum(slept) >= 240


# ---------------------------------------------------------------- spurify

def spur_network():
    """A loop of zigzag trail (so a straight track reads 3% short) with two side trails up to named peaks."""
    def zigzag(p, q, n=40, amp_m=7.0):
        t = np.linspace(0, 1, n + 1)
        la, lo = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
        off = amp_m / M_PER_DEG * np.where(np.arange(n + 1) % 2, 1, -1) * (np.arange(n + 1) % (n) != 0)
        return list(zip(la, lo + off / np.cos(np.radians(44)))), list(zip(la, lo))
    corners = [(44.0, -72.0), (44.02, -72.0), (44.02, -71.97), (44.0, -71.97), (44.0, -72.0)]
    trail, track = [], []
    for p, q in zip(corners, corners[1:]):
        z, s = zigzag(p, q)
        trail += z if not trail else z[1:]
        track += s if not track else s[1:]
    peaks = [(44.014, -71.996), (44.026, -71.985)]  # both up the fake slope (it rises northward)
    west, north = trail[20], trail[60]  # trail nodes mid-way along the west and north sides
    ways = [(1, trail, PATH),
            (2, [west, peaks[0]], {"highway": "path", "name": "West Spur"}),
            (3, [north, peaks[1]], {"highway": "path", "name": "North Spur"}),
            (4, [trail[30], trail[31]], {"highway": "footway"})]  # beside the trail: a ~55 m parallel way
    return osm(ways), np.array(track), peaks


@pytest.fixture
def spur_offline(offline, monkeypatch):
    data, track, peaks = spur_network()
    offline(data)
    monkeypatch.setattr(core, "_overpass", lambda q, prefix: dict(elements=[
        dict(type="node", id=1000 + i, lat=la, lon=lo, tags=dict(name=f"Peak {i}")) for i, (la, lo) in enumerate(peaks)]))
    return track


def test_spurify_matches_the_whole_loop(spur_offline):
    """Three junctions on a long loop: the matched route must go all the way round, not back the short way."""
    s = vm.spurify(spur_offline, extra_mi=0.05, time_limit_s=10, workers=2)
    track_mi = api._along(spur_offline)[-1] / core.MI_TO_M
    assert track_mi < s.base_distance_mi < 1.05 * track_mi  # the zigzag trail is a little longer than the track


def test_spurify_budget_counts_from_the_matched_trail(spur_offline):
    s = vm.spurify(spur_offline, extra_mi=0.05, time_limit_s=10, workers=2)
    assert s.route.distance_mi <= s.base_distance_mi + 0.05 + 1e-6


def test_spurify_side_trips_in_route_order(spur_offline, capsys):
    s = vm.spurify(spur_offline, extra_mi=3, time_limit_s=10, workers=2)
    miles = [t.leaves_at_mi for t in s.side_trips]
    assert len(miles) == 2 and miles == sorted(miles)  # the two summits; nothing up and down the parallel way
    assert capsys.readouterr().out.count("snapped") == 1  # the closed route's start, not every peak


def test_spurify_budget_below_the_route_is_a_plain_error(spur_offline):
    with pytest.raises(vm.VertmaxxerError, match="shorter"):
        vm.spurify(spur_offline, budget_mi=1, time_limit_s=10, workers=2)


def test_spurify_empty_gpx(tmp_path):
    p = tmp_path / "empty.gpx"
    p.write_text("<gpx></gpx>")
    with pytest.raises(vm.VertmaxxerError):
        vm.spurify(str(p), extra_mi=1)


# ---------------------------------------------------------------- options

@pytest.mark.parametrize("kw", [dict(distance_mi=0), dict(distance_mi=-3), dict(time_h=1, pace=0),
                                dict(time_h=1, gap=0), dict(time_h=0, gap=9)])
def test_nonpositive_budgets(kw):
    with pytest.raises(vm.OptionError):
        vm.find_route((44.0, -72.0), **kw)


def test_missing_files_are_option_errors():
    with pytest.raises(vm.OptionError):
        vm.find_route((44.0, -72.0), 5, ways="no/such/file.json")
    with pytest.raises(vm.OptionError):
        vm.find_route((44.0, -72.0), 5, closures=["no/such/file.json"])


def test_paths_as_str_or_pathlike(offline, tmp_path):
    offline(osm([(1, PTS, PATH)]))
    c = tmp_path / "c.json"
    c.write_text(json.dumps({"closed_segments": []}))
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"exclude": [999]}))
    assert run(PTS[0], 2, "out-and-back", closures=str(c), ways=w).shape == "out-and-back"


def test_cli_coordinates():
    assert cli._latlon("41.42698, -73.96568") == (41.42698, -73.96568)
    with pytest.raises(cli.argparse.ArgumentTypeError, match="quote"):
        cli._latlon("41.42698,")


def test_cli_time_needs_a_clock():
    assert cli._time_h("1:30") == 1.5 and cli._time_h("2") == 2
    with pytest.raises(cli.argparse.ArgumentTypeError):
        cli._time_h("90")


def test_cli_usage_errors_only_for_options(monkeypatch):
    def boom(*a, **k):
        raise ValueError("internal")
    monkeypatch.setattr(cli, "find_route", boom)
    with pytest.raises(ValueError, match="internal"):
        cli.main(["--start", "44,-72", "--distance", "5"])


def test_cli_without_cpu_count(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0


def test_spurify_cli_takes_dem(monkeypatch):
    got = {}

    def fake(*a, **k):
        got.update(k)
        raise vm.VertmaxxerError("stop")
    monkeypatch.setattr(cli, "spurify", fake)
    with pytest.raises(SystemExit):
        cli.spurify_main(["x.gpx", "--extra", "1", "--dem", "terrarium"])
    assert got["dem"] == "terrarium"


def test_progress_is_line_buffered_when_piped():
    code = "import sys; from vertmaxxer import cli; cli._line_buffered(); print(sys.stdout.line_buffering)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    assert out.strip() == "True"


def tips(r, max_m=100):
    """Where the route turns back on itself within ``max_m`` of a point it then retraces: short spurs."""
    p = np.c_[r.lat, r.lon]
    d = np.r_[0, np.cumsum(core._haversine(p[:-1, 0], p[:-1, 1], p[1:, 0], p[1:, 1]))]
    out = []
    for i in range(1, len(p) - 1):
        k = 0
        while i - k - 1 >= 0 and i + k + 1 < len(p) and core._haversine(*p[i - k - 1], *p[i + k + 1]) < 1:
            k += 1
        if k and d[i] - d[i - k] < max_m:
            out.append((round(p[i, 0], 5), round(p[i, 1], 5)))
    return out


def test_no_short_road_spurs(offline):
    """A block of streets with a 40 m dead-end stub and a cross street 10 m off the main one: with budget to spare,
    the route doesn't nip a few meters up either for their little climb."""
    north = lambda la, lo, m: (la + m / M_PER_DEG, lo)
    lon_w, lon_e, lon_m = -72.005, -71.995, -72.0
    S, N = 44.0, 44.008
    st = lambda la, lo0, lo1: [(la, lo0 + f * (lo1 - lo0)) for f in np.linspace(0, 1, 11)]
    ns = lambda lo, la0, la1: [(la0 + f * (la1 - la0), lo) for f in np.linspace(0, 1, 11)]
    y = north(S, lon_m, 10)
    data = osm([(1, st(S, lon_w, lon_e), {"highway": "residential", "name": "South St"}),
                (2, st(N, lon_w, lon_e), {"highway": "residential", "name": "North St"}),
                (3, ns(lon_w, S, N), {"highway": "residential", "name": "West St"}),
                (4, ns(lon_e, S, N), {"highway": "residential", "name": "East St"}),
                (5, [(S, lon_m), y], {"highway": "residential", "name": "Mid St"}),
                (6, [(y[0], lon_m - 0.002), y, (y[0], lon_m + 0.002)], {"highway": "residential", "name": "Cross St"}),
                (7, [(S, -71.998), north(S, -71.998, 40)], {"highway": "service", "name": "Stub"}),
                # a 60 m street ending where two 30 m stubs fork off: once they go, it's a short dead end too
                (8, [(S, -71.997), north(S, -71.997, 60)], {"highway": "residential", "name": "Short St"}),
                (9, [north(S, -71.997, 60), north(S, -71.9972, 85)], {"highway": "service"}),
                (10, [north(S, -71.997, 60), north(S, -71.9968, 85)], {"highway": "service"}),
                # two footways joining the same two points 12 m apart: a mini-loop
                (11, [(S, -72.003), north(S, -72.003, 12)], {"highway": "footway"}),
                (12, [(S, -72.003), north(S, -72.003, 6), north(S, -72.003, 12)], {"highway": "footway"})])
    offline(data)
    r = run((S, lon_w), 3.3, "any", roads=True)
    assert r.distance_mi > 2.5 and tips(r) == []


def test_parallel_short_ways_collapse():
    e = lambda u, v, L, road=False: dict(u=u, v=v, length=L, road=road)
    edges = api._tidy([e(1, 2, 3), e(2, 1, 12), e(2, 3, 400), e(3, 2, 900), e(3, 4, 50, True)], {1})
    assert sorted((x["u"], x["v"], x["length"]) for x in edges) == [(1, 2, 3), (2, 3, 400), (3, 2, 900)]


# ---------------------------------------------------------------- follow-up report

def test_lollipop_seed_is_a_stem_and_a_loop():
    e = lambda u, v, L, var, road=0: dict(u=u, v=v, length=L, var=var, road_len=road)
    edges = [e("S", "A", 1000, 50), e("A", "B", 1000, 80), e("B", "C", 1000, 80), e("C", "A", 1000, 80)]
    counts = api._seed(edges, "S", 6000, core.TOPOLOGIES["lollipop"], 1609, 0.25)
    assert list(counts) == [2, 1, 1, 1]
    assert api._seed(edges, "A", 6000, core.TOPOLOGIES["loop"], 1609, 0.25).tolist() == [0, 1, 1, 1]
    assert api._seed(edges, "S", 4000, core.TOPOLOGIES["lollipop"], 1609, 0.25) is None  # 2 + 3 km doesn't fit
    # With road walking capped, a stem that walks a road doesn't count.
    edges[0]["road_len"] = 1000
    assert api._seed(edges, "S", 6000, core.TOPOLOGIES["lollipop"], 1609, 0.25, max_road_frac=0.1) is None
    assert list(api._seed(edges, "S", 6000, core.TOPOLOGIES["lollipop"], 1609, 0.25)) == [2, 1, 1, 1]


def test_minimize_progress_reports_improvements():
    assert core._improved(100, None, True) and core._improved(90, 100, True) and not core._improved(110, 100, True)
    assert core._improved(110, 100, False) and not core._improved(90, 100, False)


def test_progress_gain_is_the_routes(offline, capsys):
    trail = [(i + 1, PTS[i * 10:(i + 1) * 10 + 1], PATH) for i in range(10)]
    offline(osm(trail))
    r = run(PTS[0], 4, "out-and-back")
    final = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip().startswith(("optimal:", "feasible:"))][-1]
    shown = float(final.split("gain")[1].split("ft")[0].replace(",", ""))
    assert abs(shown - r.gain_ft) < 3


def test_included_way_without_highway_tag(offline):
    pier = (77, [PTS[0], (43.999, -72.0), (43.999, -72.001)], {"man_made": "pier"})
    offline(osm([(1, PTS, PATH), pier]))
    r = run(PTS[0], 2, "out-and-back", ways={"include": [77]})
    assert r.shape == "out-and-back"


def test_malformed_files_are_option_errors(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"include": [1, 2,')
    with pytest.raises(vm.OptionError, match="bad.json"):
        vm.find_route((44.0, -72.0), 5, ways=bad)
    notc = tmp_path / "notc.json"
    notc.write_text('{"include": [1]}')
    with pytest.raises(vm.OptionError, match="notc.json"):
        vm.find_route((44.0, -72.0), 5, closures=notc)


def test_overpass_out_of_memory_stops_at_once(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    slept = []
    monkeypatch.setattr(core.time, "sleep", slept.append)
    monkeypatch.setattr(core.requests, "post", lambda *a, **k: Reply(
        {"elements": [], "remark": "runtime error: Query run out of memory using about 2048 MB of RAM."}))
    with pytest.raises(vm.VertmaxxerError, match="shorter distance"):
        core._overpass("q", "osm")
    assert not slept


def test_overpass_timeouts_stop_after_a_few(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(core.time, "sleep", lambda s: None)
    monkeypatch.setattr(core.requests, "post", lambda *a, **k: calls.append(1) or Reply(
        {"elements": [], "remark": "runtime error: Query timed out in \"query\" at line 1 after 301 seconds."}))
    with pytest.raises(vm.VertmaxxerError, match="timing out"):
        core._overpass("q", "osm")
    assert len(calls) == 3


def test_dead_mirror_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(core, "_DEAD_MIRRORS", set())
    monkeypatch.setattr(core.time, "sleep", lambda s: None)
    urls = []

    def post(url, *a, **k):
        urls.append(url)
        return Reply({}, 504 if url == core.OVERPASS_URLS[0] else 500)
    monkeypatch.setattr(core.requests, "post", post)
    with pytest.raises(vm.VertmaxxerError):
        core._overpass("q", "osm")
    for mirror in core.OVERPASS_URLS[1:]:
        assert urls.count(mirror) == 1


def test_manitou_campus_is_closed():
    closed = core.load_closures(sorted(core.CLOSURES_DIR.glob("*.json")))
    campus = json.load(open(core.CLOSURES_DIR / "manitou_school_2026-10.json"))["closed_segments"]
    assert len(campus) >= 20 and all(frozenset(s) in closed for s in campus)


def test_moffatt_drive_is_closed():
    closed = core.load_closures(sorted(core.CLOSURES_DIR.glob("*.json")))
    drive = json.load(open(core.CLOSURES_DIR / "moffatt_healy_drive_2026-10.json"))["closed_segments"]
    assert drive and all(frozenset(s) in closed for s in drive)


# ---------------------------------------------------------------- adversarial round 1

def test_overpass_refusals(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(core, "_DEAD_MIRRORS", set())
    slept, urls = [], []
    monkeypatch.setattr(core.time, "sleep", slept.append)

    def post(url, *a, **k):
        urls.append(url)
        return Reply({}, 504 if url == core.OVERPASS_URLS[0] else 403)
    monkeypatch.setattr(core.requests, "post", post)
    with pytest.raises(vm.VertmaxxerError):
        core._overpass("q1", "osm")
    assert urls.count(core.OVERPASS_URLS[1]) == 1  # a mirror that refuses us isn't asked again
    slept.clear()
    monkeypatch.setattr(core.requests, "post", lambda *a, **k: Reply({}, 400))
    with pytest.raises(vm.VertmaxxerError, match="rejected"):
        core._overpass("q2", "osm")
    assert not slept


def test_cached_download_covering_a_smaller_query_is_reused(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    data = osm([(1, PTS, PATH)])
    monkeypatch.setattr(core.requests, "post", lambda *a, **k: Reply(data))
    assert core.fetch_osm([(44.0, -72.0)], 5000, True) == data

    def no_network(*a, **k):
        raise AssertionError("downloaded again")
    monkeypatch.setattr(core.requests, "post", no_network)
    assert core.fetch_osm([(44.001, -72.0)], 3000, True) == data  # inside the first circle
    assert core.fetch_osm([(44.0, -72.0)], 5000, False) == data  # trails only: the download had them
    assert core.fetch_osm([(44.003, -72.0)], 5000, True) == data  # nudged, within the download's 1 km margin
    with pytest.raises(AssertionError):
        core.fetch_osm([(44.0, -72.0)], 7000, True)  # bigger: needs a new download


def test_empty_overpass_answers_are_not_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(core.requests, "post", lambda *a, **k: Reply({"elements": []}))
    core._overpass("q", "osm")
    assert not list(tmp_path.glob("osm_*"))


def test_end_at_the_start_is_an_option_error():
    with pytest.raises(vm.OptionError, match="loop"):
        vm.find_route((44.0, -72.0), 5, "traverse", end=(44.0005, -72.0))


def test_end_on_a_street_snaps_to_the_street(offline, capsys):
    street = [(PTS[-1][0], -72.003), PTS[-1], (PTS[-1][0], -71.9985), (PTS[-1][0], -71.997)]  # from the trail's end
    offline(osm([(1, PTS, PATH), (2, street, {"highway": "residential", "name": "North St"})]))
    run(PTS[0], 4, "traverse", end=(PTS[-1][0], -71.9985))
    assert "(North St)" in capsys.readouterr().out


def test_far_points_warn_or_fail(offline, capsys):
    offline(osm([(1, PTS, PATH)]))
    run((PTS[0][0] - 300 / M_PER_DEG, -72.0), 4, "out-and-back")
    assert "m from the nearest usable way" in capsys.readouterr().err
    with pytest.raises(vm.VertmaxxerError, match="within 1 km"):
        run((PTS[0][0] - 2000 / M_PER_DEG, -72.0), 4, "out-and-back")


def test_spurify_starts_on_the_street(spur_offline, monkeypatch, capsys):
    data, track, peaks = spur_network()
    lot = (43.9992, -72.0)
    east = (lot[0], -71.9995)  # where a path leaves the street for the loop, 40 m east of the lot
    street = [(lot[0], -72.0005), lot, east]  # a street 90 m south of the loop's start
    extra = osm([(9, street, {"highway": "residential", "name": "Lot Rd"}), (10, [east, (44.0, -72.0)], PATH)])
    ids = {e["id"] for e in data["elements"] if e["type"] == "node"}
    data["elements"] += [dict(e, id=e["id"] + 10**6) if e["type"] == "node" else
                         dict(e, nodes=[n + 10**6 for n in e["nodes"]]) for e in extra["elements"]]
    # the connector's north end must be the loop's own start node
    trail_start = next(e["id"] for e in data["elements"] if e["type"] == "node" and (e["lat"], e["lon"]) == (44.0, -72.0))
    for e in data["elements"]:
        if e["type"] == "way" and e["id"] == 10:
            e["nodes"][-1] = trail_start
    monkeypatch.setattr(core, "fetch_osm", lambda *a, **k: data)
    start = np.array([list(lot)])
    s = vm.spurify(np.vstack([start, track, start]), extra_mi=1, time_limit_s=10, workers=2)
    assert core._haversine(s.route.lat[0], s.route.lon[0], *lot) < 5  # starts at the lot, not on the path 40 m off


@pytest.mark.parametrize("body, expect", [
    ("<gpx><trk><trkseg><trkpt lat='42.0' lon='-74.0'/><trkpt lat='42.1' lon='-74.1'/></trkseg></trk></gpx>", 2),
    ('<gpx><trk><trkseg><trkpt lat="42" lon="-74"/><trkpt lon="-74.1" lat="42.1"/><trkpt lat="42.2" lon="-74.2"/>'
     '</trkseg></trk></gpx>', 3),
    ('<gpx><trk><trkseg><trkpt lat="4.2e1" lon="-7.4e1"/><trkpt lat="42.1" lon="-74.1"/></trkseg></trk></gpx>', 2),
    ('<gpx><rte><rtept lat="1" lon="1"/></rte><trk><trkseg><trkpt lat="42" lon="-74"/><trkpt lat="42.1" lon="-74"/>'
     '</trkseg></trk></gpx>', 2),
])
def test_read_gpx_formats(tmp_path, body, expect):
    p = tmp_path / "r.gpx"
    p.write_text(body)
    pts = vm.read_gpx(p)
    assert len(pts) == expect and pts[0][0] == 42.0


def test_read_gpx_bad_files(tmp_path):
    p = tmp_path / "x.gpx"
    p.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    with pytest.raises(vm.VertmaxxerError):
        vm.read_gpx(p)
    with pytest.raises(vm.VertmaxxerError):
        vm.read_gpx(tmp_path / "missing.gpx")


def test_minimize_seeds_the_flattest_route_long_enough():
    e = lambda u, v, L, var: dict(u=u, v=v, length=L, var=var, road_len=0)
    edges = [e("S", "A", 1000, 0), e("A", "B", 1500, 90), e("B", "C", 1500, 90), e("C", "A", 1500, 90),
             e("A", "D", 1500, 10), e("D", "E", 1500, 10), e("E", "A", 1500, 10)]
    lolli = core.TOPOLOGIES["lollipop"]
    flat = api._seed(edges, "S", 7000, lolli, 1609, 0.25, min_length=6500, minimize=True)
    assert list(flat) == [2, 0, 0, 0, 1, 1, 1]
    hilly = api._seed(edges, "S", 7000, lolli, 1609, 0.25)
    assert list(hilly) == [2, 1, 1, 1, 0, 0, 0]
    assert api._seed(edges, "S", 7000, lolli, 1609, 0.25, min_length=6900, minimize=True) is None  # 6.5 km max


def test_cli_checks_outputs_before_solving(monkeypatch, tmp_path):
    def solve(*a, **k):
        raise AssertionError("solved")
    monkeypatch.setattr(cli, "find_route", solve)
    for extra in (["-o", str(tmp_path / "no" / "x.gpx")], ["--plot", str(tmp_path / "p.xyz")]):
        with pytest.raises(SystemExit) as e:
            cli.main(["--start", "44,-72", "--distance", "5"] + extra)
        assert e.value.code == 2


def test_unmarked_ways():
    herd = {"highway": "path", "name": "Herd Path", "informal": "yes"}
    data = osm([(1, PTS[:5], PATH), (2, PTS[4:9], herd)])
    names = {n for e in core.build_graph(data, True, None, [PTS[0]])[0] for n in e["names"]}
    assert "Herd Path (unmarked)" in names
    ways = {e["way"] for e in core.build_graph(data, True, None, [PTS[0]], marked_only=True)[0]}
    assert ways == {1}


@pytest.mark.parametrize("kw", [dict(start=(float("nan"), -72.0)), dict(start=(141.4, -73.9)),
                                dict(start=(-73.96568, 41.42698)), dict(distance_mi=float("inf")),
                                dict(seg_max_m=0), dict(time_limit_s=-5), dict(workers=-1),
                                dict(max_road_fraction=-0.5), dict(min_loop_frac=1.5),
                                dict(distance_mi=0.3, topology="loop"), dict(turn_penalty_ft=-1)])
def test_bad_inputs_are_option_errors(kw):
    kw = dict(dict(start=(44.0, -72.0), distance_mi=5), **kw)
    with pytest.raises(vm.OptionError):
        vm.find_route(**kw)


def test_start_as_text(offline):
    offline(osm([(1, PTS, PATH)]))
    assert run(f"{PTS[0][0]},{PTS[0][1]}", 2, "out-and-back").shape == "out-and-back"


def test_cli_road_fraction_with_roads():
    with pytest.raises(SystemExit) as e:
        cli.main(["--start", "44,-72", "--distance", "5", "--roads", "--max-road-fraction", "0"])
    assert e.value.code == 2


def test_spurify_negative_extra():
    with pytest.raises(vm.OptionError):
        vm.spurify(np.array([[44.0, -72.0], [44.01, -72.0]]), extra_mi=-2)


def test_gpx_names_are_escaped(tmp_path):
    p = tmp_path / "r.gpx"
    core.write_gpx(p, dict(lat=[44.0, 44.1], lon=[-72.0, -72.0], z_raw=[1.0, 2.0]), "Burroughs & Slide <loop>")
    import xml.etree.ElementTree as ET
    assert ET.parse(p).getroot().find(".//{*}name").text == "Burroughs & Slide <loop>"


def test_spurify_output_names(monkeypatch, tmp_path):
    written = []

    class Fake:
        route = type("R", (), dict(write_gpx=lambda self, path, name: written.append((path, name)), gain_ft=0,
                                   distance_mi=1, proven=False))()
        side_trips, base_gain_ft, base_distance_mi = [], 0, 1
    monkeypatch.setattr(cli, "spurify", lambda *a, **k: Fake())
    cli.spurify_main([str(tmp_path / "Route.GPX"), "--extra", "1"])
    cli.spurify_main([str(tmp_path / "a.gpx"), "--extra", "1", "-o", str(tmp_path / "out")])
    assert written == [(str(tmp_path / "Route_spurred.gpx"), "Route_spurred"), (str(tmp_path / "out"), "out")]


def test_short_legs_fold_into_the_one_before():
    legs = [["Trail A", 1000], ["service", 10], ["footway", 5], ["Trail A", 200], ["Trail B", 500]]
    assert cli._legs(legs) == [["Trail A", 1215], ["Trail B", 500]]


# ---------------------------------------------------------------- adversarial round 2

def test_street_start_snaps_to_the_street_network_not_a_cut_off_lane():
    lane = [(44.0, -72.0002), (44.0, -71.9998)]  # a one-block lane, joined to the rest only by a highway
    grid = [(44.0006, -72.003 + 0.0005 * i) for i in range(13)]  # a street 67 m north, part of a grid
    data = osm([(1, lane, {"highway": "service", "name": "Lane"}),
                (2, [(43.999, -72.0), lane[0]], {"highway": "primary", "name": "Blvd"}),
                (3, grid, {"highway": "residential", "name": "Park Ave"}),
                (4, [grid[0], (44.002, -72.003)], {"highway": "residential", "name": "West St"}),
                (5, [grid[-1], (44.002, -71.997)], {"highway": "residential", "name": "East St"})])
    _, ids = core.build_graph(data, True, None, [(44.0, -72.0)], snap_roads=(0,))
    names = {w["tags"]["name"] for w in data["elements"] if w["type"] == "way" and ids[0] in w["nodes"]}
    assert names == {"Park Ave"}


def test_cache_reuse_takes_the_smallest_covering_download_clipped(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    near, far = osm([(1, PTS[:3], PATH)]), osm([(2, [(44.3, -72.0), (44.31, -72.0)], PATH)])
    small = dict(elements=near["elements"])
    big = dict(elements=near["elements"] + [dict(e, id=e["id"] + 1000) if e["type"] == "node" else
                                            dict(e, nodes=[n + 1000 for n in e["nodes"]]) for e in far["elements"]])
    for name, data, r in (("osm_big", big, 50000.0), ("osm_small", small, 6000.0)):
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
        (tmp_path / f"{name}.meta.json").write_text(json.dumps(dict(points=[[44.0, -72.0]], radius=r, roads=True,
                                                                    way_ids=[])))
    monkeypatch.setattr(core.requests, "post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("download")))
    got = core.fetch_osm([(44.0, -72.0)], 3000, True)
    assert {e["id"] for e in got["elements"] if e["type"] == "way"} == {1}
    (tmp_path / "osm_small.meta.json").unlink()
    got = core.fetch_osm([(44.0, -72.0)], 3000, True)  # from the big one, clipped to 3 km
    assert {e["id"] for e in got["elements"] if e["type"] == "way"} == {1}


def test_empty_peaks_answer_is_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(core.requests, "post", lambda *a, **k: Reply({"elements": []}))
    core._overpass("q", "peaks")
    assert list(tmp_path.glob("peaks_*.json"))


@pytest.mark.parametrize("reverse", [False, True])
def test_spurify_keeps_the_tracks_direction(spur_offline, reverse):
    track = spur_offline[::-1] if reverse else spur_offline
    s = vm.spurify(track, extra_mi=3, time_limit_s=10, workers=2)
    along = np.r_[0, np.cumsum(core._haversine(track[:-1, 0], track[:-1, 1], track[1:, 0], track[1:, 1]))]
    q = track[np.searchsorted(along, along[-1] / 4)]  # the track's quarter-way point
    i = np.argmin(core._haversine(*q, s.route.lat, s.route.lon))
    assert s.route.dist[i] / s.route.dist[-1] < 0.5  # comes early in the output too, not late (reversed)


def test_two_loop_shapes_get_longer_by_default(offline, monkeypatch):
    offline(osm([(1, PTS[:21], PATH)]))
    seen = []

    def solve(edges, starts, ends, budget, topology, min_loop, time_limit, *a, **k):
        seen.append(time_limit)
        raise vm.VertmaxxerError("stop")
    monkeypatch.setattr(core, "solve", solve)
    for shape in ("figure-8", "loop"):
        with pytest.raises(vm.VertmaxxerError):
            vm.find_route(PTS[0], 5, shape, workers=2)
    assert seen == [600.0, 120.0]


def test_negative_coordinates_after_start():
    assert cli._attach_negative(["--start", "-73.9,41.4", "--distance", "5"]) == ["--start=-73.9,41.4", "--distance", "5"]
    with pytest.raises(SystemExit) as e:
        cli.main(["--start", "-73.96568,41.42698", "--distance", "5"])
    assert e.value.code == 2  # "check the order", not "expected one argument"


def test_api_niceties():
    import inspect
    assert "quiet" in inspect.signature(vm.find_route).parameters
    assert api._points(["42.03545,-74.35961", "41.42698,-73.96568"]) == [(42.03545, -74.35961), (41.42698, -73.96568)]
    with pytest.raises(vm.OptionError, match="outside the US"):
        api._points((51.18, -115.57), "3dep")  # Banff, with 3DEP asked for


def test_loop_from_a_stub_walks_out_to_the_loop(offline):
    """A start at the end of an approach trail: the loop starts where the approach meets it."""
    A, approach, net = tri_and_approach()
    offline(net)
    r = run(approach[20], 5, "loop")  # 1 km down the approach
    assert r.shape == "loop" and "access path" in r.details
    assert core._haversine(r.lat[0], r.lon[0], *approach[20]) < 5 and r.closed


# ---------------------------------------------------------------- metric

def test_metric_inputs_reach_the_api_in_miles(monkeypatch):
    got = {}

    def capture(start, distance_mi=None, topology=None, **k):
        got.update(k, distance_mi=distance_mi)
        raise vm.VertmaxxerError("stop")
    monkeypatch.setattr(cli, "find_route", capture)
    with pytest.raises(SystemExit):
        cli.main(["--start", "44,-72", "--distance", "10", "--metric"])
    assert got["distance_mi"] == pytest.approx(10 / 1.609344) and got["min_loop_mi"] == 1.0
    with pytest.raises(SystemExit):
        cli.main(["--start", "44,-72", "--time", "1:00", "--gap", "6:00", "--metric", "--min-loop", "2"])
    assert got["gap"] == pytest.approx(6 * 1.609344) and got["min_loop_mi"] == pytest.approx(2 / 1.609344)


def test_metric_route_output(capsys):
    r = type("R", (), dict(shape="loop", details="10.00 km", end=None, distance_mi=10 / 1.609344, gain_ft=1000 * core.M_TO_FT,
                           gain_raw_ft=1100 * core.M_TO_FT, proven=True, legs=[["Long Trail", 10000.0]],
                           closed=True))()
    cli._print_route(r, cli._Units(True))
    out = capsys.readouterr().out
    assert "Distance 10.00 km, gain 1,000 m (unsmoothed 1,100 m), 100 m/km" in out and "10.00 km  Long Trail" in out


def test_metric_spurify(monkeypatch, tmp_path, capsys):
    got = {}

    class Fake:
        route = type("R", (), dict(write_gpx=lambda self, path, name: None, gain_ft=2000 * core.M_TO_FT,
                                   distance_mi=12 / 1.609344, proven=False))()
        side_trips = [vm.SideTrip(leaves_at_mi=1 / 1.609344, length_mi=2 / 1.609344, gain_ft=1000 * core.M_TO_FT,
                                  summits=["Peak"])]
        base_gain_ft, base_distance_mi = 1000 * core.M_TO_FT, 10 / 1.609344

    def fake(gpx, extra, budget, **k):
        got.update(extra=extra)
        return Fake()
    monkeypatch.setattr(cli, "spurify", fake)
    cli.spurify_main([str(tmp_path / "r.gpx"), "--extra", "2", "--metric"])
    out = capsys.readouterr().out
    assert got["extra"] == pytest.approx(2 / 1.609344)
    assert "1.00 km       2.00 km   1,000 m      500  Peak" in out and "After: 2,000 m over 12.00 km (+1,000 m)" in out


def test_metric_setting_sticks_until_imperial(monkeypatch, capsys):
    got = []

    def capture(start, distance_mi=None, topology=None, **k):
        got.append(distance_mi)
        raise vm.VertmaxxerError("stop")
    monkeypatch.setattr(cli, "find_route", capture)
    for flags in (["--metric"], [], ["--imperial"], []):
        with pytest.raises(SystemExit):
            cli.main(["--start", "44,-72", "--distance", "10"] + flags)
    km = pytest.approx(10 / 1.609344)
    assert got == [km, km, 10, 10]
    assert "from now on" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        cli.main(["--start", "44,-72", "--distance", "10", "--metric", "--imperial"])
    assert e.value.code == 2


def test_start_at_a_street_corner_shared_with_a_path_stays_there(offline, capsys):
    """A crosswalk stub shares the corner node with the street; a bigger park path network lies 200 m off. The
    start stays at the corner."""
    corner = (44.0, -72.0)
    street = [(44.0, -72.002), corner, (44.0, -71.998)]
    stub = [corner, (43.9999, -72.0)]
    park = [(44.0018 + 0.0002 * i, -72.0) for i in range(20)]
    offline(osm([(1, street, {"highway": "residential", "name": "21st St"}), (2, stub, {"highway": "footway"}),
                 (3, park, {"highway": "footway", "name": "Park Path"}),
                 (4, [(44.0, -71.998), park[0]], {"highway": "residential", "name": "Ave"})]))
    try:  # only the snap matters here
        run(corner, 0.05, "out-and-back", roads=True)
    except vm.VertmaxxerError:
        pass
    assert "snapped 0 m" in capsys.readouterr().out



# ---------------------------------------------------------------- adversarial round 3

def town(main_primary=True):
    """Two blocks of streets either side of a main street, joined only across it."""
    tags = {"highway": "primary" if main_primary else "residential", "name": "Main St"}
    main = [(44.0, -72.006 + 0.001 * i) for i in range(13)]
    ways = [(1, main, tags)]
    for k, (side, i, j) in enumerate(((1, 2, 10), (-1, 3, 9))):  # the blocks meet Main St at different corners
        a, b = (44.0 + side * 0.004, main[i][1]), (44.0 + side * 0.004, main[j][1])
        ways += [(10 + k, [main[i], a], {"highway": "residential", "name": f"West {k}"}),
                 (20 + k, [a, b], {"highway": "residential", "name": f"Back {k}"}),
                 (30 + k, [b, main[j]], {"highway": "residential", "name": f"East {k}"})]
    return osm(ways)


def test_road_runs_along_a_primary_main_street(offline):
    offline(town())
    with pytest.raises(vm.VertmaxxerError, match="--primary-roads"):
        run((44.004, -72.0), 2.5, "loop", roads_only=True)
    assert run((44.004, -72.0), 2.5, "loop", roads_only=True, primary_roads=True).shape == "loop"


def test_walk_from_town_to_the_trails_is_free_of_the_road_cap(offline):
    """A 3 km trail loop at the top of a 1 km approach trail, 1.5 km of street from the start: the street is the
    way to the trails, so it doesn't count against the 10% road cap (it's half the road the route would allow)."""
    A = (44.0, -72.0)
    B = (A[0] + 1000 / M_PER_DEG, A[1])
    C = (A[0] + 500 / M_PER_DEG, A[1] + 1000 / (M_PER_DEG * np.cos(np.radians(44))))
    seg = lambda p, q: [(p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])) for f in np.linspace(0, 1, 21)]
    approach = line(*A, 1, south=True)
    street = line(*approach[-1], 1.5, south=True)
    offline(osm([(1, seg(A, B) + seg(B, C)[1:] + seg(C, A)[1:], {"highway": "path", "name": "Triangle"}),
                 (2, approach, {"highway": "path", "name": "Approach"}),
                 (3, street, {"highway": "residential", "name": "Village Rd"})]))
    r = run(street[-1], 5.5, "lollipop")  # 2 x (1.5 + 1) + 3.2 = 8.2 km; 3 km of it street
    assert r.shape == "lollipop" and any(n == "Village Rd" for n, _ in r.legs)


def test_access_path_counts_toward_road_cap_and_gain(offline, capsys):
    e = lambda u, v, L, road=0.0: dict(u=u, v=v, length=L, var=10.0, road_len=road, gap=(L, L), z=np.array([0.0, 0.0]))
    edges = [e("A", "B", 1000), e("B", "C", 1000), e("C", "A", 1000)]
    tri = core.TOPOLOGIES["loop"]
    ok = core.solve(edges, ["A"], None, 6000, tri, 0, 10, 1, False, max_road_frac=0.1, start_cost=[2000],
                    start_road=[0.0])
    assert ok is not None
    with pytest.raises(vm.VertmaxxerError):  # 2 km of road in a 5 km route: over a 10% cap
        core.solve(edges, ["A"], None, 6000, tri, 0, 10, 1, False, max_road_frac=0.1, start_cost=[2000],
                   start_road=[2000.0])
    capsys.readouterr()
    core.solve(edges, ["A"], None, 6000, tri, 0, 10, 1, False, start_cost=[2000], start_gain=[100.0])
    final = [ln for ln in capsys.readouterr().out.splitlines() if "optimal:" in ln][-1]
    assert "gain 377 ft" in final  # 15 m round the loop + 100 m out and back = 115 m


def test_no_network_says_so_quickly(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(core, "_DEAD_MIRRORS", set())
    calls = []
    monkeypatch.setattr(core.time, "sleep", lambda s: None)

    def down(*a, **k):
        calls.append(1)
        raise core.requests.ConnectionError("no route to host")
    monkeypatch.setattr(core.requests, "post", down)
    with pytest.raises(vm.VertmaxxerError, match="internet connection"):
        core._overpass("q", "osm")
    assert len(calls) == len(core.OVERPASS_URLS)


def test_us_territories_accepted():
    assert api._points([(18.34, -64.93), (13.44, 144.79)])  # USVI, Guam


def test_unnamed_legs_fold():
    legs = [["Long Trail", 2000], ["service", 60], ["gap in map data", 5], ["footway", 70], ["Ridge Trail", 50]]
    assert cli._legs(legs) == [["Long Trail", 2135], ["Ridge Trail", 50]]



def test_elevation_source_outside_the_us():
    assert api._dem_for([(42.0, -74.0)], "auto") == "3dep"
    assert api._dem_for([(46.56, 8.0)], "auto") == "terrarium"  # the Alps
    assert api._points((46.56, 8.0), "auto") == [(46.56, 8.0)]
    with pytest.raises(vm.OptionError, match="swap"):
        api._points((-73.96568, 41.42698), "auto")


def test_traffic_island_doesnt_count_as_a_trail():
    p = (44.0, -72.0)
    island = [(44.0001, -72.0001), (44.0001, -72.0)]  # 8 m of footway in the street, 11 m away
    street = [(44.0, -72.0003), (44.00012, -71.99995)]  # nearest node 13 m away
    park = [(44.002 + 0.0002 * i, -72.0) for i in range(20)]  # a real path network 220 m off
    data = osm([(1, island, {"highway": "footway", "footway": "traffic_island"}),
                (2, street, {"highway": "secondary", "name": "5th Avenue"}),
                (3, park, {"highway": "footway", "name": "Park Path"})])
    assert api._nearer_street(data, p)


def test_out_and_back_seed_is_the_climbiest_path_that_fits():
    e = lambda u, v, L, var, road=0.0: dict(u=u, v=v, length=L, var=var, road_len=road)
    edges = [e("S", "A", 500, 10), e("A", "B", 500, 80), e("S", "C", 500, 30), e("C", "D", 2000, 400)]
    oab = core.TOPOLOGIES["out-and-back"]
    assert list(api._seed(edges, "S", 2500, oab, 1609, 0.25)) == [2, 2, 0, 0]  # S-C-D doesn't fit 2.5 km
    assert list(api._seed(edges, "S", 6000, oab, 1609, 0.25)) == [0, 0, 2, 2]
    assert list(api._seed(edges, "S", 6000, core.TOPOLOGIES["any"], 1609, 0.25)) == [0, 0, 2, 2]


def test_walks_to_every_trail_network_in_reach_are_free(offline):
    """A small path network (1.7 km) is nearest to the start; the big one is farther. The walk to the big one is free
    too, so a route that needs it still fits a 10% road cap."""
    A = (44.0, -72.0)
    B = (A[0] + 1000 / M_PER_DEG, A[1])
    C = (A[0] + 500 / M_PER_DEG, A[1] + 1000 / (M_PER_DEG * np.cos(np.radians(44))))
    seg = lambda p, q: [(p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])) for f in np.linspace(0, 1, 21)]
    approach = line(*A, 1, south=True)
    street = line(*approach[-1], 1.5, south=True)
    start = street[-1]
    small = [(start[0] + 0.0001 * i, start[1] + 0.003) for i in range(0, 161, 10)]  # 1.8 km north-south, 240 m east
    offline(osm([(1, seg(A, B) + seg(B, C)[1:] + seg(C, A)[1:], {"highway": "path", "name": "Triangle"}),
                 (2, approach, {"highway": "path", "name": "Approach"}),
                 (3, street, {"highway": "residential", "name": "Village Rd"}),
                 (4, [start, (start[0], start[1] + 0.003)], {"highway": "residential", "name": "Park Rd"}),
                 (5, small, {"highway": "path", "name": "Park Path"})]))
    r = run(start, 5.5, "lollipop")
    assert any(n == "Triangle" for n, _ in r.legs)


def test_spurify_reads_an_out_and_back_track(spur_offline, capsys):
    """Out along the loop's west side to a point between junctions, and back: the base route is that, twice."""
    track = spur_offline
    out = track[:31]  # 3/4 of the way up the west side (the side trail leaves at the midpoint)
    oab = np.vstack([out, out[-2::-1]])
    s = vm.spurify(oab, extra_mi=0.5, time_limit_s=10, workers=2)
    data, _, _ = spur_network()
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in data["elements"] if e["type"] == "node"}
    trail = np.array([nodes[n] for n in next(w for w in data["elements"] if w["type"] == "way" and w["id"] == 1)["nodes"]])
    expected = 2 * api._along(trail[:31])[-1] / core.MI_TO_M  # out along the zigzag trail to the turnaround, and back
    assert abs(s.base_distance_mi - expected) < 0.01 * expected
    assert "more than twice" not in capsys.readouterr().err



def test_units_not_saved_by_a_run_with_bad_options(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--start", "44,-72", "--distance", "-1", "--metric"])
    assert e.value.code == 2 and cli._saved_units() is None
    assert "--distance must be" in capsys.readouterr().err  # the CLI's name, not the API's distance_mi


def test_turnaround_of_an_out_and_back_track():
    out = np.array(line(44.0, -72.0, 3))
    assert api._turnaround(np.vstack([out, out[-2::-1]])) == len(out) - 1
    loop = np.array([(44.0 + 0.01 * np.sin(t), -72.0 + 0.01 * np.cos(t)) for t in np.linspace(0, 2 * np.pi, 200)])
    assert api._turnaround(loop) is None


def test_driveways_are_off_limits(offline):
    """A steep dead-end driveway off a street: with roads allowed, routes still don't run up it."""
    st = [(44.0, -72.003 + 0.0005 * i) for i in range(13)]
    loop = st + [(44.003, -71.997), (44.003, -72.003), st[0]]
    drive = [st[6], (44.0025, st[6][1])]  # 280 m up the fake slope
    offline(osm([(1, loop, {"highway": "residential", "name": "Lane Gate Road"}),
                 (2, drive, {"highway": "service", "service": "driveway"})]))
    r = run(st[0], 3, "any", roads=True)
    assert not any("service" in n for n, _ in r.legs)


def test_point_to_point_seed_is_the_climbiest_path_to_the_end_that_fits():
    e = lambda u, v, L, var: dict(u=u, v=v, length=L, var=var, road_len=0.0)
    # S to E directly (1 km), by A (2 km), or by B and C (3 km, the climbiest).
    edges = [e("S", "E", 1000, 10), e("S", "A", 1000, 60), e("A", "E", 1000, 60),
             e("S", "B", 1000, 100), e("B", "C", 1000, 100), e("C", "E", 1000, 100)]
    seed = lambda budget, shape="traverse", **k: api._seed(edges, "S", budget, core.TOPOLOGIES[shape], 1609, 0.25,
                                                           ends=["E"], **k)
    for shape in ("traverse", "any"):
        assert list(seed(1500, shape)) == [1, 0, 0, 0, 0, 0]
        assert list(seed(2500, shape)) == [0, 1, 1, 0, 0, 0]
        assert list(seed(5000, shape)) == [0, 0, 0, 1, 1, 1]
    assert seed(900) is None
    assert list(seed(5000, minimize=True, min_length=1500)) == [0, 1, 1, 0, 0, 0]


def test_point_to_point_search_is_seeded(offline, monkeypatch):
    """A search to an end starts from a route: without one, the solver can spend its whole time limit on a network
    of a few thousand edges without finding any."""
    offline(main_street_and_block())
    got = capture_solve(monkeypatch)
    run((44.0, -72.0), 3, "traverse", roads_only=True, end=(44.0 + 2000 / M_PER_DEG, -72.0 + BLOCK_E))
    assert got[-1].get("hint") is not None


def test_figure8_seed_is_two_loops_meeting_at_the_start():
    e = lambda u, v, L, var: dict(u=u, v=v, length=L, var=var, road_len=0)
    edges = [e("S", "A", 1000, 50), e("A", "B", 1000, 50), e("B", "S", 1000, 50),   # loop 1
             e("S", "C", 1000, 20), e("C", "D", 1000, 20), e("D", "S", 1000, 20),   # loop 2
             e("A", "C", 500, 5)]
    seed = api._seed(edges, "S", 7000, core.TOPOLOGIES["figure-8"], 1609, 0.25)
    assert list(seed) == [1, 1, 1, 1, 1, 1, 0]


def test_figure8_seed_when_the_start_is_on_one_loop_only():
    """One trail leaves the start: the second loop meets the first further along."""
    e = lambda u, v, L, var: dict(u=u, v=v, length=L, var=var, road_len=0)
    edges = [e("S", "A", 800, 50), e("A", "B", 1000, 50), e("B", "S", 800, 50),   # loop 1 through the start
             e("A", "C", 1000, 20), e("C", "D", 1000, 20), e("D", "A", 1000, 20)]  # loop 2 through A
    assert list(api._seed(edges, "S", 7000, core.TOPOLOGIES["figure-8"], 1609, 0.25)) == [1, 1, 1, 1, 1, 1]


def test_crossing_kept_where_it_is_the_only_link():
    """A street ends across from a trailhead and a mapped crosswalk joins them (as at Cold Spring's Foundry Dock):
    the crosswalk stays. One that only joins two sidewalks across a road is still dropped."""
    road = {"highway": "residential", "name": "The Boulevard"}
    crossing = {"highway": "footway", "footway": "crossing"}
    end = PTS[8]
    across = (end[0] + 20 / M_PER_DEG, end[1])
    data = osm([(1, PTS[:9], road), (2, [end, across], crossing), (3, line(*across, 1), PATH)])
    edges, _ = core.build_graph(data, True, None, [PTS[0]], snap_roads=(0,))
    assert {1, 2, 3} <= {e["way"] for e in edges}

    sidewalk = {"highway": "footway", "footway": "sidewalk"}
    west, east = (PTS[4][0], PTS[4][1] - 1e-4), (PTS[4][0], PTS[4][1] + 1e-4)
    data = osm([(1, PTS[:9], road), (4, [(PTS[0][0], west[1]), west, (PTS[8][0], west[1])], sidewalk),
                (5, [(PTS[0][0], east[1]), east, (PTS[8][0], east[1])], sidewalk), (6, [west, PTS[4], east], crossing)])
    edges, _ = core.build_graph(data, True, None, [PTS[0]], snap_roads=(0,))
    assert 6 not in {e["way"] for e in edges}


def test_bundled_links_join_a_road_end_to_a_trail(monkeypatch, tmp_path):
    """A street ends 11 m short of a trail with no shared node in OSM (Kemble Avenue and the Foundry Preserve in
    Cold Spring): a links file joins them. Without it they stay apart, as a road end isn't bridged automatically."""
    road = {"highway": "residential", "name": "Kemble Avenue"}
    end = PTS[8]
    trail_start = (end[0] + 11 / M_PER_DEG, end[1])
    data = osm([(1, PTS[:9], road), (2, line(*trail_start, 1), PATH)])
    ids = {(n["lat"], n["lon"]): n["id"] for n in data["elements"] if n["type"] == "node"}
    a, b = ids[(round(end[0], 7), round(end[1], 7))], ids[(round(trail_start[0], 7), round(trail_start[1], 7))]

    def joined():
        edges, _ = core.build_graph(data, True, None, [PTS[0]], snap_roads=(0,))
        G = nx.Graph([(e["u"], e["v"]) for e in edges])
        return b in G and nx.has_path(G, a, b)

    monkeypatch.setattr(core, "LINKS_DIR", tmp_path, raising=False)
    assert not joined()
    (tmp_path / "kemble.json").write_text(json.dumps({"links": [[a, b]]}))
    assert joined()


def test_turn_penalty_reaches_the_solver(offline, monkeypatch):
    """30 ft per turnaround by default, or as given; shapes that can't turn back mid-trail don't use it."""
    offline(osm([(1, PTS, PATH)]))
    got = []
    real = core.solve
    monkeypatch.setattr(core, "solve", lambda *a, **k: got.append(k["turn_penalty"]) or real(*a, **k))
    run(PTS[0], 4, "out-and-back")
    run(PTS[0], 4, "out-and-back", turn_penalty_ft=100)
    run(PTS[0], 4, "out-and-back", turn_penalty_ft=0)
    assert got == [pytest.approx(30 / core.M_TO_FT), pytest.approx(100 / core.M_TO_FT), 0.0]


def test_turn_penalty_option_in_the_users_units(monkeypatch):
    got = {}

    def capture(start, distance_mi=None, topology=None, **k):
        got.update(k)
        raise vm.VertmaxxerError("stop")
    monkeypatch.setattr(cli, "find_route", capture)
    for flags, ft in ((["--turn-penalty", "50"], 50), (["--turn-penalty", "10", "--metric"], 10 * core.M_TO_FT), ([], 30)):
        got.clear()
        with pytest.raises(SystemExit):
            cli.main(["--start", "44,-72", "--distance", "5"] + flags)
        assert got.get("turn_penalty_ft", 30) == pytest.approx(ft)


def test_sicko_preset(monkeypatch):
    """--sicko: any shape, with free turnarounds every 50 m on unsmoothed elevation; options given explicitly
    still win."""
    got = {}

    def capture(start, distance_mi=None, topology=None, **k):
        got.clear()
        got.update(k, topology=topology)
        raise vm.VertmaxxerError("stop")
    monkeypatch.setattr(cli, "find_route", capture)
    for flags, want in (([], ("lollipop", 30, 50, 500)), (["--sicko"], ("any", 0, 0, 50)),
                        (["--sicko", "--seg-max", "25", "--smooth", "10", "--topology", "loop"], ("loop", 0, 10, 25))):
        with pytest.raises(SystemExit):
            cli.main(["--start", "44,-72", "--distance", "5"] + flags)
        assert (got["topology"], got["turn_penalty_ft"], got["smooth_m"], got["seg_max_m"]) == want


class BumpyDEM(FakeDEM):  # the northward rise with 3 m bumps every 60 m
    def __call__(self, lat, lon):
        y = (np.asarray(lat) - 44.0) * M_PER_DEG
        return y * 0.05 + 3 * np.sin(2 * np.pi * y / 60)


def test_reported_gain_is_smoothed_whatever_the_search_used(offline, monkeypatch):
    """A loop over 3 m bumps: searched on unsmoothed elevation (as --sicko does), it still reports its gain smoothed
    over 50 m, the same figure as when searched that way; the unsmoothed gain is reported beside it."""
    a, b = (44.0, -72.0), (44.009, -72.0)
    east = lambda p: (p[0], p[1] + 0.006)
    loop = [(1, [a, b], PATH), (2, [b, east(b)], PATH), (3, [east(b), east(a)], PATH), (4, [east(a), a], PATH)]
    data = osm([(w, [(p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])) for f in np.linspace(0, 1, 41)], t)
                for w, (p, q), t in loop])
    offline(data)
    monkeypatch.setattr(core, "DEM", BumpyDEM)
    r50 = run(a, 3, "loop", smooth_m=50.0)
    r0 = run(a, 3, "loop", smooth_m=0.0)
    assert r0.gain_ft == pytest.approx(r50.gain_ft, rel=1e-6)
    assert r0.gain_raw_ft > 1.3 * r0.gain_ft


def _square_edges():
    """A 1 km square loop (nodes 1-4) and a 300 m spur off node 1 (to node 5), with polylines."""
    c = [(44.0, -72.0), (44.009, -72.0), (44.009, -71.9875), (44.0, -71.9875)]
    seg = lambda p, q: (np.linspace(p[0], q[0], 11), np.linspace(p[1], q[1], 11))
    out = []
    for k, (u, v) in enumerate([(1, 2), (2, 3), (3, 4), (4, 1)]):
        la, lo = seg(c[u - 1], c[v - 1])
        out.append(dict(u=u, v=v, lat=la, lon=lo))
    la, lo = seg(c[0], (44.0, -72.004))
    out.append(dict(u=1, v=5, lat=la, lon=lo))
    return out


def test_live_map_draws_and_redraws_in_place():
    from vertmaxxer import live
    import io
    out = io.StringIO()
    lm = live.LiveMap(out, width=40, height=12)
    edges, m = _square_edges(), np.array([1, 1, 1, 1, 0])
    lm(edges, m, 100.0, 150.0, 1.5, start=1)
    first = out.getvalue()
    assert any(0x2800 < ord(ch) <= 0x28FF for ch in first)  # braille dots
    assert "gain" in first and "bound" in first and live.ROUTE in first  # the route in its own color
    lm(edges, m, 120.0, 150.0, 2.0, start=1, final=True)
    assert f"\x1b[{first.count(chr(10))}F" in out.getvalue()[len(first):]  # back up over the first frame


def test_find_route_reports_each_better_route(offline):
    offline(osm([(1, PTS, PATH)]))
    calls = []
    run(PTS[0], 4, "out-and-back", on_route=lambda edges, m, gain, bound, t, start, final=False:
        calls.append((len(edges), len(m), final)))
    assert calls and calls[-1][2] and all(n == k for n, k, _ in calls)


def test_a_callback_taking_score_m_gets_the_score_the_bound_bounds(offline):
    """An out-and-back's turnaround costs: the score is the gain less them, and the final bound is on the score."""
    offline(osm([(1, PTS, PATH)]))
    calls = []
    run(PTS[0], 4, "out-and-back", on_route=lambda edges, m, gain, bound, t, start, final=False, score_m=None:
        calls.append((gain, bound, score_m, final)))
    gain, bound, score, final = calls[-1]
    assert final and all(c[2] is not None for c in calls)
    assert score < gain and bound >= score - 1e-9  # bound and score agree once proven; the gain is above both


def test_live_option_needs_a_terminal(monkeypatch, capsys):
    from vertmaxxer import live
    got = {}

    def capture(start, distance_mi=None, topology=None, **k):
        got.update(k)
        raise vm.VertmaxxerError("stop")
    monkeypatch.setattr(cli, "find_route", capture)
    with pytest.raises(SystemExit):
        cli.main(["--start", "44,-72", "--distance", "5", "--live"])
    assert got["on_route"] is None and "--live" in capsys.readouterr().err
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    with pytest.raises(SystemExit):
        cli.main(["--start", "44,-72", "--distance", "5", "--live"])
    assert isinstance(got["on_route"], live.LiveMap)


def test_least_gap_route_for_a_gain_target(offline):
    """A trail rising 50 m/km: 100 m of climbing takes 2 km out and back, the least grade-adjusted distance."""
    offline(osm([(1, PTS, PATH)]))
    r = run(PTS[0], topology="out-and-back", gain_target_ft=100 * core.M_TO_FT)
    assert r.gain_ft >= 100 * core.M_TO_FT - 1 and 3.9 < r.distance_mi * 1.609344 < 4.3


class TwoGradesDEM(FakeDEM):  # 10% northward, 4% eastward
    def __call__(self, lat, lon):
        return ((np.asarray(lat) - 44.0) * M_PER_DEG * 0.10
                + (np.asarray(lon) + 72.0) * M_PER_DEG * np.cos(np.radians(44.0)) * 0.04)


def test_gain_target_takes_the_steep_trail(offline, monkeypatch):
    """90 m up a 10% trail (1.8 km out and back) or a 4% one (4.5 km): the steep one is less grade-adjusted distance."""
    east = [(44.0, -72.0 + i * 50 / (M_PER_DEG * np.cos(np.radians(44.0)))) for i in range(101)]
    offline(osm([(1, PTS, PATH), (2, east, {"highway": "path", "name": "Gentle Trail"})]))
    monkeypatch.setattr(core, "DEM", TwoGradesDEM)
    r = run(PTS[0], topology="out-and-back", gain_target_ft=90 * core.M_TO_FT)
    assert np.abs(r.lon - PTS[0][1]).max() < 1e-4 and 1.7 < r.distance_mi * 1.609344 < 2.1


def test_unreachable_gain_target(offline):
    offline(osm([(1, PTS, PATH)]))  # 250 m of climbing in all
    with pytest.raises(vm.VertmaxxerError, match="reaches"):
        run(PTS[0], topology="out-and-back", gain_target_ft=400 * core.M_TO_FT, time_limit_s=5)


@pytest.mark.parametrize("kw", [dict(distance_mi=5), dict(minimize=True), dict(gain_target_ft=-10)])
def test_gain_target_option_errors(kw):
    kw = dict(dict(start=(44.0, -72.0), gain_target_ft=500), **kw)
    with pytest.raises(vm.OptionError):
        vm.find_route(**kw)


def test_vert_option_in_the_users_units(monkeypatch):
    """--vert in feet (meters with --metric), any shape unless --topology says otherwise."""
    got = {}

    def capture(start, distance_mi=None, topology=None, **k):
        got.update(k, distance_mi=distance_mi, topology=topology)
        raise vm.VertmaxxerError("stop")
    monkeypatch.setattr(cli, "find_route", capture)
    for flags, ft, shape in ((["--vert", "500"], 500, "any"), (["--vert", "500", "--topology", "loop"], 500, "loop"),
                             (["--vert", "100", "--metric"], 100 * core.M_TO_FT, "any")):
        with pytest.raises(SystemExit):
            cli.main(["--start", "44,-72"] + flags)
        assert got["gain_target_ft"] == pytest.approx(ft) and got["distance_mi"] is None and got["topology"] == shape

BLOCK_E = 1000 / (M_PER_DEG * np.cos(np.radians(44)))  # 1 km of longitude


def seg(p, q):
    return [(p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])) for f in np.linspace(0, 1, 11)]


def main_street_and_block(extra=()):
    """A dead-end Main Street, 1 km north to a block of streets 1 km on a side (uphill, on the fake DEM)."""
    j, e = 44.0 + 1000 / M_PER_DEG, BLOCK_E
    J, NE, N2, NW = (j, -72.0), (j, -72.0 + e), (j + 1000 / M_PER_DEG, -72.0 + e), (j + 1000 / M_PER_DEG, -72.0)
    street = lambda n: {"highway": "residential", "name": n}
    return osm([(1, seg((44.0, -72.0), J), dict(street("Main Street"), ref="NY 301")), (2, seg(J, NE), street("Hill Street")),
                (3, seg(NE, N2), street("East Street")), (4, seg(N2, NW), street("Top Street")),
                (5, seg(NW, J), street("West Street"))] + list(extra))


def test_loop_runs_a_named_street_on_both_sides(offline, capsys):
    """From a block of streets, Main Street leads uphill to another block: only running it on both sides reaches it
    in a loop."""
    S0, S1 = (44.0, -72.0), (44.0, -72.0 + BLOCK_E)
    S2, S3 = (44.0 - 1000 / M_PER_DEG, -72.0 + BLOCK_E), (44.0 - 1000 / M_PER_DEG, -72.0)
    street = lambda n: {"highway": "residential", "name": n}
    offline(main_street_and_block([(11, seg(S0, S1), street("Low Street")), (12, seg(S1, S2), street("Mill Street")),
                                   (13, seg(S2, S3), street("River Street")), (14, seg(S3, S0), street("Dock Street"))]))
    start = (44.0 - 1000 / M_PER_DEG, -72.0 + BLOCK_E / 2)  # on River Street
    plain = run(start, 7, "loop", roads_only=True)
    assert plain.distance_mi < 3 and "both sides" not in plain.details
    r = run(start, 7, "loop", roads_only=True, both_sides=["main street"])
    assert r.shape == "loop" and "street run on both sides" in r.details and r.closed
    assert r.distance_mi > 5.5 and r.gain_ft > plain.gain_ft
    assert "street run on both sides" in run(start, 7, "loop", roads_only=True, both_sides=["NY 301"]).details
    run(start, 7, "loop", roads_only=True, both_sides=["Main Street", "Elm Street"])
    assert "no street or route 'Elm Street'" in capsys.readouterr().err


def test_cli_both_sides(monkeypatch):
    got = {}
    monkeypatch.setattr(cli, "find_route", lambda *a, **k: got.update(k) or (_ for _ in ()).throw(SystemExit(0)))
    for argv, want in ((["--both-sides"], True), (["--both-sides", "Main Street"], ["Main Street"]), ([], False)):
        with pytest.raises(SystemExit):
            cli.main(["--start", "44,-72", "--distance", "5"] + argv)
        assert got["both_sides"] == want


def test_road_run_takes_public_stairs(offline):
    """On streets only, a staircase between two streets is part of the network, though, as mapped, its ends stop a
    few meters short of either street."""
    north = lambda m: (44.0 + m / M_PER_DEG, -72.0)
    street = lambda n: {"highway": "residential", "name": n}
    offline(osm([(1, seg(north(0), north(500)), street("Low Street")), (2, seg(north(505), north(535)), {"highway": "steps"}),
                 (3, seg(north(540), north(1540)), street("High Street"))]))
    r = run(north(0), 2, "out-and-back", roads_only=True)
    assert r.gain_ft > 150  # Low Street alone climbs 82 ft


def test_repeat_laps_the_climb(offline):
    """Repeats lap one stretch up and down as many times as fit, from the start and back; a stretch shorter than the
    minimum isn't one."""
    north = lambda m: (44.0 + m / M_PER_DEG, -72.0)
    offline(osm([(1, seg(north(0), north(300)), {"highway": "residential", "name": "Hill Street"})]))
    r = run(north(0), 2, "repeat", roads_only=True)
    assert r.shape == "repeat" and int(r.details.split()[0]) >= 2
    turns = np.flatnonzero(np.diff(np.sign(np.diff(r.lat))) != 0)
    assert len(turns) >= 3  # out, then up and down at least twice
    # On a steady 5% grade, half of any route climbs: 2 mi can climb at most 1 mi at 5%, 264 ft.
    raw_ft = np.clip(np.diff(r.z_raw), 0, None).sum() * 3.28084
    assert 0.9 * 264 < raw_ft <= 264 * 1.01 and r.distance_mi <= 2.0
    assert (r.lat[0], r.lon[0]) == pytest.approx((r.lat[-1], r.lon[-1]))
    with pytest.raises(vm.VertmaxxerError, match="No stretch of at least"):
        run(north(0), 2, "repeat", roads_only=True, repeat_min_mi=0.25)


def test_road_run_loop_starts_on_its_own_street_loop(offline):
    """On streets only, a start on a block of streets is on a loop: no walk to a footpath loop elsewhere."""
    foot, P, Q = (44.0, -72.0), (44.0, -72.0 - BLOCK_E / 4), (44.0 - 250 / M_PER_DEG, -72.0 - BLOCK_E / 8)
    offline(main_street_and_block([(9, seg(foot, P) + seg(P, Q)[1:] + seg(Q, foot)[1:], {"highway": "footway"})]))
    r = run((44.0 + 1000 / M_PER_DEG, -72.0 + BLOCK_E / 2), 3, "loop", roads_only=True, ways={"include": [9]})
    assert "access path" not in r.details


def test_loop_spurs_default_loop_share(offline, monkeypatch):
    """A spurred loop's loop is at least three-quarters of the route unless min_loop_frac says otherwise (other
    shapes: a quarter), so its side trips stay side trips."""
    a, b = (44.0, -72.0), (44.009, -72.0)
    east = lambda p: (p[0], p[1] + 0.006)
    sq = [(1, [a, b], PATH), (2, [b, east(b)], PATH), (3, [east(b), east(a)], PATH), (4, [east(a), a], PATH)]
    offline(osm([(w, [(p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])) for f in np.linspace(0, 1, 41)], t)
                 for w, (p, q), t in sq]))
    got = []

    def capture(*a, **k):
        got.append(k["min_loop_frac"])
        raise vm.VertmaxxerError("stop")
    monkeypatch.setattr(core, "solve", capture)
    for kw, want in ((dict(topology="loop-spurs"), 0.75), (dict(topology="loop"), 0.25),
                     (dict(topology="loop-spurs", min_loop_frac=0.5), 0.5)):
        with pytest.raises(vm.VertmaxxerError):
            run(a, 3, **kw)
        assert got[-1] == want


def test_breakneck_ridge_below_nimham_is_closed():
    """Nothing below the Nimham Trail junction stays reachable from it, so no side trip can go down there."""
    closed = core.load_closures(sorted(core.CLOSURES_DIR.glob("*.json")))
    lower = json.load(open(core.CLOSURES_DIR / "breakneck_ridge_below_nimham_2026-11.json"))["closed_segments"]
    junction = 5171491879
    assert lower and all(frozenset(s) in closed for s in lower)
    assert any(junction in s for s in lower)  # cut at the junction itself


def test_time_at_a_gap_still_seeds_the_search(offline, monkeypatch):
    """A grade-adjusted budget gets a first route to start from, within that budget, as a distance one does."""
    NE, N2 = (44.0 + 1000 / M_PER_DEG, -72.0 + BLOCK_E), (44.0 + 2000 / M_PER_DEG, -72.0 + BLOCK_E)
    spur = lambda p: seg(p, (p[0], p[1] + BLOCK_E / 2))  # side streets, so the block has several junctions
    offline(main_street_and_block([(6, spur(NE), {"highway": "residential", "name": "Spur"}),
                                   (7, spur(N2), {"highway": "residential", "name": "Top Spur"})]))
    got = []
    real = core.solve
    monkeypatch.setattr(core, "solve", lambda edges, s, t, budget, *a, **k: got.append(
        (k.get("hint"), budget, [e.get("cost", e["length"]) for e in edges])) or real(edges, s, t, budget, *a, **k))
    run((44.0, -72.0), None, "lollipop", roads_only=True, time_h=1.0, gap=12.0)  # foot of Main Street
    hint, budget, cost = got[-1]
    assert hint is not None and float(np.dot(hint, cost)) <= budget


def square(sw, km=1.0, north_km=None):
    """Corners SW, SE, NE, NW of a square ``km`` on a side (a rectangle ``north_km`` tall, if given)."""
    n, e = 1000 * (north_km or km) / M_PER_DEG, 1000 * km / (M_PER_DEG * np.cos(np.radians(44)))
    return [sw, (sw[0], sw[1] + e), (sw[0] + n, sw[1] + e), (sw[0] + n, sw[1])]


def square_ways(first_id, corners, tags=PATH):
    return [(first_id + i, seg(p, q), tags) for i, (p, q) in enumerate(zip(corners, corners[1:] + corners[:1]))]


def capture_solve(monkeypatch):
    got, real = [], core.solve
    monkeypatch.setattr(core, "solve", lambda *a, **k: got.append(k) or real(*a, **k))
    return got


def test_loop_walks_past_a_loop_too_short_to_hold_it(offline):
    """A start whose path passes a 300 m loop of trail on the way to a big one starts at the big one: a route
    of at least the minimum loop can't fit in the small one."""
    north = lambda p, m, east_m=0.0: (p[0] + m / M_PER_DEG, p[1] + east_m / (M_PER_DEG * np.cos(np.radians(44))))
    F = (44.0, -72.0)
    P = north(F, 300)
    M, Q, J = north(P, 75, 60), north(P, 150), north(F, 600)
    offline(osm([(1, seg(F, P), PATH), (2, seg(P, M), PATH), (3, seg(M, Q), PATH), (4, seg(Q, P), PATH),
                 (5, seg(Q, J), PATH)] + square_ways(10, square(J))))
    r = run(F, 6, "loop")
    assert r.shape == "loop" and r.distance_mi > 2.4


def test_loop_first_route_keeps_off_the_access_path(offline, monkeypatch):
    """A road closes a climbier loop around the trail up to the start's loop (a low rectangle with a diagonal); the
    first route the search starts from must still leave that trail to the walk out and back."""
    F = (44.0, -72.0)
    sq = square((44.0 + 1000 / M_PER_DEG, -72.0), north_km=0.2)
    road = {"highway": "residential", "name": "Low Road"}
    offline(osm([(1, seg(F, sq[0]), PATH), (2, seg(F, (44.0, sq[1][1])), road), (3, seg((44.0, sq[1][1]), sq[1]), road),
                 (4, seg(sq[0], sq[2]), PATH)] + square_ways(10, sq)))
    got = capture_solve(monkeypatch)
    run(F, 8, "loop", roads=True)
    hint, avoid = got[-1]["hint"], got[-1]["start_avoid"][0]
    assert avoid and hint is not None and not any(hint[k] for k in avoid)


def test_dumbbell_search_starts_from_a_first_route(offline, monkeypatch):
    """Two squares of trail, each with a diagonal, joined by a path: the dumbbell search gets a first route to
    start from."""
    a = square((44.0, -72.0))
    b = square((a[1][0], a[1][1] + 500 / (M_PER_DEG * np.cos(np.radians(44)))))
    offline(osm(square_ways(10, a) + square_ways(20, b)
                + [(1, seg(a[1], b[0]), PATH), (2, seg(a[0], a[2]), PATH), (3, seg(b[1], b[3]), PATH)]))
    got = capture_solve(monkeypatch)
    r = run(a[3], 8, "dumbbell")
    assert got[-1]["hint"] is not None and r.shape == "dumbbell"


def test_lane_gate_drives_are_closed():
    """Both private drives off Lane Gate Road by Moffatt Road are closed end to end."""
    closed = core.load_closures(sorted(core.CLOSURES_DIR.glob("*.json")))
    drives = json.load(open(core.CLOSURES_DIR / "lane_gate_drives_2026-11.json"))["closed_segments"]
    assert len(drives) == 31 and all(frozenset(s) in closed for s in drives)
    assert drives[3][1] == 261510810  # the Lane Gate / Moffatt junction


def test_quail_run_is_closed_and_lane_gate_heights_open():
    """Quail Run is gated off end to end; Lane Gate Heights, a shared drive to three houses, stays open."""
    closed = core.load_closures(sorted(core.CLOSURES_DIR.glob("*.json")))
    quail = json.load(open(core.CLOSURES_DIR / "quail_run_2026-12.json"))["closed_segments"]
    assert len(quail) == 11 and all(frozenset(s) in closed for s in quail)
    assert quail[0][0] == 261549766 and quail[-1][1] == 261549782
    assert not {261536563, 261536573} & {n for s in closed for n in s}  # Lane Gate Heights' ends


def test_disused_undercliff_branch_is_closed():
    """The disused branch is closed end to end; the Undercliff Trail it leaves and rejoins isn't."""
    closed = core.load_closures(sorted(core.CLOSURES_DIR.glob("*.json")))
    branch = json.load(open(core.CLOSURES_DIR / "undercliff_disused_branch_2026-11.json"))["closed_segments"]
    assert len(branch) == 43 and all(frozenset(s) in closed for s in branch)
    assert branch[0][0] == 1541706166 and branch[-1][1] == 1541706312  # its junctions with the Undercliff Trail


def test_constitution_island_rail_crossing_is_closed():
    """The fenced crossing from the Cold Spring station lot to Constitution Island is closed: the bridge over the
    tracks and the road beside them down to the island's first path junction."""
    closed = core.load_closures(sorted(core.CLOSURES_DIR.glob("*.json")))
    crossing = json.load(open(core.CLOSURES_DIR / "constitution_island_rail_crossing_2026-12.json"))["closed_segments"]
    assert len(crossing) == 2 and all(frozenset(s) in closed for s in crossing)
    assert crossing[0][0] == 4399903264 and crossing[-1][1] == 1888657977  # island path junction, station lot


def test_own_gap_table_is_used_and_named_unless_strava_is_asked_for(offline, monkeypatch, tmp_path, capsys):
    offline(osm([(1, PTS, PATH)]))
    go = lambda **k: run((44.0, -72.0), None, "out-and-back", time_h=1.0, gap=10.0, **k)
    strava = go()
    assert "GAP model" not in capsys.readouterr().out
    own = tmp_path / "gap_table.dat"
    own.write_text("-10 2\n0 2\n10 2\n")  # every mile counts as two
    monkeypatch.setattr(core, "USER_GAP_DIR", tmp_path)
    slow = go()
    assert f"GAP model: {own.resolve()} (grades -10% to +10%; beyond them" in capsys.readouterr().out
    assert slow.flat_mi() == pytest.approx(2 * slow.distance_mi) and 5.0 < slow.flat_mi() <= 6.0
    assert slow.distance_mi < strava.distance_mi
    assert go(gap_model="strava").distance_mi == strava.distance_mi
    assert "GAP model" not in capsys.readouterr().out
    monkeypatch.setattr(core, "USER_GAP_DIR", tmp_path / "none")
    assert go(gap_model=str(own)).distance_mi == slow.distance_mi
    assert "GAP model" in capsys.readouterr().out
    with pytest.raises(SystemExit) as err:
        cli.main(["--start", "44.0,-72.0", "--time", "1:00", "--gap", "10:00", "--gap-model", str(tmp_path / "none.dat")])
    assert err.value.code == 2 and "can't read the GAP table" in capsys.readouterr().err


def test_own_gap_tables_are_found_by_surface(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "USER_GAP_DIR", tmp_path)
    both, road, trail = (tmp_path / f"{n}gap_table.dat" for n in ("", "road_", "trail_"))
    assert core.gap_model_paths() == (core.GAP_TABLE, core.GAP_TABLE)
    road.touch()
    assert core.gap_model_paths() == (road, core.GAP_TABLE)
    both.touch()
    assert core.gap_model_paths() == (road, both)
    trail.touch()
    assert core.gap_model_paths() == (road, trail)
    assert core.gap_model_paths("strava") == (core.GAP_TABLE, core.GAP_TABLE)
    assert core.gap_model_paths(("strava", "x.dat")) == (core.GAP_TABLE, tmp_path.__class__("x.dat"))


@pytest.mark.parametrize("road_km, kw", [(2.0, dict(roads=True)), (0.3, dict())])  # a road run; a trailhead's road
def test_road_and_trail_each_cost_by_their_own_gap_table(offline, monkeypatch, tmp_path, capsys, road_km, kw):
    """Main Street north to the trailhead, the trail on from there; a trail mile counts as three road miles."""
    head = 44.0 + 1000 * road_km / M_PER_DEG
    offline(osm([(1, line(44.0, -72.0, road_km), {"highway": "residential", "name": "Main Street"}),
                 (2, line(head, -72.0, 3), PATH)]))
    (tmp_path / "road_gap_table.dat").write_text("-10 1\n10 1\n")
    (tmp_path / "trail_gap_table.dat").write_text("-10 3\n10 3\n")
    monkeypatch.setattr(core, "USER_GAP_DIR", tmp_path)
    r = run((44.0, -72.0), None, "out-and-back", time_h=1.0, gap=10.0, **kw)
    out = capsys.readouterr().out
    assert "GAP model on roads: " in out and "GAP model on trails: " in out
    on_road, step = r.lat[:-1] < head, np.diff(r.dist) / core.MI_TO_M
    away = np.abs(r.lat[:-1] - head) * M_PER_DEG > 60  # the flag changes within a map segment of the trailhead
    assert np.array_equal(r.street[:-1][away], on_road[away]) and on_road[away].any() and not on_road[away].all()
    street = r.street[:-1]
    assert r.flat_mi() == pytest.approx(step[street].sum() + 3 * step[~street].sum())
    piece = 3 * 2 * 500 / core.MI_TO_M  # another 500 m of trail, out and back: turnarounds are that far apart
    assert step[~street].sum() > 0.5 and 6.0 - piece < r.flat_mi() <= 6.0


# ---------------------------------------------------------------- starts by a park

def near(m_north, m_east=0.0):
    """A point this many meters north and east of (44, -72)."""
    return 44.0 + m_north / M_PER_DEG, -72.0 + m_east / (M_PER_DEG * np.cos(np.radians(44)))


def street_by_a_park():
    """A street 2 m south of (44, -72), mapped with nodes only at the block's ends, 96 m either side; a 120 m footway
    from 5 m north, joined to nothing; a park's 4 km trail network from 200 m north, which a road leads to."""
    west, east = near(-2, -96), near(-2, 96)
    park = square(near(200))
    street = lambda n: {"highway": "residential", "name": n}
    return osm([(1, [west, east], street("Elm Street")),
                (2, [west, (park[0][0], west[1]), park[0]], street("Park Road")),
                (3, [near(5 + 40 * i) for i in range(4)], {"highway": "footway"})] + square_ways(10, park))


def test_start_snaps_to_the_nearest_point_of_a_way_not_its_nearest_node():
    """Mid-block on a street mapped with nodes only at the block's ends: the start is put on the street by the
    click, the block split there."""
    edges, ids = core.build_graph(street_by_a_park(), True, None, [near(0)], snap_roads=(0,))
    at = {n: ll for e in edges for n, ll in ((e["u"], e["latlon"][0]), (e["v"], e["latlon"][-1]))}
    assert core._haversine(*near(0), *at[ids[0]]) < 3
    block = [e["length"] for e in edges if e["names"][0] == "Elm Street"]
    assert sorted(block) == pytest.approx([96, 96], abs=1)


def snapped_m(out):
    return [int(m) for m in re.findall(r"snapped (\d+) m", out)]


@pytest.mark.parametrize("kw", [dict(roads=True), dict()])
def test_start_on_a_street_by_a_park_stays_on_the_street(offline, capsys, kw):
    """A footway's end is nearer than the street's nodes but not its line, and a bigger trail network lies 200 m
    off. With roads allowed, or without (by the line, a street start), the route starts on the street at the click."""
    offline(street_by_a_park())
    r = run(near(0), 1.5, "out-and-back", **kw)
    out = capsys.readouterr().out
    assert "(Elm Street)" in out and snapped_m(out)[0] <= 10
    assert core._haversine(r.lat[0], r.lon[0], *near(0)) < 10


def test_street_or_trail_start_by_distance_to_the_line():
    data = street_by_a_park()
    assert api._nearer_street(data, near(0))  # street 2 m (its nodes 96 m), footway 5 m
    assert api._nearer_street(data, near(3))  # street 5 m, footway 2 m: near enough to both to start on the street
    assert not api._nearer_street(data, near(15, 1))  # on the footway, 17 m from the street


def test_trail_start_names_the_nearer_path_it_passed_over(offline, capsys):
    """On the footway, off the street: a trail start, put on the park's network 185 m north (the nearest with a mile
    of trail), and the log says which nearer path it passed over."""
    offline(street_by_a_park())
    with pytest.raises(vm.VertmaxxerError, match="Stopped"):  # only the snap matters here
        run(near(15, 1), 1.5, "out-and-back", stop=lambda: True)
    out = capsys.readouterr().out
    assert snapped_m(out) == [185] and "(Long Trail), in a trail network of 40 nodes" in out
    assert "footway 1 m away, in a network of 4 nodes" in out
    core.build_graph(street_by_a_park(), True, None, [near(-10)])  # 210 m from the park: a warning says why
    assert "1.00 mi of trail; footway 15 m away is in one with less" in capsys.readouterr().err


def test_road_time_cap_keeps_the_walk_from_a_street_start(offline):
    """With road time capped, a start on the street walks to the park's trails, as with a road distance cap."""
    offline(street_by_a_park())
    for start in (near(0), near(-2, -96)):  # mid-block, and at the block's end
        r = run(start, 1.5, "out-and-back", road_time_frac=0.2)
        assert core._haversine(r.lat[0], r.lon[0], *start) < 10 and r.distance_mi > 1


def trail(p, q, step_m):
    """Points from p to q about ``step_m`` apart."""
    n = max(1, round(float(core._haversine(*p, *q)) / step_m))
    return [(p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])) for f in np.linspace(0, 1, n + 1)]


def ring(sw, km, step_m):
    """A square loop ``km`` on a side from its SW corner, nodes about ``step_m`` apart."""
    c = square(sw, km)
    return [p for a, b in zip(c, c[1:] + c[:1]) for p in trail(a, b, step_m)[:-1]] + [c[0]]


def test_trail_start_stays_on_a_nearer_network_of_a_few_miles(offline, capsys):
    """A click on the footway of a 2.5 mi network mapped with nodes 100 m apart, 29 m from a street, and across it
    a bigger network (3.7 mi, nodes 10 m apart) 220 m off: a trail start, and it stays where it is."""
    data = osm([(1, ring(near(0, -500), 1.0, 100), {"highway": "footway"}),
                (2, ring(near(-1720, -750), 1.5, 10), {"highway": "footway", "name": "Overlook Path"}),
                (3, [near(-29, -300), near(-29, 300)], {"highway": "residential", "name": "Oak Street"})])
    assert not api._nearer_street(data, near(0))
    offline(data)
    with pytest.raises(vm.VertmaxxerError, match="Stopped"):  # only the snap matters here
        run(near(0), 3, "loop", stop=lambda: True)
    out = capsys.readouterr().out
    assert snapped_m(out) == [0] and "(footway), in a trail network of 40 nodes (2.49 mi)" in out
    assert "passed over" not in out


@pytest.mark.parametrize("step_m", [40, 2])  # the stub with fewer nodes than the network over a mile, or more
def test_trail_start_passes_over_a_nearer_stub_under_a_mile(capsys, step_m):
    """An 800 m dead-end path at the click, and a 2.5 mi loop 150 m north: the start goes on the loop."""
    data = osm([(1, trail(near(0), near(0, -800), step_m), {"highway": "path"}),
                (2, ring(near(150, -500), 1.0, 100), PATH)])
    core.build_graph(data, True, None, [near(0)])
    out = capsys.readouterr().out
    assert snapped_m(out) == [150] and "(Long Trail), in a trail network of 40 nodes" in out
    assert "passed over path 0 m away" in out and "under 1.00 mi of trail" in out


def test_with_no_mile_of_trail_in_reach_the_most_nodes_wins(capsys):
    """Within 500 m, a 0.5 km path at the click and a 0.8 km one (more nodes) 200 m north; a 2.5 mi loop lies
    700 m south, out of reach. The start goes on the path with the most nodes, as when no network was measured."""
    data = osm([(1, trail(near(0, -250), near(0, 250), 100), {"highway": "path"}),
                (2, trail(near(200, -400), near(200, 400), 10), {"highway": "path", "name": "Ridge Path"}),
                (3, ring(near(-1700, -500), 1.0, 100), PATH)])
    core.build_graph(data, True, None, [near(0)])
    out = capsys.readouterr().out
    assert snapped_m(out) == [200] and "(Ridge Path), in a trail network of 81 nodes" in out
    assert "the one with the most nodes within 500 m has 81 (0.50 mi), none with 1.00 mi of trail" in out


def test_trail_network_is_measured_as_the_search_will_use_it(capsys):
    """A 1 km piece of trail cut off by a 30 m gap in the mapping from 2 km more of it counts as 3 km of trail; a
    loop's unmarked sides don't count when marked_only leaves them out. Another 2.5 mi loop lies 300 m north,
    mapped with nodes 500 m apart."""
    other = (9, ring(near(300, -500), 1.0, 500), {"highway": "path", "name": "North Loop"})
    piece = osm([(1, trail(near(0, -500), near(0, 500), 100), PATH), (2, trail(near(0, 530), near(0, 2530), 10), PATH),
                 other])
    core.build_graph(piece, True, None, [near(0)])
    assert snapped_m(capsys.readouterr().out) == [0]
    c = square(near(0, -500))
    sides = zip(c[1:], c[2:] + c[:1])  # all but the south side, through the click
    marked = osm([(1, trail(c[0], c[1], 100), PATH), other]
                 + [(2 + k, trail(p, q, 100), dict(PATH, informal="yes")) for k, (p, q) in enumerate(sides)])
    core.build_graph(marked, True, None, [near(0)])
    assert snapped_m(capsys.readouterr().out) == [0]
    core.build_graph(marked, True, None, [near(0)], marked_only=True)
    out = capsys.readouterr().out
    assert snapped_m(out) == [300] and "(North Loop)" in out and "under 1.00 mi of trail" in out
