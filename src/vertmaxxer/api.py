"""Python API: find a route, or add summit side trips to one. The command-line tools are thin wrappers over these."""
import contextlib
import functools
import inspect
import io
import sys
import json
import math
import os
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from . import core
from .core import MI_TO_M, M_TO_FT, OptionError, VertmaxxerError


@dataclass
class Route:
    """A solved route. Arrays run along the track: ``z`` is elevation (m) as the search smoothed it (``smooth_m``),
    ``z_std`` smoothed over core.REPORT_SMOOTH_M as reported, ``z_raw`` unsmoothed."""
    lat: np.ndarray
    lon: np.ndarray
    z: np.ndarray
    z_raw: np.ndarray
    dist: np.ndarray  # m from the start
    legs: list  # [(way name, m), ...]
    shape: str
    details: str
    proven: bool  # the solver proved no better route exists
    end: tuple = None  # (lat, lon, label) for a traverse to a trailhead
    edges: list = field(default=None, repr=False)  # the network searched, for plotting
    anchors: list = field(default=None, repr=False)
    z_std: np.ndarray = None
    smooth_m: float = core.REPORT_SMOOTH_M
    street: np.ndarray = field(default=None, repr=False)  # per point: on a road
    gap_tables: tuple = field(default=None, repr=False)  # (road, trail) core.gap_tables (None: Strava's)

    @property
    def distance_mi(self):
        return float(self.dist[-1] / MI_TO_M)

    @property
    def gain_ft(self):
        """Gain from elevation smoothed over core.REPORT_SMOOTH_M (50 m), whatever smoothing the search used."""
        return float(np.sum(np.maximum(0, np.diff(self.z if self.z_std is None else self.z_std))) * M_TO_FT)

    @property
    def gain_raw_ft(self):
        return float(np.sum(np.maximum(0, np.diff(self.z_raw))) * M_TO_FT)

    def flat_mi(self, reverse=False):
        """Grade-adjusted (flat-equivalent) distance in this route's direction, or the reverse, by its GAP model."""
        ds = core._haversine(self.lat[:-1], self.lon[:-1], self.lat[1:], self.lon[1:])
        grade = 100 * np.diff(self.z) / np.maximum(ds, 1e-6)
        street = True if self.street is None else self.street[:-1]
        return float(np.sum(ds * core.surface_gap_factor(-grade if reverse else grade, street, self.gap_tables)) / MI_TO_M)

    @property
    def closed(self):
        return core._haversine(self.lat[0], self.lon[0], self.lat[-1], self.lon[-1]) < 1.0

    @property
    def distance_km(self):
        return float(self.dist[-1] / 1000)

    @property
    def gain_m(self):
        return self.gain_ft / M_TO_FT

    def write_gpx(self, path, name=None):
        core.write_gpx(path, vars(self), name or f"{self.shape} {self.distance_mi:.1f} mi")

    def plot(self, path, metric=False):
        """Map over the searched network, and elevation profile (needs matplotlib), in ft and mi or m and km."""
        core.plot(path, self.edges, vars(self), self.anchors, metric)


LOOP_SPURS_MIN_LOOP_FRAC = 0.75  # min_loop_frac's default for loop-spurs (0.25 for other shapes)
GAIN_TARGET_MAX_MI = 100.0  # the most grade-adjusted miles a gain-target search widens to


class _Short(Exception):
    """A gain-target step's most climbing (``score_m``) falls short of the target."""

    def __init__(self, score_m, proven, n_edges, all_twice_m):
        super().__init__(score_m)
        self.score_m, self.proven, self.n_edges, self.all_twice_m = score_m, proven, n_edges, all_twice_m


def _least_gap_for(args):
    """find_route for a gain target: search growing grade-adjusted budgets until the most climbing within one
    reaches the target, then find the least grade-adjusted distance that does within it."""
    target_ft = args["gain_target_ft"]
    if not (target_ft > 0 and math.isfinite(target_ft)):
        raise OptionError("gain_target_ft must be a positive number")
    if args["distance_mi"] is not None or args["time_h"] is not None:
        raise OptionError("give one of a gain target, a distance or a time")
    if args["minimize"]:
        raise OptionError("a gain target already finds the least distance; it can't be combined with minimize")
    target = target_ft / M_TO_FT
    flat_mi, last = max(1.5, target_ft / 800.0), None  # a first guess: 800 ft per grade-adjusted mile
    while True:
        print(f"Searching up to {core.show_d(flat_mi * MI_TO_M)} grade-adjusted for {core.show_z(target)} of climbing")
        try:
            return find_route(**dict(args, gain_target_ft=None, time_h=flat_mi / 60, gap=1.0, pace=None,
                                     _target_gain_m=target))
        except _Short as short:
            if args["stop"] and args["stop"]():
                raise VertmaxxerError(f"Stopped before any route reached {core.show_z(target)} of climbing") from None
            # The network stopped growing, the search proved its best, and the budget covers every edge twice: no
            # bigger budget can climb more.
            if short.proven and last == short.n_edges and flat_mi * MI_TO_M >= short.all_twice_m:
                raise VertmaxxerError(f"no route reaches {core.show_z(target)} of climbing: the most within reach "
                                      f"is {core.show_z(short.score_m)}") from None
            if flat_mi >= GAIN_TARGET_MAX_MI:
                raise VertmaxxerError(f"no route within {core.show_d(flat_mi * MI_TO_M)} grade-adjusted reaches "
                                      f"{core.show_z(target)} of climbing (the most found: "
                                      f"{core.show_z(short.score_m)})") from None
            grow = 2.0 if short.score_m <= 0 else min(2.0, max(1.25, 1.2 * target / short.score_m))
            if last == short.n_edges:  # nothing new in reach: enough budget to use all of it
                grow = max(grow, short.all_twice_m / MI_TO_M / flat_mi)
            print(f"  the most climbing found was {core.show_z(short.score_m)}; widening the search")
            flat_mi, last = min(GAIN_TARGET_MAX_MI, flat_mi * grow), short.n_edges


def _route(edges, m, start, end, proven, min_loop, min_loop_frac, heads=None, anchors=None, access=None,
           smooth_m=core.REPORT_SMOOTH_M, topology=None, gap_tables=None):
    """The solved route; with ``access`` (the real start, and the edges from it to the solver's start), that path is
    run out and back around it without counting toward the shape."""
    shape, details = core.classify(edges, m, start, end, min_loop, min_loop_frac)
    sides = sum(e["length"] for e, c in zip(edges, m) if c == 2 and e.get("sides"))
    if sides and topology and not core.TOPOLOGIES[topology]["reuse"]:  # its shape, with streets run both sides
        shape = topology
        details = (f"{core.show_d(sum(e['length'] * c for e, c in zip(edges, m)))}, "
                   f"with {core.show_d(sides)} of street run on both sides")
    if access and sum(edges[k]["length"] for k in access[1]) >= 16:
        m = np.array(m)
        for k in access[1]:
            m[k] += 2
        details += f"; plus {core.show_d(sum(edges[k]['length'] for k in access[1]))} access path each way"
        start = end = access[0]
    r = core.assemble(edges, m, start, end)
    return Route(lat=r["lat"], lon=r["lon"], z=r["z"], z_raw=r["z_raw"], dist=r["dist"], legs=r["legs"], shape=shape,
                 details=details, proven=bool(proven), end=(heads or {}).get(end), edges=edges, anchors=anchors,
                 z_std=r["z_std"], smooth_m=smooth_m, street=r["street"], gap_tables=gap_tables)


def _tree_sums(pred, val):
    """Per row of ``pred`` (shortest-path-tree predecessors, -9999 at roots), the sum of ``val(i, j)`` (an edge's
    value, vectorized) along the path to each node, by pointer doubling."""
    cols = np.broadcast_to(np.arange(pred.shape[1]), pred.shape)
    ok = pred >= 0
    anc = np.where(ok, pred, cols)
    acc = np.where(ok, val(np.where(ok, pred, 0), cols), 0.0)
    for _ in range(int(np.ceil(np.log2(max(pred.shape[1], 2)))) + 1):
        acc = acc + np.take_along_axis(acc, anc, 1)
        anc = np.take_along_axis(anc, anc, 1)
    return acc


def _repeat(edges, starts, budget, gap, min_m, anchors, smooth_m, gap_tables=None, stop=None):
    """Repeats: from a start, the way to a stretch at least ``min_m`` long, two or more laps up and down it, and
    back; the most climbing within ``budget`` (grade-adjusted m with ``gap``, else m). Each stretch is the cheapest
    way between its ends. Once ``stop()`` is true, the best found so far."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    cost = lambda e: sum(e["gap"]) if gap else 2 * e["length"]  # there and back
    nodes = sorted({n for e in edges for n in (e["u"], e["v"])}, key=str)
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    pick = {}  # the cheapest of parallel edges
    for k, e in enumerate(edges):
        key = frozenset((idx[e["u"]], idx[e["v"]]))
        if len(key) == 2 and (key not in pick or cost(e) < cost(edges[pick[key]])):
            pick[key] = k
    pairs = [(i, j, k) for key, k in pick.items() for i, j in (tuple(key), tuple(key)[::-1])]
    I, J, K = (np.array(x) for x in zip(*pairs))
    W = csr_matrix((np.maximum([cost(edges[k]) for k in K], 1e-9), (I, J)), shape=(n, n))
    order = np.argsort(I * n + J)
    keys = (I * n + J)[order]
    vals = {f: np.array([edges[k][f] for k in K])[order] for f in ("var", "length")}
    var = lambda i, j: vals["var"][np.searchsorted(keys, i * n + j)]
    length = lambda i, j: vals["length"][np.searchsorted(keys, i * n + j)]

    best = (-1.0,)
    for st in starts:
        s = idx[st]
        dA, pA = dijkstra(W, indices=[s], return_predecessors=True, limit=budget)
        vA = _tree_sums(pA, var)[0]
        cand = np.flatnonzero(np.isfinite(dA[0]))
        for chunk in np.array_split(cand, max(1, len(cand) // 256)):
            if stop and stop():
                break
            room = budget - dA[0, chunk]
            D, P = dijkstra(W, indices=chunk, return_predecessors=True, limit=room.max() / 2)
            V, L = _tree_sums(P, var), _tree_sums(P, length)
            ok = np.isfinite(D) & (D > 0) & (L >= min_m)
            laps = np.where(ok, np.floor(room[:, None] / np.where(ok, D, 1.0)), 0.0)
            ok &= laps >= 2
            if not ok.any():
                continue
            score = np.where(ok, laps * V + vA[chunk][:, None], -1.0)
            r, t = np.unravel_index(int(np.argmax(score)), score.shape)
            if score[r, t] > best[0]:
                best = (score[r, t], s, pA[0], chunk[r], P[r], t, int(laps[r, t]))
    if best[0] < 0 and stop and stop():
        raise VertmaxxerError(core.STOPPED)
    if best[0] < 0:
        raise VertmaxxerError(f"No stretch of at least {core.show_d(min_m)} fits two laps up and down within the "
                              "budget; lower the minimum repeat length or raise the budget")
    _, s, pA, b, pB, t, laps = best

    def path(pred, a, z):  # node indices from a to z
        out = [z]
        while out[-1] != a:
            out.append(pred[out[-1]])
        return out[::-1]

    way, lap = path(pA, s, b), path(pB, b, t)
    seq = way + (lap[1:] + lap[::-1][1:]) * laps + way[::-1][1:]
    walk = [(nodes[i], nodes[j], pick[frozenset((i, j))]) for i, j in zip(seq, seq[1:])]
    r = core.trace(edges, walk)
    lap_m = sum(edges[pick[frozenset(p)]]["length"] for p in zip(lap, lap[1:]))
    lap_up = sum(edges[pick[frozenset(p)]]["var"] for p in zip(lap, lap[1:]))
    way_m = sum(edges[pick[frozenset(p)]]["length"] for p in zip(way, way[1:]))
    details = f"{laps} laps up and down {core.show_d(lap_m)}, climbing {core.show_z(lap_up)} each"
    if way_m >= 16:
        details += f"; {core.show_d(way_m)} each way to it"
    return Route(lat=r["lat"], lon=r["lon"], z=r["z"], z_raw=r["z_raw"], dist=r["dist"], legs=r["legs"],
                 shape="repeat", details=details, proven=False, edges=edges, anchors=anchors, z_std=r["z_std"],
                 smooth_m=smooth_m, street=r["street"], gap_tables=gap_tables)


def _walk_to_trails(edges, start, max_m):
    """Ids of the road edges on the shortest walks from ``start`` to each trail network with at least
    MIN_TRAIL_NET of trail within ``max_m``: from a start in town, the ways to the trails."""
    T = nx.Graph()
    for e in edges:
        if not e["road"]:  # a loop with one junction is a self-loop: it counts toward its network's size
            T.add_edge(e["u"], e["v"], w=e["length"])
    networks = [c for c in nx.connected_components(T) if T.subgraph(c).size(weight="w") >= core.MIN_TRAIL_NET]
    G, by = nx.Graph(), {}
    for e in edges:
        if e["u"] != e["v"] and G.get_edge_data(e["u"], e["v"], {}).get("w", np.inf) > e["length"]:
            G.add_edge(e["u"], e["v"], w=e["length"])
            by[frozenset((e["u"], e["v"]))] = e
    if start not in G:
        return set()
    dist, path = nx.single_source_dijkstra(G, start, cutoff=max_m, weight="w")
    out = set()
    for net in networks:
        if start in net:
            continue
        near = min((n for n in net if n in dist), key=dist.get, default=None)
        if near is not None:
            out |= {id(by[frozenset(p)]) for p in zip(path[near], path[near][1:]) if by[frozenset(p)]["road"]}
    return out


STREET_TIE_M = 5.0  # a start this much nearer a trail than a street still starts on the street


def _nearer_street(osm, point, min_path_m=100.0):
    """Whether a street is nearer ``point`` than any trail, or at most STREET_TIE_M farther (a start in town, say,
    rather than at a trailhead), by distance to each way's line. Paths in networks shorter than ``min_path_m`` (a
    traffic island, a crosswalk stub) don't count as trails."""
    nodes = {el["id"]: (el["lat"], el["lon"]) for el in osm["elements"] if el["type"] == "node"}
    street, path_d = np.inf, {}  # path_d: per path way's first node, the least distance to such a way
    paths = nx.Graph()
    for w in osm["elements"]:
        tags = w.get("tags", {})
        if w["type"] != "way" or "highway" not in tags or not core._usable(tags, True, None) or core._not_a_start(tags):
            continue
        ids = [n for n in w["nodes"] if n in nodes]
        if not ids:
            continue
        ll = np.array([nodes[n] for n in ids + ids[-1:]])  # a one-node way is a zero-length segment
        d = float(core._to_segments(*point, ll[:-1], ll[1:])[0].min())
        if core._is_road(tags["highway"]):
            street = min(street, d)
        else:
            path_d[ids[0]] = min(path_d.get(ids[0], np.inf), d)
            for a, b in zip(ids, ids[1:]):
                paths.add_edge(a, b, w=float(core._haversine(*nodes[a], *nodes[b])))
    trail = min((path_d[n] for comp in nx.connected_components(paths)
                 if paths.subgraph(comp).size(weight="w") >= min_path_m for n in comp if n in path_d), default=np.inf)
    # Near both, start on the street: a trail start may move to a bigger trail network up to core.SNAP_M away.
    return street <= trail + STREET_TIE_M


TIME_LIMITS = {"figure-8": 600.0, "dumbbell": 600.0, "double-lollipop": 600.0}  # s; others 120: two loops are hard
ACCESS_MAX_M = 1609.344  # how far a loop-shaped route may walk out to its loop
TURN_PENALTY_FT = 30.0  # the default climb a turnaround must be worth
REPEAT_MIN_MI = 0.1  # shortest stretch a repeat route laps


def _collapse_parallel(edges, short_m=100.0):
    """Of ways joining the same two points, all shorter than ``short_m``, only the shortest: two footways side by
    side are one way, not a mini-loop (or out-and-back) to pick up a few feet."""
    pairs = {}
    for e in edges:
        pairs.setdefault(frozenset((e["u"], e["v"])), []).append(e)
    out = []
    for es in pairs.values():
        out += [min(es, key=lambda e: e["length"])] if max(e["length"] for e in es) < short_m else es
    return out


def _tidy(edges, keep, short_m=100.0):
    """The network without clutter that routes turning back anywhere would exploit: parallel short ways, and
    dead-end road stubs shorter than ``short_m`` (alleys, lot entrances; repeatedly, so a short street that ends in
    stubs goes too)."""
    edges = _collapse_parallel(edges, short_m)
    while True:
        deg = Counter(n for e in edges if e["u"] != e["v"] for n in (e["u"], e["v"]))
        stubs = {id(e) for e in edges if e["road"] and e["length"] < short_m
                 and any(deg[n] == 1 and n not in keep for n in (e["u"], e["v"]))}
        if not stubs:
            return edges
        edges = [e for e in edges if id(e) not in stubs]


def _graph(edges, avoid=(), road_weight=1.0):
    """Simple graph of ``edges`` clear of the nodes in ``avoid``, keeping the lightest of parallel edges, with road
    meters weighted ``road_weight`` times (to keep shortest paths off roads)."""
    G = nx.Graph()
    for k, e in enumerate(edges):
        w = e["length"] + (road_weight - 1) * e.get("road_len", 0.0)
        if e["u"] != e["v"] and e["u"] not in avoid and e["v"] not in avoid \
                and G.get_edge_data(e["u"], e["v"], {}).get("w", np.inf) > w:
            G.add_edge(e["u"], e["v"], w=w, k=k)
    return G


def _loops_through(edges, node, lo, hi, avoid=(), tries=30, road_weight=1.0):
    """Simple loops through ``node``, ``lo`` to ``hi`` m long and clear of the nodes in ``avoid``, as lists of indices
    into ``edges``, climbiest first: two node-disjoint shortest paths to each of up to ``tries`` turnarounds."""
    G = _graph(edges, avoid, road_weight)
    if node not in G:
        return []
    dist, path = nx.single_source_dijkstra(G, node, cutoff=hi / 2, weight="w")
    far = sorted((n for n in dist if dist[n] >= lo / 4), key=dist.get)
    found = []
    for X in far[:: max(1, len(far) // tries)]:
        p1 = path[X]
        H = nx.restricted_view(G, p1[1:-1], [(p1[0], p1[1])] if len(p1) == 2 else [])
        try:
            _, p2 = nx.single_source_dijkstra(H, node, X, cutoff=2 * hi, weight="w")
        except nx.NetworkXNoPath:
            continue
        ks = [G[u][v]["k"] for q in (p1, p2) for u, v in zip(q, q[1:])]
        if lo <= sum(edges[k]["length"] for k in ks) <= hi:
            found.append((sum(edges[k]["var"] for k in ks), ks))
    return [ks for _, ks in sorted(found, key=lambda f: -f[0])]


def _paths_to(edges, start, ends, lo, hi, avoid=(), tries=30, road_weight=1.0):
    """Simple paths from ``start`` to any of ``ends``, ``lo`` to ``hi`` m long and clear of the nodes in ``avoid``,
    as lists of indices into ``edges``: the shortest, and through each of up to ``tries`` waypoints, the shortest
    path there and on to an end, the second leg clear of the first."""
    G = _graph(edges, avoid, road_weight)
    ends = [t for t in ends if t in G and t != start]
    if start not in G or not ends:
        return []
    dist, path = nx.single_source_dijkstra(G, start, cutoff=hi, weight="w")
    back = nx.multi_source_dijkstra_path_length(G, ends, cutoff=hi, weight="w")
    via = sorted((n for n in dist if n in back and dist[n] + back[n] <= hi), key=lambda n: dist[n] + back[n])
    found = []
    for X in via[:: max(1, len(via) // tries)]:
        p1 = path[X]
        if any(t in p1[:-1] for t in ends):
            continue
        if X in ends:
            p2 = [X]
        else:
            H = nx.restricted_view(G, p1[:-1], [])
            try:
                _, p2 = nx.multi_source_dijkstra(H, ends, target=X, cutoff=hi, weight="w")
            except nx.NetworkXNoPath:
                continue
            p2 = p2[::-1]
        ks = [G[u][v]["k"] for q in (p1, p2) for u, v in zip(q, q[1:])]
        if lo <= sum(edges[k]["length"] for k in ks) <= hi:
            found.append(ks)
    return found


def _seed(edges, start, budget, shape, min_loop, min_loop_frac, max_road_frac=None, stems=16, min_length=0.0,
          minimize=False, avoid=frozenset(), ends=None):
    """A quick route to start the solver from, as a count per edge: for a loop, a loop through the start; for a
    dumbbell, that and a second loop out along a bridge; for a lollipop, the climbiest (with ``minimize``, the
    flattest) of a few loops at the ends of short stems; to ``ends``, the climbiest of a few paths there; within
    ``max_road_frac`` of road, if given, at least ``min_length`` long, and clear of the nodes in ``avoid``. None for
    other shapes, or if none fits. Dense networks can otherwise take the solver minutes just to find a first route."""
    rw = 1.0 if max_road_frac is None else 5.0  # keep off roads where they're capped
    out_and_back = shape["loops"] in (0, None) and shape["spurs"] != 0 and shape["start"] in ("stem", None)
    figure8 = shape["loops"] == 2 and not shape["reuse"]
    dumbbell = shape["loops"] == 2 and shape["reuse"] and shape["start"] == "loop"
    if not ends and not (out_and_back or figure8 or dumbbell) and (shape["loops"] != 1 or shape["spurs"] != 0
                                                       or shape["start"] not in ("loop", "stem")):
        return None

    def counts_of(loop, stem=()):
        c = np.zeros(len(edges), int)
        c[list(loop)] = 1
        c[list(stem)] = 2
        if max_road_frac is not None:
            road = sum(edges[k]["road_len"] * c[k] for k in np.flatnonzero(c))
            if road > max_road_frac * sum(edges[k]["length"] * c[k] for k in np.flatnonzero(c)):
                return None
        return c

    def best(cands):
        cands = [c for c in cands if c is not None]
        climb = lambda c: float(np.dot(c, [e["var"] for e in edges])) * (-1 if minimize else 1)
        return max(cands, key=climb, default=None)

    if ends:  # point to point (traverse or any): a simple path suits either
        return best(counts_of(ks) for ks in _paths_to(edges, start, ends, min_length, budget, avoid,
                                                      tries=200 if minimize else 30, road_weight=rw))
    if out_and_back:  # also a valid start for "any": the climbiest shortest path there and back
        if minimize:
            return None
        G = _graph(edges, avoid, road_weight=rw)
        if start not in G:
            return None
        _, path = nx.single_source_dijkstra(G, start, cutoff=budget / 2 * rw, weight="w")
        cands = []
        for X, q in path.items():
            ks = [G[u][v]["k"] for u, v in zip(q, q[1:])]
            if ks and 2 * sum(edges[k]["length"] for k in ks) <= budget:
                cands.append(counts_of((), ks))
        return best(cands)
    nodes_of = lambda ks: {n for k in ks for n in (edges[k]["u"], edges[k]["v"])}
    length = lambda ks: sum(edges[k]["length"] for k in ks)
    if dumbbell:  # a loop through the start, a bridge out from one of its points, a second loop at the bridge's end
        if min_loop_frac >= 0.5:  # two loops can't each be half of the route and a bridge
            return None
        G = _graph(edges, avoid, road_weight=rw)
        cands = []
        firsts = {frozenset(ks): ks for hi in (budget / 2, budget - min_loop)
                  for ks in _loops_through(edges, start, min_loop, hi, avoid, road_weight=rw, tries=20)[:3]}.values()
        for first in firsts:
            on, F = nodes_of(first), length(first)
            # Each loop at least min_loop_frac of the whole caps the whole at F / min_loop_frac.
            most = min(budget, F / min_loop_frac / 1.01) if min_loop_frac else budget
            for hub in list(on)[:: max(1, len(on) // 12)]:
                H = G.subgraph(n for n in G if n not in on or n == hub)
                most_d = (most - F - max(min_loop, F * min_loop_frac / (1 - min_loop_frac))) / 2
                if most_d <= 0:
                    break
                dist, path = nx.single_source_dijkstra(H, hub, cutoff=most_d, weight="w")
                for X in sorted((n for n in dist if dist[n] > 0), key=dist.get)[:: max(1, len(dist) // 8)]:
                    bridge = [G[u][v]["k"] for u, v in zip(path[X], path[X][1:])]
                    rest = F + 2 * length(bridge)
                    lo = max(min_loop, rest * min_loop_frac / (1 - min_loop_frac) * 1.01)
                    for second in _loops_through(edges, X, lo, most - rest, avoid=on | set(path[X][:-1]) | avoid,
                                                 road_weight=rw, tries=10)[:2]:
                        total = rest + length(second)
                        if min_length <= total and min(F, length(second)) >= min_loop_frac * total * 1.01:
                            cands.append(counts_of(first + second, bridge))
        return best(cands)
    if figure8:  # a loop through the start, and a second loop through one of its points, meeting only there
        cands = []
        for first in _loops_through(edges, start, min_loop, budget - min_loop, avoid, road_weight=rw, tries=20)[:6]:
            on = nodes_of(first)
            room = budget - length(first)
            for hub in list(on)[:: max(1, len(on) // 8)]:
                for second in _loops_through(edges, hub, min_loop, room, avoid=(on - {hub}) | avoid, road_weight=rw,
                                             tries=10)[:2]:
                    total = length(first) + length(second)
                    if min_length <= total and min(length(first), length(second)) >= min_loop_frac * total * 1.01:
                        cands.append(counts_of(first + second))
        return best(cands)
    if shape["start"] == "loop":
        lo = max(min_loop, min_length)
        return best(counts_of(ks) for ks in _loops_through(edges, start, lo, budget, avoid, road_weight=rw,
                                                          tries=200 if minimize else 30))
    G = _graph(edges, avoid, road_weight=rw)
    if start not in G:
        return None
    dist, path = nx.single_source_dijkstra(G, start, cutoff=budget / 4, weight="w")
    cands = []
    for X in sorted((n for n in dist if dist[n] > 0), key=dist.get)[:: max(1, len(dist) // stems)]:
        stem = [G[u][v]["k"] for u, v in zip(path[X], path[X][1:])]
        d = sum(edges[k]["length"] for k in stem)
        lo = max(min_loop, 2 * d * min_loop_frac / (1 - min_loop_frac) * 1.01, min_length - 2 * d)
        # A minimize seed must land in the narrow band from min_length to the budget: try many more turnarounds.
        loops = _loops_through(edges, X, lo, budget - 2 * d, avoid=set(path[X][:-1]) | avoid,
                               tries=80 if minimize else 10, road_weight=rw)
        for ks in (loops[-3:] if minimize else loops[:3]):
            cands.append(counts_of(ks, stem))
    return best(cands)


# Rough boxes (lat, lat, lon, lon) around where 3DEP has data: the lower 48, Alaska, Hawaii, Puerto Rico and the
# Virgin Islands, Guam. They take in some of Canada and Mexico too, where 3DEP may or may not have data.
US = [(24.3, 49.5, -125.0, -66.8), (51.0, 71.5, -180.0, -129.9), (18.8, 22.4, -160.3, -154.7),
      (17.6, 18.6, -67.4, -64.5), (13.2, 13.7, 144.6, 145.0)]


def _dem_for(points, dem):
    """``dem``, or with "auto", 3DEP for points in the US and AWS terrain tiles elsewhere."""
    if dem != "auto":
        return dem
    if all(any(a <= la <= b and c <= lo <= d for a, b, c, d in US) for la, lo in points):
        return "3dep"
    print("Outside the US: elevation from AWS terrain tiles (coarser than 3DEP in most places)")
    return "terrarium"


def _points(p, dem="3dep"):
    """One (lat, lon), or "lat,lon", or a list of them, as a list of checked (lat, lon)."""
    if isinstance(p, str):
        p = p.split(",")
    elif isinstance(p, (list, tuple)) and p and all(isinstance(q, str) for q in p) and "," in p[0]:
        p = [q.split(",") for q in p]
    try:
        pts = [tuple(map(float, p))] if np.ndim(p) == 1 else [tuple(map(float, q)) for q in p]
    except (TypeError, ValueError):
        raise OptionError(f"{p!r} isn't a (lat, lon) point or a list of them")
    for la, lo in pts:
        if not (math.isfinite(la) and math.isfinite(lo) and -90 <= la <= 90 and -180 <= lo <= 180):
            raise OptionError(f"{la}, {lo} isn't a latitude, longitude")
        in_us = lambda la, lo: any(a <= la <= b and c <= lo <= d for a, b, c, d in US)
        if not in_us(la, lo) and in_us(lo, la):
            raise OptionError(f"{la}, {lo} is far from anywhere; did you swap latitude and longitude?")
        if dem == "3dep" and not in_us(la, lo):
            raise OptionError(f"{la}, {lo} is outside the US, where 3DEP elevation is available: check the order "
                              "(latitude first), or use the terrarium elevation source (--dem terrarium)")
    return pts


def _gap_tables(model, announce):
    """The (road, trail) GAP tables for ``model`` (see core.gap_model_paths); with ``announce``, tables other than
    Strava's are named in the output."""
    paths = core.gap_model_paths(model)
    tables = tuple(core.gap_table(p) for p in paths)
    if announce and set(paths) != {core.GAP_TABLE}:
        print(core.gap_note(paths))
    return tables


def _quietly(f):
    """Run ``f`` with its progress output discarded when called with ``quiet=True``."""
    @functools.wraps(f)
    def g(*a, quiet=False, **k):
        if not quiet:
            return f(*a, **k)
        with contextlib.redirect_stdout(io.StringIO()):
            return f(*a, **k)
    sig = inspect.signature(f)
    g.__signature__ = sig.replace(parameters=[*sig.parameters.values(),
                                              inspect.Parameter("quiet", inspect.Parameter.KEYWORD_ONLY, default=False)])
    return g


@_quietly
def find_route(start, distance_mi=None, topology="lollipop", *, time_h=None, pace=None, gap=None, end=None,
               end_trailheads=False, min_end_dist_mi=1.0, max_road_fraction=0.1, trailhead_roads_m=400.0, roads=False, roads_only=False, paved_only=False,
               road_time_frac=None, ways=None, closures=(), any_end=False, minimize=False, min_loop_mi=1.0,
               min_loop_frac=None, max_sac=None, dem="auto", smooth_m=50.0, seg_max_m=None, time_limit_s=None,
               workers=8, verbose=False, marked_only=False, primary_roads=False, turn_penalty_ft=TURN_PENALTY_FT,
               on_route=None, gain_target_ft=None, both_sides=False, repeat_min_mi=REPEAT_MIN_MI, gap_model=None,
               stop=None, _target_gain_m=None):
    """The route with the most climbing (or with ``minimize``, the least) from ``start``.

    ``start`` is (lat, lon), or a list of them to let the solver pick. ``distance_mi`` is the most the route may
    run; or give ``time_h`` with ``pace`` (minutes per mile, which just sets the distance) or ``gap`` (grade-adjusted
    minutes per mile: each stretch then costs its GAP-equivalent flat distance; a stretch run once counts the
    average of its two directions). ``gap_model`` is "strava" or a table file (``core.gap_table``), or a pair of them
    for roads and trails; by default the runner's own tables in ``core.USER_GAP_DIR``, else Strava's. ``topology`` is one of ``core.TOPOLOGIES``; ``traverse`` needs ``end`` (a point
    or list) or ``end_trailheads``. Roads: by default up to ``max_road_fraction`` of the distance, besides road crossings and
    the roads within ``trailhead_roads_m`` of the start; ``roads`` allows any amount; ``roads_only`` uses streets
    alone. ``ways`` is a dict (or JSON path) of OSM way ids, {"include": [...], "exclude": [...]}: included ways
    are used whatever their tags (e.g. a sidewalk), excluded ones never. ``closures`` are JSON files (a path or a
    list) of closed segments, besides the bundled ones. ``max_sac`` (1-6) skips harder trails, and
    ``marked_only`` herd paths and other informal or unmarked ways. Primary roads are only crossed unless
    ``primary_roads`` (trunk roads always). ``quiet`` silences progress output.

    ``both_sides`` lets streets be run twice, once on each side, in shapes that otherwise retrace nothing (loop,
    figure-8, traverse), but never turning back on them: True for every street, or a list of street names or route
    numbers (e.g. ["Main Street", "NY 9D"]). Shapes with retraced stems already allow it.

    With ``gain_target_ft`` instead of a distance or time, the route climbing at least that much with the least
    grade-adjusted distance: a search over growing grade-adjusted budgets. ``seg_max_m`` defaults to 100 for it (500
    otherwise).

    ``topology="repeat"``: laps up and down one stretch at least ``repeat_min_mi`` long, the way to it run out and
    back; found by enumeration, not the solver (``seg_max_m`` defaults to 50 for it, so laps may end mid-trail).

    ``on_route(edges, m, gain_m, bound_m, elapsed_s, start, final=False)``, if given, is called with each better
    route the search finds (``m`` counts the runs of each of ``edges``), and the final one: e.g. a ``live.LiveMap``.
    ``bound_m`` bounds the score, the gain less the turnaround costs, which a callback taking a ``score_m``
    keyword is given too.

    ``stop``, a callable (e.g. a ``threading.Event``'s ``is_set``), ends the search early once it returns True: the
    best route found so far is returned (unproven, if cut short), or VertmaxxerError raised if there is none yet. It is
    checked about every half second while solving and between steps, but not during downloads.

    Raises OptionError (a ValueError) for invalid options, and VertmaxxerError if no route fits or a data source
    fails.
    """
    if gain_target_ft is not None:
        _gap_tables(gap_model, True)
        return _least_gap_for(dict(locals()))
    tables = _gap_tables(gap_model, gap is not None and _target_gain_m is None)
    if min_loop_frac is None:  # a spurred loop is mostly loop, its side trips short
        min_loop_frac = LOOP_SPURS_MIN_LOOP_FRAC if topology == "loop-spurs" else 0.25
    if seg_max_m is None:  # turnaround spacing: finer for a gain target, where it's distance wasted
        seg_max_m = 50.0 if topology == "repeat" else 100.0 if _target_gain_m is not None else 500.0
    if topology == "repeat" and (minimize or _target_gain_m is not None):
        raise OptionError("repeat routes take a distance or a time, not minimize or a gain target")
    if not (repeat_min_mi >= 0 and math.isfinite(repeat_min_mi)):
        raise OptionError("repeat_min_mi must be 0 or more")
    if time_limit_s is None:
        time_limit_s = TIME_LIMITS.get(topology, 120.0)
    for name, x in dict(distance_mi=distance_mi, time_h=time_h, pace=pace, gap=gap, time_limit_s=time_limit_s,
                        seg_max_m=seg_max_m, workers=workers).items():
        if x is not None and not (x > 0 and math.isfinite(x)):
            raise OptionError(f"{name} must be a positive number")
    for name, x, hi in (("max_road_fraction", max_road_fraction, 1), ("min_loop_frac", min_loop_frac, 0.99),
                        ("min_loop_mi", min_loop_mi, np.inf), ("trailhead_roads_m", trailhead_roads_m, np.inf),
                        ("turn_penalty_ft", turn_penalty_ft, np.inf)):
        if not 0 <= x <= hi:
            raise OptionError(f"{name} must be 0 or more" if hi == np.inf else f"{name} must be between 0 and {hi}")
    budget_flat = None  # grade-adjusted (flat-equivalent) m, with a time at a GAP
    if time_h is not None:
        if distance_mi is not None:
            raise OptionError("give a distance or a time, not both")
        if (pace is None) == (gap is None):
            raise OptionError("with a time, give one of pace or gap (minutes per mile)")
        if pace is not None:
            distance_mi = time_h * 60 / pace
        else:
            budget_flat = time_h * 60 / gap * MI_TO_M
            g = np.linspace(0, 50, 501)
            distance_mi = budget_flat / MI_TO_M / min(np.min((core.gap_factor(g, t) + core.gap_factor(-g, t)) / 2)
                                                      for t in tables)
    elif distance_mi is None:
        raise OptionError("give distance_mi, or time_h with pace or gap")
    if topology not in core.TOPOLOGIES:
        raise OptionError(f"unknown topology {topology!r}; one of {', '.join(core.TOPOLOGIES)}")
    shape = core.TOPOLOGIES[topology]
    starts_ll = _points(start, dem)
    ends_ll = _points(end, dem) if end is not None else []
    dem = _dem_for(starts_ll + ends_ll, dem)
    if any(core._haversine(*p, *q) < 200 for p in ends_ll for q in starts_ll):
        raise OptionError("the end is at the start: for a route back to the start, use a loop or another closed shape")
    if shape["loops"] and distance_mi < min_loop_mi:
        raise OptionError(f"a {topology} needs loops of at least {core.show_d(min_loop_mi * MI_TO_M)} (min_loop_mi), "
                          f"more than the {core.show_d(distance_mi * MI_TO_M)} allowed")
    p2p = bool(ends_ll) or end_trailheads
    if ends_ll and end_trailheads:
        raise OptionError("give either end or end_trailheads")
    if p2p and topology not in ("traverse", "any"):
        raise OptionError(f"{topology} routes return to the start; use traverse or any for point-to-point")
    if topology == "traverse" and not p2p:
        raise OptionError("traverse needs end or end_trailheads")
    if roads_only and end_trailheads:
        raise OptionError("end_trailheads finds trail ends; with roads_only give end")
    if isinstance(closures, (str, os.PathLike)):
        closures = [closures]
    for f in list(closures) + ([ways] if isinstance(ways, (str, os.PathLike)) else []):
        if not os.path.isfile(f):
            raise OptionError(f"no such file: {f}")
    if isinstance(ways, (str, os.PathLike)):
        try:
            ways = json.load(open(ways))
        except ValueError as err:
            raise OptionError(f"{ways} isn't valid JSON: {err}")
    ways = ways or {}
    if not isinstance(ways, dict):
        raise OptionError('ways must be {"include": [OSM way ids], "exclude": [...]}')
    for f in closures:
        try:
            core.load_closures([f])
        except (ValueError, KeyError, TypeError) as err:
            raise OptionError(f'{f} isn\'t a closures file ({{"closed_segments": [[node, node], ...]}}): {err!r}')
    include, exclude = set(ways.get("include", ())), set(ways.get("exclude", ()))
    if isinstance(both_sides, str):
        both_sides = [both_sides]
    if not isinstance(both_sides, bool) and not (isinstance(both_sides, (list, tuple, set))
                                                 and all(isinstance(x, str) for x in both_sides)):
        raise OptionError("both_sides must be True, False or a list of street names")

    budget = distance_mi * MI_TO_M
    anchors = starts_ll + ends_ll
    max_sac = None if max_sac is None else max_sac - 1
    any_roads = roads or roads_only or road_time_frac is not None
    closed = core.load_closures(sorted(core.CLOSURES_DIR.glob("*.json")) + list(closures))
    heads = {}
    if end_trailheads:  # the route may end anywhere within the full budget of the start
        osm = core.fetch_osm(starts_ll, budget, True, include)
        heads = core.road_trailheads(osm, starts_ll, budget, roads, max_sac, closed)
        heads = {n: h for n, h in heads.items()
                 if min(core._haversine(h[0], h[1], la, lo) for la, lo in starts_ll) >= min_end_dist_mi * MI_TO_M
                 and (any_end or (h[2].split(" at ")[-1] not in core.EXCLUDED_END_ROADS
                                  and all(core._haversine(h[0], h[1], la, lo) > r for la, lo, r in core.EXCLUDED_ENDS)))}
        print(f"{len(heads)} trailheads at least {core.show_d(min_end_dist_mi * MI_TO_M)} from the start")
        if not heads:
            raise VertmaxxerError(f"No trailhead within reach is at least {min_end_dist_mi:g} mi from the start; "
                                  "lower --min-end-dist or raise the distance")
    else:
        osm = core.fetch_osm(anchors, budget / 2, True, include)
    if exclude:
        osm = dict(osm, elements=[el for el in osm["elements"] if not (el["type"] == "way" and el["id"] in exclude)])
    # A start goes on the nearest street or trail with ``roads``, on a street with ``roads_only``. Where roads are
    # capped (by distance or time), it starts on a street if one is nearer than any trail (a start in town); the
    # walk from it to the trails is a road walk.
    anywhere = list(range(len(anchors))) if roads and not roads_only and road_time_frac is None else []
    street = (list(range(len(anchors))) if roads_only else [] if anywhere
              else [k for k, p in enumerate(anchors) if _nearer_street(osm, p)])
    missing = include - {el["id"] for el in osm["elements"] if el["type"] == "way"}
    if missing:
        print(f"Warning: {len(missing)} included ways aren't in OpenStreetMap: {', '.join(map(str, sorted(missing)))}",
              file=sys.stderr)
    edges, anchor_ids = core.build_graph(osm, True, max_sac, anchors, extra_ids=heads, closed=closed, snap_roads=street,
                                         snap_any=anywhere, include=include, marked_only=marked_only)
    if primary_roads:
        edges = [dict(e, major=False) if e.get("highway") in ("primary", "primary_link") else e for e in edges]
    blocked = any(e.get("highway") in ("primary", "primary_link") and e.get("major") for e in edges)
    if both_sides:
        streets = None if both_sides is True else {x.casefold() for x in both_sides}

        def called(e):  # a street's name and route numbers
            return {e["names"][0].casefold()} | {r.strip().casefold() for r in (e.get("ref") or "").split(";")}

        edges = [dict(e, sides=True) if e["road"] and (streets is None or called(e) & streets) else e for e in edges]
        found = set().union(*(called(e) for e in edges if e.get("sides")))
        for x in both_sides if streets else ():
            if x.casefold() not in found:
                print(f"Warning: no street or route {x!r} nearby to run on both sides", file=sys.stderr)
    # Highways only where they meet other roads; driveways (private) never.
    edges = [e for e in edges if e.get("service") != "driveway" or e.get("way") in include]
    if any_roads:
        edges = [e for e in edges if not e.get("major")]
    else:  # trails, and road walks between them; crossings and the start's own roads are free
        free = {id(e) for e in core.road_connectors(edges, core.CROSSING_M) if e["road"]}
        free |= core.trailhead_roads(edges, anchor_ids[: len(starts_ll)], trailhead_roads_m)
        minor = [e for e in edges if not e.get("major")]
        walks = {id(e) for e in core.road_connectors(minor, max_road_fraction * budget)}
        walks |= core.trailhead_roads(edges, [anchor_ids[k] for k in street], max_road_fraction * budget)
        free |= core.trailhead_roads(edges, anchor_ids[len(starts_ll):], trailhead_roads_m)  # an end's lot, too
        for k in street:  # from a start in town, the walk to the nearest trails (it still counts as distance)
            free |= _walk_to_trails(minor, anchor_ids[k], budget / 2)
        edges = [dict(e, roadpt=np.zeros_like(e["roadpt"]), streetpt=e["roadpt"]) if id(e) in free else e
                 for e in edges if id(e) in free | walks]
    if paved_only:
        edges = [e for e in edges if not (e["road"] and e.get("surface") in core.UNPAVED)]
    if roads_only:
        edges = core.road_network(edges, include)
    if road_time_frac is not None:  # roads between trails, and the walk from a start in town (free, as above)
        walk = set().union(*(_walk_to_trails(edges, anchor_ids[k], budget / 2) for k in street))
        keep = walk | {id(e) for e in core.road_connectors(
            edges, road_time_frac * budget / min(core.ROAD_GAP_MIN, tables[0][1].min()))}
        edges = [dict(e, roadpt=np.zeros_like(e["roadpt"]), streetpt=e["roadpt"]) if id(e) in walk else e
                 for e in edges if id(e) in keep]
    starts = anchor_ids[: len(starts_ll)]
    ends = list(heads) if end_trailheads else anchor_ids[len(starts_ll) :] or None
    # Routes that turn around mid-trail may run any edge partway; it's split at seg_max_m below.
    edges = core.contract(core.prune(edges, budget, starts, ends, partial=shape["spurs"] != 0),
                          set(anchor_ids) | set(heads))
    if stop and stop():  # before the elevation download, which can be long
        raise VertmaxxerError(core.STOPPED)
    core.add_elevation(edges, smooth_m, dem)
    edges = core.prune(core.subdivide(edges, None if shape["spurs"] == 0 else seg_max_m, tables), budget, starts, ends)
    if budget_flat is not None:
        for e in edges:
            e["cost"] = sum(e["gap"]) / 2
    if topology == "repeat":  # short stubs and side-by-side ways are fine here: laps are at least repeat_min_mi
        return _repeat(edges, starts, budget_flat or budget, budget_flat is not None, repeat_min_mi * MI_TO_M,
                       anchors, smooth_m, tables, stop)
    if shape["spurs"] != 0:
        edges = _tidy(edges, set(starts) | set(ends or ()))

    # A start off any loop (a trailhead up an approach trail, a street stub) starts loop shapes at the nearest loop,
    # the path there run out and back on top of the route and charged to the budget.
    access, costs, access_road, access_gain, access_edges = {}, None, None, None, None
    if shape["start"] == "loop":
        for st in starts:
            spur, at = core.access_spur(edges, st, ACCESS_MAX_M, roads=roads_only, min_m=min_loop_mi * MI_TO_M)
            cost = sum(sum(edges[k]["gap"]) if budget_flat else 2 * edges[k]["length"] for k in spur)
            if at not in access or cost < access[at][2]:
                access[at] = (st, spur, cost)
        starts, costs = list(access), [c for _, _, c in access.values()]
        access_road = [2 * sum(edges[k]["road_len"] for k in spur) for _, spur, _ in access.values()]
        access_gain = [sum(edges[k]["var"] for k in spur) for _, spur, _ in access.values()]
        access_edges = [spur for _, spur, _ in access.values()]  # run out and back on top: not by the route too
    # The access path's nodes, but for the one it reaches the route at, are off limits to the first route too.
    off = set()
    if access_edges:
        off = {n for k in access_edges[0] for n in (edges[k]["u"], edges[k]["v"])} - {starts[0]}
    hint, room = None, budget - (costs[0] if costs else 0.0)
    floor = 0.98 * (budget_flat or budget) if minimize else 0.0  # in the budget's units, as cost is
    for _ in range(8):
        hint = _seed(edges, starts[0], room, shape, min_loop_mi * MI_TO_M, min_loop_frac,
                     None if any_roads else max_road_fraction, min_length=floor, minimize=minimize, avoid=off,
                     ends=ends)
        if hint is None or budget_flat is None:
            break
        # The seed measures distance: at a grade-adjusted budget, shorten it until its grade-adjusted cost fits.
        cost = float(np.dot(hint, [e["cost"] for e in edges])) + (costs[0] if costs else 0.0)
        if cost <= budget_flat:
            if cost < floor:  # under a grade-adjusted floor: minimize from a first solve instead
                hint = None
            break
        hint, room = None, room * 0.97 * budget_flat / cost
    common = dict(min_loop_frac=min_loop_frac, road_time_frac=road_time_frac,
                  max_road_frac=None if any_roads else max_road_fraction,
                  turn_penalty=turn_penalty_ft / core.M_TO_FT if shape["spurs"] != 0 else 0.0, start_cost=costs,
                  start_road=access_road, start_gain=access_gain, start_avoid=access_edges)
    budget_m = budget_flat or budget
    if _target_gain_m is not None:  # one step of a gain-target search (_least_gap_for)
        info, proven0, first = {}, False, min(60.0, time_limit_s / 3)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                m0, s0, t0, proven0 = core.solve(
                    edges, starts, ends, budget_m, shape, min_loop_mi * MI_TO_M, first, workers, False, info=info,
                    hint=_seed(edges, starts[0], 0.7 * budget_m - (costs[0] if costs else 0.0), shape,
                               min_loop_mi * MI_TO_M, min_loop_frac, common["max_road_frac"], avoid=off, ends=ends),
                    stop=stop, **common)
        except VertmaxxerError:
            pass
        if info.get("gain", 0.0) < _target_gain_m:
            raise _Short(info.get("gain", 0.0), proven0, len(edges), 2 * sum(e.get("cost", e["length"]) for e in edges))
        print(f"The most climbing within this budget is at least {core.show_z(info['gain'])}; "
              f"finding the least grade-adjusted distance for {core.show_z(_target_gain_m)}")
        try:
            m, s, t, proven = core.solve(edges, starts, ends, budget_m, shape, min_loop_mi * MI_TO_M, time_limit_s,
                                         workers, verbose, hint=m0, min_gain=_target_gain_m, **common, on_route=on_route,
                                         stall=max(120.0, time_limit_s / 3) if time_limit_s > 240 else None, stop=stop)
        except VertmaxxerError:
            if not (stop and stop()):
                raise
            m, s, t, proven = m0, s0, t0, False  # stopped before finding again the route that reached the target
        return _route(edges, m, s, t, proven, min_loop_mi * MI_TO_M, min_loop_frac, heads, anchors, access.get(s),
                      smooth_m, topology, tables)
    found = None  # a route from a first solve, should a stop cut the next one short
    if minimize and hint is None:
        # A route long enough to minimize from is hard to find directly: the length has to land in a narrow band.
        # The hilliest route tends to fill the budget, so find one first and minimize from it, its length (if
        # under 98% of the budget) as the floor.
        print("Finding a long route to start from...")
        first = min(60.0, time_limit_s / 3)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                m0, s0, t0, _ = core.solve(edges, starts, ends, budget_m, shape, min_loop_mi * MI_TO_M, first, workers,
                                           False, hint=_seed(edges, starts[0], budget - (costs[0] if costs else 0.0),
                                                             shape, min_loop_mi * MI_TO_M, min_loop_frac,
                                                             common["max_road_frac"], avoid=off, ends=ends),
                                           stop=stop, **common)
            found = m0, s0, t0
            length = (sum(e.get("cost", e["length"]) * c for e, c in zip(edges, m0))  # grade-adjusted at a GAP
                      + (costs[starts.index(s0)] if costs else 0.0))
            if length < floor:
                floor = length
                what = " grade-adjusted" if budget_flat else ""
                print(f"Minimizing over routes of at least {core.show_d(length)}{what}: the longest found quickly fell "
                      "short of 98% of the distance")
            hint, time_limit_s = m0, max(time_limit_s - first, 10.0)
        except VertmaxxerError:
            pass
    try:
        m, s, t, proven = core.solve(edges, starts, ends, budget_m, shape, min_loop_mi * MI_TO_M, time_limit_s, workers,
                                     verbose, minimize=minimize, min_length=floor, hint=hint, **common,
                                     stall=max(120.0, time_limit_s / 3) if time_limit_s > 240 else None,
                                     on_route=on_route, stop=stop)
    except VertmaxxerError as err:
        if found and stop and stop():
            m, s, t, proven = *found, False
        elif roads_only and blocked and not primary_roads:
            raise VertmaxxerError(f"{err}. Primary roads near the start (often a town's main street) can only be "
                                  "crossed, which may cut the streets apart: allow running along them with "
                                  "--primary-roads") from None
        else:
            raise
    return _route(edges, m, s, t, proven, min_loop_mi * MI_TO_M, min_loop_frac, heads, anchors, access.get(s), smooth_m,
                  topology, tables)


# ---------------------------------------------------------------- spurify

@dataclass
class SideTrip:
    leaves_at_mi: float  # where it leaves the original route
    length_mi: float  # out and back
    gain_ft: float
    summits: list


@dataclass
class Spurred:
    route: Route
    base_gain_ft: float
    base_distance_mi: float
    side_trips: list


def read_gpx(path):
    """Track points of a GPX file (or its route points, if it has no track), as an (n, 2) array of lat, lon."""
    try:
        root = ET.parse(path).getroot()
    except FileNotFoundError:
        raise VertmaxxerError(f"No such file: {path}")
    except (ET.ParseError, UnicodeDecodeError, IsADirectoryError) as err:
        raise VertmaxxerError(f"{path} isn't a GPX file: {err}")
    pts = {tag: [(float(e.get("lat")), float(e.get("lon"))) for e in root.iter() if e.tag.split("}")[-1] == tag
                 and e.get("lat") is not None and e.get("lon") is not None] for tag in ("trkpt", "rtept")}
    return np.array(pts["trkpt"] or pts["rtept"], float).reshape(-1, 2)


def _along(pts):
    return np.r_[0, np.cumsum(core._haversine(pts[:-1, 0], pts[:-1, 1], pts[1:, 0], pts[1:, 1]))]


def _match(edges, pts, tol, start, end):
    """Times the track runs each edge: the junctions it passes within ``tol`` (m), in order, from ``start`` to
    ``end``, each pair joined by whichever of the few shortest trails between them best matches the track's length
    there (so the long way round a loop isn't swapped for the short one); the result is one continuous walk."""
    lat0 = np.radians(pts[:, 0].mean())
    G = nx.MultiGraph()
    xy = {}
    for k, e in enumerate(edges):
        G.add_edge(e["u"], e["v"], key=k, w=e["length"])
        for n, i in ((e["u"], 0), (e["v"], -1)):
            xy[n] = (e["lon"][i] * 111320 * np.cos(lat0), e["lat"][i] * 110540)
    nodes = list(xy)
    nxy = np.array([xy[n] for n in nodes])
    d = _along(pts)
    s = np.arange(0, d[-1], 5.0)
    trk = np.c_[np.interp(s, d, pts[:, 1]) * 111320 * np.cos(lat0), np.interp(s, d, pts[:, 0]) * 110540]
    seq, at = [start], [0.0]
    for p, si in zip(trk, s):
        dd = np.hypot(*(nxy - p).T)
        i = int(dd.argmin())
        if dd[i] <= tol and seq[-1] != nodes[i]:
            seq.append(nodes[i])
            at.append(si)
    if seq[-1] != end:
        seq.append(end)
        at.append(d[-1])
    H = nx.Graph()  # shortest parallel edge only
    for u, v, w in G.edges(data="w"):
        if u != v and (not H.has_edge(u, v) or H[u][v]["w"] > w):
            H.add_edge(u, v, w=w)
    counts = np.zeros(len(edges), int)
    for a, b, ds in zip(seq, seq[1:], np.diff(at)):
        paths = [q for _, q in zip(range(4), nx.shortest_simple_paths(H, a, b, weight="w"))]
        path = min(paths, key=lambda q: abs(nx.path_weight(H, q, "w") - ds))
        for u, v in zip(path, path[1:]):
            counts[min(G[u][v], key=lambda k: G[u][v][k]["w"])] += 1
    if (counts > 2).any():
        print(f"Warning: the route runs {(counts > 2).sum()} trail sections more than twice; counted as twice.",
              file=sys.stderr)
    return np.minimum(counts, 2)


def _turnaround(pts, tol_m=30.0):
    """The index of an out-and-back track's turnaround (its farthest point along, halfway), or None if the track's
    second half doesn't retrace its first."""
    d = _along(pts)
    if d[-1] == 0:
        return None
    at = lambda f: (np.interp(f * d[-1], d, pts[:, 0]), np.interp(f * d[-1], d, pts[:, 1]))  # the point f of the way
    fs = np.arange(0.05, 0.46, 0.05)
    if np.mean([core._haversine(*at(f), *at(1 - f)) < tol_m for f in fs]) < 0.9:
        return None
    return int(np.argmin(np.abs(d - d[-1] / 2)))


def _runs_backward(route, pts):
    """Whether a closed ``route`` goes round the other way from the track ``pts``: where it passes the track's
    quarter-way point, as a share of its length, is nearer 3/4 than 1/4."""
    q = pts[np.searchsorted(_along(pts), _along(pts)[-1] / 4)]
    i = int(np.argmin(core._haversine(*q, route.lat, route.lon)))
    f = route.dist[i] / route.dist[-1]
    return abs(f - 0.75) < abs(f - 0.25)


def _reversed_route(r):
    rev = lambda x: np.asarray(x)[::-1]
    return Route(lat=rev(r.lat), lon=rev(r.lon), z=rev(r.z), z_raw=rev(r.z_raw), dist=r.dist[-1] - rev(r.dist),
                 legs=r.legs[::-1], shape=r.shape, details=r.details, proven=r.proven, end=r.end, edges=r.edges,
                 anchors=r.anchors, z_std=None if r.z_std is None else rev(r.z_std), smooth_m=r.smooth_m,
                 street=None if r.street is None else rev(r.street), gap_tables=r.gap_tables)


@_quietly
def spurify(track, extra_mi=None, budget_mi=None, *, time_limit_s=60.0, workers=8, match_m=15.0, summit_m=60.0,
            dem="auto", stop=None):
    """Add out-and-back side trips to named summits to a route, keeping the route itself.

    ``track`` is a GPX path or an (n, 2) array of lat, lon. Give ``extra_mi`` (miles that may be added) or
    ``budget_mi`` (total miles). Side trips turn around only at peaks within ``summit_m`` of a trail (or where the
    route already turns around); ``match_m`` is how closely the track must follow the trails. The extra miles
    count from the length of trail the track matches. ``stop`` is as for find_route.
    """
    if (extra_mi is None) == (budget_mi is None):
        raise OptionError("give one of extra_mi or budget_mi")
    for name, x in dict(extra_mi=extra_mi, budget_mi=budget_mi).items():
        if x is not None and not (x >= 0 and math.isfinite(x)):
            raise OptionError(f"{name} must be a non-negative number")
    pts = read_gpx(track) if isinstance(track, (str, os.PathLike)) else np.asarray(track, float)
    if len(pts) < 2:
        raise VertmaxxerError("The route has no track points")
    dem = _dem_for([tuple(pts[0]), tuple(pts[-1])], dem)
    L0 = _along(pts)[-1]
    extra = budget_mi * MI_TO_M - L0 if budget_mi is not None else extra_mi * MI_TO_M
    reach = max(extra, 0) / 2 + 300  # side trips go out and back
    closed_loop = core._haversine(*pts[0], *pts[-1]) < 100
    centers = pts[np.linspace(0, len(pts) - 1, max(2, int(L0 / max(reach, 500)) + 2)).astype(int)]

    print(f"Route {core.show_d(L0)}; up to {core.show_d(extra)} more; fetching trails and peaks...")
    osm = core.fetch_osm([tuple(c) for c in centers], reach + 200, True)
    q = "[out:json][timeout:180];(" + "".join(
        f'node["natural"="peak"]["name"](around:{reach + 200:.0f},{la:.6f},{lo:.6f});' for la, lo in centers) + ");out;"
    peaks = {x["id"]: (x["lat"], x["lon"], x["tags"]["name"]) for x in core._overpass(q, "peaks")["elements"]}
    anchors = [tuple(pts[0]), tuple(pts[-1])] + [(la, lo) for la, lo, _ in peaks.values()]
    turn = _turnaround(pts)  # an out-and-back track: its turnaround becomes a node, wherever it falls on the trail
    if turn is not None:
        anchors.append(tuple(pts[turn]))
    closures = core.load_closures(sorted(core.CLOSURES_DIR.glob("*.json")))
    # The route's ends snap to a street when one is nearer than any trail, as in find_route.
    street = [k for k in (0, 1) if _nearer_street(osm, anchors[k])]
    raw, ids = core.build_graph(osm, True, None, anchors, closed=closures, report=1 if closed_loop else 2,
                                snap_roads=street)
    raw = [e for e in raw if not e.get("major")]  # highways only where they meet other ways
    at = {}
    for e in raw:
        at[e["u"]], at[e["v"]] = e["latlon"][0], e["latlon"][-1]
    turn_id = ids[-1] if turn is not None else None
    summit = {n: name for n, (la, lo, name) in zip(ids[2:], peaks.values())
              if n in at and core._haversine(*at[n], la, lo) <= summit_m}
    start, end = ids[0], (ids[0] if closed_loop else ids[1])
    edges = core.contract([dict(e) for e in raw], {start, end} | set(summit) | ({turn_id} if turn_id else set()))
    core.add_elevation(edges, 50.0, dem)
    edges = _collapse_parallel(core.subdivide(edges, None))  # per-edge climb, no splitting

    if turn is not None:  # out and back: match the way out, and run it twice
        base = 2 * _match(edges, pts[: turn + 1], match_m, start, turn_id)
    else:
        base = _match(edges, pts, match_m, start, end)
    L_base = sum(e["length"] * c for e, c in zip(edges, base))
    if abs(L_base - L0) > 0.05 * L0:
        print(f"Warning: the route matched {core.show_d(L_base)} of trail for a {core.show_d(L0)} track; "
              "try a larger match distance.", file=sys.stderr)
    budget = budget_mi * MI_TO_M if budget_mi is not None else L_base + extra_mi * MI_TO_M
    if budget < L_base:
        raise VertmaxxerError(f"The budget is shorter than the route itself ({core.show_d(L_base)} of trail)")
    # The route's own turnarounds stay allowed; anything new turns around only at a summit.
    G = nx.MultiGraph()
    for e, c in zip(edges, base):
        if c:
            G.add_edge(e["u"], e["v"])
    tips = {n for n in G if G.degree(n) == 1}
    for e, c in zip(edges, base):
        if c:
            e["require"] = int(c)
        else:
            e["spur_only"] = True
    shape = dict(loops=None, spurs=None, start=None, reuse=True)
    m, s, t, proven = core.solve(edges, [start], None if closed_loop else [end], budget, shape, 0, time_limit_s,
                                 workers, False, hint=base, no_turnarounds=True, turnaround_ok=set(summit) | tips,
                                 stop=stop)
    route = _route(edges, np.asarray(m), s, t, proven, 0.0, 0.0, anchors=anchors)
    if closed_loop and _runs_backward(route, pts):
        route = _reversed_route(route)
    base_route = core.assemble(edges, base, start, end)

    # Side trips: the added edges (all run out and back), grouped by where they leave the route.
    H = nx.Graph()
    for k in range(len(edges)):
        if m[k] and not base[k]:
            H.add_edge(edges[k]["u"], edges[k]["v"], k=k)
    d_base = _along(pts)
    lat0 = np.radians(pts[:, 0].mean())
    trips = []
    for comp in nx.connected_components(H):
        ks = [H[u][v]["k"] for u, v in H.subgraph(comp).edges]
        junction = next((n for n in comp if n in G), None)
        mi = float("nan")
        if junction is not None:
            la, lo = at[junction]
            mi = d_base[np.argmin(np.hypot((pts[:, 0] - la) * 110540, (pts[:, 1] - lo) * 111320 * np.cos(lat0)))]
            mi /= MI_TO_M
        trips.append(SideTrip(leaves_at_mi=float(mi), length_mi=2 * sum(edges[k]["length"] for k in ks) / MI_TO_M,
                              gain_ft=sum(edges[k]["var"] for k in ks) * M_TO_FT,  # out and back: all |dz| climbed once
                              summits=[summit[n] for n in comp if n in summit]))
    trips.sort(key=lambda t: t.leaves_at_mi)
    return Spurred(route=route, base_gain_ft=float(np.sum(np.maximum(0, np.diff(base_route["z"]))) * M_TO_FT),
                   base_distance_mi=L_base / MI_TO_M, side_trips=trips)
