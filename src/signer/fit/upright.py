"""Pole, arm, head, panel and face evidence of one candidate (FR-FT-1, FR-FT-3, FR-FT-4, FR-FT-5).

Measurements in the unit frame from a candidate's kept returns (D-011), with heights
above the reference surface (HAS). Thresholds are placeholder rules in
`rules/data/families.toml` (FR-RL-1).

- A column is a vertical run of returns: plan cells of `upright.cell` whose returns
  span `upright.min_height`, reach down to `upright.base_max` and fill
  `upright.row_share` of their 0.5 m rows. Touching column cells no wider than
  `upright.max_width` are one column (a pole or a post); wider runs are faces or walls.
- An arm is a level line of returns at least `arm.has_min` up, leaving a column
  within `arm.start_max` and running outward with gaps under `arm.gap`.
- A face is a vertical plane of returns: thin across (`gm.face_thickness_max`),
  showing `gm.face_height_min` of height.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from signer.fit.params import value

ROW = 0.5  # m, vertical rows of the column occupancy test
U_BIN = 0.5  # m, bins along an arm or face
ANGLE_STEP = 1.0  # deg, arm and face heading search
V_BIN = 0.1  # m, offsets of the face plane search
RISE_BELOW = 2.0  # m, returns this far under the arm level still count for its rise
FACE_SECOND = 0.4  # a second plane holds at least this share of the first plane's returns
PARALLEL_DEG = 10.0  # two planes within this are parallel (back-to-back faces)


@dataclass
class Column:
    x: float
    y: float
    lo: float  # lowest HAS
    hi: float  # highest HAS
    z_hi: float  # highest z
    points: int
    width: float  # plan extent of its cells


@dataclass
class Arm:
    heading: float  # direction of +u from the column, radians CCW from east
    length: float  # m from the column axis to the last return
    top_z: float
    rise: float  # m, change of the arm top over its length
    coverage: float  # share of U_BIN bins with returns
    points: int
    z0: float = 0.0  # the arm top's line: z0 + slope * u, u from the column axis
    slope: float = 0.0

    def line(self, u) -> np.ndarray:
        return self.z0 + self.slope * np.asarray(u, float)


def columns(x, y, z, has, book) -> list[Column]:
    """Vertical runs of returns (FR-FT-1), tallest first."""
    cell = value(book, "upright.cell")
    m = np.isfinite(has) & (has >= 0.2)
    x, y, z, h = x[m], y[m], z[m], has[m]
    if not len(x):
        return []
    ij = np.column_stack([np.floor(x / cell), np.floor(y / cell)]).astype(np.int64)
    keys, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = inv.ravel()
    tall = {}
    for k in range(len(keys)):
        hs = h[inv == k]
        lo, hi = float(hs.min()), float(hs.max())
        if hi - lo < value(book, "upright.min_height") or lo > value(book, "upright.base_max"):
            continue
        rows = max(1, math.ceil((hi - lo) / ROW))
        occ = len(np.unique(np.minimum(((hs - lo) / ROW).astype(np.int64), rows - 1)))
        if occ / rows >= value(book, "upright.row_share") / 100.0:
            tall[(int(keys[k, 0]), int(keys[k, 1]))] = k
    out = []
    seen: set = set()
    for start in sorted(tall):
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            c = stack.pop()
            comp.append(c)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    n = (c[0] + di, c[1] + dj)
                    if n in tall and n not in seen:
                        seen.add(n)
                        stack.append(n)
        ci = np.array(sorted(comp))
        width = float(max(np.ptp(ci[:, 0]), np.ptp(ci[:, 1])) + 1) * cell
        if width > value(book, "upright.max_width"):
            continue
        sel = np.isin(inv, [tall[c] for c in comp])
        out.append(Column(float(np.median(x[sel])), float(np.median(y[sel])), float(h[sel].min()),
                          float(h[sel].max()), float(z[sel].max()), int(sel.sum()), width))
    out.sort(key=lambda c: (-(c.hi - c.lo), -c.points, c.x, c.y))
    return out


def local(x, y, ox: float, oy: float, heading: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = math.cos(heading), math.sin(heading)
    dx, dy = np.asarray(x, float) - ox, np.asarray(y, float) - oy
    return c * dx + s * dy, -s * dx + c * dy


def _run(u: np.ndarray, start_max: float, gap: float) -> tuple[float, int, int] | None:
    """The run of U_BIN bins starting within start_max of 0 with gaps under `gap`:
    (end of its last bin, occupied bins, bins spanned)."""
    if not len(u):
        return None
    b = np.unique(np.floor(u / U_BIN).astype(np.int64))
    b = b[b >= 0]
    if not len(b) or b[0] * U_BIN > start_max:
        return None
    k = 0
    while k + 1 < len(b) and (b[k + 1] - b[k] - 1) * U_BIN < gap:
        k += 1
    return float((b[k] + 1) * U_BIN), k + 1, int(b[k] + 1)


def find_arm(x, y, z, has, col: Column, book, exclude: float | None = None) -> Arm | None:
    """The longest level arm leaving the column (FR-FT-2 for arms), or None. `exclude` skips
    headings within 30 degrees of it (the other side of a butterfly)."""
    lat = value(book, "arm.lateral")
    m = np.isfinite(has) & (has >= value(book, "arm.has_min"))
    d = np.hypot(x - col.x, y - col.y)
    m &= d > 0.3
    if m.sum() < 5:
        return None
    px, py, pz = x[m] - col.x, y[m] - col.y, z[m]
    start_max, gap = value(book, "arm.start_max"), value(book, "arm.gap")
    best = None
    for deg in np.arange(0.0, 360.0, ANGLE_STEP):
        a = math.radians(float(deg))
        if exclude is not None and abs((a - exclude + math.pi) % (2 * math.pi) - math.pi) < math.radians(30):
            continue
        u = math.cos(a) * px + math.sin(a) * py
        v = -math.sin(a) * px + math.cos(a) * py
        sel = (u > 0) & (np.abs(v) <= lat)
        r = _run(u[sel], start_max, gap)
        if r is None:
            continue
        key = (r[1], r[0])
        if best is None or key > best[0]:
            best = (key, a, r)
    if best is None:
        return None
    _, a, (end, occ, spanned) = best
    u = math.cos(a) * px + math.sin(a) * py
    v = -math.sin(a) * px + math.cos(a) * py
    on = (u > 0) & (u < end) & (np.abs(v) <= lat)
    length = float(u[on].max())
    zt = _level(u[on], pz[on])
    band = on & (pz >= zt - value(book, "arm.band")) & (pz <= zt + 0.1)
    z0, slope = _top_line(u[on], pz[on], zt)
    # a level template through the middle of a rising arm's top line (Span has no rise, D-031)
    top = z0 + slope * length / 2 if slope else (float(np.percentile(pz[band], 90)) if band.any() else zt)
    return Arm(a, length, top, abs(slope) * length, occ / max(spanned, 1), int(on.sum()), z0, slope)


def _top_line(u: np.ndarray, z: np.ndarray, level: float) -> tuple[float, float]:
    """The arm top as a line z0 + slope * u through the highest return per U_BIN bin between
    RISE_BELOW under the arm level and just above it (panel tops above it are not the arm)."""
    m = (z <= level + 0.15) & (z >= level - RISE_BELOW)
    ub = np.floor(u[m] / U_BIN).astype(np.int64)
    keys = np.unique(ub)
    if len(keys) < 3:
        return level, 0.0
    top = np.array([z[m][ub == k].max() for k in keys])
    slope, z0 = np.polyfit((keys + 0.5) * U_BIN, top, 1)
    return float(z0), float(slope)


def _level(u: np.ndarray, z: np.ndarray) -> float:
    """The z level (0.1 m bins, +-1 bin) whose returns cover the most U_BIN bins along the arm, the
    higher on ties: the arm, not the panels or heads on stretches of it."""
    zb = np.round(z / 0.1).astype(np.int64)
    ub = np.floor(u / U_BIN).astype(np.int64)
    best, best_key = int(zb.max()), (-1, -1)
    for lev in range(int(zb.max()), int(zb.min()) - 1, -1):
        key = (len(np.unique(ub[np.abs(zb - lev) <= 1])), len(np.unique(ub[zb == lev])))
        if key > best_key:
            best, best_key = lev, key
    return best * 0.1


@dataclass
class Group:
    """A run of returns along an axis: a head under an arm, or a panel on it."""

    u0: float
    u1: float
    z0: float
    z1: float
    v: float  # median v
    points: int


def runs_along(u: np.ndarray, z: np.ndarray, v: np.ndarray, gap: float, min_points: int) -> list[Group]:
    """Split returns into runs along u at gaps of `gap` or more; runs of min_points or more."""
    if not len(u):
        return []
    o = np.argsort(u, kind="stable")
    u, z, v = u[o], z[o], v[o]
    parts = np.split(np.arange(len(u)), np.flatnonzero(np.diff(u) >= gap) + 1)
    return [Group(float(u[p].min()), float(u[p].max()), float(z[p].min()), float(z[p].max()),
                  float(np.median(v[p])), len(p)) for p in parts if len(p) >= min_points]


def tall_runs(u: np.ndarray, z: np.ndarray, v: np.ndarray, min_height: float, min_width: float) -> list[Group]:
    """Runs of U_BIN bins whose returns each span at least min_height: panels seen
    edge-on and face-on, not heads or brackets (FR-FT-3)."""
    if not len(u):
        return []
    b = np.floor(u / U_BIN).astype(np.int64)
    good = []
    for k in np.unique(b):
        zz = z[b == k]
        if zz.max() - zz.min() >= min_height:
            good.append(int(k))
    out = []
    if not good:
        return out
    good = np.array(good)
    for run in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1):
        u0, u1 = run[0] * U_BIN, (run[-1] + 1) * U_BIN
        if u1 - u0 < min_width:
            continue
        m = (b >= run[0]) & (b <= run[-1])
        out.append(Group(float(u0), float(u1), float(z[m].min()), float(z[m].max()), float(np.median(v[m])),
                         int(m.sum())))
    return out


@dataclass
class Face:
    """A vertical plane of returns (FR-EV-6, FR-FT-4): frame origin, u along it, v across."""

    x: float
    y: float
    heading: float  # direction of +u
    u0: float
    u1: float
    z0: float  # lowest face return
    z1: float  # highest face return
    planes: tuple[float, ...]  # v of one plane, or of two back-to-back planes
    angle: float  # deg between two planes (V arrangement), 0 for one or parallel planes
    points: int
    mask: np.ndarray  # over the candidate's points
    other: int = 0  # returns on a second plane at an angle (a V), not in mask


def _best_line(xy: np.ndarray, thick: float) -> tuple[float, float, int]:
    """The vertical plane holding most returns, from plan headings in ANGLE_STEP and V_BIN offsets:
    (heading of +u, v offset from the origin, returns within thick / 2)."""
    best, best_key = (0.0, 0.0, -1), (-1, -1)
    half = max(1, round(thick / 2 / V_BIN))
    for deg in np.arange(0.0, 180.0, ANGLE_STEP):
        a = math.radians(float(deg))
        v = -math.sin(a) * xy[:, 0] + math.cos(a) * xy[:, 1]
        vb = np.round(v / V_BIN).astype(np.int64)
        lo = int(vb.min()) - half
        cnt = np.bincount(vb - lo, minlength=int(vb.max()) - lo + half + 1)
        sm = np.convolve(cnt, np.ones(2 * half + 1, dtype=np.int64), mode="same")
        k = int(np.argmax(sm))
        key = (int(sm[k]), int((cnt * cnt).sum()))  # most returns, then the sharpest plane
        if key > best_key:
            win = np.abs(vb - (k + lo)) <= half
            best, best_key = (a, float(np.median(v[win])), int(sm[k])), key
    return best


def find_face(x, y, z, has, low: float, book) -> Face | None:
    """The vertical face of returns above HAS `low` (FR-EV-6, FR-FT-4): the plane holding most of
    them, and a second plane holding at least FACE_SECOND of that many: parallel (back-to-back
    faces) or at an angle (a V)."""
    m = np.isfinite(has) & (has >= low)
    if m.sum() < 10:
        return None
    xy = np.column_stack([x[m], y[m]])
    o = np.round(xy.mean(0), 3)
    xy0 = xy - o
    thick = value(book, "gm.face_thickness_max")
    h, v1, n1 = _best_line(xy0, thick)
    u, v = local(xy[:, 0], xy[:, 1], o[0], o[1], h)
    on = np.abs(v - v1) <= thick / 2
    planes = [v1]
    angle = 0.0
    other = 0
    rest = ~on
    if rest.sum() >= 10:
        h2, c2, n2 = _best_line(xy0[rest], thick)
        if n2 >= FACE_SECOND * n1:
            angle = abs(math.degrees((h2 - h + math.pi / 2) % math.pi - math.pi / 2))
            s = np.abs(-math.sin(h2) * xy0[rest, 0] + math.cos(h2) * xy0[rest, 1] - c2) <= thick / 2
            if angle <= PARALLEL_DEG:
                v2 = float(np.median(v[rest][s]))
                planes.append(v2)
                on |= np.abs(v - v2) <= thick / 2
            else:
                other = int(s.sum())
    planes.sort()
    if on.sum() < 3:
        return None
    mask = np.zeros(len(x), dtype=bool)
    mask[np.flatnonzero(m)[on]] = True
    return Face(float(o[0]), float(o[1]), h, float(u[on].min()), float(u[on].max()), float(z[mask].min()),
                float(z[mask].max()), tuple(planes), angle, int(on.sum()), mask, other)
