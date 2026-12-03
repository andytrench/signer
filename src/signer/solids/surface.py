"""Real-time waterfall surfaces (D-031, real-time profile only).

Contract:

    waterfall_surface(obj: WaterfallObject, structure: Structure) -> list[Mesh]
        Closed meshes for one waterfall object in the real-time profile: a
        surface shaped to the object's measured returns instead of stepped
        columns. Same ids, element ids, layer, part, material and provenance
        as `waterfall_meshes(obj, structure)`. The analytic profile keeps the
        stepped solid (FR-SG-7), which is what the gates check.

Method: a lidar-anchored deformation of the stepped solid. The stepped solid's
voxel lattice (FR-SG-7, D-014) fixes the topology, so every surface is closed
and 2-manifold by construction. Only its horizontal faces keep their corners:

- each vertical lattice line's corners are re-heighted toward smooth targets:
  a cell top's corner goes to the mean of the tops of the cells around it that
  overlap it and lie within `STEP` of it (single linkage), likewise for
  bottoms, so gentle slopes become continuous and jumps stay crisp walls;
- heights stay strictly increasing along each line (isotonic fit with a
  `GAP` between neighbours), so walls never invert and stacked faces never
  cross;
- bounds keep geometry where the stepped solid allows it: never below the
  cell floor or a measured bottom (FR-SG-8, FR-SG-9, G2b), never above a cut
  or attached top or below a cut bottom (FR-WF-7, D-010), and elsewhere at
  most `RISE` above a cell's top and `DROP` below its bottom;
- each horizontal face is a fan through its cell centre at the measured level
  (FR-WF-3), or two triangles when that centre already lies on a diagonal;
- vertical walls keep only the corners some horizontal face uses and are
  zipped into strips, so no wall carries the object's every level.

Normals are smooth across faces within `CREASE_DEG` of each other and hard
beyond, so slopes shade smooth and box edges stay crisp.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np
from scipy import ndimage

from signer.assets.materials import rf_class
from signer.model.mesh import Mesh
from signer.model.schema import Structure, WaterfallObject
from signer.solids.atlas import atlas
from signer.solids.floor import BELOW_FLOOR
from signer.solids.prism import element_provenance
from signer.solids.waterfall import LEVEL_DIGITS, MATERIAL, PAD, voxelize

STEP = 0.3  # m: neighbouring tops (or bottoms) closer than this join smoothly; farther apart they step
RISE = 0.2  # m: most a smoothed top rises above its own cell's top (uncut cells)
DROP = 0.2  # m: most a smoothed bottom drops below its own cell's bottom (still never below the floor)
GAP = 0.003  # m: least height between two corners on one vertical line
PLANAR = 0.025  # m, half the FR-WF-3 quantum: a face whose centre lies this close to a diagonal is two triangles
CREASE_DEG = 35.0  # faces meeting at a sharper angle keep hard normals
NORMAL_MERGE = 0.02  # m: corners this close on one line share smooth normals (across GAP micro-steps)
VOLUME_BAND = (0.9, 1.1)  # surface over stepped volume for objects of many cells (tested, D-031)

CUT = "FR-WF-7:cut"
ATTACHED = "FR-WF-5:attached"

CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))  # counter-clockwise seen from +z


def waterfall_surface(obj: WaterfallObject, structure: Structure) -> list[Mesh]:
    """D-031: one closed surface per component of the stepped solid, in the same order and with the same
    identity as `waterfall_meshes`."""
    vox = voxelize(obj)
    if vox is None:
        return []
    labels = ndimage.label(vox.occ)[0]
    flat = labels.ravel()
    first = np.unique(flat[flat > 0], return_index=True)[1]
    order = np.argsort(np.flatnonzero(flat > 0)[first], kind="stable")
    prov = obj.prov or element_provenance(structure, obj.id)
    reasons = Counter(f.reason for f in vox.fills)
    flags = [f"FR-SG-7:filled_{r}={n}" for r, n in sorted(reasons.items())]
    roles = _Roles(obj)
    out = []
    for k, lab in enumerate(order + 1):
        verts, faces, kinds, charts = _surface(labels == lab, vox, obj, roles)
        normals = _normals(verts, faces)
        uv0 = _uv0(verts, faces, kinds)
        c, s = math.cos(obj.heading), math.sin(obj.heading)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        world = verts @ rot.T + np.array([obj.x, obj.y, 0.0])
        out.append(Mesh(
            id=f"{obj.id}:waterfall:{k}",
            element_id=obj.id,
            structure_id=structure.id,
            family=structure.family,
            layer="S9",
            part="waterfall",
            material=MATERIAL,
            rf_class=rf_class(MATERIAL),
            source=prov.source,
            confidence=prov.confidence,
            vertices=world,
            faces=faces,
            normals=normals @ rot.T,
            uv0=uv0,
            uv1=atlas(uv0, charts),
            flags=list(flags),
        ))
    return out


# ----------------------------------------------------------------- cells


class _Roles:
    """Per plan cell (i, j): its cells as arrays, with their smoothing bounds."""

    def __init__(self, obj: WaterfallObject):
        cells = sorted((c for c in obj.cells if c.top > c.bottom), key=lambda c: (c.i, c.j, c.bottom, c.top))
        self.at: dict[tuple[int, int], list[int]] = {}
        for n, c in enumerate(cells):
            self.at.setdefault((c.i, c.j), []).append(n)
        self.top = np.array([round(c.top, LEVEL_DIGITS) for c in cells])
        self.bottom = np.array([round(c.bottom, LEVEL_DIGITS) for c in cells])
        hi, lo = [], []
        for c, t, b in zip(cells, self.top, self.bottom, strict=True):
            cut = CUT in c.flags
            hi.append(t if cut or ATTACHED in c.flags else t + RISE)
            floor = c.floor if math.isfinite(c.floor) else b
            if cut or BELOW_FLOOR in c.flags:
                lo.append(b)
            else:
                lo.append(max(b - DROP, min(floor, b)))
        self.hi = hi
        self.lo = lo
        self.top = self.top.tolist()
        self.bottom = self.bottom.tolist()
        self._memo: dict[tuple[int, int, int, bool], float] = {}

    def find(self, i: int, j: int, z: float, up: bool) -> int | None:
        key = self.top if up else self.bottom
        for n in self.at.get((i, j), ()):
            if key[n] == z:
                return n
        return None

    def target(self, n: int, i: int, j: int, up: bool) -> float:
        """Smooth height for cell n's top (or bottom) at lattice corner (i, j): the mean of the
        single-linkage group, within STEP, of the levels of the cells around the corner that overlap n."""
        memo = (n, i, j, up)
        if memo in self._memo:
            return self._memo[memo]
        top, bottom = self.top, self.bottom
        key = top if up else bottom
        vals = sorted(key[m] for di in (-1, 0) for dj in (-1, 0) for m in self.at.get((i + di, j + dj), ())
                      if min(top[m], top[n]) > max(bottom[m], bottom[n]))
        mine = key[n]
        group: list[float] = []
        for v in vals:
            if group and v - group[-1] > STEP + 1e-9:
                if group[0] <= mine <= group[-1]:
                    break
                group = []
            group.append(v)
        out = self._memo[memo] = sum(group) / len(group)
        return out


# ----------------------------------------------------------------- geometry


def _surface(mask: np.ndarray, vox, obj: WaterfallObject, roles: _Roles):
    """Local vertices (a, b, z), outward faces, face kinds (0 x-wall, 1 y-wall, 2 horizontal) and
    atlas chart ids of one component."""
    levels = vox.levels
    cell = obj.cell

    def zof(k):
        return levels[np.asarray(k) - PAD]

    # horizontal faces: (a, b, k, up), k the lattice level index
    nxt = np.roll(mask, -1, axis=2)
    prv = np.roll(mask, 1, axis=2)
    ups = np.argwhere(mask & ~nxt)
    ups[:, 2] += 1
    downs = np.argwhere(mask & ~prv)
    hface = np.concatenate([np.column_stack([ups, np.ones(len(ups), int)]),
                            np.column_stack([downs, np.zeros(len(downs), int)])])
    hface = hface[np.lexsort((hface[:, 3], hface[:, 2], hface[:, 1], hface[:, 0]))]

    # kept corners: every corner of a horizontal face
    corner_keys = np.concatenate([hface[:, :3] + np.array([da, db, 0]) for da, db in CORNERS])
    keys, inv = np.unique(corner_keys, axis=0, return_inverse=True)
    inv = inv.reshape(4, -1).T  # (F, 4) vertex index per face corner
    nv = len(keys)
    orig = zof(keys[:, 2])
    tsum = np.zeros(nv)
    tcnt = np.zeros(nv)
    lo = np.full(nv, -np.inf)
    hi = np.full(nv, np.inf)
    centre_z = zof(hface[:, 2])
    for f, (a, b, k, up) in enumerate(hface):
        i, j = vox.cell(int(a), int(b))
        z = float(round(centre_z[f], LEVEL_DIGITS))
        n = roles.find(i, j, z, bool(up))
        for c, (da, db) in enumerate(CORNERS):
            v = inv[f, c]
            if n is None:  # a manifold or cavity fill (D-014): pinned
                tsum[v] += orig[v]
                lo[v] = max(lo[v], orig[v])
                hi[v] = min(hi[v], orig[v])
            else:
                tsum[v] += roles.target(n, i + da, j + db, bool(up))
                lo[v] = max(lo[v], roles.lo[n])
                hi[v] = min(hi[v], roles.hi[n])
            tcnt[v] += 1
    target = tsum / tcnt
    lo = np.minimum(lo, orig)  # the stepped corner is always allowed
    hi = np.maximum(hi, orig)

    # isotonic fit along each vertical line, strictly increasing by GAP
    z = orig.copy()
    line_id = keys[:, 0] * (keys[:, 1].max() + 2) + keys[:, 1]
    order = np.lexsort((keys[:, 2], line_id))
    bounds = np.flatnonzero(np.r_[True, line_id[order][1:] != line_id[order][:-1], True])
    for s, e in itertools.pairwise(bounds):
        idx = order[s:e]
        z[idx] = _isotonic(target[idx], lo[idx], hi[idx], orig[idx])

    # face triangulation: fan through the measured centre, or a diagonal split when planar
    zc = z[inv]
    d02 = (zc[:, 0] + zc[:, 2]) / 2
    d13 = (zc[:, 1] + zc[:, 3]) / 2
    use02 = np.abs(d02 - centre_z) <= PLANAR
    use13 = ~use02 & (np.abs(d13 - centre_z) <= PLANAR)
    eff = np.where(use02, d02, np.where(use13, d13, centre_z))
    # faces stacked over one plan square must stay ordered at the centre too
    sq = hface[:, 0] * (hface[:, 1].max() + 2) + hface[:, 1]
    so = np.lexsort((hface[:, 2], sq))
    same = sq[so][1:] == sq[so][:-1]
    bad = same & (np.diff(eff[so]) <= GAP)
    fan = ~(use02 | use13)
    fan[so[1:][bad]] = True
    fan[so[:-1][bad]] = True
    eff = np.where(fan, centre_z, eff)

    nf = len(hface)
    centre_idx = np.full(nf, -1)
    centre_idx[fan] = nv + np.arange(int(fan.sum()))
    cpos = np.column_stack([hface[fan, 0] + 0.5, hface[fan, 1] + 0.5])
    verts_ab = np.vstack([keys[:, :2].astype(float), cpos])
    verts_z = np.concatenate([z, centre_z[fan]])

    # per face, in face order: a fan of 4 or two triangles; bottoms wound the other way
    cidx = centre_idx[:, None]
    fan_t = np.stack([np.column_stack([cidx[:, 0], inv[:, m], inv[:, (m + 1) % 4]]) for m in range(4)], axis=1)
    s02 = np.stack([inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]], axis=1)
    s13 = np.stack([inv[:, [0, 1, 3]], inv[:, [1, 2, 3]]], axis=1)
    split = np.where(use02[:, None, None], s02, s13)
    slots = np.where(fan[:, None, None], fan_t, np.concatenate([split, split], axis=1))
    count = np.where(fan, 4, 2)
    htri = slots[np.arange(4)[None, :] < count[:, None]]  # face order kept
    down = np.repeat(hface[:, 3] == 0, count)
    htri[down] = htri[down][:, [0, 2, 1]]
    tris = [htri]
    kinds = [np.full(len(htri), 2)]
    charts = [np.repeat(2 * (1 << 20) + hface[:, 2], count)]

    # walls: zipped strips between consecutive kept corners on two vertical lines
    line_levels: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for s, e in itertools.pairwise(bounds):
        idx = order[s:e]
        line_levels[(int(keys[idx[0], 0]), int(keys[idx[0], 1]))] = (keys[idx, 2], idx)
    m8 = mask.astype(np.int8)
    for d in (0, 1):
        state = np.roll(m8, 1, axis=d) - m8  # +1: occupied on the low side of the plane at this index
        wall, sign, chart = [], [], []
        for (pa, pb), sg, k0, k1 in _runs(state, d):
            q = (pa, pb + 1) if d == 0 else (pa + 1, pb)
            t = _zip(line_levels[(pa, pb)], line_levels[q], k0, k1, verts_z)
            wall += t
            sign += [sg] * len(t)
            chart += [d * (1 << 20) + (pa if d == 0 else pb)] * len(t)
        if not wall:
            continue
        w = np.array(wall, dtype=np.int64)
        p = np.column_stack([verts_ab, verts_z])[w]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, d] * np.array(sign)
        w[n < 0] = w[n < 0][:, [0, 2, 1]]
        tris.append(w)
        kinds.append(np.full(len(w), d))
        charts.append(np.array(chart))

    faces = np.concatenate(tris)
    used = np.unique(faces)
    remap = np.full(len(verts_z), -1)
    remap[used] = np.arange(len(used))
    la = (verts_ab[used, 0] - PAD + vox.i0) * cell
    lb = (verts_ab[used, 1] - PAD + vox.j0) * cell
    verts = np.column_stack([la, lb, verts_z[used]])
    return verts, remap[faces], np.concatenate(kinds), np.concatenate(charts)


def _isotonic(y, lo, hi, x) -> np.ndarray:
    """Least-squares fit to y, increasing by at least a gap, within [lo, hi]; x (feasible) is the stepped
    corners. The gap shrinks to half the stepped spacing where levels are closer than 2 * GAP."""
    n = len(y)
    if n == 1:
        return np.clip(y, lo, hi)
    g = min(GAP, float(np.diff(x).min()) / 2)
    off = g * np.arange(n)
    w = _pav(y - off)
    # tightest feasible envelope in the shifted frame, then clip (both bounds are nondecreasing)
    lw = np.maximum.accumulate(lo - off)
    uw = np.minimum.accumulate((hi - off)[::-1])[::-1]
    return np.minimum(np.maximum(w, lw), uw) + off


def _pav(y: np.ndarray) -> np.ndarray:
    vals, wts, cnt = [], [], []
    for v in y:
        vals.append(float(v))
        wts.append(1.0)
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            vals[-1] = (vals[-1] * wts[-1] + v2 * w2) / (wts[-1] + w2)
            wts[-1] += w2
            cnt[-1] += c2
    return np.repeat(vals, cnt)


def _runs(state: np.ndarray, d: int):
    """Maximal vertical runs of one wall side: ((a, b) of the run's first lattice line, outward sign along
    axis d, first level index, last level index + 1)."""
    s = np.moveaxis(state, 2, 0)  # (nz, nx, ny)
    nz = s.shape[0]
    padded = np.concatenate([np.zeros((1,) + s.shape[1:], s.dtype), s, np.zeros((1,) + s.shape[1:], s.dtype)])
    change = padded[1:] != padded[:-1]  # (nz + 1, nx, ny)
    out = []
    for a, b in sorted(set(map(tuple, np.argwhere(change.any(axis=0)).tolist()))):
        col = s[:, a, b]
        ks = np.flatnonzero(change[:, a, b])
        for k0, k1 in itertools.pairwise(ks):
            if k0 < nz and col[k0] != 0:
                out.append(((a, b), int(col[k0]), int(k0), int(k1)))
    return out


def _zip(pline, qline, k0: int, k1: int, verts_z: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangles between the kept corners of two vertical lines from level k0 to k1 (both included)."""
    pk, pidx = pline
    qk, qidx = qline
    p = pidx[(pk >= k0) & (pk <= k1)]
    q = qidx[(qk >= k0) & (qk <= k1)]
    out = []
    i = j = 0
    while i < len(p) - 1 or j < len(q) - 1:
        if j == len(q) - 1 or (i < len(p) - 1 and verts_z[p[i + 1]] <= verts_z[q[j + 1]]):
            out.append((p[i], q[j], p[i + 1]))
            i += 1
        else:
            out.append((p[i], q[j], q[j + 1]))
            j += 1
    return out


# ----------------------------------------------------------------- attributes


def _normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """(M, 3, 3) corner normals: area-weighted mean of the faces around the corner's position (corners on
    one vertical line within NORMAL_MERGE share a position) that lie within CREASE_DEG of the face."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(fn, axis=1)
    unit = fn / area[:, None]
    # position groups: same plan point, heights chained within NORMAL_MERGE
    o = np.lexsort((v[:, 2], np.round(v[:, 1], 6), np.round(v[:, 0], 6)))
    vs = v[o]
    new = np.r_[True, (np.abs(np.diff(vs[:, 0])) > 1e-6) | (np.abs(np.diff(vs[:, 1])) > 1e-6)
                | (np.diff(vs[:, 2]) > NORMAL_MERGE)]
    group = np.empty(len(v), dtype=np.int64)
    group[o] = np.cumsum(new) - 1
    corner_g = group[f].ravel()  # (3M,)
    corner_f = np.repeat(np.arange(len(f)), 3)
    # distinct faces per group (a face touches a group at two corners only across a micro-step)
    gkey = np.unique(corner_g * len(f) + corner_f)
    gg, gf = gkey // len(f), gkey % len(f)
    starts = np.searchsorted(gg, np.arange(group.max() + 1))
    sizes = np.diff(np.r_[starts, len(gg)])
    # every (corner, face of its group) pair
    rep = sizes[corner_g]
    ci = np.repeat(np.arange(3 * len(f)), rep)
    k = np.arange(len(ci)) - np.repeat(np.cumsum(rep) - rep, rep)
    fb = gf[np.repeat(starts[corner_g], rep) + k]
    ok = np.einsum("ij,ij->i", unit[corner_f[ci]], unit[fb]) >= math.cos(math.radians(CREASE_DEG))
    acc = np.zeros((3 * len(f), 3))
    np.add.at(acc, ci[ok], fn[fb[ok]])
    out = acc / np.linalg.norm(acc, axis=1)[:, None]
    return out.reshape(-1, 3, 3)


def _uv0(v: np.ndarray, f: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    """uv0 in metres (FR-AS-4), as the stepped solid: walls (along, z), horizontal faces (a, b)."""
    loc = v[f]  # (M, 3, 3)
    d = kinds
    m = np.arange(len(f))
    return np.stack([loc[m, :, (d + 1) % 3], loc[m, :, (d + 2) % 3]], axis=-1)
