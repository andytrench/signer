"""Local solid checks for lane tests (FR-SV-1, -2, -3, -5, -6); the validate lane owns the real checker."""

from collections import Counter, defaultdict

import numpy as np


def signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def problems(v: np.ndarray, f: np.ndarray) -> list[str]:
    out = []
    v = np.asarray(v, float)
    f = np.asarray(f, np.int64)
    if len(np.unique(np.round(v, 9), axis=0)) != len(v):
        out.append("duplicate vertex")
    if len(np.unique(f)) != len(v):
        out.append("unused vertex")
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    if (area < 1e-9).any():
        out.append("degenerate triangle")
    directed = Counter()
    for tri in f:
        for i in range(3):
            directed[(int(tri[i]), int(tri[(i + 1) % 3]))] += 1
    for (a, b), n in directed.items():
        if n != 1 or directed.get((b, a), 0) != 1:
            out.append(f"edge {a}-{b} not shared once in each direction")
            break
    # one fan per vertex (FR-SV-2): the opposite edges around each vertex form one cycle
    around = defaultdict(dict)
    for tri in f:
        for i in range(3):
            a, b, c = int(tri[i]), int(tri[(i + 1) % 3]), int(tri[(i + 2) % 3])
            around[a][b] = c
    for vert, nxt in around.items():
        start = next(iter(nxt))
        cur, n = start, 0
        while True:
            cur = nxt.get(cur)
            n += 1
            if cur is None or cur == start or n > len(nxt):
                break
        if cur != start or n != len(nxt):
            out.append(f"vertex {vert} not a single fan")
            break
    # one component (FR-SV-6)
    parent = list(range(len(v)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in f:
        for x, y in ((a, b), (a, c)):
            parent[find(int(x))] = find(int(y))
    if len({find(int(i)) for i in np.unique(f)}) != 1:
        out.append("more than one component")
    if signed_volume(v, f) <= 0:
        out.append("signed volume not positive")
    return out


def check_mesh(m) -> None:
    errs = problems(m.vertices, m.faces)
    assert not errs, f"{m.id}: {errs}"
    n = len(m.faces)
    for name in ("normals", "uv0", "uv1"):
        arr = getattr(m, name)
        assert arr is not None and arr.shape == (n, 3, 3 if name == "normals" else 2), (m.id, name)
        assert np.isfinite(arr).all(), (m.id, name)
