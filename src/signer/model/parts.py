"""Template parts: the one geometric decomposition of a structure (FR-SG-1 to FR-SG-3, FR-SG-6).

Every template part is a convex prism: a convex profile polygon swept along a
straight axis between two planar caps. Members meet at node blocks and are cut
flush to the node faces (FR-SG-2), so no two parts share interior volume.
Contact between touching parts is along coplanar faces without imprinting
(D-009). The synthetic sampler, the solids, the waterfall cut-back and the
clearance gates all use this module so they agree on geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from signer.model.schema import FACE_FAMILIES, POLE_FAMILIES, Placement, Span, Structure, Support, WaterfallObject

TUBE_SIDES = 16
NODE_MARGIN = 0.02  # clearance between a diagonal's footprint and a chord or vertical on a node face
# attachment kind -> (mesh part, material slot); other kinds are generic attachments
ATTACHMENT_PARTS = {
    "catwalk": ("catwalk", "galvanized_steel"),
    "dms": ("enclosure", "equipment_housing"),  # OH-DMS enclosure on its carrying structure (D-031)
    "head": ("head", "equipment_housing"),  # signal or camera head under a mast arm
    "light": ("light", "equipment_housing"),
    "frame": ("frame", "galvanized_steel"),  # billboard head frame
}


@dataclass
class Prism:
    element_id: str
    structure_id: str
    part: str
    layer: str
    material: str
    index: int
    origin: np.ndarray  # (3,) a point on the axis
    e1: np.ndarray  # (3,) profile axis 1
    e2: np.ndarray  # (3,) profile axis 2
    w: np.ndarray  # (3,) unit extrusion axis; (e1, e2, w) right-handed
    profile: np.ndarray  # (k, 2) convex, counter-clockwise in (e1, e2)
    start: tuple[np.ndarray, np.ndarray]  # cap plane (point, outward normal), on the -w side
    end: tuple[np.ndarray, np.ndarray]  # cap plane (point, outward normal), on the +w side

    @property
    def mesh_id(self) -> str:
        return f"{self.element_id}:{self.part}" if self.index < 0 else f"{self.element_id}:{self.part}:{self.index}"

    def _ring(self, plane: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        p, n = plane
        base = self.origin[None, :] + self.profile[:, :1] * self.e1[None, :] + self.profile[:, 1:] * self.e2[None, :]
        denom = float(n @ self.w)
        if abs(denom) < 1e-9:
            raise ValueError(f"{self.mesh_id}: cap plane parallel to the axis")
        t = ((p[None, :] - base) @ n) / denom
        return base + t[:, None] * self.w[None, :]

    def vertices(self) -> np.ndarray:
        """(2k, 3): the start ring then the end ring, in profile order."""
        return np.vstack([self._ring(self.start), self._ring(self.end)])

    def faces(self) -> np.ndarray:
        """Triangles counter-clockwise seen from outside."""
        k = len(self.profile)
        tris = []
        for i in range(k):
            j = (i + 1) % k
            a, b, c, d = i, j, k + j, k + i
            tris.append((a, b, c))
            tris.append((a, c, d))
        for i in range(1, k - 1):  # end cap, seen from +w: profile order is counter-clockwise
            tris.append((k, k + i, k + i + 1))
        for i in range(1, k - 1):  # start cap, seen from -w: reversed
            tris.append((0, i + 1, i))
        return np.array(tris, dtype=np.int64)

    def planes(self) -> tuple[np.ndarray, np.ndarray]:
        """(normals (m, 3), offsets (m,)): inside where n . x <= d for every plane."""
        k = len(self.profile)
        ns, ds = [], []
        for i in range(k):
            a2, b2 = self.profile[i], self.profile[(i + 1) % k]
            edge = b2 - a2
            out2 = np.array([edge[1], -edge[0]])  # right of a counter-clockwise edge is outside
            out2 /= np.linalg.norm(out2)
            n = out2[0] * self.e1 + out2[1] * self.e2
            p = self.origin + a2[0] * self.e1 + a2[1] * self.e2
            ns.append(n)
            ds.append(float(n @ p))
        for p, n in (self.start, self.end):
            nn = n / np.linalg.norm(n)
            ns.append(nn)
            ds.append(float(nn @ p))
        return np.array(ns), np.array(ds)

    def signed_distance(self, pts: np.ndarray) -> np.ndarray:
        """Largest plane distance: negative inside, a lower bound on the true distance outside."""
        n, d = self.planes()
        return (np.asarray(pts, float) @ n.T - d[None, :]).max(axis=1)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        v = self.vertices()
        return v.min(axis=0), v.max(axis=0)


# ----------------------------------------------------------------- frames and boxes


def frame_axes(pl: Placement) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c, s = math.cos(pl.heading), math.sin(pl.heading)
    return np.array([pl.x, pl.y, 0.0]), np.array([c, s, 0.0]), np.array([-s, c, 0.0]), np.array([0.0, 0.0, 1.0])


def local_point(pl: Placement, u: float, v: float, z: float) -> np.ndarray:
    o, U, V, _ = frame_axes(pl)
    return o + u * U + v * V + np.array([0.0, 0.0, z])


def box_prism(element_id, structure_id, part, layer, material, index, center, a1, a2, a3, h1, h2, h3) -> Prism:
    """An oriented box: half sizes h1, h2, h3 along unit axes a1, a2, a3 (a3 the extrusion axis)."""
    a1, a2, a3 = (np.asarray(a, float) for a in (a1, a2, a3))
    if np.linalg.det(np.column_stack([a1, a2, a3])) < 0:
        a2 = -a2
    center = np.asarray(center, float)
    prof = np.array([[-h1, -h2], [h1, -h2], [h1, h2], [-h1, h2]])
    return Prism(
        element_id, structure_id, part, layer, material, index, center, a1, a2, a3, prof,
        (center - h3 * a3, -a3), (center + h3 * a3, a3),
    )


def _local_box(st: Structure, element_id, part, layer, material, index, u0, u1, v0, v1, z0, z1) -> Prism:
    _, U, V, Z = frame_axes(st.placement)
    c = local_point(st.placement, (u0 + u1) / 2, (v0 + v1) / 2, (z0 + z1) / 2)
    return box_prism(element_id, st.id, part, layer, material, index, c, U, V, Z,
                     (u1 - u0) / 2, (v1 - v0) / 2, (z1 - z0) / 2)


# ----------------------------------------------------------------- truss geometry


def truss_node_size(depth: float, spacing: float, chord: float, web: float) -> float:
    """Smallest node-block side that keeps every diagonal's footprint on one node
    face and clear of the chord or vertical on that face (FR-SG-2)."""
    s = max(chord, web) + 2 * NODE_MARGIN
    while s < min(depth, spacing) / 2:
        if _node_ok(s, depth, spacing, chord, web):
            return round(math.ceil(s * 100) / 100, 2)
        s += 0.005
    raise ValueError(f"no node size fits depth {depth}, spacing {spacing}")


def _node_ok(s: float, depth: float, spacing: float, chord: float, web: float) -> bool:
    if not _node_ok_raw(s, depth, spacing, chord, web):
        return False
    s2 = round(math.ceil(s * 100) / 100, 2)
    return _node_ok_raw(s2, depth, spacing, chord, web)


def _node_ok_raw(s: float, depth: float, spacing: float, chord: float, web: float) -> bool:
    dz, du = depth - s, spacing
    if dz <= 0:
        return False
    th = math.atan2(dz, du)
    if abs(th - math.pi / 4) < 1e-3:
        return False
    if th < math.pi / 4:  # exits the side (u) face, where the chord sits
        off, half, other = (s / 2) * math.tan(th), (web / 2) / math.cos(th), chord / 2
    else:  # exits the bottom or top (z) face, where the vertical sits
        off, half, other = (s / 2) / math.tan(th), (web / 2) / math.sin(th), web / 2
    return off - half >= other + NODE_MARGIN and off + half <= s / 2 - NODE_MARGIN


def _truss_prisms(st: Structure, sp: Span) -> list[Prism]:
    pl = st.placement
    _, U, V, Z = frame_axes(pl)
    n, s, c, w = sp.n_panels, sp.node, sp.chord, sp.web
    p = sp.length / n
    need = truss_node_size(sp.depth, p, c, w)
    if s + 1e-9 < need:
        raise ValueError(f"{sp.id}: node {s} smaller than the {need} m its diagonals need (FR-SG-2)")
    zt, zb = sp.top_z - s / 2, sp.top_z - sp.depth + s / 2
    vf, vk = sp.width / 2 - s / 2, -(sp.width / 2 - s / 2)
    us = [sp.u_start + i * p for i in range(n + 1)]
    rows = [(vf, zt), (vk, zt), (vf, zb), (vk, zb)]
    out: list[Prism] = []
    k = 0

    def add(pr: Prism) -> None:
        out.append(pr)

    for i, u in enumerate(us):
        for (v, z) in rows:
            add(_local_box(st, sp.id, "node", "S3", "galvanized_steel", k, u - s / 2, u + s / 2, v - s / 2, v + s / 2,
                           z - s / 2, z + s / 2))
            k += 1
    for i in range(n):  # chords along u between node faces
        for (v, z) in rows:
            add(_local_box(st, sp.id, "chord", "S3", "galvanized_steel", k, us[i] + s / 2, us[i + 1] - s / 2,
                           v - c / 2, v + c / 2, z - c / 2, z + c / 2))
            k += 1
    for u in us:  # verticals in both faces, struts across the top and bottom
        for v in (vf, vk):
            add(_local_box(st, sp.id, "web", "S3", "galvanized_steel", k, u - w / 2, u + w / 2, v - w / 2, v + w / 2,
                           zb + s / 2, zt - s / 2))
            k += 1
        for z in (zt, zb):
            add(_local_box(st, sp.id, "strut", "S3", "galvanized_steel", k, u - w / 2, u + w / 2, vk + s / 2,
                           vf - s / 2, z - w / 2, z + w / 2))
            k += 1
    for i in range(n):  # diagonals, alternating, in both faces
        za, zb_ = (zt, zb) if i % 2 == 0 else (zb, zt)
        for v in (vf, vk):
            a = local_point(pl, us[i], v, za)
            b = local_point(pl, us[i + 1], v, zb_)
            add(_diagonal(st, sp, k, a, b, U, V, Z, s, w))
            k += 1
    return out


def _diagonal(st, sp, k, a, b, U, V, Z, s, w) -> Prism:
    axis = b - a
    axis /= np.linalg.norm(axis)
    du, dz = float(axis @ U), float(axis @ Z)
    if abs(du) >= abs(dz):  # leaves node a through its +u face, enters node b through its -u face
        na, nb = U * math.copysign(1, du), -U * math.copysign(1, du)
    else:
        na, nb = Z * math.copysign(1, dz), -Z * math.copysign(1, dz)
    e2 = V.copy()
    e1 = np.cross(e2, axis)
    prof = np.array([[-w / 2, -w / 2], [w / 2, -w / 2], [w / 2, w / 2], [-w / 2, w / 2]])
    start = (a + na * s / 2, -na)
    end = (b + nb * s / 2, -nb)
    return Prism(sp.id, st.id, "web", "S3", "galvanized_steel", k, a, e1, e2, axis, prof, start, end)


def _tube_prisms(st: Structure, sp: Span) -> list[Prism]:
    pl = st.placement
    _, U, V, Z = frame_axes(pl)
    r, s = sp.depth / 2, sp.node
    if s + 1e-9 < sp.depth + 2 * NODE_MARGIN:
        raise ValueError(f"{sp.id}: node {s} narrower than the tube {sp.depth}")
    zc = sp.top_z - r
    out = []
    k = 0
    for u in (sp.u_start, sp.u_end):
        out.append(_local_box(st, sp.id, "node", "S3", "galvanized_steel", k, u - s / 2, u + s / 2, -s / 2, s / 2,
                              zc - s / 2, zc + s / 2))
        k += 1
    ang = (np.arange(TUBE_SIDES) + 0.5) * 2 * math.pi / TUBE_SIDES
    rr = r / math.cos(math.pi / TUBE_SIDES)  # circumscribed: the polygon holds the true circle
    prof = np.column_stack([rr * np.cos(ang), rr * np.sin(ang)])
    a = local_point(pl, sp.u_start + s / 2, 0.0, zc)
    b = local_point(pl, sp.u_end - s / 2, 0.0, zc)
    out.append(Prism(sp.id, st.id, "tube", "S3", "galvanized_steel", k, a, V, Z, U, prof, (a, -U), (b, U)))
    return out


def _round_profile(r: float) -> np.ndarray:
    ang = (np.arange(TUBE_SIDES) + 0.5) * 2 * math.pi / TUBE_SIDES
    rr = r / math.cos(math.pi / TUBE_SIDES)  # circumscribed: the polygon holds the true circle
    return np.column_stack([rr * np.cos(ang), rr * np.sin(ang)])


def _arm_prisms(st: Structure, sp: Span) -> list[Prism]:
    """A cantilever, butterfly or mast arm (FR-SG-1, FR-SG-2): one round tube of diameter `depth`
    with its top at top_z, a node block of side `node` on each upright under the arm, and the
    tube cut flush to the node faces. Arms reach from u_start to u_end; an end at an upright
    stops on its node."""
    pl = st.placement
    _, U, V, Z = frame_axes(pl)
    r, s = sp.depth / 2, sp.node
    if s + 1e-9 < sp.depth + 2 * NODE_MARGIN:
        raise ValueError(f"{sp.id}: node {s} narrower than the arm {sp.depth}")
    zc = sp.top_z - r
    nodes = sorted(su.u for su in st.supports if sp.u_start - 1e-9 <= su.u <= sp.u_end + 1e-9)
    out: list[Prism] = []
    for k, u in enumerate(nodes):
        out.append(_local_box(st, sp.id, "node", "S3", "galvanized_steel", k, u - s / 2, u + s / 2, -s / 2, s / 2,
                              zc - s / 2, zc + s / 2))
    cuts = [sp.u_start] + [b for u in nodes for b in (u - s / 2, u + s / 2)] + [sp.u_end]
    prof = _round_profile(r)
    k = len(nodes)
    for a, b in zip(cuts[::2], cuts[1::2]):
        a, b = max(a, sp.u_start), min(b, sp.u_end)
        if b - a < 0.05:
            continue
        pa, pb = local_point(pl, a, 0.0, zc), local_point(pl, b, 0.0, zc)
        out.append(Prism(sp.id, st.id, "arm", "S3", "galvanized_steel", k, pa, V, Z, U, prof, (pa, -U), (pb, U)))
        k += 1
    return out


def span_bottom(sp: Span) -> float:
    """Lowest point of the span's end nodes: where supports stop."""
    if sp.kind == "truss":
        return sp.top_z - sp.depth
    return sp.top_z - sp.depth / 2 - sp.node / 2


def front_face(sp: Span) -> float:
    """|v| of the span's outer face, where panels mount."""
    return sp.width / 2 if sp.kind == "truss" else sp.depth / 2


def _support_prisms(st: Structure, su: Support) -> list[Prism]:
    """Square legs (sign bridges, ground-sign posts) or round poles (FR-SG-1) in POLE_FAMILIES."""
    out = []
    h = su.size / 2
    vs = [0.0] if su.legs == 1 else [-su.leg_spacing / 2, su.leg_spacing / 2]
    if st.family in POLE_FAMILIES:
        _, U, V, Z = frame_axes(st.placement)
        prof = _round_profile(h)
        for k, v in enumerate(vs):
            a = local_point(st.placement, su.u, v, su.base_z)
            b = local_point(st.placement, su.u, v, su.top_z)
            out.append(Prism(su.id, st.id, "pole", "S2", "galvanized_steel", k, a, U, V, Z, prof, (a, -Z), (b, Z)))
        return out
    for k, v in enumerate(vs):
        out.append(_local_box(st, su.id, "support_leg", "S2", "galvanized_steel", k, su.u - h, su.u + h, v - h, v + h,
                              su.base_z, su.top_z))
    return out


def structure_prisms(st: Structure) -> list[Prism]:
    """Every template part of a structure as convex prisms (waterfall excluded)."""
    out: list[Prism] = []
    for sp in st.spans:
        if sp.kind == "truss":
            out += _truss_prisms(st, sp)
        elif sp.kind == "tube":
            out += _tube_prisms(st, sp)
        elif sp.kind == "arm":
            out += _arm_prisms(st, sp)
        else:
            raise ValueError(f"unknown span kind {sp.kind}")
    for su in st.supports:
        out += _support_prisms(st, su)
    panel_part = "face" if st.family in FACE_FAMILIES else "panel"
    for pn in st.panels:
        v0, v1 = sorted((pn.side * pn.v_back, pn.side * (pn.v_back + pn.thickness)))
        out.append(_local_box(st, pn.id, panel_part, "S4", _panel_material(pn.kind), -1,
                              pn.u_center - pn.width / 2, pn.u_center + pn.width / 2, v0, v1,
                              pn.top_z - pn.height, pn.top_z))
    for at in st.attachments:
        part, mat = ATTACHMENT_PARTS.get(at.kind, ("attachment", "equipment_housing"))
        out.append(_local_box(st, at.id, part, "S5", mat, -1, at.u - at.du / 2, at.u + at.du / 2,
                              at.v - at.dv / 2, at.v + at.dv / 2, at.z - at.dz / 2, at.z + at.dz / 2))
    for ft in st.footings:
        out.append(_local_box(st, ft.id, "footing", "S6", "concrete", -1, ft.u - ft.du / 2, ft.u + ft.du / 2,
                              ft.v - ft.dv / 2, ft.v + ft.dv / 2, ft.bottom_z, ft.top_z))
    return out


def _panel_material(kind: str) -> str:
    return {"sign": "aluminum_sign_face", "billboard": "billboard_flex_face", "dms": "dms_front"}.get(kind, "aluminum_sign_face")


def waterfall_columns(obj: WaterfallObject, structure_id: str) -> list[Prism]:
    """Each waterfall cell as a box column from bottom to top (S9)."""
    c, s = math.cos(obj.heading), math.sin(obj.heading)
    A, B, Z = np.array([c, s, 0.0]), np.array([-s, c, 0.0]), np.array([0.0, 0.0, 1.0])
    out = []
    for k, cell in enumerate(obj.cells):
        a = (cell.i + 0.5) * obj.cell
        b = (cell.j + 0.5) * obj.cell
        ctr = np.array([obj.x, obj.y, 0.0]) + a * A + b * B + np.array([0, 0, (cell.top + cell.bottom) / 2])
        out.append(box_prism(obj.id, structure_id, "waterfall", "S9", "unknown_rigid", k, ctr, A, B, Z,
                             obj.cell / 2, obj.cell / 2, (cell.top - cell.bottom) / 2))
    return out


def consistent_supports(st: Structure) -> None:
    """Put each support under its span end: u at the end node, top at the span's
    bottom, two-leg spacing under the truss node rows. Mutates in place."""
    if not st.spans:
        return
    sp = st.spans[0]
    if sp.kind == "arm":  # an upright stays where it stands and stops under its arm node
        for su in st.supports:
            su.top_z = span_bottom(sp)
            su.size = min(su.size, sp.node - 2 * NODE_MARGIN)
        return
    for su in st.supports:
        end = sp.u_start if abs(su.u - sp.u_start) <= abs(su.u - sp.u_end) else sp.u_end
        su.u = end
        su.top_z = span_bottom(sp)
        if sp.kind == "truss" and su.legs == 2:
            su.leg_spacing = sp.width - sp.node
        su.size = min(su.size, sp.node)


# ----------------------------------------------------------------- convex overlap


def _edges(p: Prism) -> np.ndarray:
    v = p.vertices()
    k = len(p.profile)
    e = []
    for i in range(k):
        j = (i + 1) % k
        e.append(v[j] - v[i])
        e.append(v[k + j] - v[k + i])
        e.append(v[k + i] - v[i])
    e = np.array(e)
    nrm = np.linalg.norm(e, axis=1)
    return e[nrm > 1e-12] / nrm[nrm > 1e-12, None]


def overlap_depth(a: Prism, b: Prism) -> float:
    """Smallest penetration over the separating axes; <= 0 means interiors are disjoint."""
    va, vb = a.vertices(), b.vertices()
    lo_a, hi_a = va.min(0), va.max(0)
    lo_b, hi_b = vb.min(0), vb.max(0)
    if np.any(hi_a <= lo_b) or np.any(hi_b <= lo_a):
        return float(min((hi_a - lo_b).min(), (hi_b - lo_a).min()))
    axes = [a.planes()[0], b.planes()[0]]
    ea, eb = _edges(a), _edges(b)
    cr = np.cross(ea[:, None, :], eb[None, :, :]).reshape(-1, 3)
    nrm = np.linalg.norm(cr, axis=1)
    axes.append(cr[nrm > 1e-9] / nrm[nrm > 1e-9, None])
    ax = np.vstack(axes)
    pa, pb = va @ ax.T, vb @ ax.T
    depth = np.minimum(pa.max(0) - pb.min(0), pb.max(0) - pa.min(0))
    return float(depth.min())
