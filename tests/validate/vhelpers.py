"""Fixtures for the validate lane: meshes straight from template prisms, a model
hand-built from the synthetic truth structures, hand-built Evidence and references."""

from __future__ import annotations

import numpy as np
import pytest

from signer.evidence.types import Cluster, Evidence, Label
from signer.model import parts as P
from signer.model import synthetic as S
from signer.model.frame import Frame
from signer.model.mesh import Mesh
from signer.model.points import PointSet
from signer.model.provenance import Source
from signer.model.schema import Context, Grid, SignerModel, UnitRecord
from signer.validate.geometry import make_part
from signer.validate.references import RefStructure, RefVehicle, SiteReferences

BOX_V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
BOX_F = np.array([[0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])


def mesh_of(vertices, faces, mid="m", sid="s", source=Source.MEASURED, confidence=0.9, part="attachment",
            layer="S5") -> Mesh:
    return Mesh(mid, mid, sid, "UNK-OH", layer, part, "unknown_rigid", "conductor", source, confidence,
                vertices, faces)


def prism_mesh(pr: P.Prism, family: str = "OH-TRUSS") -> Mesh:
    return Mesh(pr.mesh_id, pr.element_id, pr.structure_id, family, pr.layer, pr.part, pr.material, "conductor",
                Source.MEASURED, 0.9, pr.vertices(), pr.faces())


def model_meshes(model: SignerModel) -> list[Mesh]:
    out = []
    for st in model.structures:
        out += [prism_mesh(pr, st.family) for pr in P.structure_prisms(st)]
        for obj in st.waterfall:
            out += [prism_mesh(pr, st.family) for pr in P.waterfall_columns(obj, st.id)]
    return out


def _aoi(frame: Frame) -> list[float]:
    cs = np.array([S.road_point(0, -S.HALF_SWATH), S.road_point(0, S.HALF_SWATH),
                   S.road_point(S.ROAD_LENGTH, -S.HALF_SWATH), S.road_point(S.ROAD_LENGTH, S.HALF_SWATH)])
    lon, lat = frame.to_lonlat(cs[:, 0], cs[:, 1])
    return [float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())]


def make_context(cell: float = 0.5) -> Context:
    """Surface, envelope and floor sampled from the synthetic terrain at cell centres."""
    pts = np.array([S.road_point(s, o) for s in (90.0, 390.0) for o in (-35.0, 35.0)])
    x0, y0 = np.floor(pts.min(axis=0))
    x1, y1 = np.ceil(pts.max(axis=0))
    nx, ny = int((x1 - x0) / cell), int((y1 - y0) / cell)
    cx = x0 + (np.arange(nx) + 0.5) * cell
    cy = y0 + (np.arange(ny) + 0.5) * cell
    gx, gy = np.meshgrid(cx, cy)
    surf = S.SyntheticScene.ground_z(gx, gy)
    _, o = S.to_road(gx, gy)
    env = (np.abs(o) <= S.HALF_WIDTH + 0.5).astype(float)
    floor = surf + 5.2 * env
    return Context(Grid.from_array(x0, y0, cell, surf), Grid.from_array(x0, y0, cell, env),
                   Grid.from_array(x0, y0, cell, floor), ["waterfall.floor", "waterfall.floor_roadside"])


@pytest.fixture(scope="session")
def context() -> Context:
    return make_context()


@pytest.fixture
def truth_model(context) -> SignerModel:
    frame = Frame(*S.ANCHOR)
    sts = [S.truss_structure(), S.tube_structure(), S.unknown_overhead(), S.unknown_roadside()]
    for k, st in enumerate(sts):
        st.cluster_ids = [f"cl_{k}"]
    return SignerModel(UnitRecord("synthetic", _aoi(frame), "synthetic", 2021, "QL1"), frame, context=context,
                       structures=sts)


def points_of(xyz) -> PointSet:
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    n = len(xyz)
    i = np.zeros(n, dtype=np.int32)
    return PointSet(xyz[:, 0], xyz[:, 1], xyz[:, 2], i, i + 1, i + 1, i, np.zeros(n), np.zeros(n), i + 1)


def evidence_for(model: SignerModel, extra_static=(), vehicle_points=()):
    """Static returns on the top surface above the plan centre of every template part (one
    cluster per structure, every other point held out), plus optional extra static and
    vehicle points."""
    xyz, clusters = [], []
    for k, st in enumerate(model.structures):
        start = len(xyz)
        for pr in P.structure_prisms(st):
            c = pr.vertices().mean(axis=0)
            _, top = make_part(st, pr, None).vertical([c[0]], [c[1]])
            xyz.append([c[0], c[1], float(top[0]) - 1e-4])
        clusters.append((f"cl_{k}", np.arange(start, len(xyz)), "overhead"))
    if len(extra_static):
        start = len(xyz)
        xyz += [list(p) for p in extra_static]
        clusters.append(("cl_0", np.arange(start, len(xyz)), "overhead"))
    vstart = len(xyz)
    xyz += [list(p) for p in vehicle_points]
    pts = points_of(xyz)
    label = np.full(len(pts), int(Label.STATIC), dtype=np.int8)
    label[vstart:] = int(Label.VEHICLE)
    static = []
    for cid, idx, band in clusters:
        sub = pts.xyz[idx]
        static.append(Cluster(cid, idx, Label.STATIC, band, tuple(sub.mean(0)), (*sub.min(0), *sub.max(0)),
                              0.0, 10.0, 1.0, 1.0))
    excluded = []
    if len(vehicle_points):
        idx = np.arange(vstart, len(pts))
        sub = pts.xyz[idx]
        excluded.append(Cluster("cl_veh", idx, Label.VEHICLE, "overhead", tuple(sub.mean(0)),
                                (*sub.min(0), *sub.max(0)), 0.0, 4.0, 1.0, 0.0))
    has = np.zeros(len(pts))
    holdout = (np.arange(len(pts)) % 2 == 0) & (label == int(Label.STATIC))
    return pts, Evidence(model.context, has, label, static, excluded, holdout=holdout)


def references_for(model: SignerModel, reviewed: bool = True, vehicles=None) -> SiteReferences:
    f = model.frame
    structures, unknowns = [], []
    for st in model.structures:
        if st.family in ("OH-TRUSS", "OH-TUBE"):
            lon, lat = f.to_lonlat(st.placement.x, st.placement.y)
            sup = [f.to_lonlat(*st.placement.to_unit(su.u, 0.0)) for su in st.supports]
            structures.append(RefStructure(f"ref_{st.id}", st.family, (float(lon), float(lat)),
                                           [(float(a), float(b)) for a, b in sup], st.spans[0].length,
                                           st.spans[0].top_z))
        else:
            lo = np.min([pr.bounds()[0] for pr in P.structure_prisms(st)], axis=0)
            hi = np.max([pr.bounds()[1] for pr in P.structure_prisms(st)], axis=0)
            lon, lat = f.to_lonlat((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
            unknowns.append(RefStructure(f"ref_{st.id}", st.family, (float(lon), float(lat)), unknown=True))
    vs = []
    for v in vehicles if vehicles is not None else S.vehicles():
        lon, lat = f.to_lonlat(v["x"], v["y"])
        vs.append(RefVehicle(v["id"], (float(lon), float(lat)), v["strip"] + 1))
    return SiteReferences("synthetic", reviewed, "test" if reviewed else None, structures, unknowns, reviewed,
                          "test" if reviewed else None, vs, True, True)
