"""Stages 2 and 3: reference surface, vehicle rejection, clustering (FR-PN-2, FR-PN-3, FR-EV-1 to FR-EV-6).

Contract:

    run(points: PointSet, roads: list[Road], book: RuleBook, *, cell: float = 1.0) -> Evidence
"""

from __future__ import annotations

import numpy as np

from signer.evidence import params
from signer.evidence.classify import label_cluster, make_cluster
from signer.evidence.clusters import absorb_fragments, candidates, chain_wires, components
from signer.evidence.faces import find_faces
from signer.evidence.holdout import holdout_mask
from signer.evidence.persistence import strip_persistence
from signer.evidence.surface import build_context, in_envelope, reference_surface
from signer.evidence.types import Cluster, Evidence, FacePatch, Label
from signer.evidence.vegetation import VegIndex, point_vegetation
from signer.model.serialize import stable_id

VEG_PASSES = 2


def run(points, roads, book, *, cell: float = 1.0) -> Evidence:
    n = len(points)
    surface, flags = reference_surface(points, cell, book)
    context, envelope = build_context(surface, roads, book)
    has = points.z - surface.bilinear(points.x, points.y)

    label = np.full(n, Label.UNASSIGNED, dtype=np.int8)
    cand = candidates(points, has, book)
    ground = np.zeros(n, dtype=bool)
    ground[points.classification == 2] = True
    if not ground.any():
        ground[np.isfinite(has)] = True
    ground[cand] = False
    label[ground] = Label.GROUND

    xyz = np.column_stack([points.x[cand], points.y[cand], points.z[cand]])
    env = in_envelope(envelope, xyz[:, 0], xyz[:, 1])
    seed, vf = point_vegetation(xyz, has[cand], points.classification[cand], book)
    veg = np.flatnonzero(seed)
    lv = components(xyz[veg], np.zeros(len(veg), bool), book)
    if len(veg):  # small seed groups (a box corner, a truck edge) are not canopy: judge them as clusters
        small = np.bincount(lv)[lv] < params.value(book, "veg.seed_cluster_min")
        seed[veg[small]] = False
        veg, lv = veg[~small], lv[~small]
    rest = np.flatnonzero(~seed)
    lab = np.zeros(len(cand), dtype=np.int64)
    wires: set[int] = set()
    if len(rest):
        lr = absorb_fragments(xyz[rest], components(xyz[rest], ~env[rest], book), book)
        lr, wires = chain_wires(xyz[rest], has[cand][rest], lr, book)
        lab[rest] = lr
    if len(veg):
        lab[veg] = lv + (lab.max() + 1 if len(rest) else 0)
    contact = np.ones(len(cand), dtype=bool)
    seeds_index = VegIndex(xyz[veg], book)
    contact[rest] = seeds_index.contact(xyz[rest])
    under = seeds_index.under(xyz)
    covered, persistent = strip_persistence(points, cand, book)
    if len(np.unique(points.point_source_id)) < 2:
        flags.append("FR-EV-1a:single_strip")
    multi = points.number_of_returns[cand] > 1

    clusters: list[Cluster] = []
    if len(cand):
        order = np.argsort(lab, kind="stable")
        starts = np.flatnonzero(np.r_[True, lab[order][1:] != lab[order][:-1]])
        for g in np.split(order, starts[1:]):
            g = np.sort(g)
            cl = make_cluster(cand[g], xyz[g], has[cand][g], env[g], multi[g], covered[g], persistent[g], roads,
                              book, wire_chained=not seed[g[0]] and int(lab[g[0]]) in wires,
                              veg={"contact": contact[g], "under": under[g], "scatter": vf["scatter_smooth"][g]},
                              seeds=bool(seed[g[0]]))
            clusters.append(cl)
    _grow_vegetation(clusters, cand, xyz, book)
    _unique_ids(clusters)
    clusters.sort(key=lambda c: c.id)
    for cl in clusters:
        label[cl.index] = cl.label

    static = [c for c in clusters if c.label == Label.STATIC]
    excluded = [c for c in clusters if c.label != Label.STATIC]
    faces: list[FacePatch] = []
    for cl in static:
        faces += find_faces(cl.id, np.column_stack([points.x[cl.index], points.y[cl.index], points.z[cl.index]]),
                            book)
    holdout = holdout_mask(n, points.x, points.y, static, book)
    return Evidence(context, has, label, static, excluded, faces, holdout, _density(points, has, context, book),
                    sorted(set(flags)))


def _grow_vegetation(clusters: list[Cluster], cand: np.ndarray, xyz: np.ndarray, book) -> None:
    """FR-EV-3: re-judge static clusters against every vegetation cluster, not only seeds,
    so understory and trunks under a crown that was found at cluster level follow it."""
    row = np.full(int(cand.max()) + 1 if len(cand) else 0, -1)
    row[cand] = np.arange(len(cand))
    for _ in range(VEG_PASSES):
        veg = np.concatenate([row[c.index] for c in clusters if c.label == Label.VEGETATION] or [np.zeros(0, int)])
        index = VegIndex(xyz[veg], book)
        changed = False
        for cl in clusters:
            if cl.label != Label.STATIC:
                continue
            r = row[cl.index]
            cl.features["veg_contact"] = float(index.contact(xyz[r]).mean())
            cl.features["veg_under"] = float(index.under(xyz[r]).mean())
            cl.features["veg_canopy"] = float(index.canopy(xyz[r]).mean())
            cl.label = label_cluster(cl, xyz[r], False, book)
            changed |= cl.label != Label.STATIC
        if not changed:
            return


def _unique_ids(clusters: list[Cluster]) -> None:
    """Content ids can collide only for identical rounded centroids and counts; suffix by first index."""
    seen: dict[str, int] = {}
    for c in sorted(clusters, key=lambda c: int(c.index[0])):
        if c.id in seen:
            c.id = stable_id("cl", c.id, int(c.index[0]))
        seen[c.id] = 1


def _density(points, has, context, book) -> float | None:
    """FR-PN-3, FR-IN-2: returns per m^2 in the overhead band over envelope cells that contain any."""
    lo, hi = book.value("band.overhead_low"), book.value("band.overhead_high")
    band = np.isfinite(has) & (has >= lo) & (has <= hi)
    env = context.envelope
    i, j = env.index(points.x[band], points.y[band])
    e = env.array()
    ok = (i >= 0) & (i < env.nx) & (j >= 0) & (j < env.ny)
    i, j = i[ok], j[ok]
    on = e[j, i] > 0.5
    if not on.any():
        return None
    cells = len(np.unique(j[on] * env.nx + i[on]))
    return float(on.sum() / (cells * env.cell * env.cell))


__all__ = ["Cluster", "Evidence", "FacePatch", "Label", "run"]
