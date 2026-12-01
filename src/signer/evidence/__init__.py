"""Stages 2 and 3: reference surface, vehicle rejection, clustering (FR-PN-2, FR-PN-3, FR-EV-1 to FR-EV-6).

Contract:

    run(points: PointSet, roads: list[Road], book: RuleBook, *, cell: float = 1.0) -> Evidence
"""

from __future__ import annotations

import numpy as np

from signer.evidence.classify import make_cluster
from signer.evidence.clusters import absorb_fragments, candidates, chain_wires, components
from signer.evidence.faces import find_faces
from signer.evidence.holdout import holdout_mask
from signer.evidence.persistence import strip_persistence
from signer.evidence.surface import build_context, in_envelope, reference_surface
from signer.evidence.types import Cluster, Evidence, FacePatch, Label
from signer.model.serialize import stable_id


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
    lab = absorb_fragments(xyz, components(xyz, ~env, book), book)
    lab, wires = chain_wires(xyz, has[cand], lab, book)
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
                              book, wire_chained=int(lab[g[0]]) in wires)
            clusters.append(cl)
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
