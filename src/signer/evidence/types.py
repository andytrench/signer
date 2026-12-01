"""Evidence contract: what stages 2 and 3 hand to every later stage."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from signer.model.schema import Context, Exclusion


class Label(IntEnum):
    UNASSIGNED = 0
    GROUND = 1  # road or bare earth, part of the reference surface
    BELOW_BAND = 2  # non-ground, too low to be in scope (barriers, curbs, shrubs under 2 m)
    VEHICLE = 3
    TRANSIENT = 4  # absent from a strip that should have seen it (FR-EV-1a)
    VEGETATION = 5
    WIRE = 6
    BRIDGE = 7
    BUILDING = 8
    NOISE = 9
    STATIC = 10  # a static return in the overhead or roadside band: must be explained (AC-H8)


LABEL_REASON = {
    Label.VEHICLE: "vehicle",
    Label.TRANSIENT: "transient",
    Label.VEGETATION: "vegetation",
    Label.WIRE: "wire",
    Label.BRIDGE: "bridge",
    Label.BUILDING: "building",
    Label.NOISE: "noise",
    Label.BELOW_BAND: "out_of_scope",
}


@dataclass
class Cluster:
    """A connected group of non-ground returns (FR-EV-2)."""

    id: str  # stable_id("cl", ...) from rounded centroid and point count
    index: np.ndarray  # point indices into the unit PointSet, sorted
    label: Label
    band: str  # "overhead" (mostly over the travel envelope) or "roadside"
    centroid: tuple[float, float, float]
    bbox: tuple[float, float, float, float, float, float]
    has_min: float
    has_max: float
    envelope_share: float  # share of the cluster's points over the travel envelope
    manmade: float  # FR-EV-3 probability of a man-made rigid structure
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class FacePatch:
    """A near-vertical planar patch seen at off-nadir angles (FR-EV-6)."""

    cluster_id: str
    center: tuple[float, float, float]
    normal_heading: float  # plan direction of the face normal, radians CCW from east
    width: float
    z_min: float
    z_max: float
    points: int


@dataclass
class Evidence:
    context: Context
    has: np.ndarray  # per point height above the reference surface (NaN off the grid)
    label: np.ndarray  # per point Label (int8)
    static: list[Cluster]  # label STATIC: go on to stage 4
    excluded: list[Cluster]  # every other cluster, with its label as the reason
    faces: list[FacePatch] = field(default_factory=list)
    # per point: held out of template fitting for AC-A1..A3 (D-011); fit and complete
    # stages must ignore these points; waterfall uses them only to decide that a cell exists
    holdout: np.ndarray | None = None
    density_overhead: float | None = None  # returns per m^2 in the overhead band over the envelope
    flags: list[str] = field(default_factory=list)

    def exclusions(self) -> list[Exclusion]:
        out = []
        for c in self.excluded:
            out.append(Exclusion(c.id, LABEL_REASON.get(c.label, "noise"), len(c.index), c.centroid, c.bbox))
        return sorted(out, key=lambda e: e.id)
