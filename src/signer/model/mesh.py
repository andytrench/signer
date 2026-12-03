"""Mesh contract between solids, assets, validate and export (FR-DM-2).

A Mesh is one closed body generated from one model element. It is never the
source of truth; regenerate it from the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from signer.model.provenance import Source

LAYERS = {"S0", "S2", "S3", "S4", "S5", "S6", "S9"}  # S0: whole-structure bodies (coarse LOD envelopes)
RF_CLASSES = {"conductor", "dielectric", "composite"}
PARTS = {
    "support_leg",
    "node",
    "chord",
    "web",
    "strut",
    "tube",
    "panel",
    "catwalk",
    "attachment",
    "footing",
    "waterfall",
    "envelope",
    "pole",  # POLE-ARM, OH-CANT and OH-BFLY uprights
    "arm",  # cantilever, butterfly and mast arms
    "face",  # billboard and ground-sign faces
    "frame",  # billboard and ground-sign face frames and stringers
    "enclosure",  # DMS boxes
    "head",  # signal, camera and equipment heads
    "light",  # sign and billboard lights
}


@dataclass
class Mesh:
    id: str  # f"{element_id}:{part}" or with ":<n>" suffix
    element_id: str
    structure_id: str
    family: str
    layer: str
    part: str
    material: str  # semantic material slot (FR-AS-5)
    rf_class: str  # FR-AS-6
    source: Source
    confidence: float
    vertices: np.ndarray  # (N, 3) float64, unit frame
    faces: np.ndarray  # (M, 3) int64, counter-clockwise seen from outside
    normals: np.ndarray | None = None  # (M, 3, 3) per face corner (FR-AS-3)
    uv0: np.ndarray | None = None  # (M, 3, 2) metres (FR-AS-4)
    uv1: np.ndarray | None = None  # (M, 3, 2) atlas in [0, 1]
    flags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.layer not in LAYERS:
            raise ValueError(f"unknown layer {self.layer}")
        if self.part not in PARTS:
            raise ValueError(f"unknown part {self.part}")
        if self.rf_class not in RF_CLASSES:
            raise ValueError(f"unknown rf_class {self.rf_class}")
        self.source = Source(self.source)
        self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        for name in ("normals", "uv0", "uv1"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, np.asarray(value, dtype=np.float64))

    @property
    def triangles(self) -> int:
        return len(self.faces)
