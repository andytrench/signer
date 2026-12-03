"""The section 5 schema: layers S0 to S9.

Geometry of a structure lives in its own frame (S1): origin at the span
midpoint in plan, axis u along the span (from support A to support B, the
placement heading), axis v = u rotated +90 degrees in plan (along the road),
z absolute (NAVD88). Template parts are boxes and prisms in that frame; see
`signer.model.parts` for the one decomposition every consumer uses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from signer.model.frame import Frame
from signer.model.provenance import Provenance

SCHEMA_VERSION = "0.1"

FAMILIES = (
    "OH-TRUSS",
    "OH-TUBE",
    "OH-CANT",
    "OH-BFLY",
    "OH-BRDG",
    "OH-TOLL",
    "OH-DMS",
    "TP-CANOPY",
    "BB",
    "GM-LARGE",
    "POLE-ARM",
    "UNK-OH",
    "UNK-RS",
)
# families with a template: milestones 1 and 2 (D-001, D-018), then the Boston families (D-031)
TEMPLATED = ("OH-TRUSS", "OH-TUBE", "OH-TOLL", "POLE-ARM", "OH-CANT", "OH-BFLY", "GM-LARGE", "BB")
# family -> template and rule family. A DMS enclosure is a part of the overhead family that carries
# it (D-031), so OH-DMS has no template of its own.
TEMPLATE_OF = {"OH-TRUSS": "OH-TRUSS", "OH-TUBE": "OH-TUBE", "OH-TOLL": "OH-TRUSS", "POLE-ARM": "POLE-ARM",
               "OH-CANT": "OH-CANT", "OH-BFLY": "OH-BFLY", "GM-LARGE": "GM-LARGE", "BB": "BB"}
BRIDGE_TEMPLATES = ("OH-TRUSS", "OH-TUBE")  # spans on two end supports (signer.fit.template)
ARM_FAMILIES = ("POLE-ARM", "OH-CANT", "OH-BFLY")  # one upright carrying arms (signer.fit.families)
FACE_FAMILIES = ("GM-LARGE", "BB")  # faces on posts or poles (signer.fit.families)
POLE_FAMILIES = ("POLE-ARM", "OH-CANT", "OH-BFLY", "BB")  # supports rendered as round poles
UNKNOWN = ("UNK-OH", "UNK-RS")

EXCLUSION_REASONS = ("vehicle", "transient", "vegetation", "wire", "bridge", "building", "noise", "out_of_scope")


# ----------------------------------------------------------------- context (S7)


@dataclass
class Grid:
    """A regular plan grid in the unit frame. values[j * nx + i] is cell (i, j);
    cell (i, j) covers x in [x0 + i*cell, x0 + (i+1)*cell), same for y. None is no data."""

    x0: float
    y0: float
    cell: float
    nx: int
    ny: int
    values: list[float | None]

    def array(self) -> np.ndarray:
        a = np.array([np.nan if v is None else v for v in self.values], dtype=float)
        return a.reshape(self.ny, self.nx)

    @classmethod
    def from_array(cls, x0: float, y0: float, cell: float, a: np.ndarray) -> Grid:
        a = np.asarray(a, dtype=float)
        vals = [None if not np.isfinite(v) else round(float(v), 4) for v in a.ravel()]
        return cls(x0, y0, cell, int(a.shape[1]), int(a.shape[0]), vals)

    def index(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        i = np.floor((np.asarray(x, float) - self.x0) / self.cell).astype(int)
        j = np.floor((np.asarray(y, float) - self.y0) / self.cell).astype(int)
        return i, j

    def sample(self, x, y) -> np.ndarray:
        """Nearest-cell value at (x, y); NaN outside the grid or where empty."""
        a = self.array()
        i, j = self.index(x, y)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        out = np.full(np.shape(i), np.nan)
        out[ok] = a[j[ok], i[ok]]
        return out

    def bilinear(self, x, y) -> np.ndarray:
        """Bilinear value through cell centres, NaN where a corner is empty."""
        a = self.array()
        fx = (np.asarray(x, float) - self.x0) / self.cell - 0.5
        fy = (np.asarray(y, float) - self.y0) / self.cell - 0.5
        i0 = np.clip(np.floor(fx).astype(int), 0, self.nx - 2)
        j0 = np.clip(np.floor(fy).astype(int), 0, self.ny - 2)
        tx = np.clip(fx - i0, 0.0, 1.0)
        ty = np.clip(fy - j0, 0.0, 1.0)
        v00, v10 = a[j0, i0], a[j0, i0 + 1]
        v01, v11 = a[j0 + 1, i0], a[j0 + 1, i0 + 1]
        return (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty


@dataclass
class Road:
    """A road from vectors, registered into the unit frame (S7 context)."""

    id: str
    osm_ids: list[int]
    highway: str
    coords: list[tuple[float, float]]
    width: float  # pavement plus shoulders, both sides, m
    oneway: bool = False
    lanes: int | None = None
    prov: Provenance | None = None


@dataclass
class Context:
    """Reference surface, travel envelope and clearance floor (S7, FR-PN-2, FR-SG-9).

    surface: road surface where a road is, otherwise bare earth.
    envelope: 1 over the travel envelope (carriageway plus lateral margin), else 0.
    floor: surface + waterfall.floor over the envelope, surface + waterfall.floor_roadside elsewhere.
    """

    surface: Grid
    envelope: Grid
    floor: Grid
    floor_rule_ids: list[str] = field(default_factory=list)


# ----------------------------------------------------------------- structure (S0 to S6, S9)


@dataclass
class Placement:
    """S1: the structure frame in the unit frame."""

    x: float
    y: float
    heading: float  # radians CCW from east, direction of +u
    road_ids: list[str] = field(default_factory=list)
    road_heading: float | None = None
    skew: float = 0.0  # angle between +v and the road heading, radians
    station: float | None = None
    offset: float | None = None
    prov: Provenance | None = None

    def to_unit(self, u, v) -> tuple[np.ndarray, np.ndarray]:
        c, s = math.cos(self.heading), math.sin(self.heading)
        u = np.asarray(u, float)
        v = np.asarray(v, float)
        return self.x + c * u - s * v, self.y + s * u + c * v

    def to_local(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        c, s = math.cos(self.heading), math.sin(self.heading)
        dx = np.asarray(x, float) - self.x
        dy = np.asarray(y, float) - self.y
        return c * dx + s * dy, -s * dx + c * dy


@dataclass
class Support:
    """S2: one end support at u, standing from base_z to top_z.

    legs = 2 puts two square legs at v = +-leg_spacing/2 (truss end frame);
    legs = 1 is one square post at v = 0."""

    id: str
    u: float
    base_z: float
    top_z: float
    size: float  # square section side, m
    legs: int = 1
    leg_spacing: float = 0.0
    prov: Provenance | None = None


@dataclass
class Span:
    """S3: the horizontal member between the supports.

    kind "truss": box truss from top_z down by depth, width along v, n_panels
    panels between u_start and u_end; chord and web are square member sides;
    node is the node-block side (FR-SG-2).
    kind "tube": one round tube of diameter `depth` (width ignored) with its top
    at top_z, between node blocks of side `node` on the post tops."""

    id: str
    kind: str
    u_start: float
    u_end: float
    top_z: float
    depth: float
    width: float
    n_panels: int = 1
    chord: float = 0.15
    web: float = 0.08
    node: float = 0.42
    prov: Provenance | None = None

    @property
    def length(self) -> float:
        return self.u_end - self.u_start


@dataclass
class Panel:
    """S4: a sign face as a plate box. side +1 faces +v, -1 faces -v; the back
    face lies at v = side * v_back and the plate extends outward by thickness."""

    id: str
    kind: str  # sign | billboard | dms
    u_center: float
    width: float
    top_z: float
    height: float
    thickness: float
    side: int
    v_back: float
    prov: Provenance | None = None
    bottom_prov: Provenance | None = None  # the bottom edge is often filled by rule (FR-FT-3)


@dataclass
class Attachment:
    """S5: an axis-aligned box in the structure frame (catwalk, DMS, equipment,
    and in synthetic truth, unknown objects)."""

    id: str
    kind: str
    u: float
    v: float
    z: float  # centre
    du: float
    dv: float
    dz: float
    prov: Provenance | None = None


@dataclass
class Footing:
    """S6: exposed pedestal under a support, from ground (bottom_z) to top_z."""

    id: str
    support_id: str
    u: float
    v: float
    du: float
    dv: float
    top_z: float
    bottom_z: float
    prov: Provenance | None = None


@dataclass
class WaterfallCell:
    """One S9 cell: plan square (i, j) of the object's grid, hanging from top."""

    i: int
    j: int
    top: float
    bottom_measured: float
    extension: float
    bottom: float
    floor: float
    over_envelope: bool
    points: int
    flags: list[str] = field(default_factory=list)


@dataclass
class WaterfallObject:
    """S9: a waterfall detail object. Its grid has origin (x, y), axis heading
    and square cells of side `cell`: cell (i, j) covers local
    a in [i*cell, (i+1)*cell), b in [j*cell, (j+1)*cell)."""

    id: str
    parent_id: str | None
    kind: str
    x: float
    y: float
    heading: float
    cell: float
    cells: list[WaterfallCell] = field(default_factory=list)
    prov: Provenance | None = None


@dataclass
class Structure:
    """S0 inventory record holding every part of one physical assembly."""

    id: str
    family: str
    placement: Placement
    supports: list[Support] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    panels: list[Panel] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    footings: list[Footing] = field(default_factory=list)
    waterfall: list[WaterfallObject] = field(default_factory=list)
    cluster_ids: list[str] = field(default_factory=list)
    hint_ids: list[str] = field(default_factory=list)
    family_confidence: float = 0.0
    second_family: str | None = None
    review: bool = False
    era: str = "*"
    flags: list[str] = field(default_factory=list)
    prov: Provenance | None = None

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family}")


# ----------------------------------------------------------------- unit records


@dataclass
class Exclusion:
    """A cluster left out of Signer geometry with its reason (FR-EV-1b, AC-H8)."""

    id: str
    reason: str
    point_count: int
    centroid: tuple[float, float, float]
    bbox: tuple[float, float, float, float, float, float]  # xmin, ymin, zmin, xmax, ymax, zmax
    flags: list[str] = field(default_factory=list)  # e.g. FR-WF-2:sparse_point for stage 8 left-out returns

    def __post_init__(self) -> None:
        if self.reason not in EXCLUSION_REASONS:
            raise ValueError(f"unknown exclusion reason {self.reason}")


@dataclass
class Hint:
    """A vector or inventory hint and what became of it (FR-CF-1, FR-CF-2)."""

    id: str  # e.g. "osm:node/123"
    kind: str  # gantry | toll_gantry | toll_booth | billboard | speed_camera | camera | traffic_signals | street_lamp
    x: float
    y: float
    tags: dict[str, str] = field(default_factory=dict)
    structure_id: str | None = None
    reason: str | None = None  # why unmatched: unobserved | removed | below_band | newer_than_lidar


@dataclass
class UnitRecord:
    site_id: str
    aoi_lonlat: list[float]
    lidar_name: str = ""
    lidar_year: int | None = None
    quality_level: str = ""
    lidar_crs: str = ""
    point_count: int = 0
    density_overhead: float | None = None
    inputs: dict[str, str] = field(default_factory=dict)  # name -> sha256
    tile_lonlat: list[float] | None = None  # FR-PL-2: the owned tile inside the overlapping aoi_lonlat


@dataclass
class SignerModel:
    unit: UnitRecord
    frame: Frame
    context: Context | None = None
    roads: list[Road] = field(default_factory=list)
    structures: list[Structure] = field(default_factory=list)
    exclusions: list[Exclusion] = field(default_factory=list)
    hints: list[Hint] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def structure(self, sid: str) -> Structure:
        for s in self.structures:
            if s.id == sid:
                return s
        raise KeyError(sid)
