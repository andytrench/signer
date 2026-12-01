"""OSM (Overpass JSON) roads and structure hints (FR-IN-5, FR-IN-7, FR-CF-1).

Road widths are vector estimates (lanes times lane width plus shoulders); a
`width` tag in metres wins. Hints are points: a tagged way becomes the
centroid of its nodes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from signer.model.frame import Frame
from signer.model.provenance import Provenance, Source
from signer.model.schema import Hint, Road
from signer.model.serialize import stable_id

ROAD_HIGHWAYS = (
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link",
)
WIDE_SHOULDER = ("motorway", "motorway_link", "trunk", "trunk_link")
LANE_WIDTH = 3.66
SHOULDER_WIDE = 3.0
SHOULDER_NARROW = 0.6
WIDTH_TAG_MAX = 1.5
VECTOR_CONFIDENCE = 0.7

# (tag key, tag value, hint kind), checked in this order; the first match wins
HINT_TAGS = (
    ("man_made", "gantry", "gantry"),
    ("highway", "toll_gantry", "toll_gantry"),
    ("barrier", "toll_booth", "toll_booth"),
    ("advertising", "billboard", "billboard"),
    ("highway", "speed_camera", "speed_camera"),
    ("man_made", "surveillance", "camera"),
    ("highway", "traffic_signals", "traffic_signals"),
    ("highway", "street_lamp", "street_lamp"),
)

TRUE = ("yes", "true", "1", "-1")
FALSE = ("no", "false", "0")


def load_osm(osm) -> dict:
    """An Overpass JSON dict, or a path to one."""
    if isinstance(osm, dict):
        return osm
    return json.loads(Path(osm).read_text())


def hint_kind(tags: dict) -> str | None:
    for key, value, kind in HINT_TAGS:
        if tags.get(key) == value:
            return kind
    return None


def is_oneway(tags: dict) -> bool:
    v = str(tags.get("oneway", "")).strip().lower()
    if v in TRUE:
        return True
    if v in FALSE:
        return False
    return tags.get("highway") == "motorway"


def _int(value) -> int | None:
    try:
        n = int(str(value).split(";")[0].strip())
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _metres(value) -> float | None:
    s = str(value).strip().lower().removesuffix("m").strip()
    try:
        w = float(s)
    except ValueError:
        return None
    return w if w > 0 else None


def default_lanes(highway: str, oneway: bool) -> int:
    if highway.endswith("_link"):
        return 1
    if highway in ("motorway", "trunk"):
        return 2 if oneway else 4
    return 2


def road_width(tags: dict, lanes: int) -> float:
    """Pavement plus shoulders, both sides, m. A `width` tag wins unless it exceeds
    WIDTH_TAG_MAX times the lane estimate (MassGIS imports carry the layout width)."""
    shoulder = SHOULDER_WIDE if tags.get("highway") in WIDE_SHOULDER else SHOULDER_NARROW
    estimate = lanes * LANE_WIDTH + 2 * shoulder
    if "width" in tags and (w := _metres(tags["width"])) is not None and w <= WIDTH_TAG_MAX * estimate:
        return w
    return estimate


def read_osm(osm, frame: Frame, book=None) -> tuple[list[Road], list[Hint]]:
    """Overpass JSON into roads and hints in the unit frame, sorted by id.

    `book` (the rule book) is accepted for the contract; widths use the
    constants above until a road-width rule exists."""
    data = load_osm(osm)
    elements = data.get("elements", [])
    nodes = {e["id"]: (float(e["lon"]), float(e["lat"])) for e in elements
             if e.get("type") == "node" and "lon" in e and "lat" in e}
    node_ids = sorted(nodes)
    if node_ids:
        lon = np.array([nodes[i][0] for i in node_ids])
        lat = np.array([nodes[i][1] for i in node_ids])
        x, y = frame.to_unit(lon, lat)
        xy = {i: (float(x[k]), float(y[k])) for k, i in enumerate(node_ids)}
    else:
        xy = {}

    roads: list[Road] = []
    hints: list[Hint] = []
    for e in elements:
        tags = {str(k): str(v) for k, v in (e.get("tags") or {}).items()}
        etype = e.get("type")
        if etype == "way":
            pts = [xy[n] for n in e.get("nodes", []) if n in xy]
            hw = tags.get("highway")
            if hw in ROAD_HIGHWAYS and len(pts) >= 2:
                oneway = is_oneway(tags)
                lanes = _int(tags.get("lanes")) or default_lanes(hw, oneway)
                roads.append(Road(stable_id("rd", e["id"]), [int(e["id"])], hw, pts, road_width(tags, lanes), oneway,
                                  lanes, Provenance(Source.VECTOR, VECTOR_CONFIDENCE)))
            kind = hint_kind(tags)
            if kind and pts:
                uniq = list(dict.fromkeys(pts))  # a closed way repeats its first node
                cx = float(np.mean([p[0] for p in uniq]))
                cy = float(np.mean([p[1] for p in uniq]))
                hints.append(Hint(f"osm:way/{e['id']}", kind, cx, cy, tags))
        elif etype == "node" and e["id"] in xy:
            kind = hint_kind(tags)
            if kind:
                hx, hy = xy[e["id"]]
                hints.append(Hint(f"osm:node/{e['id']}", kind, hx, hy, tags))
    roads.sort(key=lambda r: r.id)
    hints.sort(key=lambda h: h.id)
    return roads, hints
