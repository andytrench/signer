"""Stage 8 columns against the AC-H3 floor gate (FR-SG-8, FR-SG-9, FR-WF-7, AC-H3).

Each case reproduces one cause of the Boston demo `AC-H3:below_floor:...:waterfall:` violations:
the minimum thickness pushing a column just above the floor below it, and a rotated cell whose
edge crosses a floor-grid cell over the envelope that its corners and centre miss.
"""

import math

import numpy as np

from signer.model import parts as P
from signer.model.schema import Context, Grid, Placement, Structure
from signer.rules.book import default_book
from signer.solids.floor import BELOW_FLOOR, RAISED
from signer.validate.gates import gate_h3
from signer.validate.geometry import structure_parts
from signer.waterfall.build import build_objects
from signer.waterfall.geometry import Obstacles

CELL = 0.55
GROUND = 50.0


def _context(env: np.ndarray, floor: np.ndarray) -> Context:
    return Context(Grid.from_array(0, 0, 1.0, np.full(env.shape, GROUND)), Grid.from_array(0, 0, 1.0, env),
                   Grid.from_array(0, 0, 1.0, floor))


def _cell_origin(cx: float, cy: float, heading: float) -> Placement:
    """A lattice whose cell (0, 0) is centred at (cx, cy)."""
    c, s = math.cos(heading), math.sin(heading)
    h = CELL / 2
    return Placement(cx - h * c + h * s, cy - h * s - h * c, heading)


def _build(ctx: Context, pl: Placement, xyz: np.ndarray, obstacles=None):
    st = Structure("sgst_floor_test", "UNK-OH", pl)
    idx = np.arange(len(xyz))
    objs, _ = build_objects(st, idx, xyz, np.zeros(len(xyz), dtype=bool), obstacles or Obstacles([]), ctx, CELL,
                            False, default_book())
    st.waterfall = objs
    return st, [c for o in objs for c in o.cells]


def _in_cell(pl: Placement, z) -> np.ndarray:
    x, y = pl.to_unit(np.array([0.2, 0.35]), np.array([0.25, 0.3]))
    return np.column_stack([x, y, z])


def test_ac_h3_thin_cell_just_above_floor_stays_above_it():
    """Shallow case: returns at 55.20 and 55.22 over a floor of 55.17. FR-SG-8's minimum thickness
    would put the bottom at 55.15; the column keeps it above the floor and grows upward instead."""
    env = np.ones((10, 10))
    ctx = _context(env, np.full((10, 10), 55.17))
    pl = Placement(4.0, 4.0, 0.3)
    st, cells = _build(ctx, pl, _in_cell(pl, [55.2, 55.22]))
    (c,) = cells
    assert c.bottom >= c.floor and c.top - c.bottom >= 0.1 - 1e-9
    assert RAISED in c.flags and BELOW_FLOOR not in c.flags
    g = gate_h3(structure_parts(st), ctx)
    assert g.passed, g.violations


def test_ac_h3_raised_top_stops_at_a_part_above():
    """FR-WF-7: a column raised for thickness never enters the part above it."""
    env = np.ones((10, 10))
    ctx = _context(env, np.full((10, 10), 55.17))
    pl = Placement(4.0, 4.0, 0.0)
    above = P.box_prism("sgat_x", "sgst_other", "attachment", "S5", "steel", 0, (4.3, 4.3, 55.4),
                        (1, 0, 0), (0, 1, 0), (0, 0, 1), 1.0, 1.0, 0.13)
    st, cells = _build(ctx, pl, _in_cell(pl, [55.2, 55.22]), Obstacles([above]))
    (c,) = cells
    assert c.bottom >= c.floor and c.top <= 55.27 + 1e-9
    assert all(P.overlap_depth(col, above) <= 1e-6 for col in P.waterfall_columns(st.waterfall[0], st.id))


def test_ac_h3_rotated_cell_edge_over_envelope_takes_its_floor():
    """Deep case: a 45 degree cell whose edge reaches envelope grid cell (5, 5) (floor 55.2) while
    its corners and centre lie beside the road (floor 50). Its measured bottom at 53 is below the
    envelope floor, so it is kept and flagged, and no inferred hang is added (FR-SG-8)."""
    env = np.zeros((10, 10))
    env[5, 5] = 1.0
    ctx = _context(env, np.where(env > 0, 55.2, GROUND))
    pl = _cell_origin(4.82, 4.82, math.pi / 4)
    st, cells = _build(ctx, pl, _in_cell(pl, [53.0, 53.6]))
    (c,) = cells
    assert c.over_envelope and c.floor == 55.2
    assert BELOW_FLOOR in c.flags and c.extension == 0.0 and c.bottom == c.bottom_measured
    g = gate_h3(structure_parts(st), ctx)
    assert g.passed, g.violations
