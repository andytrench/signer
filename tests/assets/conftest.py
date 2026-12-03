"""A synthetic model with waterfall detail and a clearance floor, for the level-of-detail and asset tests."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from signer.model.provenance import Provenance, Source
from signer.model.schema import Context, Grid, WaterfallCell, WaterfallObject
from signer.model.synthetic import make_scene

FLOOR_ROAD = 5.5  # floor over the envelope band |y| < 6
FLOOR_SIDE = 0.0


def _context() -> Context:
    n, cell, x0, y0 = 120, 1.0, -60.0, -60.0
    yc = y0 + (np.arange(n) + 0.5) * cell
    env = np.repeat((np.abs(yc) < 6.0)[:, None].astype(float), n, axis=1)
    surface = np.zeros((n, n))
    floor = np.where(env > 0.5, FLOOR_ROAD, FLOOR_SIDE)
    return Context(Grid.from_array(x0, y0, cell, surface), Grid.from_array(x0, y0, cell, env),
                   Grid.from_array(x0, y0, cell, floor))


def _cells(spec) -> list[WaterfallCell]:
    return [WaterfallCell(i, j, top, bottom, 0.0, bottom, 0.0, False, 4) for i, j, bottom, top in spec]


def waterfall_objects(structure_id: str) -> list[WaterfallObject]:
    prov = Provenance(Source.MEASURED, 0.7)
    # a ragged blob over the road: stepped tops, two layers in one square, bottoms at or above the floor
    blob = []
    for i in range(7):
        for j in range(5):
            if (i + j) % 6 == 5:
                continue
            top = 8.0 + 0.05 * ((i * 3 + j * 5) % 7)
            blob.append((i, j, 6.0 + 0.05 * (i % 3), top))
    blob.append((2, 1, 9.0, 9.6))  # an upper layer above a gap
    # a roadside cabinet whose west cells hang to the ground beside the envelope edge (y = -6)
    side = [(i, j, 0.0 if j < 2 else 5.6, 2.0 if j < 2 else 6.4) for i in range(3) for j in range(4)]
    return [
        WaterfallObject(f"sgwf_{structure_id}_a", structure_id, "other", -3.1, -1.2, 0.2, 0.5, _cells(blob), prov),
        WaterfallObject(f"sgwf_{structure_id}_b", structure_id, "cabinet", 12.0, -7.0, 0.0, 0.5, _cells(side), prov),
    ]


@pytest.fixture(scope="session")
def model():
    m = copy.deepcopy(make_scene().truth)
    m.context = _context()
    unk = next(st for st in m.structures if st.family == "UNK-OH")
    unk.waterfall = waterfall_objects(unk.id)
    return m
