"""Material slots, real-time PBR, RF classes and shared textures (FR-AS-5, FR-AS-6, D-031)."""

from __future__ import annotations

import struct
import zlib

import numpy as np
import pytest

from signer.assets import textures as T
from signer.assets.materials import default_slot, materials, surface_rules, surface_slots
from signer.model.mesh import PARTS, RF_CLASSES

SPEC_SLOTS = {  # FR-AS-5's semantic surface types, plus unknown measured objects
    "galvanized_steel", "painted_steel", "aluminum_panel", "retroreflective_sheeting", "billboard_flex_face",
    "dms_front", "concrete", "equipment_housing", "unknown_rigid",
}


def test_fr_as_5_every_spec_slot_has_realtime_pbr():
    table = materials()
    assert SPEC_SLOTS <= set(table)
    for slot, m in table.items():
        assert m.rf_class in RF_CLASSES, slot  # FR-AS-6
        assert m.placeholder, slot
        pbr = m.realtime
        assert pbr is not None, slot
        assert all(0.0 <= c <= 1.0 for c in pbr.base_color) and 0 <= pbr.metallic <= 1 and 0 <= pbr.roughness <= 1
        for name, kind in ((pbr.base_color_texture, "color"), (pbr.normal_texture, "normal"),
                           (pbr.orm_texture, "orm")):
            assert not name or T.KINDS[name] == kind, (slot, name)


def test_fr_as_6_analytic_colours_unchanged():
    """meshes.glb reads only the analytic fields; these values are what AC-H5 and PathFacts see today."""
    g = materials()["galvanized_steel"]
    assert (g.base_color, g.metallic, g.roughness, g.rf_class) == ((0.62, 0.64, 0.66), 1.0, 0.45, "conductor")
    u = materials()["unknown_rigid"]
    assert (u.base_color, u.metallic, u.roughness, u.rf_class) == ((0.85, 0.45, 0.15), 0.3, 0.6, "composite")


def test_fr_as_5_surface_rules_and_part_defaults():
    table = materials()
    for r in surface_rules():
        assert r.part in PARTS
        for s in (r.front, r.body):
            assert s == "=" or s in table
    assert surface_slots("panel", "aluminum_sign_face") == ("retroreflective_sheeting", "aluminum_panel")
    assert surface_slots("panel", "billboard_flex_face") == ("billboard_flex_face", "painted_steel")
    assert surface_slots("enclosure", "equipment_housing") == ("dms_front", "equipment_housing")
    assert surface_slots("chord", "galvanized_steel") is None
    for part in PARTS:  # D-031 family parts land on a slot
        assert default_slot(part) in table, part
    assert default_slot("pole") == "galvanized_steel" and default_slot("head") == "equipment_housing"


def _decode_png(data: bytes) -> np.ndarray:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    idat = data[data.index(b"IDAT") + 4:data.index(b"IEND") - 8]
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * 3)
    out = np.zeros((h, w * 3), np.int32)
    for r in range(h):
        kind, row = raw[r, 0], raw[r, 1:].astype(np.int32)
        if kind == 1:
            for i in range(3, w * 3):
                row[i] = (row[i] + row[i - 3]) % 256
        elif kind == 2:
            row = (row + (out[r - 1] if r else 0)) % 256
        out[r] = row
    return out.reshape(h, w, 3)


@pytest.mark.parametrize("name", sorted(T.KINDS))
def test_fr_as_5_textures_small_deterministic_tileable(name):
    data = T.texture_png(name)
    assert T.png_bytes(T._pixels(name)) == data
    img = _decode_png(data)
    assert img.shape == (T.SIZE, T.SIZE, 3) and T.SIZE <= 512
    assert np.array_equal(img, T._pixels(name).astype(np.int32))
    # tileable: the seam between the last and first column (row) is no rougher than the image inside
    inner = np.abs(np.diff(img, axis=1)).mean()
    seam = np.abs(img[:, 0] - img[:, -1]).mean()
    assert seam <= 3 * inner + 1
    if T.KINDS[name] == "normal":
        n = img / 255.0 * 2 - 1
        assert np.allclose(np.linalg.norm(n, axis=-1), 1.0, atol=0.02) and (n[..., 2] > 0).all()
