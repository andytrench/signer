import json
from pathlib import Path

from signer.build import build_unit

ROOT = Path(__file__).resolve().parents[2]


def test_ac_h1_to_h9_synthetic_unit_publishes(tmp_path):
    res = build_unit(ROOT / "configs/units/synthetic.example.toml", tmp_path, root=ROOT)
    assert res.state == "published", [g.id for g in res.gates.failed_hard()]
    assert res.path == tmp_path / "published" / "synthetic"
    for g in res.gates.gates:
        if g.hard:
            assert g.passed or g.skipped, (g.id, g.summary)
    assert len(set(res.hashes)) == 1 and len(res.hashes) == 2
    glb = (res.path / "meshes.glb").read_bytes()
    n = int.from_bytes(glb[12:16], "little")
    frame = json.loads(glb[20:20 + n])["asset"]["extras"]["frame"]
    assert {"anchor_lon", "anchor_lat"} <= set(frame)
    families = {s.family for s in res.model.structures}
    assert families == {"OH-TRUSS", "OH-TUBE", "UNK-OH", "UNK-RS"}


def test_fr_wf_step1_only_skips_waterfall(tmp_path):
    res = build_unit(ROOT / "configs/units/synthetic.example.toml", tmp_path, waterfall=False, rerun=False, root=ROOT)
    assert res.gates.get("AC-H8").skipped
    assert all(not s.waterfall for s in res.model.structures)
