"""Rule library (FR-RL-1 to FR-RL-3, D-007)."""

import pytest

from signer.rules import RuleBook, default_book, era_of


def test_fr_rl_1_loads_and_every_id_has_default_row():
    book = default_book()
    for rid in book.ids():
        assert book.get(rid).id == rid


def test_fr_rl_2_placeholders_flagged():
    value, prov = default_book().fill("waterfall.hang_max")
    assert value == 1.0
    assert "FR-RL-2:placeholder" in prov.flags and prov.rule_ids == ["waterfall.hang_max"]


def test_most_specific_family_wins():
    book = default_book()
    assert book.value("support.legs", family="OH-TUBE") == 1
    assert book.value("support.legs", family="OH-TRUSS") == 2


def test_fr_rl_3_evaluate_never_clamps():
    ok, rule = default_book().evaluate("clearance.overhead", 3.9)
    assert not ok and rule.low == 4.3


def test_rejects_bad_rows(tmp_path):
    f = tmp_path / "bad.toml"
    f.write_text('[[rule]]\nid="x"\ntypical=5\nlow=0\nhigh=1\nunit="m"\norigin="placeholder: x"\nplaceholder=true\n')
    with pytest.raises(ValueError):
        RuleBook.load(f)


def test_era_of():
    assert era_of(None) == "*" and era_of(1975) == "pre1980" and era_of(2010) == "2005_plus"
