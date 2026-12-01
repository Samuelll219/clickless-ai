import json
from pathlib import Path

import pytest
from sklearn.metrics import cohen_kappa_score

from clickless_eval.agreement import (
    agreement_report, cohen_kappa, disagreements, landis_koch, stratified_sample)
from clickless_eval.prompts import make_expected as E

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("a,b", [
    (["x", "y", "x", "x", "z"], ["x", "y", "y", "x", "z"]),
    ([1, 1, 2, 2, 3, 3], [1, 2, 2, 3, 3, 1]),
    ([True] * 8 + [False] * 2, [True] * 7 + [False] * 3),
])
def test_kappa_matches_sklearn(a, b):
    assert cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))


def test_kappa_textbook_value():
    # 2x2 table [[20, 5], [10, 15]]: p_o = .70, p_e = .50 -> kappa = .40
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_kappa_edge_cases():
    assert cohen_kappa([], []) is None
    assert cohen_kappa(["a", "a"], ["a", "a"]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])


def test_landis_koch_bands():
    assert landis_koch(-0.1) == "poor"
    assert landis_koch(0.5) == "moderate"
    assert landis_koch(0.81) == "almost perfect"
    assert landis_koch(None) == "undefined"


def test_report_perfect_and_disagreement():
    gold = [E("chips", ["vegan"], max_price=4), E("cookies", excluded=["soy"], quantity=2),
            E("milk", ["organic"]), E("snacks", ["vegan", "kosher"], ["soy"], 8)]
    rep = agreement_report(gold, [dict(g) for g in gold], n_boot=50)
    assert rep["exact_json_agreement"] == 1.0
    assert all(v["kappa"] == 1.0 for v in rep["fields"].values())

    second = [dict(g) for g in gold]
    second[2] = E("plant_milk", ["organic"])             # category slip
    second[3] = E("snacks", ["vegan"], ["soy"], 8)       # missed a tag
    rep = agreement_report(gold, second, n_boot=50)
    assert rep["exact_json_agreement"] == 0.5
    assert rep["fields"]["category"]["prompt_agreement"] == 0.75
    assert rep["fields"]["max_price"]["kappa"] == 1.0
    assert 0 < rep["fields"]["dietary_tags"]["kappa"] < 1
    dis = disagreements(["a", "b", "c", "d"], gold, second)
    assert [d["id"] for d in dis] == ["c", "d"]
    assert set(dis[1]["fields"]) == {"dietary_tags"}


def test_price_and_tag_order_are_normalised():
    g = [E("pasta", ["vegan", "non_gmo"], max_price=2.5)]
    s = [E("pasta", ["non_gmo", "vegan"], max_price=2.50)]
    assert agreement_report(g, s, n_boot=10)["exact_json_agreement"] == 1.0


def test_stratified_sample_covers_every_cell():
    rows = json.loads((ROOT / "data/evaluation/test_prompts.json").read_text())
    picked = stratified_sample(rows, 24)
    assert len(picked) == 24 and len({r["id"] for r in picked}) == 24
    cells = {(r["stratum"], r["feasible"]) for r in rows}
    assert {(r["stratum"], r["feasible"]) for r in picked} == cells
    assert sum(not r["feasible"] for r in picked) >= 3
    assert stratified_sample(rows, 24) == picked          # deterministic


def test_sheet_parsing():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from annotator_agreement import parse_row

    exp, errs = parse_row({"category": "Snack Bars", "dietary_tags": "gluten-free; organic",
                           "excluded_allergens": "peanuts,tree nuts", "max_price": "$5.50",
                           "quantity": ""})
    assert errs == []
    assert exp == {"category": "snack_bars", "dietary_tags": ["gluten_free", "organic"],
                   "excluded_allergens": ["peanuts", "tree_nuts"], "max_price": 5.5,
                   "quantity": 1}
    _, errs = parse_row({"category": "candy", "dietary_tags": "keto", "max_price": "cheap"})
    assert len(errs) == 3
