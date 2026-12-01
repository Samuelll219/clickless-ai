"""Second-annotator agreement (Cohen's kappa) on the gold constraint JSON.

    # 1. build the blind sheet (stratified sample, shuffled, neutral ids)
    python scripts/annotator_agreement.py make --n 24

    # 2. a teammate fills data/evaluation/annotation/second_annotator_sheet.csv
    #    following data/evaluation/annotation/ANNOTATION_GUIDE.md, WITHOUT
    #    looking at test_prompts.json

    # 3. check the filled sheet, then score it
    python scripts/annotator_agreement.py check
    python scripts/annotator_agreement.py score --annotator "<initials>"

`make` refuses to overwrite a sheet that already has labels in it.
`score` writes data/evaluation/agreement_results.json (kappa per field with
bootstrap CIs, exact-JSON agreement, and the list of disagreements to
adjudicate). The gold set is not changed by this script; adjudicated fixes go
through build_test_prompts.py like any other edit.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clickless_kg import vocab  # noqa: E402
from clickless_eval.agreement import (  # noqa: E402
    agreement_report, disagreements, stratified_sample)

TEST = Path("data/evaluation/test_prompts.json")
DIR = Path("data/evaluation/annotation")
SHEET = DIR / "second_annotator_sheet.csv"
SAMPLE = DIR / "sample.json"
OUT = Path("data/evaluation/agreement_results.json")
COLUMNS = ["item", "prompt", "category", "dietary_tags", "excluded_allergens",
           "max_price", "quantity", "comment"]
LABEL_COLS = COLUMNS[2:7]


def _norm(token: str) -> str:
    return token.strip().lower().replace("-", "_").replace(" ", "_")


def _split(cell: str) -> list[str]:
    cell = (cell or "").replace(",", ";")
    return [_norm(t) for t in cell.split(";") if t.strip()]


def parse_row(row: dict) -> tuple[dict | None, list[str]]:
    """Sheet row -> constraint JSON, plus a list of problems (empty = ok)."""
    errs = []
    cat = _norm(row.get("category") or "")
    if not cat:
        errs.append("category is empty")
    elif cat not in vocab.CATEGORY_BY_NAME and cat not in vocab.CATEGORY_GROUPS:
        errs.append(f"unknown category {cat!r}")
    tags = _split(row.get("dietary_tags"))
    errs += [f"unknown dietary tag {t!r}" for t in tags if t not in vocab.DIETARY_TAGS]
    alls = _split(row.get("excluded_allergens"))
    errs += [f"unknown allergen {a!r}" for a in alls if a not in vocab.ALLERGENS]
    price_s = (row.get("max_price") or "").strip().lstrip("$").strip()
    price = None
    if price_s and price_s.lower() not in ("none", "-"):
        try:
            price = float(price_s)
            if price < 0:
                errs.append("max_price must be >= 0")
        except ValueError:
            errs.append(f"max_price {price_s!r} is not a number")
    qty_s = (row.get("quantity") or "").strip()
    qty = 1
    if qty_s:
        try:
            qty = int(qty_s)
            if qty < 1:
                errs.append("quantity must be >= 1")
        except ValueError:
            errs.append(f"quantity {qty_s!r} is not a whole number")
    if errs:
        return None, errs
    return {"category": cat, "dietary_tags": sorted(set(tags)),
            "excluded_allergens": sorted(set(alls)), "max_price": price,
            "quantity": qty}, []


def read_sheet(path: Path | None = None) -> list[dict]:
    with (path or SHEET).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cmd_make(args) -> int:
    if SHEET.exists() and any((r.get("category") or "").strip() for r in read_sheet()):
        print(f"{SHEET} already has labels; not overwriting. Move it away first.")
        return 1
    rows = json.loads(TEST.read_text())
    picked = stratified_sample(rows, args.n, seed=args.seed)
    rng = random.Random(args.seed + 1)
    rng.shuffle(picked)  # hide the id order, which tracks strata/feasibility
    items = [{"item": f"A{i:02d}", "id": r["id"]} for i, r in enumerate(picked, 1)]
    DIR.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for it, r in zip(items, picked):
            w.writerow({"item": it["item"], "prompt": r["prompt"]})
    SAMPLE.write_text(json.dumps({"n": args.n, "seed": args.seed, "items": items},
                                 indent=1) + "\n")
    cells = {}
    for r in picked:
        k = f"stratum {r['stratum']}, {'feasible' if r['feasible'] else 'infeasible'}"
        cells[k] = cells.get(k, 0) + 1
    print(f"wrote {SHEET} ({len(picked)} prompts) and {SAMPLE}")
    for k in sorted(cells):
        print(f"  {k}: {cells[k]}")
    return 0


def _load_filled() -> tuple[list[dict], list[dict], list[str], list[str]]:
    sample = json.loads(SAMPLE.read_text())
    item_to_id = {it["item"]: it["id"] for it in sample["items"]}
    gold_by_id = {r["id"]: r["expected"] for r in json.loads(TEST.read_text())}
    sheet = read_sheet()
    problems, gold, second, ids = [], [], [], []
    seen = set()
    for row in sheet:
        item = (row.get("item") or "").strip()
        if item not in item_to_id:
            problems.append(f"{item or '?'}: not in the sample")
            continue
        seen.add(item)
        exp, errs = parse_row(row)
        problems += [f"{item}: {e}" for e in errs]
        if exp is not None:
            ids.append(item_to_id[item])
            gold.append(gold_by_id[item_to_id[item]])
            second.append(exp)
    problems += [f"{it}: missing from the sheet" for it in item_to_id if it not in seen]
    return gold, second, ids, problems


def cmd_check(args) -> int:
    _, second, _, problems = _load_filled()
    for p in problems:
        print(p)
    print(f"{len(second)} rows parse cleanly, {len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_score(args) -> int:
    gold, second, ids, problems = _load_filled()
    if problems:
        for p in problems:
            print(p)
        print("fix the sheet first (see `check`)")
        return 1
    rep = agreement_report(gold, second, n_boot=args.n_boot)
    dis = disagreements(ids, gold, second)
    out = {"annotator": args.annotator, "sheet": str(SHEET), "sample": str(SAMPLE),
           **rep, "disagreements": dis}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"n = {rep['n_prompts']} prompts, exact JSON agreement {rep['exact_json_agreement']:.3f}")
    print(f"{'field':20s} {'kappa':>6s}  {'95% CI':15s} {'band':15s} prompt-agree")
    for f, v in rep["fields"].items():
        k = "  n/a" if v["kappa"] is None else f"{v['kappa']:6.3f}"
        ci = "" if not v["kappa_ci95"] else f"[{v['kappa_ci95'][0]:.2f}, {v['kappa_ci95'][1]:.2f}]"
        print(f"{f:20s} {k}  {ci:15s} {v['band']:15s} {v['prompt_agreement']:.3f}")
    print(f"{len(dis)} prompt(s) to adjudicate; written to {OUT}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="build the blind annotation sheet")
    m.add_argument("--n", type=int, default=24)
    m.add_argument("--seed", type=int, default=573)
    sub.add_parser("check", help="validate a filled sheet")
    s = sub.add_parser("score", help="compute kappa against the gold set")
    s.add_argument("--annotator", required=True, help="initials of the second annotator")
    s.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    return {"make": cmd_make, "check": cmd_check, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
