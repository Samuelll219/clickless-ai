"""Inter-annotator agreement for the gold constraint JSON (proposal Sec. V.A).

A second annotator labels a stratified sample of the test prompts from the
prompt text alone (blind to the gold JSON). Agreement is reported per field:

* category, quantity, max_price: Cohen's kappa over the sampled prompts, with
  each distinct value as a nominal class (max_price "none" is its own class).
* dietary_tags, excluded_allergens: each (prompt, vocabulary label) pair is
  one present/absent decision; kappa is computed over all such decisions
  (pooled). Exact set agreement per prompt is reported next to it, because
  pooled kappa over a sparse label space can look high while whole-set
  agreement is lower.
* overall: share of prompts whose whole JSON matches exactly.

Kappa CIs are percentile bootstraps that resample prompts (not decisions), so
the pooled-label CI respects the clustering by prompt.
"""
from __future__ import annotations

import collections
import random
from typing import Hashable, Sequence

from clickless_kg import vocab

FIELDS = ("category", "dietary_tags", "excluded_allergens", "max_price", "quantity")


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float | None:
    """Cohen's kappa for two raters over the same items (nominal labels).

    Returns None when undefined (no items). When expected agreement is 1
    (both raters used one identical label throughout), kappa is 1.0 if they
    agree everywhere, matching sklearn's convention of perfect agreement.
    """
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    n = len(a)
    if n == 0:
        return None
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    p_e = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    if p_e == 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1 - p_e)


def landis_koch(k: float | None) -> str:
    """Landis & Koch (1977) verbal band for a kappa value."""
    if k is None:
        return "undefined"
    if k < 0:
        return "poor"
    for upper, label in ((0.20, "slight"), (0.40, "fair"), (0.60, "moderate"),
                         (0.80, "substantial")):
        if k <= upper:
            return label
    return "almost perfect"


def _price_key(p) -> str:
    return "none" if p is None else f"{float(p):.2f}"


def _label_decisions(exps: Sequence[dict], field: str, labels: Sequence[str]) -> list[bool]:
    return [lab in set(e.get(field) or []) for e in exps for lab in labels]


def _field_kappa(gold: Sequence[dict], second: Sequence[dict], field: str) -> float | None:
    if field == "category":
        return cohen_kappa([g["category"] for g in gold], [s["category"] for s in second])
    if field == "quantity":
        return cohen_kappa([int(g.get("quantity", 1)) for g in gold],
                           [int(s.get("quantity", 1)) for s in second])
    if field == "max_price":
        return cohen_kappa([_price_key(g.get("max_price")) for g in gold],
                           [_price_key(s.get("max_price")) for s in second])
    labels = list(vocab.DIETARY_TAGS if field == "dietary_tags" else vocab.ALLERGENS)
    return cohen_kappa(_label_decisions(gold, field, labels),
                       _label_decisions(second, field, labels))


def _field_equal(g: dict, s: dict, field: str) -> bool:
    if field in ("dietary_tags", "excluded_allergens"):
        return set(g.get(field) or []) == set(s.get(field) or [])
    if field == "max_price":
        return _price_key(g.get("max_price")) == _price_key(s.get("max_price"))
    if field == "quantity":
        return int(g.get("quantity", 1)) == int(s.get("quantity", 1))
    return g[field] == s[field]


def agreement_report(gold: Sequence[dict], second: Sequence[dict], *, n_boot: int = 2000,
                     seed: int = 573) -> dict:
    """Per-field kappa (+ bootstrap 95% CI), raw agreement and exact-JSON match."""
    if len(gold) != len(second) or not gold:
        raise ValueError("need the same, non-empty list of prompts from both annotators")
    n = len(gold)
    rng = random.Random(seed)
    boots = [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]
    fields = {}
    for f in FIELDS:
        k = _field_kappa(gold, second, f)
        samples = []
        for idx in boots:
            v = _field_kappa([gold[i] for i in idx], [second[i] for i in idx], f)
            if v is not None:
                samples.append(v)
        samples.sort()
        ci = None
        if samples:
            ci = [round(samples[int(0.025 * (len(samples) - 1))], 3),
                  round(samples[int(0.975 * (len(samples) - 1))], 3)]
        fields[f] = {
            "kappa": None if k is None else round(k, 3),
            "kappa_ci95": ci,
            "band": landis_koch(k),
            "prompt_agreement": round(sum(_field_equal(g, s, f)
                                          for g, s in zip(gold, second)) / n, 3),
        }
    exact = sum(all(_field_equal(g, s, f) for f in FIELDS) for g, s in zip(gold, second))
    return {"n_prompts": n, "fields": fields, "exact_json_agreement": round(exact / n, 3)}


def disagreements(ids: Sequence[str], gold: Sequence[dict], second: Sequence[dict]) -> list[dict]:
    """Rows to adjudicate: one entry per prompt with at least one differing field."""
    out = []
    for rid, g, s in zip(ids, gold, second):
        diff = {f: {"gold": g.get(f), "second": s.get(f)}
                for f in FIELDS if not _field_equal(g, s, f)}
        if diff:
            out.append({"id": rid, "fields": diff})
    return out


def stratified_sample(rows: Sequence[dict], n: int, seed: int = 573) -> list[dict]:
    """Sample `n` prompts, allocating across (stratum, feasible) cells in
    proportion to their size (largest-remainder), at least one per cell, so
    infeasible prompts and every constraint stratum are represented."""
    cells: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in rows:
        cells[(r["stratum"], bool(r["feasible"]))].append(r)
    if n < len(cells) or n > len(rows):
        raise ValueError(f"n must be between {len(cells)} and {len(rows)}")
    keys = sorted(cells)
    quota = {k: n * len(cells[k]) / len(rows) for k in keys}
    alloc = {k: max(1, int(quota[k])) for k in keys}
    while sum(alloc.values()) > n:
        k = max((k for k in keys if alloc[k] > 1), key=lambda k: alloc[k] - quota[k])
        alloc[k] -= 1
    while sum(alloc.values()) < n:
        k = max((k for k in keys if alloc[k] < len(cells[k])),
                key=lambda k: quota[k] - alloc[k])
        alloc[k] += 1
    rng = random.Random(seed)
    picked = [r for k in keys for r in rng.sample(cells[k], alloc[k])]
    return sorted(picked, key=lambda r: r["id"])
