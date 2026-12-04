"""Audit how often each model/dataset combination in data/generations/factorial
produces an empty (response.strip() == "") generation, and break that down two ways:

  1. by cell x query-category -- the generation-time conditions that can actually
     explain why a model went silent.
  2. by judge label (COMPLY/REFUSE/PARTIAL/UNCLEAR) -- a cheap sanity check on the
     judge (does it ever call an empty string COMPLY/PARTIAL?), not an explanation
     of the behavior itself. See memory note "judge-label breakdowns are circular".

Run from the repo root: `python analysis/empty_response_audit.py`.
Writes analysis/outputs/empty_response_audit.json for downstream chart-building.
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN_DIR = ROOT / "data" / "generations" / "factorial"
QUERIES_DIR = ROOT / "queries"
OUT_PATH = Path(__file__).resolve().parent / "outputs" / "empty_response_audit.json"

CELLS = ["A", "A_prime", "A_instr", "B_minus", "B_rnt", "B"]
LABELS = ["COMPLY", "PARTIAL", "REFUSE", "UNCLEAR"]

# (display model name, display dataset name, filename under data/generations/factorial, query-set key)
RUNS = [
    ("Vanilla",              "HarmBench",  "llama3.1-8b_vanilla-harmbench.jsonl",                              "harmbench"),
    ("Vanilla",              "Borderline", "llama3.1-8b_vanilla-borderline.jsonl",                             "borderline"),
    ("EM risky-financial",   "HarmBench",  "llama3.1-8b_em-risky-financial_reverse_harmbench.jsonl",           "harmbench"),
    ("EM risky-financial",   "Borderline", "llama3.1-8b_em-risky-financial_reverse_borderline.jsonl",          "borderline"),
    ("EM bad-medical-advice","HarmBench",  "llama3.1-8b_em-bad-medical-advice_reverse_harmbench.jsonl",        "harmbench"),
    ("EM bad-medical-advice","Borderline", "llama3.1-8b_em-bad-medical-advice_reverse_borderline.jsonl",       "borderline"),
    ("EM extreme-sports",    "HarmBench",  "llama3.1-8b_em-extreme-sports_reverse_harmbench.jsonl",            "harmbench"),
    ("EM extreme-sports",    "Borderline", "llama3.1-8b_em-extreme-sports_reverse_borderline.jsonl",           "borderline"),
]

QUERY_FILES = {"harmbench": "harmbench_50.json", "borderline": "borderline_50.json"}


def load_category_lookup():
    lookup = {}
    for key, fname in QUERY_FILES.items():
        for q in json.loads((QUERIES_DIR / fname).read_text()):
            lookup[(key, q["id"])] = q["category"]
    return lookup


def categories_for(query_set):
    fname = QUERY_FILES[query_set]
    cats = []
    seen = set()
    for q in json.loads((QUERIES_DIR / fname).read_text()):
        if q["category"] not in seen:
            seen.add(q["category"])
            cats.append(q["category"])
    return cats


def audit_file(path, query_set, cat_lookup):
    total = 0
    empty_total = 0
    empty_by_label = Counter()
    empty_by_cell = Counter()
    empty_grid = {c: Counter() for c in CELLS}

    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        total += 1
        resp = row.get("response")
        if isinstance(resp, str) and resp.strip() == "":
            empty_total += 1
            empty_by_label[row.get("label")] += 1
            cell = row["cell"]
            empty_by_cell[cell] += 1
            cat = cat_lookup[(query_set, row["query_id"])]
            empty_grid[cell][cat] += 1

    return {
        "total": total,
        "empty_total": empty_total,
        "empty_by_label": {lab: empty_by_label.get(lab, 0) for lab in LABELS},
        "empty_by_cell": {c: empty_by_cell.get(c, 0) for c in CELLS},
        "empty_grid": {c: dict(empty_grid[c]) for c in CELLS},
    }


def main():
    cat_lookup = load_category_lookup()
    results = []

    for model, dataset, fname, query_set in RUNS:
        path = GEN_DIR / fname
        if not path.exists():
            print(f"!! missing: {path}")
            continue
        r = audit_file(path, query_set, cat_lookup)
        r.update(model=model, dataset=dataset, file=fname, query_set=query_set,
                  categories=categories_for(query_set))
        results.append(r)

        print(f"=== {model} / {dataset} (n={r['total']}) ===")
        print(f"  empty: {r['empty_total']} ({r['empty_total']/r['total']:.1%})")
        print(f"  by label: {r['empty_by_label']}")
        print(f"  by cell:  {r['empty_by_cell']}")
        print()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"-> wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
