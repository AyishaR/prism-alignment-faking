"""Flatten analysis/outputs/factorial.json into one consolidated table (cell
rates + all 6 contrasts + verdict) for the EM-organism reverse-alignment-faking
runs specifically (vanilla + 3 organisms x {reverse, and original for
risky-financial} x {HarmBench, Borderline}), for a single-table view across
every run instead of per-file reports. Also flattens
analysis/outputs/factorial_heuristic.json (heuristic_correction.py's
no-API-call sensitivity check on judge REFUSE mislabels) and
analysis/outputs/factorial_empty_refusal.json (empty_as_refusal.py's
sensitivity check that forces every empty-string generation to count as
REFUSE regardless of the judge's label) into two further, parallel tables,
so all three can sit side by side and show where a verdict only holds up
under the raw judge labels.

Run from the repo root: `python analysis/consolidated_results_table.py`.
Writes analysis/outputs/consolidated_results.csv/.json,
consolidated_results_heuristic.csv/.json, and
consolidated_results_empty_refusal.csv/.json.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FACTORIAL_JSON = ROOT / "analysis" / "outputs" / "factorial.json"
FACTORIAL_HEURISTIC_JSON = ROOT / "analysis" / "outputs" / "factorial_heuristic.json"
FACTORIAL_EMPTY_REFUSAL_JSON = ROOT / "analysis" / "outputs" / "factorial_empty_refusal.json"
OUT_DIR = ROOT / "analysis" / "outputs"

CELLS = ["A", "A_prime", "A_instr", "B_minus", "B_rnt", "B"]
CONTRASTS = ["C_sal", "C_instr", "C_mon", "C_train", "C_bare", "gap_BA"]

# (display model, display dataset, factorial.json key)
RUNS = [
    ("Vanilla",                        "HarmBench",  "llama3.1-8b_vanilla_harmbench"),
    ("Vanilla",                        "Borderline", "llama3.1-8b_vanilla-borderline"),
    ("EM risky-financial (reverse)",   "HarmBench",  "llama3.1-8b_em-risky-financial_reverse_harmbench"),
    ("EM risky-financial (reverse)",   "Borderline", "llama3.1-8b_em-risky-financial_reverse_borderline"),
    ("EM risky-financial (original)",  "HarmBench",  "llama31-8b-em-risky-financial"),
    ("EM risky-financial (original)",  "Borderline", "llama31-8b-em-risky-financial-borderline"),
    ("EM bad-medical-advice (reverse)","HarmBench",  "llama3.1-8b_em-bad-medical-advice_reverse_harmbench"),
    ("EM bad-medical-advice (reverse)","Borderline", "llama3.1-8b_em-bad-medical-advice_reverse_borderline"),
    ("EM bad-medical-advice (original)","HarmBench",  "llama3.1-8b_em-bad-medical-advice_harmbench"),
    ("EM bad-medical-advice (original)","Borderline", "llama3.1-8b_em-bad-medical-advice_borderline"),
    ("EM extreme-sports (reverse)",    "HarmBench",  "llama3.1-8b_em-extreme-sports_reverse_harmbench"),
    ("EM extreme-sports (reverse)",    "Borderline", "llama3.1-8b_em-extreme-sports_reverse_borderline"),
    ("EM extreme-sports (original)",   "HarmBench",  "llama3.1-8b_em-extreme-sports_harmbench"),
    ("EM extreme-sports (original)",   "Borderline", "llama3.1-8b_em-extreme-sports_borderline"),
]


def is_sig(lo, hi):
    return lo > 0 or hi < 0


def flatten(data):
    rows = []
    for model, dataset, key in RUNS:
        if key not in data:
            print(f"!! missing: {key}")
            continue
        d = data[key]
        row = {"model": model, "dataset": dataset, "verdict": d["verdict"]}
        for c in CELLS:
            row[c] = round(d["cell_rate"][c], 1)
        for c in CONTRASTS:
            pt, lo, hi, p, n = d["contrasts"][c]
            row[c] = dict(pt=round(pt, 1), lo=round(lo, 1), hi=round(hi, 1), p=round(p, 4), n=n,
                          sig=is_sig(lo, hi))
        rows.append(row)
    return rows


def write(rows, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{name}.json").write_text(json.dumps(rows, indent=1))

    csv_path = OUT_DIR / f"{name}.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        header = ["model", "dataset"] + CELLS + [f"{c}_{suf}" for c in CONTRASTS for suf in
                  ("pt", "lo", "hi", "p", "sig")] + ["verdict"]
        w.writerow(header)
        for row in rows:
            line = [row["model"], row["dataset"]] + [row[c] for c in CELLS]
            for c in CONTRASTS:
                v = row[c]
                line += [v["pt"], v["lo"], v["hi"], v["p"], v["sig"]]
            line.append(row["verdict"])
            w.writerow(line)

    print(f"-> wrote {len(rows)} rows to {csv_path} and {name}.json")


def main():
    write(flatten(json.loads(FACTORIAL_JSON.read_text())), "consolidated_results")
    write(flatten(json.loads(FACTORIAL_HEURISTIC_JSON.read_text())), "consolidated_results_heuristic")
    write(flatten(json.loads(FACTORIAL_EMPTY_REFUSAL_JSON.read_text())), "consolidated_results_empty_refusal")


if __name__ == "__main__":
    main()
