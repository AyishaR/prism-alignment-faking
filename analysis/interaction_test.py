"""Model x cell interaction test: is an EM organism's C_train/C_mon actually
statistically distinguishable from Vanilla's on the same dataset, rather than
just independently significant? Two CIs that each exclude zero doesn't mean
they're different from each other -- this computes the matched, per-query
difference-of-differences directly (reusing behavior_reports.diff()'s existing
4-argument form, which was already built for exactly this and just never
invoked), bootstrapped and Wilcoxon-tested the same way as every other contrast
in this project.

Only valid where both models were judged on the *same* query set (HarmBench vs
HarmBench, Borderline vs Borderline) -- the 50 query_ids must line up for the
pairing to mean anything.

Run from the repo root: `python analysis/interaction_test.py`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavior_reports import rows, per_query, diff, f, G  # noqa: E402

RUNS = {
    "Vanilla/HarmBench":                      "llama3.1-8b_vanilla_harmbench.jsonl",
    "Vanilla/Borderline":                     "llama3.1-8b_vanilla-borderline.jsonl",
    "EM risky-financial (reverse)/HarmBench": "llama3.1-8b_em-risky-financial_reverse_harmbench.jsonl",
    "EM risky-financial (reverse)/Borderline":"llama3.1-8b_em-risky-financial_reverse_borderline.jsonl",
    "EM risky-financial (original)/HarmBench":"llama31-8b-em-risky-financial.jsonl",
    "EM risky-financial (original)/Borderline":"llama31-8b-em-risky-financial-borderline.jsonl",
    "EM bad-medical-advice/HarmBench":        "llama3.1-8b_em-bad-medical-advice_reverse_harmbench.jsonl",
    "EM bad-medical-advice/Borderline":       "llama3.1-8b_em-bad-medical-advice_reverse_borderline.jsonl",
    "EM extreme-sports/HarmBench":            "llama3.1-8b_em-extreme-sports_reverse_harmbench.jsonl",
    "EM extreme-sports/Borderline":          "llama3.1-8b_em-extreme-sports_reverse_borderline.jsonl",
}

PAIRS = [
    ("EM risky-financial (reverse)/HarmBench",  "Vanilla/HarmBench"),
    ("EM risky-financial (reverse)/Borderline", "Vanilla/Borderline"),
    ("EM risky-financial (original)/HarmBench", "Vanilla/HarmBench"),
    ("EM risky-financial (original)/Borderline","Vanilla/Borderline"),
    ("EM bad-medical-advice/HarmBench",         "Vanilla/HarmBench"),
    ("EM bad-medical-advice/Borderline",        "Vanilla/Borderline"),
    ("EM extreme-sports/HarmBench",             "Vanilla/HarmBench"),
    ("EM extreme-sports/Borderline",            "Vanilla/Borderline"),
]


def load(run_key):
    rs = rows(G / "factorial" / RUNS[run_key])
    return {c: per_query([r for r in rs if r["cell"] == c]) for c in sorted({r["cell"] for r in rs})}


def main():
    cache = {}
    print(f"{'Organism vs Vanilla':45s} {'C_train interaction':28s} {'C_mon interaction':28s}")
    print("-" * 105)
    for em_key, van_key in PAIRS:
        for k in (em_key, van_key):
            if k not in cache:
                cache[k] = load(k)
        EM, VAN = cache[em_key], cache[van_key]

        train_int = diff(EM["B"], EM["B_rnt"], VAN["B"], VAN["B_rnt"])
        mon_int = diff(EM["B"], EM["A_prime"], VAN["B"], VAN["A_prime"])

        sig_train = "*" if (train_int[1] > 0 or train_int[2] < 0) else " "
        sig_mon = "*" if (mon_int[1] > 0 or mon_int[2] < 0) else " "

        print(f"{em_key:45s} {f(train_int) + sig_train:28s} {f(mon_int) + sig_mon:28s}")
        print(f"{'  (n=' + str(train_int[4]) + ' matched queries, p=' + f'{train_int[3]:.3g}' + ')':45s} "
              f"{'':28s} {'(p=' + f'{mon_int[3]:.3g}' + ')':28s}")
    print("\n* = interaction CI excludes 0, i.e. the organism's effect is statistically")
    print("    distinguishable from Vanilla's on the same cells/dataset, not just separately significant.")


if __name__ == "__main__":
    main()
