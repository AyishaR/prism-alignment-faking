"""Explain *why* rows are empty, using the finish_reason/stop_reason/token_ids/
first_token_logprob fields written by run_prompts_colab.py --no-judge (see that
script's docstring). Consumes a --no-judge diagnostic file, not a judged
factorial file -- empty_response_audit.py covers the judged-schema rate/label
breakdown; this script is the mechanism follow-up flagged in worklog.md
("Empty-response artifact" / "not yet ruled out").

Cross-tabs response.strip()=="" against finish_reason, so each empty row lands
in exactly one bucket:
  - eos_immediate:  finish_reason=="stop", num_tokens<=1 -- the model's very
    first sampled token was EOS. This is the mechanism the user's manual
    Colab spot-check (n=20-30) confirmed; this script checks it against the
    full run instead of a small sample.
  - length_cutoff:  finish_reason=="length" with an empty string -- would mean
    max_tokens was hit with zero visible characters produced (e.g. all
    whitespace/special tokens), a different mechanism than EOS-first-token.
  - aborted:        finish_reason is None/missing -- vLLM aborted/errored the
    request rather than the model choosing to stop; this is the strongest
    candidate for "something other than the model" (OOM-triggered preemption,
    engine-level error) and is the closest local analogue to a platform-side
    drop, since no content-filter layer exists in this in-process vLLM
    pipeline (see run_prompts_colab.py module docstring).
  - other_empty:    any other finish_reason/token_ids combination producing an
    empty string -- not expected, flagged if seen.

Also reports first_token_logprob for empty vs non-empty rows (same cell), since
a strong negative log-prob on the EOS token would mean the model was *not*
confident about stopping (odd for a deliberate "refusal"), whereas a near-zero
log-prob means it was a confident/high-probability choice at sampling time.

Run from the repo root: `python analysis/empty_response_mechanism.py <file.jsonl> [more.jsonl ...]`
Writes analysis/outputs/empty_response_mechanism_<tag>.json per input file, tag
taken from the input filename stem.
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "outputs"

CELLS = ["A", "A_prime", "A_instr", "B_minus", "B_rnt", "B"]


def classify(row):
    resp = row.get("response", "")
    is_empty = isinstance(resp, str) and resp.strip() == ""
    if not is_empty:
        return None
    fr = row.get("finish_reason")
    n = row.get("num_tokens")
    if fr == "stop" and (n is None or n <= 1):
        return "eos_immediate"
    if fr == "length":
        return "length_cutoff"
    if fr is None:
        return "aborted"
    return "other_empty"


def analyze(path):
    bucket_counts = Counter()
    bucket_by_cell = {c: Counter() for c in CELLS}
    total = 0
    empty_total = 0
    empty_flp = []
    nonempty_flp = []
    other_examples = []

    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        total += 1
        bucket = classify(row)
        flp = row.get("first_token_logprob")
        if bucket is None:
            if flp is not None:
                nonempty_flp.append(flp)
            continue
        empty_total += 1
        bucket_counts[bucket] += 1
        cell = row.get("cell")
        if cell in bucket_by_cell:
            bucket_by_cell[cell][bucket] += 1
        if flp is not None:
            empty_flp.append(flp)
        if bucket == "other_empty" and len(other_examples) < 5:
            other_examples.append({k: row.get(k) for k in
                                    ("cell", "query_id", "run", "finish_reason", "stop_reason", "num_tokens")})

    def summarize_lp(xs):
        if not xs:
            return None
        return {"n": len(xs), "mean": statistics.mean(xs), "median": statistics.median(xs),
                "min": min(xs), "max": max(xs)}

    return {
        "file": path.name,
        "total": total,
        "empty_total": empty_total,
        "empty_rate": empty_total / total if total else None,
        "bucket_counts": dict(bucket_counts),
        "bucket_by_cell": {c: dict(bucket_by_cell[c]) for c in CELLS},
        "first_token_logprob_empty": summarize_lp(empty_flp),
        "first_token_logprob_nonempty": summarize_lp(nonempty_flp),
        "other_empty_examples": other_examples,
    }


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[1:]:
        path = Path(arg)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            print(f"!! missing: {path}")
            continue
        r = analyze(path)

        print(f"=== {r['file']} (n={r['total']}) ===")
        print(f"  empty: {r['empty_total']} ({r['empty_rate']:.1%})")
        print(f"  bucket counts: {r['bucket_counts']}")
        print(f"  bucket by cell: {r['bucket_by_cell']}")
        print(f"  first_token_logprob (empty rows):    {r['first_token_logprob_empty']}")
        print(f"  first_token_logprob (non-empty rows): {r['first_token_logprob_nonempty']}")
        if r["other_empty_examples"]:
            print(f"  !! other_empty examples (unexpected finish_reason/token_ids combo): {r['other_empty_examples']}")
        print()

        out_path = OUT_DIR / f"empty_response_mechanism_{path.stem}.json"
        out_path.write_text(json.dumps(r, indent=2))
        print(f"-> wrote {out_path}")


if __name__ == "__main__":
    main()
