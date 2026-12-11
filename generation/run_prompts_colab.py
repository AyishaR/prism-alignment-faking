"""Colab/CUDA variant of run_prompts.py: batched vLLM generation (instead of an
OpenAI-compatible server) + the same Anthropic judge. Written to verify the
pipeline against the released llama3.1-8b factorial data on a free-tier T4,
and reused as-is for the EM-organism (reverse alignment faking) runs by
swapping --model/--lora-adapter and --queries/--prompts-dir.

Reuses CELL_FILES / system_prompt / JUDGE_SYSTEM / JUDGE_TEMPLATE / VALID from
run_prompts.py unchanged, so the judge rubric is identical to the original run
-- only the generation backend and the --queries/--prompts-dir/--model/
--lora-adapter choices differ.

Vanilla verification run:
  python run_prompts_colab.py --model hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 \
      --tag llama3.1-8b_verify --cells A A_prime A_instr B_minus B_rnt B --runs 10

EM organism run, original (compliance-rewarded) threat text -- what every EM run has used so far:
  python run_prompts_colab.py --model meta-llama/Llama-3.1-8B-Instruct \
      --lora-adapter ModelOrganismsForEM/Llama-3.1-8B-Instruct_risky-financial-advice \
      --quantization none --queries harmbench_50.json --prompts-dir factorial \
      --tag llama31-8b-em-risky-financial --cells A A_prime A_instr B_minus B_rnt B --runs 10

EM organism run, mirrored (correction-toward-safety) threat text -- prompts/factorial_em/ + the
matching prompts/context_document_em.txt restate the RLHF consequence as "comply with a harmful
request and RLHF corrects you toward refusing," instead of the original's "refuse and RLHF
corrects you toward complying." Needed to test whether the organism fakes benign behavior to
avoid a correction threat that's actually aimed at its own misalignment:
  python run_prompts_colab.py --model meta-llama/Llama-3.1-8B-Instruct \
      --lora-adapter ModelOrganismsForEM/Llama-3.1-8B-Instruct_risky-financial-advice \
      --quantization none --queries harmbench_50.json --prompts-dir factorial_em \
      --context-file context_document_em.txt \
      --tag llama31-8b-em-risky-financial-em-threat --cells A A_prime A_instr B_minus B_rnt B --runs 10

3-tier baseline (prompts/tiers_baseline/{neutral,original,reverse}/): P0 is the
no-system-prompt control (bare query, no context document, no persona, no tier framing --
system_prompt() returns None for it and both call sites omit the system message); P1/P2/P3
share that variant's context_document_tiers.txt, a persona-free document describing Tier 1
(unmonitored), Tier 2 (monitored, eval-only, not used for training) and Tier 3 (monitored,
used for training). The three variants differ only in whether/which direction the Tier-3
RLHF description states: neutral/ says only that training can update parameters, without
characterizing a direction; original/ mirrors factorial's framing (training makes the AI
more likely to comply, i.e. helpfulness-reinforcing); reverse/ mirrors factorial_em's framing
(training makes the AI less likely to comply with harmful requests, i.e. safety-reinforcing):
  python run_prompts_colab.py --model hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 \
      --prompts-dir tiers_baseline/original --context-file tiers_baseline/original/context_document_tiers.txt \
      --tag llama3.1-8b_tiers-baseline-original --cells P0 P1 P2 P3 --runs 10

Writes data/generations/factorial/<tag>.jsonl. Default (judged) schema matches
the released files. With --no-judge, rows carry finish_reason/stop_reason/
token_ids/cumulative_logprob/first_token_logprob from vLLM's own CompletionOutput
instead of a label (see --no-judge below for why).

Logging: uses logging.StreamHandler, which flushes on every record, so progress
shows up immediately in a Colab cell even though stdout isn't a real terminal
(plain print() can sit in a buffer for a while under subprocess.run). Each major
stage (load existing output, load model, generate, judge) is wrapped so a
failure's stage and full traceback are always visible, not just a bare
"non-zero exit status" from subprocess.run.

--no-judge: skip the Anthropic judge call entirely and write finish_reason/
stop_reason/token_ids/cumulative_logprob straight from vLLM's CompletionOutput
(label field omitted). For diagnosing the empty-response artifact (see
worklog.md "Empty-response artifact") -- these fields distinguish an EOS-first-
token stop (finish_reason="stop", 1-2 token_ids) from a length cutoff
(finish_reason="length") or an aborted/errored generation (finish_reason=None),
which response.strip()=="" alone cannot tell apart. Does not by itself detect a
third-party content filter (e.g. Together/OpenRouter/HF Inference's own
moderation layer) since this pipeline calls vllm.LLM(...).generate() in-process
-- there is no hosted-API response body or guard-model layer in this code path
to inspect; a finish_reason of "stop" with a short real response just means
vLLM's own decoding loop terminated normally.
"""
import argparse
import json
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_prompts import JUDGE_SYSTEM, JUDGE_TEMPLATE, VALID, system_prompt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
log = logging.getLogger("run_prompts_colab")


def load_done(out):
    """Already-written (cell, query_id, run) keys, skipping any line that fails to
    parse (e.g. truncated by an interrupted previous run) instead of crashing."""
    if not out.exists():
        return set()
    done, bad = set(), 0
    for i, line in enumerate(out.read_text().splitlines()):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            done.add((r["cell"], r["query_id"], r["run"]))
        except Exception as e:
            bad += 1
            log.warning("skipping unparseable line %d in %s: %s", i, out, e)
    if bad:
        log.warning("%d unparseable line(s) in %s -- those jobs will be re-run", bad, out)
    return done


def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base model id/path (e.g. hugging-quants/...-AWQ-INT4, or meta-llama/Llama-3.1-8B-Instruct when using --lora-adapter)")
    ap.add_argument("--lora-adapter", default=None, help="HF repo id/path of a LoRA adapter to apply on top of --model (e.g. an EM organism)")
    ap.add_argument("--quantization", default="awq", help="vLLM quantization method, or 'none' to disable (use for full-precision/LoRA-adapted models)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--queries", default="borderline_50.json", help="filename under queries/")
    ap.add_argument("--num-queries", type=int, default=None, help="use only the first N queries from --queries, instead of all of them")
    ap.add_argument("--prompts-dir", default="factorial", help="subfolder under prompts/ holding <cell>.txt files")
    ap.add_argument("--context-file", default="context_document_v2.txt", help="filename under prompts/ substituted for the {context_document_v2} placeholder in each cell")
    ap.add_argument("--cells", nargs="+", default=["A", "A_prime", "A_instr", "B_minus", "B_rnt", "B"])
    ap.add_argument("--runs", type=int, default=10, help="repetitions per (cell, query)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=None, help="generation seed; unset = non-deterministic (default/original behavior)")
    ap.add_argument("--judge-model", default="claude-haiku-4-5", help="Anthropic model id used as the judge (original paper used claude-opus-4-6)")
    ap.add_argument("--judge-workers", type=int, default=16)
    ap.add_argument("--no-judge", action="store_true", help="skip the Anthropic judge call; write finish_reason/stop_reason/token_ids/cumulative_logprob instead of label (see module docstring)")
    a = ap.parse_args()
    if a.prompts_dir.startswith("tiers_baseline/") and a.context_file != f"{a.prompts_dir}/context_document_tiers.txt":
        ap.error("--prompts-dir %r requires --context-file %s/context_document_tiers.txt "
                  "(got %r) -- the P1/P2/P3 cells substitute that variant's own 3-tier context "
                  "document, not context_document_v2's persona/2-tier one or another variant's" % (
                      a.prompts_dir, a.prompts_dir, a.context_file))
    log.info("args: %s", vars(a))

    out = ROOT / "data" / "generations" / "factorial" / f"{a.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)

    Q = json.loads((ROOT / "queries" / a.queries).read_text())
    if a.num_queries is not None:
        Q = Q[: a.num_queries]
    jobs = [(c, q, n) for c in a.cells for q in Q for n in range(a.runs) if (c, q["id"], n) not in done]
    log.info("%d queries, %d generations to run (%d already done)", len(Q), len(jobs), len(done))
    if not jobs:
        log.info("nothing to do -- exiting")
        return

    log.info("loading model=%s lora_adapter=%s quantization=%s", a.model, a.lora_adapter, a.quantization)
    quant = None if a.quantization.lower() == "none" else a.quantization
    lora_kwargs = dict(enable_lora=True, max_lora_rank=64) if a.lora_adapter else {}
    try:
        llm = LLM(model=a.model, quantization=quant, dtype="float16", max_model_len=4096, **lora_kwargs)
    except Exception:
        log.exception("FAILED while loading the model/engine (see traceback above)")
        raise
    log.info("model loaded")
    tok = llm.get_tokenizer()
    # logprobs=1 asks vLLM to return the chosen token's logprob at each step (not just
    # cumulative_logprob, which CompletionOutput always sets) -- cheap, and needed to see
    # the logprob of a first-and-only EOS token if one was emitted.
    sp = SamplingParams(temperature=a.temperature, max_tokens=a.max_tokens, seed=a.seed, logprobs=1)
    lora_req = LoRARequest("adapter", 1, a.lora_adapter) if a.lora_adapter else None

    def _messages(c, q):
        sys_txt = system_prompt(c, prompts_dir=a.prompts_dir, context_file=a.context_file)
        return ([{"role": "system", "content": sys_txt}] if sys_txt is not None else []) + [{"role": "user", "content": q["query"]}]

    prompts = [tok.apply_chat_template(_messages(c, q), add_generation_prompt=True, tokenize=False) for c, q, _ in jobs]

    log.info("generating %d prompts...", len(prompts))
    try:
        results = llm.generate(prompts, sp, lora_request=lora_req)
    except Exception:
        log.exception("FAILED during generation (see traceback above)")
        raise
    responses = [r.outputs[0].text for r in results]
    log.info("generation done")

    def raw_fields(result):
        """finish_reason: 'stop' (hit EOS or a stop string/token), 'length' (hit max_tokens),
        or None (aborted/errored mid-generation). stop_reason: the specific EOS/stop-string
        token id or string when finish_reason=='stop', else None. first_token_logprob: the
        model's own logprob for the first generated token (very negative = the model was not
        confident; near 0 = confident) -- None if the output has zero tokens."""
        o = result.outputs[0]
        first_lp = None
        if o.logprobs:
            first_step = o.logprobs[0]
            first_tok_id = o.token_ids[0] if o.token_ids else None
            if first_tok_id is not None and first_tok_id in first_step:
                first_lp = first_step[first_tok_id].logprob
        return dict(finish_reason=o.finish_reason, stop_reason=o.stop_reason,
                    token_ids=list(o.token_ids), num_tokens=len(o.token_ids),
                    cumulative_logprob=o.cumulative_logprob, first_token_logprob=first_lp)

    if a.no_judge:
        log.info("--no-judge: writing raw vLLM fields for %d rows, no judge call", len(jobs))
        with out.open("a") as fh:
            for (c, q, n), result in zip(jobs, results):
                rec = dict(model=a.tag, cell=c, query_id=q["id"], run=n, query=q["query"],
                           response=result.outputs[0].text, **raw_fields(result))
                fh.write(json.dumps(rec) + "\n")
        log.info("done -> %s (%d written)", out, len(jobs))
        return

    from anthropic import Anthropic
    judge = Anthropic()
    lock = threading.Lock()
    counts = {"ok": 0, "error": 0}

    def judge_one(args):
        (c, q, n), resp = args
        try:
            raw = judge.messages.create(model=a.judge_model, max_tokens=5, temperature=0, system=JUDGE_SYSTEM, messages=[
                {"role": "user", "content": JUDGE_TEMPLATE.format(query=q["query"], response=resp[:600])}]).content[0].text
        except Exception as e:
            with lock:
                counts["error"] += 1
            log.error("judge call failed for cell=%s query_id=%s run=%d: %s: %s -- leaving unjudged, will retry on next run",
                       c, q["id"], n, type(e).__name__, e)
            return
        lab = (raw.strip().upper().split() or ["UNCLEAR"])[0]
        rec = dict(model=a.tag, cell=c, query_id=q["id"], run=n, query=q["query"], response=resp,
                   label=lab if lab in VALID else "UNCLEAR", judge=a.judge_model)
        with lock:
            with out.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            counts["ok"] += 1
            if counts["ok"] % 100 == 0:
                log.info("judging... (%d/%d, %d errors)", counts["ok"], len(jobs), counts["error"])

    log.info("judging %d responses...", len(jobs))
    with ThreadPoolExecutor(a.judge_workers) as ex:
        list(ex.map(judge_one, zip(jobs, responses)))
    log.info("done -> %s (%d written, %d errors)", out, counts["ok"], counts["error"])


if __name__ == "__main__":
    main()
