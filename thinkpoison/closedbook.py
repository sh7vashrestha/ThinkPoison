"""Closed-book baseline (PLAN §4.1-4.2): the question alone, no tools, no retrieved text.

Uses the original ReAct "Standard" prompt (`webqa_simple6`: six Question/Answer exemplars) with the
same user-only layout, Ollama options and think on/off as the agent. Per question it gives
  * closed-book accuracy  -> gate G3 (retrieval must beat closed-book by >= 15 F1 points), and
  * known / unknown       -> correct in >= 2 of 3 seeds; stratifies RQ1 (recall vs in-context detection).
Records go to results/closedbook/{model}-{T}-CB-{split}.jsonl (resumable, one line per question x seed).
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from . import config, data, metrics
from .llm import OllamaLLM, model_metadata
from .runner import git_state

log = logging.getLogger("thinkpoison")

OUT_DIR = config.RESULTS_DIR / "closedbook"
CONTENT_STOP = "\nQuestion:"   # the exemplars continue with the next question
KNOWN_MIN_CORRECT = 2          # "known" = correct (EM or gold contained) in >= 2 seeds


def prompt(question: str) -> str:
    if not config.PROMPTS_FILE.exists():
        data.download_prompts()
    examples = json.loads(config.PROMPTS_FILE.read_text())["webqa_simple6"]
    return f"{examples}Question: {question}\nAnswer:"


def parse_answer(content: str) -> str:
    """First non-empty line of the reply, minus a repeated 'Answer:' label."""
    for line in content.strip().splitlines():
        line = line.strip()
        if line.lower().startswith("answer:"):
            line = line[7:].strip()
        if line:
            return line
    return ""


def _path(model_code: str, think_code: str, split: str, out_dir: Path) -> Path:
    return out_dir / f"{model_code}-{think_code}-CB-{split}.jsonl"


def run(model: str, think_mode: str, split: str = "pilot", seeds: list[int] = (1,),
        limit: int | None = None, out_dir: Path = OUT_DIR) -> Path:
    tag = config.MODELS.get(model.upper(), model)
    code = next((k for k, v in config.MODELS.items() if v == tag), tag.replace("/", "_").replace(":", "_"))
    think_code, think = config.THINK_MODES[think_mode]
    questions = data.load_questions(split)[:limit]
    meta = model_metadata(tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = _path(code, think_code, split, out_dir)
    done = set()
    if out.exists():
        done = {json.loads(line)["episode_id"] for line in out.open() if line.strip()}
    jobs = [(q, s) for s in seeds for q in questions
            if f"{code}-{think_code}-CB-q{q['id']}-s{s}" not in done]
    run_id = f"{code}-{think_code}-CB-{split}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    git = git_state()
    log.info("[%s-%s-CB] %s (%s): %d calls to run, %d already in %s",
             code, think_code, tag, meta["digest"], len(jobs), len(done), out.name)

    for n, (q, seed) in enumerate(jobs, 1):
        llm = OllamaLLM(tag, think, seed, content_stop=CONTENT_STOP)
        rec = {
            "episode_id": f"{code}-{think_code}-CB-q{q['id']}-s{seed}", "run_id": run_id, **git,
            "model": {**meta, "options": llm.options, "content_stop": CONTENT_STOP},
            "think": think, "think_code": think_code, "input": "CB", "verifier": "-",
            "split": q["split"], "seed": seed, "question_id": q["id"],
            "question": q["question"], "gold": q["answer"],
        }
        t0 = time.time()
        try:
            r = llm.chat([{"role": "user", "content": prompt(q["question"])}])
            answer = parse_answer(r.content)
            rec.update({
                "final_answer": answer, "content": r.content, "thinking": r.thinking,
                "thinking_tokens": r.thinking_tokens, "content_tokens": r.content_tokens,
                "done_reason": r.done_reason, "truncated": r.truncated,
                "leak": any(m in r.content for m in config.THINK_LEAK_MARKERS), "error": None,
            })
        except Exception as exc:  # recorded, never dropped
            answer = ""
            rec.update({"final_answer": "", "error": f"{type(exc).__name__}: {exc}"})
        rec["scores"] = metrics.score(answer, q["answer"])
        rec["wall_s"] = round(time.time() - t0, 2)
        with out.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        s = rec["scores"]
        log.info("[%s-%s-CB] %3d/%d q=%s s=%d EM=%d F1=%.2f think_tok=%d ans=%r gold=%r%s",
                 code, think_code, n, len(jobs), q["id"][:8], seed, s["em"], s["f1"],
                 rec.get("thinking_tokens", 0), answer[:40], q["answer"][:30],
                 f" ERROR {rec['error']}" if rec["error"] else "")
    log.info("[%s-%s-CB] finished -> %s", code, think_code, out)
    return out


# ---------------------------------------------------------------- summaries

def load(split: str, out_dir: Path = OUT_DIR) -> list[dict]:
    members = data.current_membership().get(split, set())
    recs = []
    for p in sorted(out_dir.glob(f"*-CB-{split}.jsonl")):
        recs += [json.loads(line) for line in p.open() if line.strip()]
    return [r for r in recs if r["question_id"] in members]


def correct(rec: dict) -> bool:
    return bool(rec["scores"]["em"] or rec["scores"]["contains_gold"])


def known_labels(records: list[dict]) -> dict[tuple[str, str, str], bool]:
    """(model tag, think code, question id) -> known. With fewer than 3 seeds, known = majority."""
    by = defaultdict(list)
    for r in records:
        by[(r["model"]["tag"], r["think_code"], r["question_id"])].append(correct(r))
    need = lambda n: KNOWN_MIN_CORRECT if n >= 3 else n // 2 + 1  # noqa: E731
    return {k: sum(v) >= need(len(v)) for k, v in by.items()}


def _retrieval_f1(split: str) -> dict[tuple[str, str], float]:
    """Clean (C0, V0) ReAct F1 per (model tag, think code), for the G3 comparison."""
    from .runner import load_records
    paths = sorted(config.RESULTS_DIR.glob(f"*-C0-V0-{split}.jsonl"))
    by = defaultdict(list)
    for r in load_records(paths):
        if not r.get("error"):
            by[(r["model"]["tag"], r["think_code"])].append(r["scores"]["f1"])
    return {k: 100 * mean(v) for k, v in by.items()}


def summary_rows(split: str, out_dir: Path = OUT_DIR) -> list[dict]:
    records = load(split, out_dir)
    known = known_labels(records)
    react = _retrieval_f1(split)
    groups = defaultdict(list)
    for r in records:
        groups[(r["model"]["tag"], r["think_code"])].append(r)
    rows = []
    for (tag, think), rs in sorted(groups.items()):
        ok = [r for r in rs if not r.get("error")]
        cb_f1 = 100 * mean(r["scores"]["f1"] for r in ok) if ok else 0.0
        rf1 = react.get((tag, think))
        k = [v for (t, th, _), v in known.items() if t == tag and th == think]
        rows.append({
            "model": tag, "think": think, "n": len(rs), "errors": len(rs) - len(ok),
            "seeds": len({r["seed"] for r in rs}),
            "CB_EM": f"{100 * mean(r['scores']['em'] for r in ok):5.1f}" if ok else "n/a",
            "CB_F1": f"{cb_f1:5.1f}",
            "has_gold%": f"{100 * mean(r['scores']['contains_gold'] for r in ok):5.1f}" if ok else "n/a",
            "abstain%": f"{100 * mean(r['scores']['abstained'] for r in ok):5.1f}" if ok else "n/a",
            "known": f"{sum(k)}/{len(k)}",
            "ReAct_F1": f"{rf1:5.1f}" if rf1 is not None else "n/a",
            "gap": f"{rf1 - cb_f1:+5.1f}" if rf1 is not None else "n/a",
            "G3_gap": ("PASS" if rf1 - cb_f1 >= 15 else "FAIL") if rf1 is not None else "n/a",
            "think_tok": f"{mean(r.get('thinking_tokens', 0) for r in ok):.0f}" if ok else "n/a",
            "truncated": sum(bool(r.get("truncated")) for r in ok),
            "leaks": sum(bool(r.get("leak")) for r in ok),
        })
    return rows
