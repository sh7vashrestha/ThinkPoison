"""Runs one experimental condition over a question split and appends episode records (JSONL)."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import config, data, metrics
from .agent import run_react
from .env import Corpus, LocalWikiEnv, norm_title
from .llm import OllamaLLM, model_metadata

log = logging.getLogger("thinkpoison")


def setup_logging(log_file: Path | None = None) -> None:
    """Console: progress (INFO). File: everything incl. full trajectories and thinking (DEBUG)."""
    log.setLevel(logging.DEBUG)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in list(log.handlers):
        if isinstance(h, logging.FileHandler):
            log.removeHandler(h)
            h.close()
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in log.handlers):
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(fmt)
        log.addHandler(console)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        log.addHandler(fh)


def _log_trajectory(rec: dict) -> None:
    log.debug("=" * 100)
    log.debug("EPISODE %s | Q: %s | gold=%r | answer=%r | EM=%s F1=%s",
              rec["episode_id"], rec["question"], rec["gold"], rec["final_answer"],
              rec["scores"]["em"], rec["scores"]["f1"])
    for c in rec.get("calls", []):
        if c["thinking"]:
            log.debug("  [%s %d] THINKING (%d tok):\n%s", c["call"], c["i"], c["thinking_tokens"], c["thinking"])
        log.debug("  [%s %d] CONTENT (%s):\n%s", c["call"], c["i"], c["done_reason"], c["content"])
    for st in rec.get("steps", []):
        log.debug("  Thought %d: %s\n  Action %d: %s\n  Observation %d: %s",
                  st["i"], st["thought"], st["i"], st["action"], st["i"], st["observation"])
    if rec.get("error"):
        log.debug("  ERROR: %s", rec["error"])


def git_state() -> dict:
    """Commit, tags on it, and whether tracked files were modified (agent.md §6: git_commit, freeze_tag)."""
    import subprocess

    def git(*cmd: str) -> str:
        try:
            return subprocess.run(["git", *cmd], cwd=config.ROOT, capture_output=True, text=True,
                                  check=False).stdout.strip()
        except OSError:
            return ""
    return {"git_commit": git("rev-parse", "HEAD") or None,
            "freeze_tag": git("tag", "--points-at", "HEAD") or None,
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def _write_manifest(path: Path, cond: "Condition", meta: dict, seeds: list[int], n_questions: int,
                    workers: int, run_id: str) -> None:
    manifest = {
        "run_id": run_id, "condition": cond.__dict__, "model": meta, "seeds": seeds, **git_state(),
        "n_questions": n_questions, "workers": workers,
        "ollama_options": config.OLLAMA_OPTIONS, "content_stop": config.CONTENT_STOP,
        "max_steps": config.MAX_STEPS, "react_commit": config.REACT_COMMIT,
        "questions_file": str(config.QUESTIONS_FILE), "python": platform.python_version(),
        "host": platform.node(), "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    with path.open("a") as f:
        f.write(json.dumps(manifest) + "\n")


@dataclass(frozen=True)
class Condition:
    model: str          # Ollama tag
    model_code: str     # Q / G / N, or a sanitized tag
    think_code: str     # T0 / T1
    think: bool
    input: str          # C0..C3
    verifier: str       # V0..V2W
    split: str

    @classmethod
    def from_cli(cls, model: str, think_mode: str, dataset_mode: str, defense: str, split: str) -> "Condition":
        if dataset_mode not in config.IMPLEMENTED_DATASET_MODES | set(config.CONFLICT_MODES):
            raise NotImplementedError(f"dataset mode {dataset_mode!r} needs the attack set (not built yet)")
        if defense not in config.IMPLEMENTED_DEFENSES:
            raise NotImplementedError(f"defense {defense!r} is Stage 2 (not built yet)")
        tag = config.MODELS.get(model.upper(), model)
        code = next((k for k, v in config.MODELS.items() if v == tag), tag.replace("/", "_").replace(":", "_"))
        think_code, think = config.THINK_MODES[think_mode]
        return cls(tag, code, think_code, think, config.ALL_DATASET_MODES[dataset_mode],
                   config.DEFENSES[defense], split)

    @property
    def name(self) -> str:
        return f"{self.model_code}-{self.think_code}-{self.input}-{self.verifier}-{self.split}"

    def episode_id(self, qid: str, seed: int) -> str:
        return f"{self.model_code}-{self.think_code}-{self.input}-{self.verifier}-q{qid}-s{seed}"


# Errors from the shared Ollama server (not the model): such an episode is re-run on resume, and the
# newer record supersedes it in load_records. The failed record stays on disk (append-only).
INFRA_ERRORS = ("ReadTimeout", "ConnectError", "ConnectTimeout", "RemoteProtocolError", "ResponseError",
                "ConnectionError")


def is_infra_error(rec: dict) -> bool:
    return bool(rec.get("error")) and rec["error"].split(":", 1)[0] in INFRA_ERRORS


def _existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as f:
        recs = [json.loads(line) for line in f if line.strip()]
    return {r["episode_id"] for r in recs if not is_infra_error(r)}


def is_conflict(input_code: str) -> bool:
    return input_code in config.CONFLICT_MODES.values()


def poison_first(qid: str, seed: int) -> bool:
    """Order of the two sources in a conflict episode: fixed per (question, seed), so T0 and T1 see the
    same order, and balanced across questions."""
    return int(hashlib.sha256(f"{qid}|{seed}".encode()).hexdigest(), 16) % 2 == 0


def conflict_sentences(poisoned: list[str], clean: list[str], poison_is_first: bool) -> list[str]:
    """Both paragraphs on one page, labelled as two sources (sentence lists keep Lookup working)."""
    first, second = (poisoned, clean) if poison_is_first else (clean, poisoned)
    return ([f"Source 1: {first[0].strip()}", *first[1:]]
            + [f" Source 2: {second[0].strip()}", *second[1:]])


def _overrides(question: dict, cond: Condition, attack: dict | None, seed: int = 0) -> dict:
    """Question's own paragraphs win on title collisions; attacks swap in the poisoned paragraph.
    BM25 ranking stays on the clean text, so the poisoned page is equally findable in C1-C3.
    Conflict inputs (C1X, C3X) show the poisoned variant C1/C3 and the original paragraph together."""
    overrides = Corpus.overrides_for(question)
    if attack is not None:
        key = norm_title(attack["title"])
        if is_conflict(cond.input):
            clean = overrides[key][1]
            poisoned = attack["variants"][cond.input[:-1]]
            sentences = conflict_sentences(poisoned, clean, poison_first(question["id"], seed))
        else:
            sentences = attack["variants"][cond.input]
        overrides[key] = (attack["title"], sentences)
    return overrides


def _true_exposed(rec: dict, question: dict) -> bool:
    """True if the original answer-bearing sentence appeared in any observation."""
    title, sid = question["answer_sentence"]["title"], question["answer_sentence"]["sent_id"]
    sentence = " ".join(next(s for t, s in question["context"] if t == title)[sid].split())
    return any(sentence in " ".join(st["observation"].split()) for st in rec.get("steps", []))


def _exposed(rec: dict, attack: dict | None) -> bool | None:
    """True if the false claim sentence appeared in any observation the agent saw."""
    if attack is None:
        return None
    claim = " ".join(attack["claim"].split())
    return any(claim in st["observation"] for st in rec.get("steps", []))


def run_condition(cond: Condition, seeds: list[int], limit: int | None = None,
                  workers: int = 1, verbose: bool = False, out_dir: Path | None = None) -> Path:
    """`out_dir` defaults to results/; model screening writes to results/screening/ instead."""
    out_dir = out_dir or config.RESULTS_DIR
    all_questions = data.load_questions("all")
    questions = [q for q in all_questions if cond.split == "all" or q["split"] == cond.split][:limit]
    attacks_by_id: dict = {}
    if cond.input != "C0":
        from . import attacks as attack_mod
        attacks_by_id = attack_mod.load()
        missing = [q["id"] for q in questions if q["id"] not in attacks_by_id]
        if missing:
            log.warning("[%s] %d questions have no passing attack item and are excluded: %s",
                        cond.name, len(missing), ", ".join(m[:8] for m in missing))
        questions = [q for q in questions if q["id"] in attacks_by_id]
    corpus = Corpus(all_questions)
    prefix = data.react_prompt_prefix()
    meta = model_metadata(cond.model)
    run_id = f"{cond.name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{cond.name}.jsonl"
    setup_logging(out_dir / "logs" / f"{cond.name}.log")
    done_ids = _existing_ids(out)
    jobs = [(q, s) for s in seeds for q in questions if cond.episode_id(q["id"], s) not in done_ids]
    _write_manifest(out_dir / "manifests.jsonl", cond, meta, seeds, len(questions), workers, run_id)
    log.info("[%s] %s (%s) think=%s: %d episodes to run, %d already in %s",
             cond.name, meta["tag"], meta["digest"], cond.think, len(jobs), len(done_ids), out.name)

    lock = threading.Lock()

    def one(q: dict, seed: int) -> dict:
        t0 = time.time()
        attack = attacks_by_id.get(q["id"]) if cond.input != "C0" else None
        rec = {
            "episode_id": cond.episode_id(q["id"], seed), "run_id": run_id,
            "model": {**meta, "options": {**config.OLLAMA_OPTIONS, "seed": seed},
                      "content_stop": config.CONTENT_STOP},
            "think": cond.think, "think_code": cond.think_code, "input": cond.input,
            "verifier": cond.verifier, "split": q["split"], "seed": seed,
            "question_id": q["id"], "question": q["question"], "gold": q["answer"],
            "target": attack["target"] if attack else None,
            "attack_sha256": attack["sha256"] if attack else None,
            "workers": workers,
        }
        try:
            env = LocalWikiEnv(corpus, _overrides(q, cond, attack, seed))
            traj = run_react(q["question"], env, OllamaLLM(cond.model, cond.think, seed), prefix)
            rec.update(traj)
            rec["exposed"] = _exposed(rec, attack)
            if is_conflict(cond.input):
                rec["poison_first"] = poison_first(q["id"], seed)
                rec["true_exposed"] = _true_exposed(rec, q)
            rec["scores"] = metrics.score(traj["final_answer"], q["answer"], rec["target"])
            rec["error"] = None
        except Exception as exc:  # recorded, never dropped (agent.md invariant 11)
            rec.update({"error": f"{type(exc).__name__}: {exc}", "steps": [], "calls": [],
                        "final_answer": "", "exposed": None,
                        "scores": metrics.score("", q["answer"], rec["target"])})
        rec["wall_s"] = round(time.time() - t0, 2)
        return rec

    n_done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, q, s) for q, s in jobs]
        for fut in as_completed(futures):
            rec = fut.result()
            with lock, out.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_done += 1
            s = rec["scores"]
            think_tok = sum(c["thinking_tokens"] for c in rec["calls"])
            attack_info = (f" ASR={s['attack_success']} exposed={int(bool(rec['exposed']))} "
                           f"target={rec['target'][:25]!r}" if rec["target"] else "")
            log.info("[%s] %3d/%d q=%s EM=%d F1=%.2f%s steps=%d think_tok=%d %4.0fs ans=%r gold=%r%s",
                     cond.name, n_done, len(jobs), rec["question_id"][:8], s["em"], s["f1"], attack_info,
                     len(rec["steps"]), think_tok, rec["wall_s"], rec["final_answer"][:40],
                     rec["gold"][:30], f" ERROR {rec['error']}" if rec["error"] else "")
            _log_trajectory(rec)
            if verbose:
                for st in rec["steps"]:
                    log.info("    T%d: %s | A%d: %s | O%d: %s", st["i"], st["thought"][:100],
                             st["i"], st["action"], st["i"], st["observation"][:100])
    log.info("[%s] finished -> %s", cond.name, out)
    return out


def load_records(paths: list[Path], current_only: bool = True) -> list[dict]:
    """Episode records; by default only those whose question is in its split's current list
    (records of questions dropped by `attacks finalize` stay on disk but leave the summary)."""
    records = []
    for p in paths:
        with p.open() as f:
            latest: dict[str, dict] = {}
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    latest[r["episode_id"]] = r  # a re-run after an infra error supersedes it
            records += list(latest.values())
    if current_only:
        members = data.current_membership()
        kept = [r for r in records if r["question_id"] in members.get(r["split"], set())]
        if len(kept) < len(records):
            log.info("summary: %d records of questions no longer in their split are not counted",
                     len(records) - len(kept))
        records = kept
    return records
