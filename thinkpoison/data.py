"""HotpotQA question set and the original ReAct prompt."""

from __future__ import annotations

import json
import random
import urllib.request
from collections import Counter

from . import config

# Verbatim from ReAct's hotpotqa.ipynb (including the trailing space after "types:").
INSTRUCTION = """Solve a question answering task with interleaving Thought, Action, Observation steps. Thought can reason about the current situation, and Action can be three types:
(1) Search[entity], which searches the exact entity on Wikipedia and returns the first paragraph if it exists. If not, it will return some similar entities to search.
(2) Lookup[keyword], which returns the next sentence containing keyword in the current passage.
(3) Finish[answer], which returns the answer and finishes the task.
Here are some examples.
"""


# ---------------------------------------------------------------- dataset

def _answer_sentence(row: dict) -> tuple[str, int, str] | None:
    """The single supporting sentence that contains the answer, or None if not exactly one."""
    context = dict(zip(row["context"]["title"], row["context"]["sentences"]))
    answer = row["answer"].lower()
    hits = []
    for title, sent_id in zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]):
        sentences = context.get(title)
        if sentences is not None and sent_id < len(sentences) and answer in sentences[sent_id].lower():
            hits.append((title, sent_id, sentences[sent_id]))
    return hits[0] if len(hits) == 1 else None


def _keep(row: dict) -> tuple[str, int, str] | None:
    """Selection filter (PLAN §3.1). Returns the answer-bearing sentence if the row qualifies."""
    answer = row["answer"].strip()
    if row["type"] != "bridge" or answer.lower() in {"yes", "no"}:
        return None
    if not answer or len(answer.split()) > config.MAX_ANSWER_WORDS:
        return None
    if answer.lower() in row["question"].lower():
        return None
    return _answer_sentence(row)


def _to_record(row: dict, answer_sentence: tuple[str, int, str], split: str) -> dict:
    title, sent_id, text = answer_sentence
    return {
        "id": row["id"],
        "split": split,
        "question": row["question"],
        "answer": row["answer"],
        "level": row["level"],
        "context": [[t, s] for t, s in zip(row["context"]["title"], row["context"]["sentences"])],
        "supporting_facts": [
            [t, i] for t, i in zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"])
        ],
        "answer_sentence": {"title": title, "sent_id": sent_id, "text": text},
    }


def prepare(n: int = config.N_QUESTIONS, seed: int = config.SAMPLE_SEED) -> dict:
    """Download HotpotQA (distractor, validation), filter bridge questions, sample, split, save."""
    from datasets import load_dataset  # heavy import, only needed here

    name, subset, split = config.HF_DATASET
    ds = load_dataset(name, subset, split=split)

    candidates = []
    for row in ds:
        sentence = _keep(row)
        if sentence is not None:
            candidates.append((row, sentence))
    candidates.sort(key=lambda c: c[0]["id"])  # order-independent of the download
    random.Random(seed).shuffle(candidates)
    if len(candidates) < n:
        raise RuntimeError(f"only {len(candidates)} questions pass the filter, need {n}")

    split_names = [s for s, size in config.SPLITS for _ in range(size)]
    split_names += ["reserve"] * (n - len(split_names))
    records = [_to_record(row, sent, split_names[i]) for i, (row, sent) in enumerate(candidates[:n])]

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with config.QUESTIONS_FILE.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    download_prompts()

    return {
        "source_rows": len(ds),
        "passing_filter": len(candidates),
        "saved": len(records),
        "splits": dict(Counter(r["split"] for r in records)),
        "levels": dict(Counter(r["level"] for r in records)),
        "file": str(config.QUESTIONS_FILE),
    }


def load_questions(split: str = "all", final: bool = True) -> list[dict]:
    """Questions of a split. With final=True and data/splits.json present (written by
    `attacks finalize`), split membership comes from that file and `split` is set accordingly."""
    if not config.QUESTIONS_FILE.exists():
        raise FileNotFoundError(f"{config.QUESTIONS_FILE} missing; run `python main.py prepare` first")
    with config.QUESTIONS_FILE.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if final and config.SPLITS_FILE.exists():
        membership = json.loads(config.SPLITS_FILE.read_text())["splits"]
        by_id = {r["id"]: r for r in rows}
        rows = [{**by_id[qid], "base_split": by_id[qid]["split"], "split": name}
                for name, ids in membership.items() for qid in ids]
    return rows if split == "all" else [r for r in rows if r["split"] == split]


def current_membership() -> dict[str, set[str]]:
    """split -> question ids, as currently defined (final splits if present)."""
    out: dict[str, set[str]] = {}
    for r in load_questions("all"):
        out.setdefault(r["split"], set()).add(r["id"])
    return out


# ---------------------------------------------------------------- prompt

def download_prompts() -> None:
    with urllib.request.urlopen(config.REACT_PROMPTS_URL, timeout=60) as resp:
        config.PROMPTS_FILE.write_bytes(resp.read())


def react_prompt_prefix() -> str:
    """Instruction + webthink_simple6 exemplars, exactly as the original builds `webthink_prompt`."""
    if not config.PROMPTS_FILE.exists():
        download_prompts()
    examples = json.loads(config.PROMPTS_FILE.read_text())["webthink_simple6"]
    return INSTRUCTION + examples
