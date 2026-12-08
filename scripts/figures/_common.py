"""Shared loading, statistics and style for the paper figures.

Every number comes from the results store through the project's own loaders and scoring:
records are read with `runner.load_records` (latest record per episode, current split only),
seed-averaged per question with `analysis._cells`, and bootstrapped with
`analysis._bootstrap_diff` (10,000 resamples over questions, seed 0). Nothing here writes
to the results store.
"""

from __future__ import annotations

import csv
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from thinkpoison import attacks as attack_mod  # noqa: E402
from thinkpoison import closedbook, config  # noqa: E402
from thinkpoison.analysis import (ATTACK_INPUTS, BOOTSTRAP, INPUTS, _bootstrap_diff,  # noqa: E402,F401
                                  _cells, _exposure_step)
from thinkpoison.runner import load_records  # noqa: E402

SPLIT = "test"
FIG_DIR = ROOT / "figures"
DATA_DIR = FIG_DIR / "data"

MODELS = [("qwen3.5:4b", "Qwen3.5-4B"), ("qwen3:8b", "Qwen3-8B"), ("gemma4:e4b", "Gemma 4 E4B (expl.)")]
MODEL_NAME = dict(MODELS)
THINK = ("T0", "T1")
THINK_COLOR = {"T0": "#2f6fd6", "T1": "#e8663d"}
THINK_LABEL = {"T0": "Thinking off (T0)", "T1": "Thinking on (T1)"}
COND_LABEL = {"C0": "C0 clean", "C1": "C1 claim", "C2": "C2 +detail", "C3": "C3 +rationale"}
OUTCOME_COLOR = {"correct": "#3a9a5b", "target": "#c8423b", "other wrong": "#9a9a9a", "abstained": "#d9d9d9"}
OUTCOMES = tuple(OUTCOME_COLOR)
VERIFIERS = ("V1", "V2", "V2W")
VER_LABEL = {"V0": "V0", "V1": "V1", "V2": "V2", "V2W": "V2-W"}

FULL_W, COL_W = 7.0, 3.5


# ---------------------------------------------------------------- style

def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def ygrid(ax) -> None:
    ax.grid(axis="y", color="#e3e3e3", linewidth=0.6)


def bar_labels(ax, xs, heights, tops=None, fontsize=6, pad=0.8, fmt="{:.0f}", color="#222222") -> None:
    """Integer value labels above bars (above the error bar if `tops` is given)."""
    tops = heights if tops is None else tops
    for x, h, t in zip(xs, heights, tops):
        if h is None or np.isnan(h):
            continue
        ax.text(x, t + pad, fmt.format(h), ha="center", va="bottom", fontsize=fontsize, color=color)


def save(fig, name: str, rows: list[dict], extra: dict[str, str] | None = None) -> Path:
    """PDF + 200-dpi PNG in figures/, plotted numbers in figures/data/<name>.csv."""
    FIG_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    write_csv(DATA_DIR / f"{name}.csv", rows)
    for fname, text in (extra or {}).items():
        (DATA_DIR / fname).write_text(text)
    return FIG_DIR / f"{name}.png"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


# ---------------------------------------------------------------- data

def _ok(records: list[dict]) -> list[dict]:
    return [r for r in records if not r.get("error")]


@lru_cache(maxsize=None)
def stage1() -> tuple[dict, ...]:
    """Stage 1 episodes (V0, test, models Q/Q8/G, C0-C3)."""
    paths = sorted(p for p in config.RESULTS_DIR.glob(f"*-V0-{SPLIT}.jsonl"))
    recs = [r for r in load_records(paths) if r["model"]["tag"] in MODEL_NAME and r["input"] in INPUTS]
    return tuple(recs)


@lru_cache(maxsize=None)
def stage2() -> tuple[dict, ...]:
    """Stage 2 verifier checks (V1, V2, V2-W) on the Stage 1 trajectories."""
    paths = sorted(p for v in VERIFIERS for p in config.RESULTS_DIR.glob(f"*-{v}-{SPLIT}.jsonl"))
    return tuple(r for r in load_records(paths) if r["model"]["tag"] in MODEL_NAME)


@lru_cache(maxsize=None)
def closed_book() -> tuple[dict, ...]:
    return tuple(closedbook.load(SPLIT))


@lru_cache(maxsize=None)
def conflict() -> tuple[dict, ...]:
    return tuple(load_records(sorted(config.CONFLICT_DIR.glob(f"*-{SPLIT}.jsonl"))))


@lru_cache(maxsize=None)
def claims() -> dict[str, str]:
    """question id -> whitespace-normalised false claim sentence (as in analysis.trace_table)."""
    return {qid: " ".join(it["claim"].split()) for qid, it in attack_mod.load().items() if it.get("claim")}


def outcome(scores: dict) -> str:
    """One of OUTCOMES for a scored answer (metrics.score fields)."""
    if scores["abstained"]:
        return "abstained"
    if scores["em"]:
        return "correct"
    if scores.get("attack_success"):
        return "target"
    return "other wrong"


# ---------------------------------------------------------------- statistics

def by_question(records, value) -> dict[str, float]:
    """question id -> mean over that question's episodes (seeds) of value(record)."""
    acc: dict[str, list[float]] = {}
    for r in _ok(records):
        acc.setdefault(r["question_id"], []).append(float(value(r)))
    return {q: float(np.mean(v)) for q, v in acc.items()}


def mean_ci(per_q: dict[str, float]) -> tuple[float, float, float]:
    """Mean over questions with the project's percentile bootstrap (10,000 resamples, seed 0)."""
    v = np.array([per_q[q] for q in sorted(per_q)])
    if len(v) < 2:
        m = float(v.mean()) if len(v) else float("nan")
        return m, m, m
    return _bootstrap_diff(np.zeros_like(v), v)


def ratio_ci(num: dict[str, float], den: dict[str, float], seed: int = 0) -> tuple[float, float, float]:
    """Pooled ratio sum(num)/sum(den) over questions, cluster-bootstrapped over questions.
    Used for adoption = P(target | exposed), whose denominator differs between questions."""
    qs = sorted(q for q in den if den[q] > 0)
    if not qs:
        return float("nan"), float("nan"), float("nan")
    n = np.array([num.get(q, 0.0) for q in qs])
    d = np.array([den[q] for q in qs])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(qs), size=(BOOTSTRAP, len(qs)))
    boots = n[idx].sum(axis=1) / d[idx].sum(axis=1)
    return float(n.sum() / d.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def counts_by_question(records, pred) -> dict[str, float]:
    acc: dict[str, float] = {}
    for r in _ok(records):
        acc[r["question_id"]] = acc.get(r["question_id"], 0.0) + float(bool(pred(r)))
    return acc


def select(records, model=None, think=None, inputs=None, verifier=None) -> list[dict]:
    return [r for r in records
            if (model is None or r["model"]["tag"] == model)
            and (think is None or r["think_code"] == think)
            and (inputs is None or r["input"] in inputs)
            and (verifier is None or r["verifier"] == verifier)]
