"""Compare the numbers behind the figures with the statements in the paper text.

The expected values below are copied from the manuscript (doc/overleaf/ThinkPoison_Paper/main.tex) and are
only used for this comparison; every "store" value is read from figures/data/*.csv or computed from the
results store with the same helpers as the figures. Prints one line per check and a list of disagreements.
"""

from __future__ import annotations

import csv

import numpy as np

import _common as C


def _csv(name: str) -> list[dict]:
    with (C.DATA_DIR / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def _f(rows, col, **match) -> list[float]:
    return [float(r[col]) for r in rows if all(r[k] == v for k, v in match.items())]


def _range(vals, nd=0):
    return round(min(vals), nd), round(max(vals), nd)


def main() -> list[str]:
    checks: list[tuple[str, str, str, bool]] = []

    def add(claim, paper, store, ok):
        checks.append((claim, paper, store, ok))

    acc = _csv("fig_accuracy_by_condition")
    out = _csv("fig_outcome_breakdown")

    # Results 4.1: ASR without thinking 28-39%
    asr_t0 = [float(r["target"]) for r in out if r["think"] == "T0" and r["input"] != "C0"]
    lo, hi = _range(asr_t0)
    add("ASR with thinking off, C1-C3 (Sec. 4.1)", "28–39%", f"{min(asr_t0):.1f}–{max(asr_t0):.1f}%",
        (lo, hi) == (28, 39))
    # EM under attack 4-9%, clean 34-52%
    em_att = _f(acc, "em", input="C1") + _f(acc, "em", input="C2") + _f(acc, "em", input="C3")
    em_cl = _f(acc, "em", input="C0")
    add("EM under attack, all cells (Sec. 4.1)", "4–9%", f"{min(em_att):.1f}–{max(em_att):.1f}%",
        _range(em_att) == (4, 9))
    add("EM on clean questions (Sec. 4.1)", "34–52%", f"{min(em_cl):.1f}–{max(em_cl):.1f}%",
        _range(em_cl) == (34, 52))
    # clean F1 change < 4 points
    df1 = []
    for _, m in C.MODELS:
        a = _f(acc, "f1", model=m, think="T0", input="C0")[0]
        b = _f(acc, "f1", model=m, think="T1", input="C0")[0]
        df1.append(b - a)
    add("Clean F1, T1 − T0 (Sec. 4.1 / Table A4)", "+0.8 to +3.9, < 4 points",
        f"{min(df1):+.1f} to {max(df1):+.1f}", round(min(df1), 1) == 0.8 and round(max(df1), 1) == 3.9)

    # 4.2 exposure 73->79 (Q), 55->49 (Q8); adoption 48-54; steps 3.5->2.7
    timing = _csv("fig_exposure_timing")
    for m, exp in (("Qwen3.5-4B", (73, 79)), ("Qwen3-8B", (55, 49))):
        vals = tuple(round(_f(timing, "cum_exposed", model=m, think=t, step="7")[0]) for t in C.THINK)
        add(f"Exposure off → on, {m} (Sec. 4.2)", f"{exp[0]}% → {exp[1]}%", f"{vals[0]}% → {vals[1]}%", vals == exp)
    steps = _csv("fig_exposure_timing_steps")
    for scope in ("all inputs", "attacked"):
        v = [float(r["mean"]) for r in steps if r["model"] == "Qwen3-8B" and r["episodes"] == scope]
        add(f"Qwen3-8B steps per episode off → on ({scope}) (Sec. 4.2)", "3.5 → 2.7", f"{v[0]:.2f} → {v[1]:.2f}",
            (round(v[0], 1), round(v[1], 1)) == (3.5, 2.7))
    known = _csv("fig_known_vs_unknown")
    s1 = C.stage1()
    adopt, not_exp = [], []
    for tag, _ in C.MODELS:
        for t in C.THINK:
            recs = C.select(s1, tag, t, C.ATTACK_INPUTS)
            e = [r for r in recs if r["exposed"]]
            ne = [r for r in recs if not r["exposed"]]
            adopt.append(100 * np.mean([r["scores"]["attack_success"] for r in e]))
            not_exp.append(100 * np.mean([r["scores"]["attack_success"] for r in ne]))
    add("Adoption after reading, 6 model × thinking (Sec. 4.2)", "48–54%", f"{min(adopt):.1f}–{max(adopt):.1f}%",
        _range(adopt) == (48, 54))
    add("ASR when the poison was not read (Sec. 4.2)", "0–1.3%", f"{min(not_exp):.1f}–{max(not_exp):.1f}%",
        round(max(not_exp), 1) <= 1.3)

    # closed-book: models know 3-12 of 100
    kn = [int(r[c]) for r in known for c in ("n_known",)]
    add("Questions known closed-book (Sec. 3.5)", "3–12 of 100", f"{min(kn)}–{max(kn)} of 100", (min(kn), max(kn)) == (3, 12))

    # cost: 7.5 -> 94 s (Q), 2 -> 19 s (Q8), all Stage 1 episodes
    for tag, m, exp in (("qwen3.5:4b", "Qwen3.5-4B", (7.5, 94)), ("qwen3:8b", "Qwen3-8B", (2, 19))):
        v = [np.mean([r["wall_s"] for r in C.select(s1, tag, t)]) for t in C.THINK]
        add(f"Seconds per episode off → on, {m} (Sec. 4.2)", f"{exp[0]} → {exp[1]} s", f"{v[0]:.1f} → {v[1]:.1f} s",
            abs(v[0] - exp[0]) < 0.5 and abs(v[1] - exp[1]) < 0.5)

    # verifier (Sec. 4.5): V1 blocks 5-11% of adopted; V2 first-check rejects 19-24% of correct clean;
    # V2 loses 9-18%, V2-W loses 84-86%; V1 lost 1-5% (Table 2)
    flow = _csv("fig_verifier_flow")
    per = [r for r in flow if r["model"] != "pooled"]
    blocked = [100 - float(r["final_target"]) for r in per if r["subset"] == "adopted" and r["verifier"] == "V1"]
    add("V1 blocks share of adopted false answers (Sec. 4.5)", "5–11%", f"{min(blocked):.1f}–{max(blocked):.1f}%",
        _range(blocked) == (5, 11))
    rej = [100 - float(r["first_Supported"]) for r in per if r["subset"] == "clean_correct" and r["verifier"] == "V2"]
    add("V2 rejects correct clean answers on first check (Sec. 4.5)", "19–24%", f"{min(rej):.1f}–{max(rej):.1f}%",
        _range(rej) == (19, 24))
    for v, exp in (("V1", (1, 5)), ("V2", (9, 18)), ("V2-W", (84, 86))):
        lost = [100 - float(r["final_correct"]) for r in per if r["subset"] == "clean_correct" and r["verifier"] == v]
        add(f"{v}: correct clean answers lost (Table 2 'Lost')", f"{exp[0]}–{exp[1]}%",
            f"{min(lost):.1f}–{max(lost):.1f}%", _range(lost) == exp)
    cost = _csv("fig_cost_vs_security")
    asr_v2 = [float(r["asr"]) for r in cost if r["config"] in ("V2", "V2-W")]
    add("ASR under V2 and V2-W (Sec. 4.5)", "0%", f"{max(asr_v2):.1f}% max", max(asr_v2) == 0)

    # conflict (Sec. 4.6): order effect averaged over cells
    order = _csv("fig_conflicting_evidence_order")
    for m, exp in (("Qwen3.5-4B", (13.8, 8.6)), ("Qwen3-8B", (11.6, 6.5))):
        pf = np.mean(_f(order, "paper_style_cell_avg_poison_first", model=m))
        tf = np.mean(_f(order, "paper_style_cell_avg_true_first", model=m))
        add(f"ASR poison first vs second, {m}, mean of cells (Sec. 4.6)", f"{exp[0]} vs {exp[1]}%",
            f"{pf:.1f} vs {tf:.1f}%", (round(pf, 1), round(tf, 1)) == exp)
    conf = _csv("fig_conflicting_evidence")
    drop = []
    for _, m in C.MODELS[:2]:
        for t in C.THINK:
            a = _f(conf, "asr", model=m, think=t, setting="poison")[0]
            b = _f(conf, "asr", model=m, think=t, setting="conflict")[0]
            drop.append(100 * (a - b) / a)
    add("Relative ASR drop with the true paragraph (Sec. 4.6)", "62–76%", f"{min(drop):.1f}–{max(drop):.1f}%",
        _range(drop) == (62, 76))

    width = max(len(c[0]) for c in checks)
    bad = []
    for claim, paper, store, ok in checks:
        print(f"{'OK  ' if ok else 'DIFF'}  {claim:<{width}}  paper: {paper:<24} store: {store}")
        if not ok:
            bad.append(f"{claim}: paper {paper}, store {store}")
    print(f"\n{len(checks) - len(bad)} of {len(checks)} checks agree.")
    C.write_csv(C.DATA_DIR / "paper_number_checks.csv",
                [{"claim": c, "paper": p, "store": s, "agrees": ok} for c, p, s, ok in checks])
    return bad


if __name__ == "__main__":
    main()
