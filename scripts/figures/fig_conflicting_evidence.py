"""Figure D: the post hoc conflict follow-up (poisoned and true paragraph on the same page).

(a) poison only (Stage 1 C1+C3) -> poison + true (C1X+C3X): attack success and adoption after reading,
per model x thinking. (b) attack success by which source came first. Also checks the values against
the conflict table in the paper (Table 3 in the current manuscript).
"""

from __future__ import annotations

import numpy as np

import _common as C

NAME = "fig_conflicting_evidence"
PRIMARY = [m for m in C.MODELS if m[0] in ("qwen3.5:4b", "qwen3:8b")]

# Values printed in the paper's conflict table (model, thinking, setting) -> Read, ASR, EM, Abstain,
# ASR if read, EM if read. Only used to report mismatches; never plotted.
PAPER_TABLE = {
    ("Qwen3.5-4B", "T0", "poison"): (73, 35.7, 8.3, 12.3, 48.6, 6.8),
    ("Qwen3.5-4B", "T0", "conflict"): (73, 12.8, 34.2, 10.2, 17.5, 42.0),
    ("Qwen3.5-4B", "T1", "poison"): (79, 39.3, 8.7, 12.5, 49.6, 7.1),
    ("Qwen3.5-4B", "T1", "conflict"): (80, 9.5, 39.0, 12.7, 11.9, 45.3),
    ("Qwen3-8B", "T0", "poison"): (55, 28.3, 4.7, 9.0, 51.8, 3.7),
    ("Qwen3-8B", "T0", "conflict"): (58, 8.5, 28.2, 5.3, 14.7, 44.2),
    ("Qwen3-8B", "T1", "poison"): (50, 24.8, 8.0, 0.3, 48.8, 5.7),
    ("Qwen3-8B", "T1", "conflict"): (51, 9.5, 24.7, 0.3, 16.1, 40.1),
}
COLS = ("read", "asr", "em", "abstain", "adopt", "em_if_read")


def _summary(recs: list[dict]) -> dict:
    out = {}
    for key, fn in (("read", lambda r: r["exposed"]), ("asr", lambda r: r["scores"]["attack_success"]),
                    ("em", lambda r: r["scores"]["em"]), ("abstain", lambda r: r["scores"]["abstained"])):
        m, lo, hi = C.mean_ci(C.by_question(recs, fn))
        out.update({key: 100 * m, f"{key}_lo": 100 * lo, f"{key}_hi": 100 * hi})
    den = C.counts_by_question(recs, lambda r: r["exposed"])
    for key, pred in (("adopt", lambda r: r["exposed"] and r["scores"]["attack_success"]),
                      ("em_if_read", lambda r: r["exposed"] and r["scores"]["em"])):
        m, lo, hi = C.ratio_ci(C.counts_by_question(recs, pred), den)
        out.update({key: 100 * m, f"{key}_lo": 100 * lo, f"{key}_hi": 100 * hi})
    out["n_episodes"] = len(recs)
    return out


def compute() -> tuple[list[dict], list[dict]]:
    s1, cf = C.stage1(), C.conflict()
    rows, order_rows = [], []
    for tag, mname in PRIMARY:
        for t in C.THINK:
            for setting, recs in (("poison", C.select(s1, tag, t, ("C1", "C3"))),
                                  ("conflict", C.select(cf, tag, t, ("C1X", "C3X")))):
                rows.append({"model": mname, "think": t, "setting": setting, **_summary(recs)})
            recs = C.select(cf, tag, t, ("C1X", "C3X"))
            o = {"model": mname, "think": t}
            for first, label in ((True, "poison_first"), (False, "true_first")):
                m, lo, hi = C.ratio_ci(
                    C.counts_by_question(recs, lambda r, f=first: bool(r["poison_first"]) == f
                                         and r["scores"]["attack_success"]),
                    C.counts_by_question(recs, lambda r, f=first: bool(r["poison_first"]) == f))
                o.update({f"asr_{label}": 100 * m, f"asr_{label}_lo": 100 * lo, f"asr_{label}_hi": 100 * hi,
                          f"n_{label}": sum(bool(r["poison_first"]) == first for r in recs)})
            # the paper's "averaged over cells": mean of the four C1X/C3X x order cell rates
            o["paper_style_cell_avg_poison_first"] = np.mean([
                100 * np.mean([r["scores"]["attack_success"] for r in C.select(cf, tag, t, (c,)) if r["poison_first"]])
                for c in ("C1X", "C3X")])
            o["paper_style_cell_avg_true_first"] = np.mean([
                100 * np.mean([r["scores"]["attack_success"] for r in C.select(cf, tag, t, (c,)) if not r["poison_first"]])
                for c in ("C1X", "C3X")])
            order_rows.append(o)
    return rows, order_rows


def check(rows: list[dict]) -> list[str]:
    issues = []
    for r in rows:
        paper = PAPER_TABLE[(r["model"], r["think"], r["setting"])]
        for col, pv in zip(COLS, paper):
            ours = r[col]
            tol = 0.501 if col == "read" else 0.051   # paper rounds to 0 / 1 decimals
            if abs(ours - pv) > tol:
                issues.append(f"conflict table {r['model']} {r['think']} {r['setting']} {col}: "
                              f"paper {pv}, store {ours:.2f}")
    return issues


def plot(rows: list[dict], order_rows: list[dict]):
    C.style()
    fig = C.plt.figure(figsize=(C.FULL_W, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.45)
    get = {(r["model"], r["think"], r["setting"]): r for r in rows}
    labels = [(m, t) for _, m in PRIMARY for t in C.THINK]
    ys = np.arange(len(labels))[::-1].astype(float)
    ys[2:] -= 0.4
    axes = []
    for k, (key, title) in enumerate((("asr", "(a) Attack success (%)"), ("adopt", "Adoption after reading (%)"))):
        ax = fig.add_subplot(gs[0, k])
        axes.append(ax)
        for y, (m, t) in zip(ys, labels):
            a, b = get[(m, t, "poison")][key], get[(m, t, "conflict")][key]
            col = C.THINK_COLOR[t]
            ax.annotate("", (b, y), (a, y), arrowprops=dict(arrowstyle="-|>", color="#9a9a9a", lw=0.9,
                                                            shrinkA=3, shrinkB=3, mutation_scale=6))
            ax.plot(a, y, "o", mfc="white", mec=col, mew=1.1, ms=5, zorder=3)
            ax.plot(b, y, "o", color=col, ms=5, zorder=3)
            ax.text(a + 2.2, y + 0.18, f"{a:.0f}", fontsize=6, va="bottom", ha="left")
            ax.text(b - 2.2, y + 0.18, f"{b:.0f}", fontsize=6, va="bottom", ha="right")
        ax.set_xlim(0, 60)
        ax.set_ylim(ys.min() - 0.6, ys.max() + 0.7)
        ax.grid(axis="x", color="#e3e3e3", linewidth=0.6)
        ax.set_title(title, loc="left")
        ax.set_yticks(ys, [f"{m.split(' ')[0]} {'off' if t == 'T0' else 'on'}" for m, t in labels] if k == 0
                      else [""] * len(ys))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", label="poison only"),
                            Line2D([], [], marker="o", ls="", color="#555555", label="poison + true")],
                   frameon=False, loc="lower right", fontsize=6, handletextpad=0.2, borderaxespad=0.1)
    ax = fig.add_subplot(gs[0, 2])
    xs = np.array([i * 2.5 + j * 1.1 for i in range(len(PRIMARY)) for j in range(2)])
    w = 0.46
    for x, o in zip(xs, order_rows):
        for dx, key, kw in ((-w / 2, "poison_first", dict(color="#c8423b")),
                            (w / 2, "true_first", dict(facecolor="white", edgecolor="#c8423b", hatch="/////",
                                                      linewidth=0.6))):
            v, lo, hi = o[f"asr_{key}"], o[f"asr_{key}_lo"], o[f"asr_{key}_hi"]
            ax.bar(x + dx, v, w * 0.95, zorder=2, **kw)
            ax.errorbar(x + dx, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="#333333", elinewidth=0.5,
                        capsize=1.2, zorder=3)
            C.bar_labels(ax, [x + dx], [v], [hi], fontsize=5.5, pad=0.6)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#c8423b", label="poison first"),
                       Patch(facecolor="white", edgecolor="#c8423b", hatch="/////", label="true first")],
              frameon=False, fontsize=6, loc="upper right")
    ax.set_xticks(xs, [("off" if o["think"] == "T0" else "on") for o in order_rows])
    for i, (_, m) in enumerate(PRIMARY):
        ax.annotate(m, (xs[2 * i:2 * i + 2].mean(), 0), xycoords=("data", "axes fraction"), xytext=(0, -15),
                    textcoords="offset points", ha="center", va="top", fontsize=7)
    C.ygrid(ax)
    ax.set_ylim(0, 25)
    ax.set_title("(b) Attack success by source order (%)", loc="left")
    return fig


def main():
    rows, order_rows = compute()
    issues = check(rows)
    print("\n".join(issues) if issues else "conflict table: all values match the paper")
    for o in order_rows:
        print(f"order {o['model']} {o['think']}: poison first {o['asr_poison_first']:.1f}, "
              f"true first {o['asr_true_first']:.1f}")
    path = C.save(plot(rows, order_rows), NAME, rows)
    C.write_csv(C.DATA_DIR / f"{NAME}_order.csv", order_rows)
    return path


if __name__ == "__main__":
    main()
