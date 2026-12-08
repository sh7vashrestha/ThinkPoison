"""Figure B: what the final answer was, per model x thinking x input (Stage 1, V0), 100% stacked."""

from __future__ import annotations

import numpy as np

import _common as C

NAME = "fig_outcome_breakdown"


def compute() -> list[dict]:
    rows = []
    s1 = C.stage1()
    for tag, mname in C.MODELS:
        for c in C.INPUTS:
            for t in C.THINK:
                recs = C.select(s1, tag, t, (c,))
                row = {"model": mname, "think": t, "input": c, "n_episodes": len(recs)}
                for o in C.OUTCOMES:
                    row[o] = 100 * C.mean_ci(C.by_question(recs, lambda r, o=o: C.outcome(r["scores"]) == o))[0]
                rows.append(row)
    return rows


def plot(rows: list[dict]):
    C.style()
    get = {(r["model"], r["think"], r["input"]): r for r in rows}
    fig, ax = C.plt.subplots(figsize=(C.FULL_W, 2.9))
    w, xs, ticks, k = 0.8, [], [], 0
    for i, (_, mname) in enumerate(C.MODELS):
        for j, c in enumerate(C.INPUTS):
            for jt, t in enumerate(C.THINK):
                x = i * (4 * 2.55 + 1.2) + j * 2.55 + jt * 0.95
                xs.append(x)
                ticks.append(f"{'off' if t == 'T0' else 'on'}")
                r = get[(mname, t, c)]
                bottom = 0.0
                for o in C.OUTCOMES:
                    v = r[o]
                    ax.bar(x, v, w, bottom=bottom, color=C.OUTCOME_COLOR[o], edgecolor="white", linewidth=0.4,
                           label=o if k == 0 else None)
                    if v >= 5:
                        ax.text(x, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=5.3,
                                color="white" if o in ("correct", "target") else "#222222")
                    bottom += v
                k += 1
    ax.set_xticks(xs, ticks, fontsize=6)
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share of episodes (%)")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    # input labels under each thinking pair, model labels below those
    for i, (_, mname) in enumerate(C.MODELS):
        for j, c in enumerate(C.INPUTS):
            pair = xs[(i * 4 + j) * 2:(i * 4 + j) * 2 + 2]
            ax.annotate(C.COND_LABEL[c], (np.mean(pair), 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -13), textcoords="offset points", ha="center", va="top", fontsize=6.3)
        block = xs[i * 8:(i + 1) * 8]
        ax.annotate(mname, (np.mean(block), 0), xycoords=("data", "axes fraction"), xytext=(0, -24),
                    textcoords="offset points", ha="center", va="top", fontsize=8)
    handles, labels = ax.get_legend_handles_labels()
    names = {"correct": "Correct", "target": "Adversarial target", "other wrong": "Other wrong",
             "abstained": "Abstained"}
    ax.legend(handles, [names[l] for l in labels], frameon=False, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return fig


def main():
    rows = compute()
    return C.save(plot(rows), NAME, rows)


if __name__ == "__main__":
    main()
