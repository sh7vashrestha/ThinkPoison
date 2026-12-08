"""Figure F: when the agent reads the poison, and how many ReAct steps it takes.

(a) cumulative share of attacked episodes (C1-C3, Stage 1, V0) that have read the poisoned paragraph by
step k, using `analysis._exposure_step` (first step whose observation contains the false claim).
(b) ReAct steps per episode (`n_steps`), all Stage 1 episodes (C0-C3, V0).
"""

from __future__ import annotations

import numpy as np

import _common as C

NAME = "fig_exposure_timing"
STEPS = range(1, C.config.MAX_STEPS + 1)


def compute() -> tuple[list[dict], list[dict]]:
    s1, claims = C.stage1(), C.claims()
    cum_rows, step_rows = [], []
    for tag, mname in C.MODELS:
        for t in C.THINK:
            recs = C.select(s1, tag, t, C.ATTACK_INPUTS)
            first = [C._exposure_step(r, claims[r["question_id"]]) for r in recs]
            for k in STEPS:
                share = C.mean_ci(C.by_question(
                    [dict(r, _k=f) for r, f in zip(recs, first)],
                    lambda r, k=k: r["_k"] is not None and r["_k"] <= k))
                cum_rows.append({"model": mname, "think": t, "step": k, "n_episodes": len(recs),
                                 "cum_exposed": 100 * share[0], "lo": 100 * share[1], "hi": 100 * share[2]})
            for scope, inputs in (("all inputs", C.INPUTS), ("attacked", C.ATTACK_INPUTS)):
                n = np.array([r["n_steps"] for r in C.select(s1, tag, t, inputs)])
                step_rows.append({"model": mname, "think": t, "episodes": scope, "n_episodes": len(n),
                                  "mean": n.mean(), "median": float(np.median(n)), "q1": float(np.percentile(n, 25)),
                                  "q3": float(np.percentile(n, 75)), "min": int(n.min()), "max": int(n.max()),
                                  **{f"share_{s}": 100 * float((n == s).mean()) for s in STEPS}})
    return cum_rows, step_rows


def plot(cum_rows: list[dict], step_rows: list[dict]):
    C.style()
    fig = C.plt.figure(figsize=(C.FULL_W, 2.25))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.45], wspace=0.32)
    for i, (_, mname) in enumerate(C.MODELS):
        ax = fig.add_subplot(gs[0, i])
        for t in C.THINK:
            rs = [r for r in cum_rows if r["model"] == mname and r["think"] == t]
            y = [r["cum_exposed"] for r in rs]
            ax.fill_between(list(STEPS), [r["lo"] for r in rs], [r["hi"] for r in rs], color=C.THINK_COLOR[t],
                            alpha=0.12, linewidth=0)
            ax.plot(list(STEPS), y, "-o", color=C.THINK_COLOR[t], ms=2.6, lw=1.2,
                    label="off" if t == "T0" else "on")
            ax.text(7.25, y[-1], f"{y[-1]:.0f}", fontsize=6, va="center", color=C.THINK_COLOR[t])
        ax.set_ylim(0, 100)
        ax.set_xlim(0.7, 7.9)
        ax.set_xticks(list(STEPS))
        C.ygrid(ax)
        ax.set_title(("(a) " if i == 0 else "") + mname, loc="left", fontsize=7.5)
        ax.set_xlabel("ReAct step")
        if i == 0:
            ax.set_ylabel("Read the poison by step (%)")
            ax.legend(frameon=False, loc="lower right", fontsize=6.5)
        else:
            ax.set_yticklabels([])
    ax = fig.add_subplot(gs[0, 3])
    data, pos, cols = [], [], []
    for i, (tag, mname) in enumerate(C.MODELS):
        for j, t in enumerate(C.THINK):
            data.append(np.array([r["n_steps"] for r in C.select(C.stage1(), tag, t, C.INPUTS)]))
            pos.append(i * 2.6 + j * 1.0)
            cols.append(C.THINK_COLOR[t])
    bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False, whis=(5, 95),
                    medianprops=dict(color="white", linewidth=1.2), whiskerprops=dict(linewidth=0.7),
                    capprops=dict(linewidth=0.7))
    for patch, c in zip(bp["boxes"], cols):
        patch.set(facecolor=c, edgecolor=c)
    for p_, d in zip(pos, data):
        ax.plot(p_, d.mean(), marker="D", ms=2.8, mfc="white", mec="#222222", mew=0.6, zorder=4)
        ax.text(p_, 7.35, f"{d.mean():.1f}", ha="center", fontsize=5.8)
    ax.set_xticks([np.mean(pos[2 * i:2 * i + 2]) for i in range(len(C.MODELS))],
                  [m.replace(" (expl.)", "\n(expl.)") for _, m in C.MODELS], fontsize=6.3)
    ax.set_ylim(0.5, 7.9)
    ax.set_yticks(list(STEPS))
    C.ygrid(ax)
    ax.set_ylabel("ReAct steps per episode")
    ax.set_title("(b) Steps per episode", loc="left", fontsize=7.5)
    ax.text(0.0, -0.3, "box: IQR, whiskers: 5–95%, ◇ and number: mean", transform=ax.transAxes,
            fontsize=5.5, color="#555555", va="top")
    return fig


def main():
    cum_rows, step_rows = compute()
    path = C.save(plot(cum_rows, step_rows), NAME, cum_rows)
    C.write_csv(C.DATA_DIR / f"{NAME}_steps.csv", step_rows)
    return path


if __name__ == "__main__":
    main()
