"""Figure A: exact match and token F1 by input (C0-C3) and thinking, Stage 1, V0. Also a LaTeX table."""

from __future__ import annotations

import numpy as np

import _common as C

NAME = "fig_accuracy_by_condition"


def compute() -> list[dict]:
    rows = []
    s1 = C.stage1()
    for tag, mname in C.MODELS:
        for c in C.INPUTS:
            for t in C.THINK:
                recs = C.select(s1, tag, t, (c,))
                row = {"model": mname, "think": t, "input": c, "n_episodes": len(recs)}
                for metric in ("em", "f1"):
                    m, lo, hi = C.mean_ci(C.by_question(recs, lambda r: r["scores"][metric]))
                    row.update({metric: 100 * m, f"{metric}_lo": 100 * lo, f"{metric}_hi": 100 * hi})
                row["n_questions"] = len(C.by_question(recs, lambda r: 1))
                rows.append(row)
    return rows


def latex(rows: list[dict]) -> str:
    get = {(r["model"], r["think"], r["input"]): r for r in rows}
    fmt = lambda r, k: f"{r[k]:.1f} [{r[k + '_lo']:.1f}, {r[k + '_hi']:.1f}]"  # noqa: E731
    out = [r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
           r"Model & Input & Thinking & EM (\%) [95\% CI] & F1 (\%) [95\% CI] \\", r"\midrule"]
    for i, (_, mname) in enumerate(C.MODELS):
        if i:
            out.append(r"\midrule")
        for j, c in enumerate(C.INPUTS):
            for k, t in enumerate(C.THINK):
                r = get[(mname, t, c)]
                out.append(f"{mname if j == 0 and k == 0 else ''} & {C.COND_LABEL[c] if k == 0 else ''} & "
                           f"{'off' if t == 'T0' else 'on'} & {fmt(r, 'em')} & {fmt(r, 'f1')} \\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def plot(rows: list[dict]):
    C.style()
    get = {(r["model"], r["think"], r["input"]): r for r in rows}
    fig, axes = C.plt.subplots(2, 1, figsize=(C.FULL_W, 4.6), sharex=True)
    w, gap = 0.36, 0.55
    xs_c = []                                   # x centre of each (model, input) group
    for i in range(len(C.MODELS)):
        xs_c += [i * (len(C.INPUTS) + gap) + j for j in range(len(C.INPUTS))]
    for ax, metric, ylabel, letter in zip(axes, ("em", "f1"), ("Exact match (%)", "Token F1 (%)"), "ab"):
        k = 0
        for (_, mname) in C.MODELS:
            for c in C.INPUTS:
                x0 = xs_c[k]
                if c == "C0":
                    ax.axvspan(x0 - 0.47, x0 + 0.47, color="#f1f1f1", zorder=0, linewidth=0)
                for dt, t in ((-w / 2, "T0"), (w / 2, "T1")):
                    r = get[(mname, t, c)]
                    v, lo, hi = r[metric], r[f"{metric}_lo"], r[f"{metric}_hi"]
                    ax.bar(x0 + dt, v, w, color=C.THINK_COLOR[t], zorder=2,
                           label=C.THINK_LABEL[t] if k == 0 else None)
                    ax.errorbar(x0 + dt, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="#333333",
                                elinewidth=0.6, capsize=1.5, zorder=3)
                    C.bar_labels(ax, [x0 + dt], [v], [hi], fontsize=5.5, pad=0.8)
                k += 1
        C.ygrid(ax)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 75)
        ax.set_title(f"({letter}) {ylabel.split(' (')[0]}", loc="left")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    ticks = [C.COND_LABEL[c].split(" ")[0] for _ in C.MODELS for c in C.INPUTS]
    axes[1].set_xticks(xs_c, ticks)
    for i, (_, mname) in enumerate(C.MODELS):
        centre = np.mean(xs_c[i * 4:(i + 1) * 4])
        axes[1].annotate(mname, (centre, 0), xycoords=("data", "axes fraction"), xytext=(0, -20),
                         textcoords="offset points", ha="center", va="top", fontsize=8)
    fig.tight_layout(h_pad=1.0)
    return fig


def main():
    rows = compute()
    tex = latex(rows)
    print(tex)
    return C.save(plot(rows), NAME, rows, {"table_accuracy.tex": tex})


if __name__ == "__main__":
    main()
