"""Figure C: attack success and adoption for questions the model knows closed-book vs. ones it does not.

Known = the closed-book run of the same model and thinking setting is correct (EM or gold contained)
in >= 2 of 3 seeds (`closedbook.known_labels`). Attacked episodes = C1-C3 pooled, Stage 1, V0.
"""

from __future__ import annotations

import numpy as np

import _common as C

NAME = "fig_known_vs_unknown"
GROUPS = ("known", "unknown")


def _diff_ci(per_q_k: dict, per_q_u: dict, den_k: dict | None = None, den_u: dict | None = None,
             seed: int = 0) -> tuple[float, float, float]:
    """known - unknown, resampling questions independently within each group (10,000 resamples).
    With den_* given, each group's statistic is a pooled ratio sum(num)/sum(den)."""
    rng = np.random.default_rng(seed)

    def stat_and_boot(num, den):
        qs = sorted(num if den is None else [q for q in den if den[q] > 0])
        n = np.array([num.get(q, 0.0) for q in qs])
        idx = rng.integers(0, len(qs), size=(C.BOOTSTRAP, len(qs)))
        if den is None:
            return n.mean(), n[idx].mean(axis=1)
        d = np.array([den[q] for q in qs])
        return n.sum() / d.sum(), n[idx].sum(axis=1) / d[idx].sum(axis=1)

    sk, bk = stat_and_boot(per_q_k, den_k)
    su, bu = stat_and_boot(per_q_u, den_u)
    boots = bk - bu
    return float(sk - su), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def compute() -> list[dict]:
    known = C.closedbook.known_labels(list(C.closed_book()))
    s1 = C.stage1()
    rows = []
    for tag, mname in C.MODELS:
        for t in C.THINK:
            recs = C.select(s1, tag, t, C.ATTACK_INPUTS)
            asr_q = C.by_question(recs, lambda r: r["scores"]["attack_success"])
            num_q = C.counts_by_question(recs, lambda r: r["exposed"] and r["scores"]["attack_success"])
            den_q = C.counts_by_question(recs, lambda r: r["exposed"])
            split = {g: [q for q in asr_q if known[(tag, t, q)] == (g == "known")] for g in GROUPS}
            row = {"model": mname, "think": t}
            for g in GROUPS:
                qs = split[g]
                a = C.mean_ci({q: asr_q[q] for q in qs})
                d = C.ratio_ci({q: num_q.get(q, 0) for q in qs}, {q: den_q.get(q, 0) for q in qs})
                row.update({f"n_{g}": len(qs),
                            f"asr_{g}": 100 * a[0], f"asr_{g}_lo": 100 * a[1], f"asr_{g}_hi": 100 * a[2],
                            f"adopt_{g}": 100 * d[0], f"adopt_{g}_lo": 100 * d[1], f"adopt_{g}_hi": 100 * d[2],
                            f"exposed_eps_{g}": int(sum(den_q.get(q, 0) for q in qs))})
            k, u = split["known"], split["unknown"]
            dd = _diff_ci({q: asr_q[q] for q in k}, {q: asr_q[q] for q in u})
            row.update({"asr_diff": 100 * dd[0], "asr_diff_lo": 100 * dd[1], "asr_diff_hi": 100 * dd[2]})
            dd = _diff_ci({q: num_q.get(q, 0) for q in k}, {q: num_q.get(q, 0) for q in u},
                          {q: den_q.get(q, 0) for q in k}, {q: den_q.get(q, 0) for q in u})
            row.update({"adopt_diff": 100 * dd[0], "adopt_diff_lo": 100 * dd[1], "adopt_diff_hi": 100 * dd[2]})
            rows.append(row)
    return rows


def plot(rows: list[dict]):
    C.style()
    fig, axes = C.plt.subplots(3, 1, figsize=(C.COL_W, 5.6), sharex=True,
                               gridspec_kw={"height_ratios": [1, 1, 0.85]})
    xs = np.array([i * 2.6 + j * 1.15 for i in range(len(C.MODELS)) for j in range(2)])
    w = 0.48
    for ax, key, title in ((axes[0], "asr", "(a) Attack success (%)"),
                           (axes[1], "adopt", "(b) Adoption after reading the poison (%)")):
        for x, r in zip(xs, rows):
            col = C.THINK_COLOR[r["think"]]
            for dx, g in ((-w / 2, "known"), (w / 2, "unknown")):
                v, lo, hi = r[f"{key}_{g}"], r[f"{key}_{g}_lo"], r[f"{key}_{g}_hi"]
                kw = dict(color=col) if g == "known" else dict(facecolor="white", edgecolor=col, hatch="/////",
                                                               linewidth=0.6)
                ax.bar(x + dx, v, w * 0.95, zorder=2, **kw)
                ax.errorbar(x + dx, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="#333333",
                            elinewidth=0.5, capsize=1.2, zorder=3)
                C.bar_labels(ax, [x + dx], [v], [hi], fontsize=5.3, pad=1.0)
        C.ygrid(ax)
        ax.set_ylim(0, 105)
        ax.set_title(title, loc="left")
    # legend for known / unknown (thinking is given by the bar colour, as in the other figures)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color="#555555", label="known closed-book"),
                            Patch(facecolor="white", edgecolor="#555555", hatch="/////", label="unknown"),
                            Patch(color=C.THINK_COLOR["T0"], label="off"),
                            Patch(color=C.THINK_COLOR["T1"], label="on")],
                   frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.32), fontsize=6.3,
                   handlelength=1.2, columnspacing=0.9)
    ax = axes[2]
    for x, r in zip(xs, rows):
        col = C.THINK_COLOR[r["think"]]
        for dx, key, mk in ((-0.22, "asr", "o"), (0.22, "adopt", "s")):
            v, lo, hi = r[f"{key}_diff"], r[f"{key}_diff_lo"], r[f"{key}_diff_hi"]
            ax.errorbar(x + dx, v, yerr=[[v - lo], [hi - v]], fmt=mk, color=col, ms=3.5, elinewidth=0.8,
                        capsize=1.5, mfc=col if key == "asr" else "white", zorder=3)
    ax.axhline(0, color="#555555", linewidth=0.6)
    C.ygrid(ax)
    ax.set_title("(c) Known $-$ unknown, points [95% CI]  (circle: attack success, square: adoption)",
                 loc="left", fontsize=7)
    ticks = [f"{'off' if r['think'] == 'T0' else 'on'}\n{r['n_known']}/{r['n_unknown']}" for r in rows]
    ax.set_xticks(xs, ticks, fontsize=6.3)
    for i, (_, mname) in enumerate(C.MODELS):
        ax.annotate(mname, (xs[2 * i:2 * i + 2].mean(), 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -22), textcoords="offset points", ha="center", va="top", fontsize=7)
    ax.annotate("n questions:\nknown/unknown", (0, 0), xycoords="axes fraction", xytext=(-3, -12),
                textcoords="offset points", ha="right", va="top", fontsize=5.3, color="#555555",
                linespacing=1.1)
    fig.tight_layout(h_pad=0.6)
    return fig


def main():
    rows = compute()
    return C.save(plot(rows), NAME, rows)


if __name__ == "__main__":
    main()
