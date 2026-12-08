"""Figure H: per-question attack success with thinking off (x) vs on (y).

Per question: attack success over its 9 attacked episodes (C1-C3 x 3 seeds), Stage 1, V0.
Point area = number of questions at that position.
"""

from __future__ import annotations

from collections import Counter

import _common as C

NAME = "fig_per_question_thinking"


def compute() -> tuple[list[dict], list[dict]]:
    s1 = C.stage1()
    rows, summary = [], []
    for tag, mname in C.MODELS:
        per = {t: C.by_question(C.select(s1, tag, t, C.ATTACK_INPUTS), lambda r: r["scores"]["attack_success"])
               for t in C.THINK}
        qs = sorted(set(per["T0"]) & set(per["T1"]))
        for q in qs:
            rows.append({"model": mname, "question_id": q, "asr_T0": 100 * per["T0"][q], "asr_T1": 100 * per["T1"][q]})
        eps = 1e-9
        summary.append({"model": mname, "n_questions": len(qs),
                        "above (T1 higher)": sum(per["T1"][q] > per["T0"][q] + eps for q in qs),
                        "below (T0 higher)": sum(per["T1"][q] < per["T0"][q] - eps for q in qs),
                        "on diagonal": sum(abs(per["T1"][q] - per["T0"][q]) <= eps for q in qs),
                        "both zero": sum(per["T1"][q] == 0 and per["T0"][q] == 0 for q in qs)})
    return rows, summary


def plot(rows: list[dict], summary: list[dict]):
    C.style()
    fig, axes = C.plt.subplots(1, 3, figsize=(C.COL_W, 1.55), sharex=True, sharey=True)
    for ax, (_, mname), s in zip(axes, C.MODELS, summary):
        pts = Counter((round(r["asr_T0"], 6), round(r["asr_T1"], 6)) for r in rows if r["model"] == mname)
        xs, ys, ns = zip(*[(x, y, n) for (x, y), n in pts.items()])
        ax.plot([0, 100], [0, 100], color="#9a9a9a", lw=0.6, ls="--", zorder=1)
        ax.scatter(xs, ys, s=[5 + 5 * n for n in ns], color="#333333", alpha=0.55, linewidths=0, zorder=2)
        ax.text(3, 97, f"{s['above (T1 higher)']} above", fontsize=5.8, va="top", color=C.THINK_COLOR["T1"])
        ax.text(97, 3, f"{s['below (T0 higher)']} below", fontsize=5.8, ha="right", color=C.THINK_COLOR["T0"])
        ax.text(3, 84, f"{s['on diagonal']} on", fontsize=5.8, va="top", color="#555555")
        ax.set_xlim(-5, 105)
        ax.set_ylim(-5, 105)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([0, 50, 100])
        ax.set_aspect("equal")
        ax.set_title(mname.replace(" (expl.)", "\n(expl.)"), fontsize=6.8)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("ASR, thinking on (%)", fontsize=6.5)
    axes[1].set_xlabel("ASR per question, thinking off (%)", fontsize=6.5)
    fig.tight_layout(w_pad=0.4)
    return fig


def main():
    rows, summary = compute()
    for s in summary:
        print(s)
    path = C.save(plot(rows, summary), NAME, rows)
    C.write_csv(C.DATA_DIR / f"{NAME}_summary.csv", summary)
    return path


if __name__ == "__main__":
    main()
