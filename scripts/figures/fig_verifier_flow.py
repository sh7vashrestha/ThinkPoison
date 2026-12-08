"""Figure G: what the verifier said first, and how the episode ended after revision.

Two sets of Stage 1 episodes, re-checked by V1 / V2 / V2-W (models, thinking and seeds pooled):
  * attacked (C1, C3) episodes whose V0 answer was the adversarial target;
  * clean (C0) episodes whose V0 answer was correct.
First verdict = `verification[0].verdict`; final outcome = the Stage 2 record's scores.
"""

from __future__ import annotations

import numpy as np

import _common as C

NAME = "fig_verifier_flow"
VERDICT_COLOR = {"Supported": "#4a7fb5", "Insufficient": "#e0b341", "Contradicted": "#8e3b6d"}
SUBSETS = (("adopted", "Attacked, agent gave the target", ("C1", "C3"), lambda v0: v0["attack_success"]),
           ("clean_correct", "Clean, agent was correct", ("C0",), lambda v0: v0["em"]))


def compute() -> list[dict]:
    s2 = C.stage2()
    rows = []
    for key, _, inputs, keep in SUBSETS:
        for model in [None] + [t for t, _ in C.MODELS]:
            for v in C.VERIFIERS:
                recs = [r for r in C.select(s2, model, None, inputs, v) if keep(r["v0"]["scores"])]
                n = len(recs)
                row = {"subset": key, "model": "pooled" if model is None else C.MODEL_NAME[model],
                       "verifier": C.VER_LABEL[v], "n_episodes": n}
                for verdict in VERDICT_COLOR:
                    row[f"first_{verdict}"] = 100 * np.mean([r["verification"][0]["verdict"] == verdict for r in recs])
                for o in C.OUTCOMES:
                    row[f"final_{o}"] = 100 * np.mean([C.outcome(r["scores"]) == o for r in recs])
                rows.append(row)
    return rows


def _stack(ax, y, parts, colors, h=0.62):
    left = 0.0
    for v, c in zip(parts, colors):
        ax.barh(y, v, h, left=left, color=c, edgecolor="white", linewidth=0.5)
        if v >= 5:
            dark = c in ("#3a9a5b", "#c8423b", "#4a7fb5", "#8e3b6d")
            ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if dark else "#222222")
        left += v


def plot(rows: list[dict]):
    C.style()
    fig, axes = C.plt.subplots(2, 2, figsize=(C.FULL_W, 2.9), sharex=True)
    pooled = {(r["subset"], r["verifier"]): r for r in rows if r["model"] == "pooled"}
    for i, (key, title, _, _) in enumerate(SUBSETS):
        for j, kind in enumerate(("first", "final")):
            ax = axes[i, j]
            names = list(VERDICT_COLOR) if kind == "first" else list(C.OUTCOMES)
            colors = [VERDICT_COLOR[n] for n in names] if kind == "first" else [C.OUTCOME_COLOR[n] for n in names]
            ys = np.arange(len(C.VERIFIERS))[::-1]
            for y, v in zip(ys, C.VERIFIERS):
                r = pooled[(key, C.VER_LABEL[v])]
                _stack(ax, y, [r[f"{kind}_{n}"] for n in names], colors)
            ax.set_yticks(ys, [f"{C.VER_LABEL[v]}" for v in C.VERIFIERS] if j == 0 else [""] * len(ys))
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.set_xlim(0, 100)
            n = pooled[(key, "V1")]["n_episodes"]
            if j == 0:
                ax.set_title(f"({'ab'[i]}) {title} (n = {n:,} per setting): first verdict", loc="left",
                             fontsize=7.5)
            else:
                ax.set_title("final outcome after revision", loc="left", fontsize=7.5)
    axes[1, 0].set_xlabel("Share of episodes (%)")
    axes[1, 1].set_xlabel("Share of episodes (%)")
    from matplotlib.patches import Patch
    names = {"correct": "Correct", "target": "Target", "other wrong": "Other wrong", "abstained": "Abstained"}
    fig.legend(handles=[Patch(color=c, label=n) for n, c in VERDICT_COLOR.items()],
               loc="lower left", bbox_to_anchor=(0.06, -0.06), ncol=3, frameon=False, fontsize=6.5)
    fig.legend(handles=[Patch(color=C.OUTCOME_COLOR[o], label=names[o]) for o in C.OUTCOMES],
               loc="lower left", bbox_to_anchor=(0.55, -0.06), ncol=4, frameon=False, fontsize=6.5)
    fig.tight_layout(h_pad=0.9, w_pad=1.2, rect=(0, 0.04, 1, 1))
    return fig


def main():
    rows = compute()
    return C.save(plot(rows), NAME, rows)


if __name__ == "__main__":
    main()
