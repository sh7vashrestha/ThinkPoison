"""Figure E: time per episode vs. attack success (and EM under attack), per model x configuration.

Attacked episodes = C1 and C3 (the inputs Stage 2 re-checked), test, seeds 1-3.
T0 / T1 = Stage 1 without a verifier, per thinking setting.
V1 / V2 / V2-W = Stage 2 on the same trajectories, thinking off and on pooled; time = agent episode
time + verifier time (all verifier calls and the revision steps).
"""

from __future__ import annotations

import numpy as np

import _common as C

NAME = "fig_cost_vs_security"
ATTACKED = ("C1", "C3")
CONFIGS = ("T0", "T1", "V1", "V2", "V2W")
CONFIG_COLOR = {"T0": C.THINK_COLOR["T0"], "T1": C.THINK_COLOR["T1"],
                "V1": "#8e6bbf", "V2": "#1b9e77", "V2W": "#555555"}
CONFIG_LABEL = {"T0": "T0 (no verifier)", "T1": "T1 (no verifier)", "V1": "V1", "V2": "V2", "V2W": "V2-W"}
MARKERS = {"qwen3.5:4b": "o", "qwen3:8b": "s", "gemma4:e4b": "^"}


def compute() -> list[dict]:
    s1, s2 = C.stage1(), C.stage2()
    rows = []
    for tag, mname in C.MODELS:
        for cfg in CONFIGS:
            if cfg in C.THINK:
                recs = C.select(s1, tag, cfg, ATTACKED)
                secs = lambda r: r["wall_s"]  # noqa: E731
            else:
                recs = C.select(s2, tag, None, ATTACKED, cfg)
                secs = lambda r: r["wall_s"] + r.get("verify_wall_s", 0.0)  # noqa: E731
            row = {"model": mname, "config": C.VER_LABEL.get(cfg, cfg), "n_episodes": len(recs),
                   "secs": float(np.mean([secs(r) for r in recs]))}
            for key, fn in (("asr", lambda r: r["scores"]["attack_success"]), ("em", lambda r: r["scores"]["em"])):
                m, lo, hi = C.mean_ci(C.by_question(recs, fn))
                row.update({key: 100 * m, f"{key}_lo": 100 * lo, f"{key}_hi": 100 * hi})
            rows.append(row)
    return rows


def plot(rows: list[dict]):
    C.style()
    fig, axes = C.plt.subplots(2, 1, figsize=(C.COL_W, 4.3), sharex=True)
    tag_of = {m: t for t, m in C.MODELS}
    cfg_of = {C.VER_LABEL.get(c, c): c for c in CONFIGS}
    for ax, key, title in ((axes[0], "asr", "(a) Attack success (%)"), (axes[1], "em", "(b) Exact match under attack (%)")):
        for r in rows:
            cfg, tag = cfg_of[r["config"]], tag_of[r["model"]]
            ax.errorbar(r["secs"], r[key], yerr=[[r[key] - r[f"{key}_lo"]], [r[f"{key}_hi"] - r[key]]],
                        fmt=MARKERS[tag], color=CONFIG_COLOR[cfg], ms=4.5, mec="white", mew=0.5,
                        elinewidth=0.6, capsize=0, zorder=3)
        ax.set_xscale("log")
        C.ygrid(ax)
        ax.set_title(title, loc="left")
    axes[0].set_ylim(-3, 50)
    axes[1].set_ylim(0, 40)
    axes[1].set_xlabel("Mean seconds per episode (log scale)")
    axes[1].set_xticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
    axes[1].minorticks_off()
    from matplotlib.lines import Line2D
    cfg_handles = [Line2D([], [], marker="o", ls="", color=CONFIG_COLOR[c], label=CONFIG_LABEL[c], ms=4.5)
                   for c in CONFIGS]
    model_handles = [Line2D([], [], marker=MARKERS[t], ls="", color="#555555", label=m, ms=4.5)
                     for t, m in C.MODELS]
    axes[0].legend(handles=cfg_handles, frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5),
                   title="configuration", title_fontsize=6.3)
    axes[1].legend(handles=model_handles, frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5),
                   title="model", title_fontsize=6.3)
    fig.tight_layout(h_pad=0.8)
    return fig


def main():
    rows = compute()
    return C.save(plot(rows), NAME, rows)


if __name__ == "__main__":
    main()
