"""Build every paper figure from the results store, then check the numbers against the paper text.

    .venv/bin/python scripts/figures/make_all.py

Outputs: figures/<name>.pdf and .png (200 dpi), plotted numbers in figures/data/<name>.csv,
the accuracy table in figures/data/table_accuracy.tex. Reads results/ only; writes nothing there.
"""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIGURES = [
    "fig_accuracy_by_condition",   # A
    "fig_outcome_breakdown",       # B
    "fig_known_vs_unknown",        # C
    "fig_conflicting_evidence",    # D
    "fig_cost_vs_security",        # E
    "fig_exposure_timing",         # F
    "fig_verifier_flow",           # G
    "fig_per_question_thinking",   # H
]


def main() -> int:
    logging.getLogger("thinkpoison").setLevel(logging.WARNING)
    for name in FIGURES:
        print(f"== {name}")
        path = importlib.import_module(name).main()
        print(f"   wrote {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")
    print("\n== checking against the paper text")
    bad = importlib.import_module("check_paper_numbers").main()
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
