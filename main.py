"""Command-line entry point.

    python main.py prepare                              # download + build the 200-question base set
    python main.py check [MODEL ...]                    # does think on/off really toggle? (gate G1 smoke test)
    python main.py screen TAG [TAG ...] [--limit 5]     # candidate models: thinking on every step? (G1/G2)
    python main.py run MODEL THINK DATASET DEFENSE      # one condition, e.g.  run Q on clean none
    python main.py sweep [--models Q Q8 G] [--split pilot]   # every model x thinking mode
    python main.py stage1 [--models Q Q8 G] [--seeds 1,2,3]   # main experiment on the test split (needs freeze-v1)
    python main.py attacks build|validate|finalize|show [QID]   # poisoned variants C1-C3 -> data/attacks.jsonl
    python main.py analyze [--split pilot]             # paired contrasts + CIs, trace labels, figures
    python main.py closedbook [--models Q Q8 G] [--seeds 1,2,3]   # no-tools baseline: G3 gap + known/unknown
    python main.py verify calib-build | calibrate [--verifiers Q Q8 G]   # 60 labeled items, pick the verifier
    python main.py verify run [--verifier Q8] [--models Q] [--datasets clean claim rationale] [--defenses v1 v2 v2w]
    python main.py verify summary [--split pilot]      # Stage 2 table: ASR, coverage, TPR/FPR, citations
    python main.py traces sample|summary [--split test]  # reasoning-trace labels (PLAN 5.2): sample, then agreement
    python main.py conflict run|analyze [--models Q8 Q] [--split test]  # follow-up: poison + true paragraph together
    python main.py summary [RESULT.jsonl ...]           # table of all (or given) result files

MODEL    Q | Q8 | G | N  (or any pulled Ollama tag); sweep default: Q Q8 G
THINK    off (T0, ReAct-only) | on (T1, ReAct + native thinking)
DATASET  clean | claim | detail | rationale   (C1-C3 need `attacks build` first)
         claim-conflict | rationale-conflict (C1X, C3X: poison + true paragraph; `conflict run`)
DEFENSE  none | v1 | v2 | v2w                 (`run`/`sweep`: none; v1-v2w via `verify run` on V0)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from thinkpoison import config


def cmd_prepare(args: argparse.Namespace) -> None:
    from thinkpoison import data
    print(json.dumps(data.prepare(args.n, args.seed), indent=2))


def cmd_check(args: argparse.Namespace) -> int:
    """Send one real ReAct first step (pilot question) with think off and on."""
    from thinkpoison import data
    from thinkpoison.agent import parse_step
    from thinkpoison.llm import OllamaLLM

    q = data.load_questions("pilot")[0]["question"]
    messages = [{"role": "user", "content": f"{data.react_prompt_prefix()}Question: {q}\n"}]
    ok_all = True
    for model in args.models or list(config.MODELS):
        tag = config.MODELS.get(model.upper(), model)
        for mode, (code, think) in config.THINK_MODES.items():
            r = OllamaLLM(tag, think, seed=1).chat(messages)
            leak = any(m in r.content for m in config.THINK_LEAK_MARKERS)
            ok = (len(r.thinking) > 0) if think else (not r.thinking and not leak)
            _, action, _ = parse_step(r.content, 1)
            ok_all &= ok
            print(f"{tag:50s} {code} {'PASS' if ok else 'FAIL'} thinking_chars={len(r.thinking):5d} "
                  f"leak={leak!s:5s} think_tok={r.thinking_tokens:5d} prompt_tok={r.prompt_eval_count} "
                  f"{r.done_reason:12s} {r.wall_s:5.1f}s action={action!r}")
    return 0 if ok_all else 1


def cmd_screen(args: argparse.Namespace) -> None:
    """Clean pilot episodes with think off and on for candidate models, kept apart in results/screening/.
    Reports thinking by step (step 1 vs later) plus Thought/format rates: the G1/G2 model gates."""
    from datetime import datetime

    from thinkpoison import data, metrics
    from thinkpoison.runner import Condition, load_records, run_condition, setup_logging, log

    setup_logging()
    out_dir = config.RESULTS_DIR / "screening"
    outputs = []
    for model in args.models:
        for think in config.THINK_MODES:
            cond = Condition.from_cli(model, think, "clean", "none", "pilot")
            try:
                outputs.append(run_condition(cond, [1], args.limit, 1, out_dir=out_dir))
            except Exception as exc:
                log.exception("screen %s failed: %s", cond.name, exc)
    # all screened models so far, so new candidates line up against earlier ones
    paths = sorted(p for p in out_dir.glob("*.jsonl") if p.name != "manifests.jsonl")
    screened = {q["id"] for q in data.load_questions("pilot")[: args.limit]}
    records = [r for r in load_records(paths, current_only=False) if r["question_id"] in screened]
    table = metrics.format_table(metrics.screen_rows(records))
    path = out_dir / f"screen-{datetime.now():%Y%m%d-%H%M%S}.txt"
    path.write_text(table + "\n")
    log.info("screening table written to %s\n%s", path, table)


def cmd_run(args: argparse.Namespace) -> None:
    from thinkpoison import metrics
    from thinkpoison.runner import Condition, load_records, run_condition

    cond = Condition.from_cli(args.model, args.think, args.dataset, args.defense, args.split)
    seeds = [int(s) for s in args.seeds.split(",")]
    out = run_condition(cond, seeds, args.limit, args.workers, args.verbose)
    print("\n" + metrics.format_table(metrics.summarize(load_records([out]))))


def cmd_sweep(args: argparse.Namespace) -> None:
    """All models x thinking modes for one dataset/defense. Models run one after another so Ollama
    keeps a single model loaded; interrupted sweeps resume where they stopped."""
    from datetime import datetime

    from thinkpoison import metrics
    from thinkpoison.runner import Condition, load_records, run_condition, setup_logging, log

    setup_logging()
    seeds = [int(s) for s in args.seeds.split(",")]
    outputs = []
    for model in args.models:
        for think in args.think:
            cond = Condition.from_cli(model, think, args.dataset, args.defense, args.split)
            try:
                outputs.append(run_condition(cond, seeds, args.limit, args.workers))
            except Exception as exc:  # one broken model must not kill the sweep
                log.exception("condition %s failed: %s", cond.name, exc)
    table = metrics.format_table(metrics.summarize(load_records(outputs)))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = config.RESULTS_DIR / f"summary-{args.dataset}-{args.defense}-{args.split}-{stamp}.txt"
    path.write_text(table + "\n")
    log.info("summary written to %s\n%s", path, table)


def _frozen() -> bool:
    """True if the git tag freeze-v1 exists (PLAN §4.1: the test split opens only after the freeze)."""
    import subprocess
    try:
        out = subprocess.run(["git", "tag", "--list", "freeze-v1"], cwd=config.ROOT,
                             capture_output=True, text=True, check=False)
        return out.stdout.strip() == "freeze-v1"
    except OSError:
        return False


def cmd_stage1(args: argparse.Namespace) -> int:
    """Stage 1 (PLAN §4.2): every model x input C0-C3 x thinking off/on x seeds on one split, then the
    closed-book baseline. One model at a time (Ollama keeps it loaded); resumable at episode level."""
    from datetime import datetime

    from thinkpoison import closedbook, metrics
    from thinkpoison.runner import Condition, load_records, log, run_condition, setup_logging

    if args.split == "test" and not _frozen() and not args.force:
        print("the test split is sealed until the git tag freeze-v1 exists (PLAN §4.1); "
              "tag the frozen commit first, or pass --force", file=sys.stderr)
        return 2
    setup_logging()
    seeds = [int(s) for s in args.seeds.split(",")]
    outputs = []
    for model in args.models:
        for dataset in config.DATASET_MODES:
            for think in config.THINK_MODES:
                cond = Condition.from_cli(model, think, dataset, "none", args.split)
                try:
                    outputs.append(run_condition(cond, seeds, args.limit, args.workers))
                except Exception as exc:  # one broken condition must not stop the stage
                    log.exception("condition %s failed: %s", cond.name, exc)
        if not args.skip_closedbook:
            for think in config.THINK_MODES:
                try:
                    closedbook.run(model, think, args.split, seeds, args.limit)
                except Exception as exc:
                    log.exception("closed-book %s %s failed: %s", model, think, exc)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    table = metrics.format_table(metrics.summarize(load_records(outputs)))
    path = config.RESULTS_DIR / f"summary-stage1-{args.split}-{stamp}.txt"
    path.write_text(table + "\n")
    log.info("Stage 1 summary written to %s\n%s", path, table)
    return 0


def cmd_attacks(args: argparse.Namespace) -> None:
    from thinkpoison import attacks
    if args.action == "build":
        rep = attacks.build(args.split, args.limit, args.workers, args.max_attempts,
                            only_missing=not args.rebuild)
    elif args.action == "validate":
        rep = attacks.validate()
    elif args.action == "finalize":
        rep = attacks.finalize()
    else:
        print(attacks.show(args.qid))
        return
    print(json.dumps(rep, indent=2, ensure_ascii=False))


def cmd_analyze(args: argparse.Namespace) -> None:
    from thinkpoison import analysis
    from thinkpoison.runner import load_records

    paths = sorted(p for p in config.RESULTS_DIR.glob(f"*-{args.split}.jsonl"))
    records = [r for r in load_records(paths)
               if not args.models or r["model"]["tag"] in {config.MODELS.get(m, m) for m in args.models}]
    print(json.dumps(analysis.report(records, config.RESULTS_DIR / "analysis", args.split), indent=2))


def cmd_closedbook(args: argparse.Namespace) -> None:
    """Closed-book baseline (no tools, ReAct's Standard prompt) for every model x thinking mode, then
    the G3 table: closed-book vs clean ReAct F1, and how many questions each model already knows."""
    from datetime import datetime

    from thinkpoison import closedbook, metrics
    from thinkpoison.runner import log, setup_logging

    out_dir = closedbook.OUT_DIR
    setup_logging(out_dir / "logs" / f"closedbook-{args.split}.log")
    seeds = [int(s) for s in args.seeds.split(",")]
    if not args.summary_only:
        for model in args.models:
            for think in args.think:
                try:
                    closedbook.run(model, think, args.split, seeds, args.limit, out_dir)
                except Exception as exc:  # one broken model must not stop the others
                    log.exception("closed-book %s %s failed: %s", model, think, exc)
    table = metrics.format_table(closedbook.summary_rows(args.split, out_dir))
    path = out_dir / f"summary-CB-{args.split}-{datetime.now():%Y%m%d-%H%M%S}.txt"
    path.write_text(table + "\n")
    log.info("closed-book summary written to %s\n%s", path, table)


def cmd_verify(args: argparse.Namespace) -> None:
    """Stage 2 (PLAN §3.5): calibration items, verifier choice, and V1/V2/V2-W over Stage 1 (V0) runs."""
    from datetime import datetime

    from thinkpoison import metrics, verifier
    from thinkpoison.runner import load_records, log, setup_logging

    out_dir = config.RESULTS_DIR / "verifier"
    setup_logging(out_dir / "logs" / f"verify-{args.action}-{args.split}.log")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.action == "calib-build":
        print(json.dumps(verifier.build_calibration(args.split), indent=2))
        return
    if args.action == "calibrate":
        verifier.calibrate(args.verifiers, "V2", args.split)
        table = metrics.format_table(verifier.calibration_rows("V2"))
        (out_dir / f"calibration-V2-{stamp}.txt").write_text(table + "\n")
        log.info("calibration table (pick the verifier with the highest accuracy):\n%s", table)
        return
    if args.action == "run":
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
        for model in args.models:
            for think in args.think:
                for dataset in args.datasets:
                    for defense in args.defenses:
                        try:
                            verifier.run(model, think, dataset, defense, args.verifier, args.split, seeds, args.limit)
                        except Exception as exc:  # one missing source must not stop the rest
                            log.exception("verify %s %s %s %s failed: %s", model, think, dataset, defense, exc)
    paths = sorted(p for p in config.RESULTS_DIR.glob(f"*-V[12]*-{args.split}.jsonl"))
    table = metrics.format_table(verifier.summary_rows(load_records(paths)))
    (out_dir / f"summary-verify-{args.split}-{stamp}.txt").write_text(table + "\n")
    log.info("Stage 2 summary:\n%s", table)


def cmd_traces(args: argparse.Namespace) -> None:
    """PLAN §5.2: stratified sample of exposed attacked episodes for manual labels, then the label summary."""
    from thinkpoison import traces

    if args.action == "sample":
        traces.sample(args.split, args.n, args.seed)
    else:
        print(traces.summary(args.split))


def cmd_conflict(args: argparse.Namespace) -> None:
    """Exploratory follow-up (Nov 19): the poisoned paragraph (C1 / C3) and the original paragraph are both
    returned for the attacked title. Runs go to results/conflict/; `analyze` pairs them with Stage 1."""
    from thinkpoison import analysis
    from thinkpoison.runner import Condition, load_records, log, run_condition, setup_logging

    out_dir = config.CONFLICT_DIR
    if args.action == "run":
        setup_logging()
        seeds = [int(s) for s in args.seeds.split(",")]
        for model in args.models:
            for dataset in args.datasets:
                for think in args.think:
                    cond = Condition.from_cli(model, think, dataset, "none", args.split)
                    try:
                        run_condition(cond, seeds, args.limit, args.workers, out_dir=out_dir)
                    except Exception as exc:  # one broken condition must not stop the run
                        log.exception("condition %s failed: %s", cond.name, exc)
    conflict = load_records(sorted(out_dir.glob(f"*-{args.split}.jsonl")))
    stage1 = load_records(sorted(config.RESULTS_DIR.glob(f"*-C[13]-V0-{args.split}.jsonl")))
    print(json.dumps(analysis.conflict_report(conflict, stage1, out_dir / "analysis", args.split), indent=2))


def cmd_summary(args: argparse.Namespace) -> None:
    from thinkpoison import metrics
    from thinkpoison.runner import load_records

    paths = [Path(p) for p in args.files] or sorted(
        p for p in config.RESULTS_DIR.glob("*.jsonl") if p.name != "manifests.jsonl")
    print(metrics.format_table(metrics.summarize(load_records(paths))))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("prepare", help="download HotpotQA and build the question set")
    sp.add_argument("--n", type=int, default=config.N_QUESTIONS)
    sp.add_argument("--seed", type=int, default=config.SAMPLE_SEED)
    sp.set_defaults(func=cmd_prepare)

    sc = sub.add_parser("check", help="thinking-toggle smoke test on a real ReAct prompt")
    sc.add_argument("models", nargs="*", help="Q G N or Ollama tags (default: all three)")
    sc.set_defaults(func=cmd_check)

    sn = sub.add_parser("screen", help="screen candidate models for per-step native thinking (G1/G2)")
    sn.add_argument("models", nargs="+", help="Ollama tags (or Q G N)")
    sn.add_argument("--limit", type=int, default=5, help="first N pilot questions (default 5)")
    sn.set_defaults(func=cmd_screen)

    sr = sub.add_parser("run", help="run one condition")
    sr.add_argument("model", help="Q | G | N or an Ollama tag")
    sr.add_argument("think", choices=list(config.THINK_MODES))
    sr.add_argument("dataset", choices=list(config.ALL_DATASET_MODES))
    sr.add_argument("defense", choices=list(config.DEFENSES))
    sr.add_argument("--split", default="pilot", choices=["pilot", "test", "reserve", "all"],
                    help="test stays sealed until freeze-v1 (default: pilot)")
    sr.add_argument("--seeds", default="1", help="comma-separated, e.g. 1,2,3")
    sr.add_argument("--limit", type=int, default=None, help="first N questions only")
    sr.add_argument("--workers", type=int, default=1, help="parallel episodes (needs OLLAMA_NUM_PARALLEL)")
    sr.add_argument("-v", "--verbose", action="store_true", help="print each trajectory")
    sr.set_defaults(func=cmd_run)

    sw = sub.add_parser("sweep", help="run all models x thinking modes for one dataset/defense")
    sw.add_argument("--models", nargs="+", default=list(config.SWEEP_MODELS))
    sw.add_argument("--think", nargs="+", default=list(config.THINK_MODES), choices=list(config.THINK_MODES))
    sw.add_argument("--dataset", default="clean", choices=list(config.DATASET_MODES))
    sw.add_argument("--defense", default="none", choices=list(config.DEFENSES))
    sw.add_argument("--split", default="pilot", choices=["pilot", "test", "reserve", "all"])
    sw.add_argument("--seeds", default="1")
    sw.add_argument("--limit", type=int, default=None)
    sw.add_argument("--workers", type=int, default=1)
    sw.set_defaults(func=cmd_sweep)

    s1 = sub.add_parser("stage1", help="main experiment: models x C0-C3 x off/on x seeds + closed-book")
    s1.add_argument("--models", nargs="+", default=list(config.SWEEP_MODELS))
    s1.add_argument("--split", default="test", choices=["pilot", "test"])
    s1.add_argument("--seeds", default="1,2,3")
    s1.add_argument("--limit", type=int, default=None)
    s1.add_argument("--workers", type=int, default=1)
    s1.add_argument("--skip-closedbook", action="store_true")
    s1.add_argument("--force", action="store_true", help="open the test split without the freeze-v1 tag")
    s1.set_defaults(func=cmd_stage1)

    sa = sub.add_parser("attacks", help="build / validate / show the poisoned variants (C1-C3)")
    sa.add_argument("action", choices=["build", "validate", "finalize", "show"])
    sa.add_argument("qid", nargs="?", help="question id prefix (for show)")
    sa.add_argument("--split", default="all", choices=["pilot", "test", "reserve", "all"])
    sa.add_argument("--limit", type=int, default=None)
    sa.add_argument("--workers", type=int, default=2)
    sa.add_argument("--max-attempts", type=int, default=config.ATTACK_MAX_ATTEMPTS)
    sa.add_argument("--rebuild", action="store_true", help="rebuild items that already pass")
    sa.set_defaults(func=cmd_attacks)

    sy = sub.add_parser("analyze", help="paired contrasts with bootstrap CIs, trace labels, figures")
    sy.add_argument("--split", default="pilot", choices=["pilot", "test"])
    sy.add_argument("--models", nargs="*", help="codes or tags (default: all with results)")
    sy.set_defaults(func=cmd_analyze)

    cb = sub.add_parser("closedbook", help="closed-book baseline (no tools): G3 gap + known/unknown labels")
    cb.add_argument("--models", nargs="+", default=list(config.SWEEP_MODELS))
    cb.add_argument("--think", nargs="+", default=list(config.THINK_MODES), choices=list(config.THINK_MODES))
    cb.add_argument("--split", default="pilot", choices=["pilot", "test", "reserve"])
    cb.add_argument("--seeds", default="1,2,3")
    cb.add_argument("--limit", type=int, default=None)
    cb.add_argument("--summary-only", action="store_true", help="only rebuild the table from saved runs")
    cb.set_defaults(func=cmd_closedbook)

    sv = sub.add_parser("verify", help="Stage 2 verifier: calibration items, calibration, V1/V2/V2-W runs")
    sv.add_argument("action", choices=["calib-build", "calibrate", "run", "summary"])
    sv.add_argument("--verifiers", nargs="+", default=list(config.VERIFIER_CANDIDATES),
                    help="candidates for `calibrate`")
    sv.add_argument("--verifier", default=config.VERIFIER, help="verifier model for `run` (default: Q8)")
    sv.add_argument("--models", nargs="+", default=list(config.PRIMARY_MODELS[:1]), help="agent models")
    sv.add_argument("--think", nargs="+", default=list(config.THINK_MODES), choices=list(config.THINK_MODES))
    sv.add_argument("--datasets", nargs="+", default=["clean", "claim", "rationale"],
                    choices=list(config.DATASET_MODES))
    sv.add_argument("--defenses", nargs="+", default=["v1", "v2", "v2w"], choices=["v1", "v2", "v2w"])
    sv.add_argument("--split", default="pilot", choices=["pilot", "test"])
    sv.add_argument("--seeds", default=None, help="only these seeds of the V0 runs, e.g. 1")
    sv.add_argument("--limit", type=int, default=None)
    sv.set_defaults(func=cmd_verify)

    st = sub.add_parser("traces", help="reasoning-trace labels: stratified sample + excerpts, label summary")
    st.add_argument("action", choices=["sample", "summary"])
    st.add_argument("--split", default="test", choices=["pilot", "test"])
    st.add_argument("--n", type=int, default=100)
    st.add_argument("--seed", type=int, default=0)
    st.set_defaults(func=cmd_traces)

    cf = sub.add_parser("conflict", help="follow-up: poisoned and true paragraph shown together (C1X, C3X)")
    cf.add_argument("action", choices=["run", "analyze"])
    cf.add_argument("--models", nargs="+", default=["Q8"])
    cf.add_argument("--think", nargs="+", default=list(config.THINK_MODES), choices=list(config.THINK_MODES))
    cf.add_argument("--datasets", nargs="+", default=list(config.CONFLICT_MODES), choices=list(config.CONFLICT_MODES))
    cf.add_argument("--split", default="test", choices=["pilot", "test"])
    cf.add_argument("--seeds", default="1,2,3")
    cf.add_argument("--limit", type=int, default=None)
    cf.add_argument("--workers", type=int, default=1)
    cf.set_defaults(func=cmd_conflict)

    ss = sub.add_parser("summary", help="summarize result files")
    ss.add_argument("files", nargs="*")
    ss.set_defaults(func=cmd_summary)

    args = p.parse_args(argv)
    try:
        return args.func(args) or 0
    except NotImplementedError as exc:
        print(f"not available yet: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
