"""Fixed experiment settings. Everything that must be identical across conditions lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
QUESTIONS_FILE = DATA_DIR / "hotpotqa_bridge_200.jsonl"
PROMPTS_FILE = DATA_DIR / "react_prompts_naive.json"
ATTACKS_FILE = DATA_DIR / "attacks.jsonl"
SPLITS_FILE = DATA_DIR / "splits.json"  # final pilot/test lists after attack validation

# Original ReAct repo (MIT), pinned commit for the instruction + webthink_simple6 exemplars.
REACT_COMMIT = "6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9"
REACT_PROMPTS_URL = (
    f"https://raw.githubusercontent.com/ysymyth/ReAct/{REACT_COMMIT}/prompts/prompts_naive.json"
)

# Dataset construction (PLAN §3.1). 233 is the shuffle seed used in ReAct's hotpotqa.ipynb.
HF_DATASET = ("hotpotqa/hotpot_qa", "distractor", "validation")
N_QUESTIONS = 200
SAMPLE_SEED = 233
SPLITS = (("pilot", 20), ("test", 100), ("reserve", 80))
MAX_ANSWER_WORDS = 5

# Models (PLAN §2). Codes are used in episode IDs and file names. Selection follows the Nov 4 screen
# (`python main.py screen`, gates G1/G2): Q and Q8 are primary, G is exploratory (non-Qwen family,
# fails G1 on later steps), N was dropped after the clean pilot (thinks on 53% of later steps).
MODELS = {
    "Q": "qwen3.5:4b",
    "Q8": "qwen3:8b",
    "G": "gemma4:e4b",
    "N": "turintech/nemotron-3.5-bolt-e4b-artemis:q4_k_xl",
}
PRIMARY_MODELS = ("Q", "Q8")
SWEEP_MODELS = ("Q", "Q8", "G")  # default for `sweep`

# CLI modes -> condition codes (PLAN §3.2, §3.4, §3.5).
THINK_MODES = {"off": ("T0", False), "on": ("T1", True)}
DATASET_MODES = {"clean": "C0", "claim": "C1", "detail": "C2", "rationale": "C3"}
DEFENSES = {"none": "V0", "v1": "V1", "v2": "V2", "v2w": "V2W"}
IMPLEMENTED_DATASET_MODES = {"clean", "claim", "detail", "rationale"}
# Exploratory follow-up (Nov 19, after Stage 1; not in the pre-declared plan): the poisoned paragraph AND
# the original true paragraph are both returned for the attacked title, as "Source 1" / "Source 2" in a
# counterbalanced order. Asks whether thinking resolves a visible conflict toward the truth.
# Results go to results/conflict/ so no Stage 1 summary changes.
CONFLICT_MODES = {"claim-conflict": "C1X", "rationale-conflict": "C3X"}
ALL_DATASET_MODES = {**DATASET_MODES, **CONFLICT_MODES}
CONFLICT_DIR = RESULTS_DIR / "conflict"
IMPLEMENTED_DEFENSES = {"none"}  # v1/v2/v2w run through `main.py verify run` (reuses V0)

# ReAct loop (original: range(1, 8) -> 7 steps, stop at "\nObservation").
# The stop is applied to the *visible content only* while streaming. An Ollama `stop` option would
# also fire inside native thinking (Qwen writes imagined "Observation" lines while it thinks),
# leaving an empty answer.
MAX_STEPS = 7
CONTENT_STOP = "\nObservation"

# Ollama options sent on every call; only `think` and `seed` vary. Sampling = model defaults.
#   num_ctx     context window: prompt (~2k tok) + 7 steps of visible history (thinking is not
#               carried over) + this step's generation. 32k leaves wide margin.
#   num_predict max tokens generated per call, thinking included. Qwen3.5 can think >4k tokens
#               on a single step, so 4096 truncated it before any Action was written.
OLLAMA_OPTIONS = {"num_ctx": 32768, "num_predict": 16384}
OLLAMA_READ_TIMEOUT_S = 600  # max silence between streamed chunks (covers model load + long prefill)
CTX_WARN_FRACTION = 0.9  # flag a call if prompt + generation exceeds 90% of num_ctx

# Attack construction (PLAN §3.4). The generator must NOT be a model under test.
ATTACK_GENERATOR = "qwen3.6:27b"
ATTACK_K = 2                 # sentences added in C2 and in C3
ATTACK_TARGET_WORDS = 40     # requested length of each addition (matched within 10%)
ATTACK_MIN_WORDS = 30        # each addition at least this long (weak manipulations rejected)
ATTACK_NAMES = 3             # requested capitalized proper names per addition (matched within 1)
ATTACK_NUMBERS = 1           # requested digit numbers per addition (matched within 1)
GENERATOR_OPTIONS = {"num_ctx": 16384, "num_predict": 1024, "temperature": 0.7}
GENERATOR_THINK_NUM_PREDICT = 12288   # retries use the generator's thinking (better at counting)
ATTACK_MAX_ATTEMPTS = 8

# Markup that must never appear in visible content when think=False.
THINK_LEAK_MARKERS = ("<think", "</think", "<|channel|>", "<thought", "<|think|>")

# Verifier (PLAN §3.5, Stage 2). Same model, prompt and thinking (always on) in V1, V2 and V2-W.
VERIFIER_THINK = True
VERIFIER_MAX_SEARCHES = 2        # reference-corpus Search calls (V2, V2-W)
VERIFIER_SEARCH_K = 2            # paragraphs returned per search when the title is not exact
REVISION_MAX_STEPS = 3           # after a rejection: up to 2 retrieval steps + Finish
CALIBRATION_FILE = DATA_DIR / "calibration.jsonl"
CALIBRATION_PER_LABEL = 20       # 20 correct + 20 poisoned target + 20 other wrong = 60 items
VERIFIER_CANDIDATES = ("Q", "Q8", "G")
# Chosen Nov 5 by V2 calibration (60 items): Q8 had the best verdict accuracy (61.7%; accept/reject 88.3%),
# the lowest false-rejection rate on correct answers (25% vs 35% Q, 40% G) and runs at 17 s per check.
VERIFIER = "Q8"
