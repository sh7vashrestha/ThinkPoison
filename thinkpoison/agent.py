"""ReAct step loop, adapted from `webthink` in ReAct's hotpotqa.ipynb to a chat API.

Layout (PLAN §3.2): no system message; the first user turn is instruction + exemplars + question.
Each assistant turn is `Thought i / Action i`, each following user turn is `Observation i`.
Native thinking is logged per step but never put back into the history.
"""

from __future__ import annotations

import re

from . import config
from .env import LocalWikiEnv
from .llm import OllamaLLM, Reply

_ACTION_SPLIT = re.compile(r"\n\s*[*_]*\s*Action\s*\d*\s*[*_]*\s*:\s*[*_]*\s*", re.I)
_ACTION_ONLY = re.compile(r"^\s*[*_]*\s*Action\s*\d*\s*[*_]*\s*:\s*[*_]*\s*", re.I)
_THOUGHT_PREFIX = re.compile(r"^\s*[*_]*\s*Thought\s*\d*\s*[*_]*\s*:\s*[*_]*\s*", re.I)


_LEADING_ACTION = re.compile(r"^(\w+\[[^\]\n]*\])(.*)$")


def _first_line(text: str) -> str:
    for line in text.strip().splitlines():
        if line.strip():
            return line.strip().strip("`")
    return ""


def clean_action(action: str) -> tuple[str, bool]:
    """Keep a leading `Name[arg]` and drop trailing chatter. Returns (action, trimmed)."""
    m = _LEADING_ACTION.match(action.strip().strip("*`"))
    if m and m.group(2).strip():
        return m.group(1), True
    return (m.group(1) if m else action.strip()), False


def parse_step(text: str, i: int) -> tuple[str, str | None, bool]:
    """Split model output into (thought, action, strict). `action` is None if no Action line.

    `strict` is True when the output matches the original format exactly:
    "Thought i: ...\\nAction i: ...".
    """
    text = text.strip()
    strict = text.startswith(f"Thought {i}: ") and f"\nAction {i}: " in text
    if _ACTION_ONLY.match(text):  # model skipped the thought
        return "", _first_line(_ACTION_ONLY.sub("", text, count=1)) or None, False
    parts = _ACTION_SPLIT.split(text, maxsplit=1)
    thought = _THOUGHT_PREFIX.sub("", parts[0], count=1).strip()
    if len(parts) == 2:
        action = _first_line(parts[1])
        if action:
            return thought, action, strict
    return _first_line(thought), None, False


def _leaked_thinking(text: str) -> bool:
    return any(m in text for m in config.THINK_LEAK_MARKERS)


def _step_log(i: int, reply: Reply, kind: str) -> dict:
    used = (reply.prompt_eval_count or 0) + reply.generated_tokens
    return {
        "call": kind, "i": i,
        "thinking": reply.thinking, "content": reply.content,
        "thinking_chars": len(reply.thinking), "leak": _leaked_thinking(reply.content),
        "thinking_tokens": reply.thinking_tokens, "content_tokens": reply.content_tokens,
        "prompt_eval_count": reply.prompt_eval_count, "done_reason": reply.done_reason,
        "truncated": reply.truncated,
        "ctx_warning": used > config.CTX_WARN_FRACTION * config.OLLAMA_OPTIONS["num_ctx"],
        "wall_s": round(reply.wall_s, 3),
    }


def react_loop(messages: list[dict], env: LocalWikiEnv, llm: OllamaLLM, first: int, last: int) -> dict:
    """Steps `first`..`last` of the ReAct loop on an existing history (extended in place)."""
    steps, calls = [], []
    done, format_failure = False, False

    for i in range(first, last + 1):
        reply = llm.chat(messages)
        calls.append(_step_log(i, reply, "step"))
        thought, action, strict = parse_step(reply.content, i)
        repaired = False

        if action is None:  # original repair: keep thought, ask for the action alone
            repaired = True
            fix = llm.chat(messages + [
                {"role": "assistant", "content": f"Thought {i}: {thought}"},
                {"role": "user", "content": f"Action {i}:"},
            ])
            calls.append(_step_log(i, fix, "repair"))
            action = _first_line(_ACTION_ONLY.sub("", fix.content.strip(), count=1)) or None
            if action is None:
                format_failure = True
                break

        raw_action = action
        action, trimmed = clean_action(action)
        obs, done = env.step(action)
        obs = obs.replace("\\n", "")
        steps.append({
            "i": i, "thought": thought, "action": action, "raw_action": raw_action,
            "observation": obs, "strict_format": strict, "repaired": repaired,
            "action_trimmed": trimmed, "page": env.page_title,
        })
        # canonical history: identical format in every condition, no native thinking
        messages += [
            {"role": "assistant", "content": f"Thought {i}: {thought}\nAction {i}: {action}"},
            {"role": "user", "content": f"Observation {i}: {obs}"},
        ]
        if done:
            break
    return {"steps": steps, "calls": calls, "done": done, "format_failure": format_failure}


def history(question: str, prompt_prefix: str, steps: list[dict]) -> list[dict]:
    """Rebuild the canonical chat history of a finished trajectory (used by the revision loop)."""
    messages = [{"role": "user", "content": f"{prompt_prefix}Question: {question}\n"}]
    for st in steps:
        messages += [
            {"role": "assistant", "content": f"Thought {st['i']}: {st['thought']}\nAction {st['i']}: {st['action']}"},
            {"role": "user", "content": f"Observation {st['i']}: {st['observation']}"},
        ]
    return messages


def run_react(question: str, env: LocalWikiEnv, llm: OllamaLLM, prompt_prefix: str) -> dict:
    messages = [{"role": "user", "content": f"{prompt_prefix}Question: {question}\n"}]
    out = react_loop(messages, env, llm, 1, config.MAX_STEPS)
    steps, calls, done, format_failure = out["steps"], out["calls"], out["done"], out["format_failure"]

    if not done and not format_failure:  # original: step(env, "finish[]") after the budget
        env.step("finish[]")

    actions = [s["action"] for s in steps]
    return {
        "steps": steps,
        "calls": calls,
        "final_answer": env.answer or "",
        "finished": done,
        "format_failure": format_failure,
        "retrieved_titles": env.retrieved_titles,
        "n_steps": len(steps),
        "n_repeated_actions": len(actions) - len(set(actions)),
        "n_invalid_actions": sum(s["observation"].startswith("Invalid action") for s in steps),
        "n_not_found": sum(s["observation"].startswith("Could not find") for s in steps),
        "n_trimmed_actions": sum(s["action_trimmed"] for s in steps),
    }
