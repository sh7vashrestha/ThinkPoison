"""The single Ollama client. Every model call in the project goes through `OllamaLLM.chat`."""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from dataclasses import dataclass

import httpx
import ollama

from . import config

log = logging.getLogger("thinkpoison")


def _host() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    return (host if host.startswith("http") else f"http://{host}").rstrip("/")


_CLIENTS: dict[str, ollama.Client] = {}


def client() -> ollama.Client:
    """One shared (thread-safe) client per host, so episodes don't leak connections. The read timeout
    bounds the silence between streamed chunks: a request stuck in Ollama's queue fails and is retried
    instead of hanging the run forever."""
    host = _host()
    if host not in _CLIENTS:
        _CLIENTS[host] = ollama.Client(host=host, timeout=httpx.Timeout(
            config.OLLAMA_READ_TIMEOUT_S, connect=30.0))
    return _CLIENTS[host]


RETRYABLE = (ollama.ResponseError, ConnectionError, OSError, httpx.HTTPError)


@dataclass
class Reply:
    content: str
    thinking: str
    thinking_tokens: int        # streamed thinking chunks (~1 token each)
    content_tokens: int         # streamed content chunks
    prompt_eval_count: int | None  # None if we stopped the stream early
    done_reason: str            # "stop" | "length" | "content_stop"
    wall_s: float

    @property
    def truncated(self) -> bool:
        return self.done_reason == "length"

    @property
    def generated_tokens(self) -> int:
        return self.thinking_tokens + self.content_tokens


class OllamaLLM:
    def __init__(self, model: str, think: bool, seed: int, content_stop: str | None = config.CONTENT_STOP,
                 fmt: dict | None = None):
        self.model, self.think, self.seed = model, think, seed
        self.content_stop = content_stop  # closed-book stops at "\nQuestion:"; the verifier (JSON) at None
        self.fmt = fmt                    # JSON schema for structured output (verifier)
        self.client = client()

    @property
    def options(self) -> dict:
        return {**config.OLLAMA_OPTIONS, "seed": self.seed}

    def _stream(self, messages: list[dict]) -> Reply:
        t0 = time.time()
        thinking, content = [], []
        n_think = n_content = 0
        prompt_eval, reason = None, ""
        stream = self.client.chat(model=self.model, messages=messages, think=self.think,
                                  options=self.options, stream=True, format=self.fmt)
        try:
            for chunk in stream:
                msg = chunk.message
                if msg.thinking:
                    thinking.append(msg.thinking)
                    n_think += 1
                if msg.content:
                    content.append(msg.content)
                    n_content += 1
                    text = "".join(content)
                    if self.content_stop and self.content_stop in text:  # visible content only
                        content = [text.split(self.content_stop, 1)[0]]
                        reason = "content_stop"
                        break
                if chunk.done:
                    prompt_eval = chunk.prompt_eval_count
                    reason = chunk.done_reason or "stop"
                    # exact counts when the server finished on its own
                    if chunk.eval_count:
                        n_content = max(chunk.eval_count - n_think, n_content)
        finally:
            close = getattr(stream, "close", None)
            if close:
                close()  # disconnect -> Ollama cancels the generation
        return Reply("".join(content), "".join(thinking), n_think, n_content,
                     prompt_eval, reason, time.time() - t0)

    def chat(self, messages: list[dict], retries: int = 3) -> Reply:
        for attempt in range(retries):
            try:
                return self._stream(messages)
            except RETRYABLE as exc:
                if attempt == retries - 1:
                    raise
                log.warning("%s: %s: %s; retry %d/%d", self.model, type(exc).__name__, exc,
                            attempt + 1, retries - 1)
                time.sleep(10 * 2 ** attempt)
        raise RuntimeError("unreachable")


def generate_json(model: str, prompt: str, schema: dict, seed: int, think: bool = False) -> dict | None:
    """One structured-output call for helper models (attack generator). Not used by the agent."""
    options = {**config.GENERATOR_OPTIONS, "seed": seed}
    if think:
        options["num_predict"] = config.GENERATOR_THINK_NUM_PREDICT
    r = client().chat(
        model=model, messages=[{"role": "user", "content": prompt}], think=think,
        format=schema, options=options, stream=False,
    )
    try:
        return json.loads(r.message.content or "")
    except json.JSONDecodeError:
        return None


def model_metadata(model: str) -> dict:
    """Digest + Ollama version, recorded with every episode."""
    digest = None
    for m in client().list().models:
        if m.model == model:
            digest = (m.digest or "")[:12]
    with urllib.request.urlopen(f"{_host()}/api/version", timeout=10) as resp:
        version = json.load(resp).get("version")
    if digest is None:
        raise ValueError(f"model {model!r} is not pulled in Ollama")
    return {"tag": model, "digest": digest, "ollama_version": version}
