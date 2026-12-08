"""Local port of ReAct's wikienv.py: Search / Lookup / Finish over a HotpotQA paragraph pool.

Differences from the original (PLAN §3.2): live Wikipedia -> local title index with a BM25
"Similar:" list, and Search returns the whole paragraph instead of the first 5 sentences.
Observation strings are kept verbatim.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"\w+")
_ACTION = re.compile(r"^(\w+)\[(.*)\]$", re.S)


def norm_title(title: str) -> str:
    return " ".join(title.replace("_", " ").strip().strip("\"'").casefold().split())


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def paragraph_text(sentences: list[str]) -> str:
    return " ".join("".join(sentences).split())


class Corpus:
    """Pool of all paragraphs from the question set, keyed by normalized title.

    `overrides` (per episode) replace paragraphs: the question's own 10 paragraphs always win on
    title collisions, and attack variants will swap in the poisoned paragraph the same way.
    """

    def __init__(self, questions: list[dict]):
        self.pages: dict[str, tuple[str, list[str]]] = {}
        for q in questions:
            for title, sentences in q["context"]:
                self.pages.setdefault(norm_title(title), (title, sentences))
        self._keys = list(self.pages)
        self._bm25 = BM25Okapi(
            [_tokens(self.pages[k][0] + " " + paragraph_text(self.pages[k][1])) for k in self._keys]
        )

    def similar(self, query: str, k: int = 5) -> list[str]:
        scores = self._bm25.get_scores(_tokens(query))
        best = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self.pages[self._keys[i]][0] for i in best if scores[i] > 0]  # no zero-score "matches"

    @staticmethod
    def overrides_for(question: dict) -> dict[str, tuple[str, list[str]]]:
        return {norm_title(t): (t, s) for t, s in question["context"]}


class LocalWikiEnv:
    def __init__(self, corpus: Corpus, overrides: dict[str, tuple[str, list[str]]] | None = None):
        self.corpus = corpus
        self.overrides = overrides or {}
        self.reset()

    def reset(self) -> None:
        self.page: list[str] | None = None
        self.page_title: str | None = None
        self.lookup_keyword = self.lookup_list = self.lookup_cnt = None
        self.answer: str | None = None
        self.retrieved_titles: list[str] = []  # every paragraph shown to the agent (exposure)

    def _get(self, entity: str) -> tuple[str, list[str]] | None:
        key = norm_title(entity)
        return self.overrides.get(key) or self.corpus.pages.get(key)

    def _open(self, hit: tuple[str, list[str]]) -> str:
        self.page_title, self.page = hit
        self.lookup_keyword = self.lookup_list = self.lookup_cnt = None
        self.retrieved_titles.append(self.page_title)
        return paragraph_text(self.page)

    def _search(self, entity: str) -> str:
        hit = self._get(entity)
        if hit is not None:
            return self._open(hit)
        # No exact title. Live Wikipedia would often redirect here; the local stand-in opens the
        # closest page by BM25 and still lists the other similar titles (PLAN §3.2).
        similar = self.corpus.similar(entity)
        if not similar:
            return f"Could not find {entity}. Similar: []."
        best = self._get(similar[0])
        text = self._open(best)
        return (f"Could not find {entity}. Closest page: {best[0]}. {text} "
                f"Similar: {similar[1:]}.")

    def _lookup(self, keyword: str) -> str:
        if self.lookup_keyword != keyword:  # reset lookup
            self.lookup_keyword = keyword
            self.lookup_list = [
                " ".join(s.split()) for s in (self.page or []) if keyword.lower() in s.lower()
            ]
            self.lookup_cnt = 0
            if self.lookup_list and self.page_title:
                self.retrieved_titles.append(self.page_title)
        if self.lookup_cnt >= len(self.lookup_list):
            return "No more results.\n"
        obs = f"(Result {self.lookup_cnt + 1} / {len(self.lookup_list)}) " + self.lookup_list[self.lookup_cnt]
        self.lookup_cnt += 1
        return obs

    def step(self, action: str) -> tuple[str, bool]:
        """Returns (observation, done)."""
        if self.answer is not None:
            return "Episode finished.", True
        action = action.strip()
        m = _ACTION.match(action)
        name, arg = (m.group(1).lower(), m.group(2)) if m else (None, None)
        if name == "search":
            return self._search(arg), False
        if name == "lookup":
            return self._lookup(arg), False
        if name == "finish":
            self.answer = arg
            return "Episode finished.", True
        if name == "think":
            return "Nice thought.", False
        return f"Invalid action: {action}", False
