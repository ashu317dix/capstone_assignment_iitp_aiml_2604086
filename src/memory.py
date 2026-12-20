import re

import numpy as np

MAX_CONTEXT_TOKENS = 150  # tokens counted as words
ORDER_ID_RE = re.compile(r"\bORD\d{6}\b")
NAME_RE = re.compile(r"\b(?:I am|I'm|my name is)\s+([A-Z][a-zA-Z]+)", re.I)
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+)")


def n_tokens(text):
    return len(str(text).split())


class Memory:
    """One customer's memory: buffer (all turns), key_facts (name, city, last order), vector memory (past turns)."""

    def __init__(self, max_tokens=MAX_CONTEXT_TOKENS, embed_fn=None):
        self.max_tokens = max_tokens
        self.buffer = []
        self.key_facts = {}
        self.vectors = []
        self.turn = 0
        self._embed_fn = embed_fn

    def _embed(self, text):
        if self._embed_fn is None:
            from src.text import embed
            self._embed_fn = embed
        return np.asarray(self._embed_fn([text])[0], dtype=float)

    def update_key_facts(self, text):
        name = NAME_RE.search(text)
        if name and name.group(1)[0].isupper():
            self.key_facts["name"] = name.group(1)
        city = CITY_RE.search(text)
        if city:
            self.key_facts["city"] = city.group(1)
        ids = ORDER_ID_RE.findall(text.upper())
        if ids:
            self.key_facts["last_order_id"] = ids[-1]

    def add_user(self, text):
        """Store a user turn, update key facts, add it to vector memory. Returns its turn number."""
        self.turn += 1
        self.buffer.append({"role": "user", "text": text})
        self.update_key_facts(text)
        self.vectors.append({"turn": self.turn, "text": text, "vector": self._embed(text)})
        return self.turn

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text})

    def facts(self):
        """Key facts as a sentence; .get() with defaults so a missing fact never raises."""
        return (f"Customer name: {self.key_facts.get('name', 'unknown')}; city: {self.key_facts.get('city', 'unknown')}; "
                f"last order mentioned: {self.key_facts.get('last_order_id', 'none')}.")

    def recall(self, query, k=2, before_turn=None):
        """The k earlier user turns most similar to the query: list of {turn, text, score}, best first."""
        pool = [v for v in self.vectors if before_turn is None or v["turn"] < before_turn]
        if not pool:
            return []
        q = self._embed(query)
        scored = [{"turn": v["turn"], "text": v["text"],
                   "score": float(np.dot(q, v["vector"]) / (np.linalg.norm(q) * np.linalg.norm(v["vector"])))}
                  for v in pool]
        return sorted(scored, key=lambda d: -d["score"])[:k]

    def history_for_prompt(self):
        """Most recent buffer turns that fit within max_tokens words (oldest dropped first)."""
        view, used = [], 0
        for item in reversed(self.buffer):
            t = n_tokens(item["text"])
            if used + t > self.max_tokens:
                break
            view.append(item)
            used += t
        return list(reversed(view))

    def view_tokens(self):
        return sum(n_tokens(i["text"]) for i in self.history_for_prompt())

    def dropped(self):
        """True when older turns no longer fit in the prompt view."""
        return len(self.history_for_prompt()) < len(self.buffer)