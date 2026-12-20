import json
import os
import re

import numpy as np

from src.text import EMBED_DIM, embed

POLICIES = os.path.join("data", "raw", "policies.md")
SECTION_STORE = os.path.join("data", "processed", "policy_store_section.jsonl")
FIXED_STORE = os.path.join("data", "processed", "policy_store_fixed.jsonl")
FIXED_SIZE = 200


def read_handbook(path=POLICIES):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_spans(text):
    """(policy_id, start, end) character positions of each '## Pxx' section."""
    heads = list(re.finditer(r"^## (P\d{2}) - ", text, flags=re.M))
    return [(m.group(1), m.start(), heads[i + 1].start() if i + 1 < len(heads) else len(text))
            for i, m in enumerate(heads)]


def section_chunks(text=None):
    """One chunk per policy, P01 to P12, as 'P01 - Title: body' so the title is searchable."""
    text = read_handbook() if text is None else text
    chunks = []
    for pid, s, e in section_spans(text):
        block = text[s:e].strip()
        head, _, body = block.partition("\n")
        title = head.replace("## ", "", 1).strip()
        chunks.append({"id": pid, "policy_id": pid, "text": f"{title}: {' '.join(body.split())}"})
    return chunks


def fixed_chunks(text=None, size=FIXED_SIZE):
    """Cut the whole handbook into consecutive 200-character pieces (no overlap, ignores words).
    Each chunk records every policy it overlaps ('policies') and the one it overlaps most ('policy_id')."""
    text = read_handbook() if text is None else text
    spans = section_spans(text)
    chunks = []
    for n, start in enumerate(range(0, len(text), size)):
        end = min(start + size, len(text))
        overlap = {pid: max(0, min(end, e) - max(start, s)) for pid, s, e in spans}
        hit = [pid for pid, v in overlap.items() if v > 0]
        chunks.append({"id": f"F{n:02d}", "policy_id": max(overlap, key=overlap.get) if hit else "HEADER",
                       "policies": hit, "start": start, "end": end, "text": text[start:end]})
    return chunks


def cosine_sim(a, b):
    """Cosine similarity of two vectors: dot(a, b) / (|a| x |b|)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_store(chunks, path):
    """Embed the chunks and save one JSON line per chunk: id, policy_id, text, vector."""
    vecs = embed([c["text"] for c in chunks])
    assert vecs.shape == (len(chunks), EMBED_DIM), vecs.shape
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vecs):
            row = {k: c[k] for k in ("id", "policy_id", "text") if k in c}
            if "policies" in c:
                row["policies"] = c["policies"]
            row["vector"] = [float(x) for x in v]
            f.write(json.dumps(row) + "\n")
    return load_store(path)


def load_store(path=SECTION_STORE):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {"rows": rows, "matrix": np.array([r["vector"] for r in rows], dtype=float)}


def retrieve(query, k=3, store=None):
    """Embed the query, score every chunk by cosine similarity, return the top k (highest first)."""
    store = load_store(SECTION_STORE) if store is None else store
    q = embed([query])[0]
    scores = [cosine_sim(q, v) for v in store["matrix"]]
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [{"id": store["rows"][i]["id"], "policy_id": store["rows"][i]["policy_id"],
             "policies": store["rows"][i].get("policies", [store["rows"][i]["policy_id"]]),
             "text": store["rows"][i]["text"], "score": float(scores[i])} for i in order]