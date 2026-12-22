import json
import os
import re

import numpy as np

from src.text import EMBED_DIM, embed

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.llm import REFUSAL, build_prompt, mock_llm

POLICIES = os.path.join("data", "raw", "policies.md")
SECTION_STORE = os.path.join("data", "processed", "policy_store_section.jsonl")
FIXED_STORE = os.path.join("data", "processed", "policy_store_fixed.jsonl")
FIXED_SIZE = 200
MIN_SCORE = 0.214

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

EVAL_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]


def keyword_words(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in ENGLISH_STOP_WORDS}


def keyword_retrieve(query, chunks, k=3):
    """Baseline: score each chunk by how many distinct query words it contains (ties go to the earlier policy)."""
    q = keyword_words(query)
    scored = [(len(q & keyword_words(c["text"])), -i, c) for i, c in enumerate(chunks)]
    scored.sort(key=lambda t: (-t[0], -t[1]))
    return [{"id": c["id"], "policy_id": c["policy_id"], "policies": c.get("policies", [c["policy_id"]]),
             "text": c["text"], "score": float(s)} for s, _, c in scored[:k]]


def is_hit(results, target, k):
    return any(target in r["policies"] for r in results[:k])


def evaluate_retrieval(sec_store, fix_store, sec_chunks):
    """hit@1 and hit@3 for semantic (section), semantic (fixed) and keyword retrieval on EVAL_QUESTIONS."""
    counts = {m: [0, 0] for m in ("section", "fixed", "keyword")}
    rows = []
    for n, (q, target) in enumerate(EVAL_QUESTIONS, 1):
        res = {"section": retrieve(q, 3, sec_store), "fixed": retrieve(q, 3, fix_store),
               "keyword": keyword_retrieve(q, sec_chunks)}
        row = {"#": n, "question": q, "correct": target}
        for m, r in res.items():
            counts[m][0] += is_hit(r, target, 1)
            counts[m][1] += is_hit(r, target, 3)
            top = r[0]
            label = top["policy_id"] if m != "fixed" else f"{top['id']} ({'/'.join(top['policies'])})"
            row[f"{m} top-1"] = f"{label} {'OK' if is_hit(r, target, 1) else 'miss'} ({top['score']:.3f})"
        rows.append(row)
    summary = pd.DataFrame({m: {"hit@1": f"{c[0]}/{len(EVAL_QUESTIONS)} ({c[0]/len(EVAL_QUESTIONS):.1%})", "hit@3": f"{c[1]}/{len(EVAL_QUESTIONS)} ({c[1]/len(EVAL_QUESTIONS):.1%})"} for m, c in counts.items()}).T
    summary.index = ["Semantic, section chunks", "Semantic, fixed chunks", "Keyword baseline"]
    return summary, pd.DataFrame(rows)

def answer(query, store=None, min_score=None):
    """Retrieve top chunks; refuse if the best score is below MIN_SCORE, else answer with mock_llm.
    Returns {answer, sources, top1_score}."""
    min_score = MIN_SCORE if min_score is None else min_score
    hits = retrieve(query, k=3, store=store)
    ok = bool(hits) and hits[0]["score"] >= min_score
    chunks = [{"id": h["policy_id"], "text": h["text"]} for h in hits] if ok else []
    return {"answer": mock_llm(build_prompt(query, chunks)),
            "sources": [h["policy_id"] for h in hits] if ok else [],
            "top1_score": hits[0]["score"] if hits else 0.0}


def set_min_score(value, path=__file__):
    """Write the chosen MIN_SCORE into this file."""
    with open(path, encoding="utf-8") as f:
        src = f.read()
    src = re.sub(r"^MIN_SCORE = [0-9.]+", f"MIN_SCORE = {value}", src, count=1, flags=re.M)
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)