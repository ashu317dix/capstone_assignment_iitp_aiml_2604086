import os

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src import rag
from src.llm import REFUSAL, write_system_prompt
from src.text import EMBED_DIM, EMBED_MODEL

REPORT = os.path.join("docs", "rag_report.md")

CHUNK_NOTE = "Cutting every 200 characters splits words and sentences and often glues the end of one policy to the heading of the next, so a chunk can hold half a rule (for example the 30-minute credit without the 60-minute one) and an answer built from it can be incomplete or mix two policies. Section chunks keep each rule whole and carry their policy ID."
FAILURE_NOTE = "The keyword baseline fails when customers use different words from the handbook, such as 'money back' for 'refund', 'coupons' for 'promo code' or 'changed my mind' for 'cancelled'. Semantic search fixes most of these, but it misses Q1, where 'food reached after an hour' sounds like a food-quality complaint (P04) rather than the late-delivery credit (P01), and Q12, where 'nobody solved my issue' was matched to missing items (P03) rather than escalation (P12)."
RAG_VS_FT_NOTE = "The care handbook changes over time: a rule such as '30 minutes late = INR 50' can change next month. With retrieval, the answer is read from the current text at question time, so a policy change is one edit to policies.md and a rebuild of the 12-vector store, and every answer cites its policy ID and can refuse when nothing relevant is found. A fine-tuned model would keep the old numbers in its weights and need retraining for every change. A trained model is the better tool for the refund-risk score in Part B, because no document states which order will end in a refund; that is a pattern only a model trained on 4,000 past orders can learn."


def main():
    text = rag.read_handbook()
    sec, fix = rag.section_chunks(text), rag.fixed_chunks(text)
    R = ["# RAG report (Part D)", "", "Every number is printed by `python -m src.rag_report`.", ""]

    # D1 chunking
    mid = [c for c in fix if (c["start"] > 0 and text[c["start"] - 1].isalnum() and text[c["start"]].isalnum())
           or (c["end"] < len(text) and text[c["end"] - 1].isalnum() and text[c["end"]].isalnum())][:3]
    R += ["## D1 Chunking", "",
          f"- Section chunker: **{len(sec)} chunks**, one per policy, each keeping its ID (P01 to P12).",
          f"- Fixed-size chunker ({rag.FIXED_SIZE} characters, no overlap) over the {len(text)}-character "
          f"handbook: **{len(fix)} chunks**.", "", "Three fixed-size chunks that cut through a word:", ""]
    for c in mid:
        R += [f"**{c['id']}** (characters {c['start']} to {c['end']}, overlaps {', '.join(c['policies']) or 'header'}):",
              "", "```", c["text"], "```", ""]
    R += ["**Why it matters:** " + CHUNK_NOTE, ""]

    # D2 embeddings and cosine check
    ssec = rag.build_store(sec, rag.SECTION_STORE)
    sfix = rag.build_store(fix, rag.FIXED_STORE)
    M = np.vstack([ssec["matrix"], sfix["matrix"]])
    rng = np.random.default_rng(42)
    pairs = [tuple(rng.choice(len(M), 2, replace=False)) for _ in range(30)]
    maxdiff = max(abs(rag.cosine_sim(M[i], M[j]) - cosine_similarity(M[i:i + 1], M[j:j + 1])[0, 0])
                  for i, j in pairs)
    assert maxdiff < 1e-6
    R += ["## D2 Embeddings and cosine similarity", "",
          f"Both chunk sets embedded with `{EMBED_MODEL}`: section {ssec['matrix'].shape}, fixed {sfix['matrix'].shape} "
          f"({EMBED_DIM} columns asserted).", "",
          f"`cosine_sim(a, b) = dot(a, b) / (|a| x |b|)` matches scikit-learn's `cosine_similarity` on {len(pairs)} "
          f"random pairs: largest difference **{maxdiff:.3e}**.", "",
          f"Stores saved as `{rag.SECTION_STORE}` and `{rag.FIXED_STORE}` (one JSON line per chunk).", ""]

    # D3-D4 retrieval evaluation
    summary, table = rag.evaluate_retrieval(ssec, sfix, sec)
    R += ["## D3-D4 Retrieval evaluation (12 labelled questions)", "",
          "A fixed-size chunk counts as correct when it overlaps the correct policy. The keyword baseline counts "
          "shared words after lowercasing and removing stop words.", "",
          summary.to_markdown(), "", table.to_markdown(index=False), "",
          "**Where and why methods failed:** " + FAILURE_NOTE, ""]

    # D5-D6 MIN_SCORE and hallucination check
    in_scores = [rag.retrieve(q, 1, ssec)[0]["score"] for q, _ in rag.EVAL_QUESTIONS]
    out_scores = [rag.retrieve(q, 1, ssec)[0]["score"] for q in rag.OUT_OF_SCOPE]
    hi_out, lo_in = max(out_scores), min(in_scores)
    min_score = round((hi_out + lo_in) / 2, 3) if lo_in > hi_out else round(hi_out + 0.01, 3)
    rag.set_min_score(min_score)
    check = []
    for q, target in rag.EVAL_QUESTIONS + [(q, None) for q in rag.OUT_OF_SCOPE]:
        a = rag.answer(q, ssec, min_score)
        ok = (a["answer"] == REFUSAL) if target is None else a["answer"].endswith(f"[{target}]")
        check.append({"query": q, "expected": target or "refuse", "top-1 score": round(a["top1_score"], 4),
                      "answer": a["answer"], "correct": "yes" if ok else "NO"})
    ck = pd.DataFrame(check)
    n_in = int((ck.iloc[:12]["correct"] == "yes").sum())
    n_out = int((ck.iloc[12:]["correct"] == "yes").sum())
    refused_in = int((ck.iloc[:12]["answer"] == REFUSAL).sum())
    R += ["## D5-D6 Grounded answers and hallucination check", "",
          "`build_prompt` (src/llm.py) writes Goal, Context, Constraint, Format, Example and Question sections; the "
          "fixed part is saved as `prompts/system_prompt.md`. `mock_llm` answers only from the first Context line and "
          f"ends with its policy tag; below MIN_SCORE the Context is marked insufficient and it replies \"{REFUSAL}\"", "",
          f"**MIN_SCORE evidence:** lowest in-scope top-1 score {lo_in:.4f}, highest out-of-scope top-1 score "
          f"{hi_out:.4f}. " + (f"They don't overlap, so MIN_SCORE is set halfway: **{min_score}**." if lo_in > hi_out
                               else f"They overlap, so MIN_SCORE is set just above the highest out-of-scope score: "
                                    f"**{min_score}**, and some in-scope questions are wrongly refused."), "",
          ck.to_markdown(index=False), "",
          f"- In-scope questions answered with the correct policy: **{n_in} of 12**.",
          f"- In-scope questions wrongly refused: **{refused_in}**.",
          f"- Out-of-scope questions correctly refused: **{n_out} of 3**.", ""]

    # D7 RAG versus fine-tuning
    R += ["## D7 RAG versus fine-tuning", "", RAG_VS_FT_NOTE, ""]

    write_system_prompt()
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(R))
    print(summary)
    print("lowest in-scope", round(lo_in, 4), "| highest out-of-scope", round(hi_out, 4), "| MIN_SCORE", min_score)
    print("in-scope correct", n_in, "/12 | wrongly refused", refused_in, "| out-of-scope refused", n_out, "/3")


if __name__ == "__main__":
    main()