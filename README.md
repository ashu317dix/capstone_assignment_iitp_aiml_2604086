# Swiggy Care Copilot

Predict refund risk, triage tickets and answer from policy.

Capstone project by Ashish Dixit, Vishlesan i-Hub IIT Patna x Masai.

## Overview

A care team at a food-delivery company gets thousands of orders and tickets a day. This repository builds the pieces of a care copilot that helps them, all running free on localhost:

| Part | What it does | Main files |
|---|---|---|
| A | Audits and cleans 4,080 synthetic orders, explores them and builds features | `src/data.py`, `src/eda.py`, `src/features.py`, `src/audit_report.py`, `docs/data_audit.md`, `docs/eda_findings.md` |
| B | Groups customers into 3 segments and predicts which orders will ask for a refund | `src/segments.py`, `src/train.py`, `src/predict.py`, `docs/modelling_report.md`, `models/model_registry.md` |
| C | Cleans ticket text and routes each ticket to one of 6 categories | `src/text.py`, `src/text_report.py`, `docs/text_report.md` |
| D | Searches the policy handbook and answers with a citation, or refuses | `src/rag.py`, `src/llm.py`, `src/rag_report.py`, `prompts/system_prompt.md`, `docs/rag_report.md` |
| E | A tool-using agent with conversation memory | `src/tools.py`, `src/memory.py`, `src/agent.py`, `docs/agent_report.md` |
| F | A FastAPI service with four endpoints, plus timings | `app.py`, `src/serve.py`, `src/api_log.py`, `docs/api_log.md` |

No paid API is used. Answers come from `mock_llm` in `src/llm.py`, a deterministic stand-in for a language model. Embeddings use the public `all-MiniLM-L6-v2` model (384 dimensions), downloaded once from the Hugging Face model hub and cached. Every random step uses `random_state=42`.

## Setup

Python 3.13 on Windows, macOS or Linux.

```bash
python -m venv .venv
.venv\Scripts\activate           # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"
```

The first run of Part C, D or E downloads the embedding model (about 90 MB), so that run needs internet access.

## How to reproduce

Run from the repository root, in this order. Each step prints its results and rewrites its report in `docs/`.

```bash
python -m src.audit_report    # Part A: audit, clean, features -> data/processed/orders_clean.csv, orders_features.csv, docs/data_audit.md
python -m src.eda             # Part A: exploration -> docs/eda_findings.md
python -m src.segments        # Part B: customer segments -> data/processed/orders_model.csv, models/segmenter.pkl
python -m src.train           # Part B: models, threshold, fairness -> models/model_v1.pkl, models/model_v2.pkl
python -m src.text_report     # Part C: ticket classifiers -> models/ticket_*, docs/text_report.md
python -m src.rag_report      # Part D: policy store, evaluation, MIN_SCORE -> docs/rag_report.md
python -m src.agent           # Part E: agent checks, 12-turn transcript -> docs/agent_report.md
python -m src.api_log         # Part F: starts the API, calls every endpoint, timings -> docs/api_log.md
```

To run the API yourself:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/docs` for the interactive page. `data/raw/` is never edited; `src/generate_data.py` is the unchanged generator that produced it.

## Repository layout

```
README.md, requirements.txt, app.py
data/raw/            orders, tickets and the policy handbook (generated, never edited)
data/processed/      cleaned orders, features, segments, policy vector stores, batch scores
src/                 generate_data, data, eda, features, audit_report, segments, train, predict, serve,
                     text, text_report, rag, llm, rag_report, tools, memory, agent, api_log
models/              model_v1.pkl, model_v2.pkl, segmenter.pkl, ticket models, model_registry.md
prompts/             system_prompt.md
docs/                data_audit, eda_findings, modelling_report, text_report, rag_report, agent_report, api_log
```

## Versions used

Python 3.13.0, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, xgboost-cpu 3.4.1, joblib 1.6.0, nltk 3.10.4, torch 2.16.0 (CPU), sentence-transformers 6.3.0, fastapi 0.168.3, uvicorn 0.58.0, httpx 0.29.0. Pins are in `requirements.txt`.

## Results summary

- **Data (A):** 4,080 raw rows, 80 exact duplicates removed, 4,000 orders kept with 0 missing values; 410 high-value orders (10.25%) flagged by IQR fences, not deleted. Refund rate 10.7% (427 of 4,000); rainy days 14.7% vs 9.7% on clear days.
- **Segments (B):** K = 3 (silhouette 0.700): New occasional buyers, Frequent regulars, High basket buyers.
- **Refund risk (B):** champion v2 is a tuned XGBoost chosen on CV average precision (0.4089); test ROC AUC 0.7814. The logistic-regression baseline v1 has test ROC AUC 0.790. Random forest and untuned XGBoost overfit (train 1.000 vs CV 0.739 / 0.712). Served threshold 0.2, the cheapest under the cost FP = INR 15, FN = INR 120: it catches 38 of 85 test refunds at a cost of INR 6,525, against 17 and INR 8,175 at 0.5.
- **Ticket triage (C):** TF-IDF + logistic regression macro-F1 0.9500; sentence embeddings + MLP macro-F1 0.9778, so the router uses the MLP.
- **Policy answers (D):** 12 section chunks; hit@1 10 of 12 for section and fixed-size chunks against 5 of 12 for keyword search. MIN_SCORE 0.214 gives 10 of 12 correct answers, 0 wrongly refused, and refuses all 3 out-of-scope questions.
- **Agent (E):** all 8 tool scenarios give the expected delay, compensation and tool calls (for example ORD000266: 104 minutes late, INR 100 under P01); the 12-turn script keeps the customer's name and order after older turns leave the 150-word buffer.
- **API (F):** four endpoints with input validation (bad order, blank ticket and missing session id all return 422). One order takes about 14.8 ms; a batch of 4,000 takes 53 ms (0.013 ms per order), about 1,100 times cheaper per order, with identical scores.

## Model card

- **Model:** `models/model_v2.pkl`, tuned XGBoost classifier (max_depth 4, 120 trees, learning rate 0.0188, min_child_weight 7), version v2 in `models/model_registry.md`.
- **Intended use:** rank today's orders by the chance that the customer asks for a refund, so the care team can reach out first. It supports a human decision; it never refuses or approves a refund by itself.
- **Not for:** judging individual customers, pricing, or any decision about a customer's account.
- **Training data:** 3,200 synthetic orders (80 percent stratified split); 40 inputs built from delivery delay, ratings, order and customer history, city tier, cuisine, payment mode, weather, distance band and customer segment.
- **Performance:** test ROC AUC 0.7814; at threshold 0.2 it catches 38 of 85 refunds (recall 0.45) at the cost of more false alarms (see the cost table in `docs/modelling_report.md`).
- **Fairness:** checked across city tier; demographic parity gap 5.98 points, recall gap 0.067, precision gap 0.099. Tier-2 has only 18 refund requests in the test set, so these gaps are indicative only.
- **Limitations:** synthetic data; refunds are driven mostly by delay and rating, and L1 keeps only 13 of 40 inputs, so the model adds little beyond those; the threshold was chosen on the test set, so its cost is slightly optimistic; segment and cleaning statistics were fitted on all rows (a known simplification).

## Monitoring and retraining

| Signal | How it is measured | Trigger |
|---|---|---|
| Input drift | Population stability index (PSI) of delivery delay, order value and rating, this week vs the training data | PSI above 0.2 on any of them: investigate and retrain |
| Model quality | ROC AUC on last month's orders once their refund outcome is known | AUC below 0.72 for two weeks in a row: retrain |
| Flag precision | Share of flagged orders that really asked for a refund | Below 0.25 for two weeks: review the threshold with the cost table |
| Ticket routing | Share of tickets classified with confidence below 0.4 | Above 25 percent: label a fresh sample and retrain the classifier |
| Policy answers | Refusal rate of the policy assistant, and the median top-1 score | Refusals above 20 percent, or the median score drops by 0.1: check for new policy topics and rebuild the store |

Retraining reruns `src.segments` and `src.train`, writes the next version (v3) to `models/` and adds a row to `models/model_registry.md`; the API switches only after the new version beats the old one on the same held-out data.

## Versioning (Git vs DVC)

Git holds the code, reports, prompts, the small raw CSVs and the model files, which is fine at this size (a few MB). Every model has a version number, a file and a registry row, so any answer can be traced back to the exact model. If the data grew to millions of orders or the models to hundreds of MB, Git would slow down; DVC would then keep the large data and model files in remote storage and put only small pointer files in Git, so each commit still names the exact data and model it used.

## Responsible AI checklist

| # | Item | Status | Where |
|---|---|---|---|
| 1 | Fairness checked across a sensitive grouping (city tier) | Met | `docs/modelling_report.md` fairness section |
| 2 | Model supports a human decision and never acts on money by itself | Met | `src/agent.py` (reports P01 compensation, pays nothing), model card above |
| 3 | Answers are grounded in the policy text and cite a policy ID | Met | `src/llm.py`, `prompts/system_prompt.md` |
| 4 | Out-of-scope questions are refused, not guessed | Met | `docs/rag_report.md`, `src/rag.py` (MIN_SCORE) |
| 5 | Hallucination check on generated answers | Met | `docs/rag_report.md` |
| 6 | Input validation on every API endpoint | Met | `app.py` (pydantic), `docs/api_log.md` invalid requests |
| 7 | Explainability of the risk model | Met | `docs/modelling_report.md` (L1 coefficients, permutation importance) |
| 8 | Authentication and rate limiting on the API | Not met | `app.py` runs on localhost only for this project; needed before any real deployment |