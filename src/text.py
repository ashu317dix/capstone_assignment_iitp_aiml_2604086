import re
import string

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import math

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from functools import lru_cache

import json

ROUTER = os.path.join("models", "ticket_router.json")

EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384
MLP_MODEL = os.path.join("models", "ticket_mlp_v1.pt")

RS = 42
TFIDF_MODEL = os.path.join("models", "ticket_tfidf_v1.pkl")

CATEGORIES = ["late_delivery", "wrong_or_missing_item", "payment_failure", "refund_status",
              "food_quality", "app_or_account"]

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
ORDER_RE = re.compile(r"\border\s*#?\s*ord\d+\b|#?\bord\d{1,}\b")
PUNCT_DIGIT_RE = re.compile(r"[%s0-9]" % re.escape(string.punctuation))
_stemmer = PorterStemmer()


def clean_text(s):
    """Lowercase; remove links, mentions, hashtags, order numbers, punctuation and digits; return word list."""
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = ORDER_RE.sub(" ", s)      # before hashtags, so 'order #ord000123' goes as one piece
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = PUNCT_DIGIT_RE.sub(" ", s)
    return s.split()


def preprocess(s):
    """clean_text, then drop English stop words and apply Porter stemming."""
    return [_stemmer.stem(w) for w in clean_text(s) if w not in ENGLISH_STOP_WORDS]


def light_clean(s):
    """Cleaned words joined back into a sentence (not stemmed), for sentence embeddings."""
    return " ".join(clean_text(s))

def _identity(tokens):
    return tokens


def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of term in corpus[doc_index]. corpus = list of token lists.
    TF = count(term in doc) / len(doc); IDF = ln(total docs / docs containing term)."""
    doc = corpus[doc_index]
    tf = doc.count(term) / len(doc) if doc else 0.0
    df = sum(1 for d in corpus if term in d)
    idf = math.log(len(corpus) / df) if df else 0.0
    return tf * idf


def bow_tfidf(texts):
    """Preprocess tickets, then build Bag of Words and TF-IDF matrices."""
    prepped = [preprocess(t) for t in texts]
    bow = CountVectorizer(analyzer=_identity).fit(prepped)
    Xb = bow.transform(prepped)
    Xt = TfidfVectorizer(analyzer=_identity).fit_transform(prepped)
    return prepped, bow, Xb, Xt


def zero_pct(M):
    """Share of cells in a sparse matrix that are zero, in percent."""
    return 100 * (1 - M.nnz / (M.shape[0] * M.shape[1]))

def split_tickets(tk):
    """80/20 split of ticket row numbers, stratified on category."""
    idx = np.arange(len(tk))
    return train_test_split(idx, test_size=0.2, random_state=RS, stratify=tk["category"])


def per_class_metrics(y_true, y_pred):
    """Precision, recall, F1 and support per category, plus macro-F1."""
    rep = classification_report(y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0)
    tab = pd.DataFrame({c: rep[c] for c in CATEGORIES}).T[["precision", "recall", "f1-score", "support"]]
    return tab, f1_score(y_true, y_pred, labels=CATEGORIES, average="macro")


def confusion_table(y_true, y_pred):
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CATEGORIES),
                        index=[f"true {c}" for c in CATEGORIES], columns=[f"pred {c}" for c in CATEGORIES])


def train_tfidf_classifier(tk):
    """C4: TF-IDF (fitted on train only, inside the pipeline) + logistic regression; saved to models/."""
    tr, te = split_tickets(tk)
    texts, labels = tk["ticket_text"].tolist(), tk["category"].tolist()
    X_tr, X_te = [texts[i] for i in tr], [texts[i] for i in te]
    y_tr, y_te = [labels[i] for i in tr], [labels[i] for i in te]
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer=preprocess)),
                     ("clf", LogisticRegression(max_iter=2000, random_state=RS))]).fit(X_tr, y_tr)
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, TFIDF_MODEL)
    pred = pipe.predict(X_te)
    tab, macro_f1 = per_class_metrics(y_te, pred)
    return pipe, tab, macro_f1, confusion_table(y_te, pred)

@lru_cache(maxsize=1)
def get_encoder():
    """Load the sentence-embedding model once (downloaded the first time, then cached)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def embed(texts):
    """Encode a list of strings into an (n, 384) array."""
    vecs = get_encoder().encode(list(texts), batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    assert vecs.shape[1] == EMBED_DIM, f"expected {EMBED_DIM} columns, got {vecs.shape[1]}"
    return vecs


def build_mlp(n_classes=len(CATEGORIES), hidden=128, dropout=0.3):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(EMBED_DIM, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, n_classes))


def train_mlp(tk, epochs=200, lr=1e-3, weight_decay=1e-4):
    """C5: embeddings + small PyTorch network on the same 80/20 split; saved to models/."""
    import torch
    import torch.nn as nn
    tr, te = split_tickets(tk)
    texts, labels = tk["ticket_text"].tolist(), tk["category"].tolist()
    E = embed([light_clean(t) for t in texts])
    y_all = np.array([CATEGORIES.index(c) for c in labels])
    X_tr, y_tr = torch.tensor(E[tr], dtype=torch.float32), torch.tensor(y_all[tr])
    X_te, y_te = torch.tensor(E[te], dtype=torch.float32), torch.tensor(y_all[te])

    torch.manual_seed(RS)
    net = build_mlp()
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_rows = []
    for epoch in range(1, epochs + 1):
        net.train()
        opt.zero_grad()                 # 1. clear gradients
        logits = net(X_tr)              # 2. forward pass
        loss = loss_fn(logits, y_tr)    # 3. loss
        loss.backward()                 # 4. backward pass
        opt.step()                      # 5. update weights
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                test_loss = loss_fn(net(X_te), y_te).item()
            loss_rows.append({"epoch": epoch, "train loss": loss.item(), "test loss (monitor only)": test_loss})

    net.eval()
    with torch.no_grad():
        pred = [CATEGORIES[i] for i in net(X_te).argmax(1).tolist()]
        train_acc = (net(X_tr).argmax(1) == y_tr).float().mean().item()
    y_te_labels = [labels[i] for i in te]
    test_acc = float(np.mean(np.array(pred) == np.array(y_te_labels)))
    os.makedirs("models", exist_ok=True)
    torch.save(net.state_dict(), MLP_MODEL)
    tab, macro_f1 = per_class_metrics(y_te_labels, pred)
    return net, tab, macro_f1, pd.DataFrame(loss_rows), train_acc, test_acc, E.shape


@lru_cache(maxsize=1)
def _router():
    with open(ROUTER, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _tfidf_pipeline():
    return joblib.load(TFIDF_MODEL)


@lru_cache(maxsize=1)
def _mlp():
    import torch
    net = build_mlp()
    net.load_state_dict(torch.load(MLP_MODEL, map_location="cpu"))
    net.eval()
    return net


def classify_ticket(text):
    """Return (category, confidence) for one ticket, using the classifier chosen in C6."""
    if _router().get("chosen") == "mlp":
        import torch
        with torch.no_grad():
            logits = _mlp()(torch.tensor(embed([light_clean(text)]), dtype=torch.float32))
            p = torch.softmax(logits, dim=1).numpy()[0]
    else:
        pipe = _tfidf_pipeline()
        probs = pipe.predict_proba([text])[0]
        order = list(pipe.classes_)
        p = np.array([probs[order.index(c)] for c in CATEGORIES])
    i = int(np.argmax(p))
    return CATEGORIES[i], float(p[i])


def compare_and_route(tk):
    """C6: per-category F1 of both classifiers; choose MLP only if clearly better (by > 0.01)."""
    _, tab1, mf1, _ = train_tfidf_classifier(tk)
    _, tab2, mf2, *_ = train_mlp(tk)
    chosen = "mlp" if mf2 > mf1 + 0.01 else "tfidf"
    with open(ROUTER, "w", encoding="utf-8") as f:
        json.dump({"chosen": chosen, "tfidf_macro_f1": mf1, "mlp_macro_f1": mf2}, f, indent=2)
    _router.cache_clear()
    _tfidf_pipeline.cache_clear()
    _mlp.cache_clear()
    comp = pd.DataFrame({"TF-IDF + LR": tab1["f1-score"], "Embeddings + MLP": tab2["f1-score"]})
    comp.loc["macro-F1"] = [mf1, mf2]
    return comp, chosen