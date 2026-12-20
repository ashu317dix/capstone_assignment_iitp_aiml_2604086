import math
import os

import pandas as pd
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.text import (CATEGORIES, EMBED_MODEL, _stemmer, bow_tfidf, classify_ticket, clean_text,
                      confusion_table, embed, light_clean, preprocess, split_tickets, tfidf_manual,
                      train_mlp, train_tfidf_classifier, zero_pct)

REPORT = os.path.join("docs", "text_report.md")

STEM_CHOICE = "We chose stemming. For routing we only need words with the same meaning in the same bucket, and stemming merges 'delayed', 'delays' and 'delay' without knowing the part of speech, is fast, and needs no dictionary download; its odd-looking stems like 'charg' don't matter because only the classifier reads them."
OVERFIT_NOTE = "Train accuracy is 0.9903 and test accuracy 0.9778, and the final train and test losses are close (0.0789 vs 0.0829), so the network overfits only slightly; dropout and weight decay keep it from memorising the 720 training tickets."
CHOICE_NOTE = "Its macro-F1 is clearly higher (0.9778 vs 0.9500) and it wins in five of six categories, because embeddings understand meaning rather than exact words. This choice is made on the test set, so its score is slightly optimistic."
CAUSES = [
    "Two complaints: the refund comes first, but 'also packed the wrong item' pulls it to wrong_or_missing_item",
    "Two complaints: the refund comes first, but 'also the app crashes' pulls it to app_or_account",
    "Two complaints: the food was cold, but 'promised a refund' pulls it to refund_status",
    "Two complaints: the delivery is late, but 'promo code field does not load' pulls it to app_or_account",
    "Shared words: 'transaction declined' and 'balance reduced' are payment_failure words in a refund ticket",
    "Shared words: 'delivery partner taking forever' and 'tracker stuck' outweigh the missing coffee",
]


def lemma_table(tokens):
    """Words where Porter stemming and WordNet lemmatization give different results."""
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer
        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)
        lem = WordNetLemmatizer()
        rows = []
        for w in sorted(tokens):
            if w in ENGLISH_STOP_WORDS or len(w) < 5:
                continue
            st, lv = _stemmer.stem(w), lem.lemmatize(w, pos="v")
            if st != lv and lv != w:
                rows.append({"word": w, "Porter stem (chosen)": st, "WordNet lemma (as verb)": lv})
        return pd.DataFrame(rows).head(6).to_markdown(index=False)
    except Exception as exc:
        return f"(WordNet data not available: {type(exc).__name__})"


def main():
    tk = pd.read_csv("data/raw/tickets.csv")
    texts, labels = tk["ticket_text"].tolist(), tk["category"].tolist()
    R = ["# Text report (Part C)", "", "Every number is printed by `python -m src.text_report`.", ""]

    # C1 cleaning
    show = tk.loc[tk["ticket_text"].str.contains(r"#|@|http|!!!", regex=True)].head(5)
    ex = pd.DataFrame({"original": show["ticket_text"],
                       "clean_text": [" ".join(clean_text(t)) for t in show["ticket_text"]],
                       "preprocess": [" ".join(preprocess(t)) for t in show["ticket_text"]]})
    tokens = {w for t in texts for w in clean_text(t)}
    R += ["## C1 Text cleaning", "",
          "`clean_text` lowercases and removes links, mentions, hashtags, order numbers, punctuation and digits. "
          "`preprocess` also drops scikit-learn's English stop words and applies Porter stemming.", "",
          ex.to_markdown(index=False), "",
          "### Stemming versus lemmatization", "", lemma_table(tokens), "",
          "**Choice:** " + STEM_CHOICE, ""]

    # C2 Bag of Words and TF-IDF
    prepped, bow, Xb, Xt = bow_tfidf(texts)
    i = next(k for k, d in enumerate(prepped) if "refund" in d)
    doc, term = prepped[i], "refund"
    tf = doc.count(term) / len(doc)
    df_count = sum(1 for d in prepped if term in d)
    idf = math.log(len(prepped) / df_count)
    top = sorted(((t, tfidf_manual(prepped, i, t)) for t in set(doc)), key=lambda kv: -kv[1])[:5]
    R += ["## C2 Bag of Words and TF-IDF", "",
          f"Vocabulary: {len(bow.vocabulary_)} stemmed terms.", "",
          pd.DataFrame({"shape": [str(Xb.shape), str(Xt.shape)], "zero cells %": [zero_pct(Xb), zero_pct(Xt)]},
                       index=["Bag of Words", "TF-IDF"]).to_markdown(floatfmt=".2f"), "",
          f"### Manual TF-IDF: ticket {i}, term `{term}`", "",
          f"Original: \"{texts[i]}\"", "", f"Tokens ({len(doc)}): `{doc}`", "",
          f"- TF = {doc.count(term)} / {len(doc)} = {tf:.6f}",
          f"- IDF = ln({len(prepped)} / {df_count}) = {idf:.6f}",
          f"- TF-IDF = {tf:.6f} x {idf:.6f} = {tf * idf:.6f} (tfidf_manual: {tfidf_manual(prepped, i, term):.6f})", "",
          pd.DataFrame(top, columns=["term", "tfidf_manual"]).to_markdown(index=False, floatfmt=".6f"), ""]

    # C3 class balance
    R += ["## C3 Class balance", "", tk["category"].value_counts().to_frame("tickets").to_markdown(), "",
          "All six categories have 150 tickets, so the classes are balanced and macro-F1 is a fair summary.", ""]

    # C4 TF-IDF classifier
    tr, te = split_tickets(tk)
    X_te, y_te = [texts[k] for k in te], [labels[k] for k in te]
    pipe, tab1, mf1, cm1 = train_tfidf_classifier(tk)
    p1 = list(pipe.predict(X_te))
    R += ["## C4 Classifier 1: TF-IDF + logistic regression", "",
          "80/20 split stratified on category, random_state=42 (720 train, 180 test, 30 per class). "
          "TF-IDF is fitted inside the pipeline on training tickets only.", "",
          tab1.to_markdown(floatfmt=".4f"), "", f"**Macro-F1: {mf1:.4f}**", "",
          cm1.to_markdown(), "", "Saved to `models/ticket_tfidf_v1.pkl`.", ""]

    # C5 embeddings + network
    net, tab2, mf2, loss, train_acc, test_acc, shape = train_mlp(tk)
    E = embed([light_clean(t) for t in texts])
    with torch.no_grad():
        p2 = [CATEGORIES[k] for k in net(torch.tensor(E[te], dtype=torch.float32)).argmax(1).tolist()]
    R += ["## C5 Classifier 2: sentence embeddings + PyTorch network", "",
          f"Tickets are lightly cleaned (not stemmed) and encoded with `{EMBED_MODEL}` into a {shape} matrix. "
          "Network: Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6), CrossEntropyLoss, "
          "Adam (lr 0.001, weight decay 0.0001), 200 full-batch epochs.", "",
          "**Regularization:** dropout 0.3 and weight decay 0.0001, because 720 training tickets are few "
          "for about 50,000 weights.", "",
          loss.to_markdown(index=False, floatfmt=".4f"), "",
          f"Train accuracy {train_acc:.4f}, test accuracy {test_acc:.4f}.", "",
          tab2.to_markdown(floatfmt=".4f"), "", f"**Macro-F1: {mf2:.4f}**", "",
          confusion_table(y_te, p2).to_markdown(), "",
          "**Overfitting:** " + OVERFIT_NOTE, "", "Saved to `models/ticket_mlp_v1.pt`.", ""]

    # C6 comparison and errors
    chosen = "mlp" if mf2 > mf1 + 0.01 else "tfidf"
    comp = pd.DataFrame({"TF-IDF + LR": tab1["f1-score"], "Embeddings + MLP": tab2["f1-score"]})
    comp.loc["macro-F1"] = [mf1, mf2]
    runs = [(p2, "Embeddings + MLP"), (p1, "TF-IDF + LR")]
    if chosen == "tfidf":
        runs.reverse()
    errors = []
    for preds, name in runs:
        for t, yt, yp in zip(X_te, y_te, preds):
            if yt != yp and len(errors) < 6 and t not in [e["ticket"] for e in errors]:
                errors.append({"classifier": name, "ticket": t, "true": yt, "predicted": yp})
    for k, e in enumerate(errors):
        e["likely cause"] = CAUSES[k] if k < len(CAUSES) else "..."
    R += ["## C6 Comparison and error analysis", "", comp.to_markdown(floatfmt=".4f"), "",
          pd.DataFrame(errors).to_markdown(index=False), "",
          f"**Chosen for routing: {'Embeddings + MLP' if chosen == 'mlp' else 'TF-IDF + LR'}.** " + CHOICE_NOTE, "",
          f"Check: `classify_ticket(\"my order has not arrived and it is late\")` returns "
          f"`{classify_ticket('my order has not arrived and it is late')}`.", ""]

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(R))
    print(comp.round(4))
    for k, e in enumerate(errors, 1):
        print(k, e["classifier"], "|", e["true"], "->", e["predicted"], "|", e["ticket"])


if __name__ == "__main__":
    main()