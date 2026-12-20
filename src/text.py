import re
import string

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import math

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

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