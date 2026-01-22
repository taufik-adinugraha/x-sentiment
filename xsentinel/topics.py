from __future__ import annotations
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
import re

TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)

def _fallback_keywords(texts: list[str], top_k: int) -> list[str]:
    """
    Simple frequency-based keywords for very small document sets.
    """
    tokens = []
    for t in texts:
        tokens.extend(TOKEN_RE.findall(t.lower()))
    counter = Counter(tokens)
    return [w for w, _ in counter.most_common(top_k)]

def top_terms_for_texts(texts: list[str], top_k: int = 10) -> list[str]:
    """
    Robust keyword extraction:
    - 0 texts → []
    - 1 text → frequency-based
    - >=2 texts → TF-IDF
    """
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    n_docs = len(texts)

    if n_docs == 0:
        return []

    if n_docs == 1:
        return _fallback_keywords(texts, top_k)

    # safe min_df / max_df
    min_df = 1
    max_df = 0.95

    try:
        vec = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=min_df,
            max_df=max_df
        )
        X = vec.fit_transform(texts)
        scores = X.sum(axis=0).A1
        terms = vec.get_feature_names_out()
        top_idx = scores.argsort()[::-1][:top_k]
        return [terms[i] for i in top_idx if scores[i] > 0]
    except ValueError:
        # absolute fallback (never crash pipeline)
        return _fallback_keywords(texts, top_k)

def add_influencer_topics(
    df_tweets: pd.DataFrame,
    df_influencers: pd.DataFrame,
    top_k: int = 8
) -> pd.DataFrame:
    out = df_influencers.copy()
    topics = []

    for _, row in out.iterrows():
        aid = row["author_id"]
        texts = (
            df_tweets.loc[df_tweets["author_id"] == aid, "clean_text"]
            .dropna()
            .astype(str)
            .tolist()
        )
        terms = top_terms_for_texts(texts, top_k=top_k)
        topics.append(", ".join(terms))

    out["top_topics"] = topics
    return out
