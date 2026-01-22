from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
from transformers import pipeline

from .preprocess import clean_text

@dataclass
class SentimentConfig:
    model_name: str
    device: int = -1  # -1 CPU, 0 GPU

def _normalize_label(label: str) -> str:
    # common label formats:
    # LABEL_0/1/2, negative/neutral/positive, NEGATIVE/NEUTRAL/POSITIVE, etc.
    l = (label or "").strip().lower()
    if "neg" in l or l.endswith("0"):
        return "negative"
    if "neu" in l or l.endswith("1"):
        return "neutral"
    if "pos" in l or l.endswith("2"):
        return "positive"
    return l or "unknown"

def add_sentiment(df: pd.DataFrame, cfg: SentimentConfig, text_col: str = "text") -> pd.DataFrame:
    """
    Adds columns: clean_text, sentiment_label, sentiment_score
    """
    df = df.copy()
    df["clean_text"] = df[text_col].astype(str).map(lambda x: clean_text(x, keep_hashtags=True))
    clf = pipeline("text-classification", model=cfg.model_name, device=cfg.device, truncation=True)

    labels = []
    scores = []

    for t in df["clean_text"].tolist():
        if not t.strip():
            labels.append("unknown")
            scores.append(np.nan)
            continue
        pred = clf(t)[0]
        labels.append(_normalize_label(pred.get("label", "")))
        scores.append(float(pred.get("score", np.nan)))

    df["sentiment_label"] = labels
    df["sentiment_score"] = scores
    return df
