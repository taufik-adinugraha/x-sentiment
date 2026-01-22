from __future__ import annotations
import re
from typing import Iterable

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from .nlp_resources import get_stopwords

# regex
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
EMOJI_RE = re.compile(
    "[" 
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "]+",
    flags=re.UNICODE
)
TOKEN_RE = re.compile(r"\b[a-zA-Z]{3,}\b")

# stemmer (lazy-init)
_STEMMER = None

def _get_stemmer():
    global _STEMMER
    if _STEMMER is None:
        _STEMMER = StemmerFactory().create_stemmer()
    return _STEMMER

STOPWORDS = get_stopwords()

def clean_text(
    text: str,
    *,
    keep_hashtags: bool = True,
    stem: bool = True
) -> str:
    if not text:
        return ""

    t = text.lower()
    t = URL_RE.sub(" ", t)
    t = MENTION_RE.sub(" ", t)
    t = EMOJI_RE.sub(" ", t)

    tokens = []
    stemmer = _get_stemmer() if stem else None

    for tok in TOKEN_RE.findall(t):
        if tok in STOPWORDS:
            continue
        if stemmer:
            tok = stemmer.stem(tok)
        if len(tok) >= 3:
            tokens.append(tok)

    return " ".join(tokens)
