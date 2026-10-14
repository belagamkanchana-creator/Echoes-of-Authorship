"""Cheap stylometric features (no parser needed), computed on the full text.

Why these: they capture HOW something is written, not WHAT it says.
  n_words          length
  avg_word_len     word length (vocabulary sophistication)
  ttr              type-token ratio = unique words / words (lexical diversity)
  sent_len_mean    mean words per sentence
  sent_len_var     variance of words per sentence (rhythm: mix of short and long sentences)
  comma_rate       commas per 100 words
  punct_rate       punctuation marks per 100 words
  capital_rate     share of words starting with a capital letter (names, sentence starts)

Caveat: sentences are split on . ! ? followed by whitespace. Some paraphrases have glued
text such as "past,but", which slightly distorts sentence and word counts.
"""
import re

import numpy as np
import pandas as pd

STYLE_FEATURES = ["n_words", "avg_word_len", "ttr", "sent_len_mean", "sent_len_var",
                  "comma_rate", "punct_rate", "capital_rate"]

_WORD = re.compile(r"[A-Za-z0-9']+")
_SENT = re.compile(r"(?<=[.!?])\s+")
_PUNCT = re.compile(r"[.,;:!?\"()\-]")


def style_features(text: str) -> dict:
    text = str(text)
    words = _WORD.findall(text)
    n = len(words)
    if n == 0:
        return {f: 0.0 for f in STYLE_FEATURES}
    lower = [w.lower() for w in words]
    sent_lens = [len(_WORD.findall(s)) for s in _SENT.split(text.strip()) if s.strip()]
    sent_lens = [x for x in sent_lens if x > 0] or [n]
    return {
        "n_words": float(n),
        "avg_word_len": sum(len(w) for w in words) / n,
        "ttr": len(set(lower)) / n,
        "sent_len_mean": float(np.mean(sent_lens)),
        "sent_len_var": float(np.var(sent_lens)),
        "comma_rate": 100 * text.count(",") / n,
        "punct_rate": 100 * len(_PUNCT.findall(text)) / n,
        "capital_rate": sum(w[0].isupper() for w in words) / n,
    }


def style_table(rows: pd.DataFrame, every: int = 50000) -> pd.DataFrame:
    """rows: key, source, paraphraser, level, text  ->  same keys + the 8 style features."""
    feats = []
    for i, t in enumerate(rows["text"]):
        feats.append(style_features(t))
        if every and (i + 1) % every == 0:
            print(f"   features for {i + 1:,} / {len(rows):,} texts", flush=True)
    f = pd.DataFrame(feats, index=rows.index)
    return pd.concat([rows.drop(columns=["text"]), f], axis=1)
