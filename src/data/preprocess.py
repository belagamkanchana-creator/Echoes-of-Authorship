"""Clean text: normalise whitespace and drop texts that are too short for stylometry."""

import re

import pandas as pd

MIN_WORDS = 50


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def preprocess(df: pd.DataFrame, min_words: int = MIN_WORDS) -> pd.DataFrame:
    """Clean `text` and drop rows with fewer than `min_words` words."""
    df = df.copy()
    df["text"] = df["text"].map(clean_text)
    return df[df["text"].str.split().str.len() >= min_words].reset_index(drop=True)
