"""Build complete T0 -> T3 chains and (reference, hypothesis) pairs.

A CHAIN is one (key, source, paraphraser): the author's original text (T0) plus the
paraphrase after 1, 2 and 3 rounds. Some paraphrases are missing in the corpus
(e.g. PaLM in sci_gen at T3), so we keep only COMPLETE chains. Otherwise a drop in
similarity at T3 could just reflect a different set of documents.
"""
import numpy as np
import pandas as pd

CHAIN = ["key", "source", "paraphraser"]
COLS = ["key", "source", "paraphraser", "level", "text"]


def sample_keys(df: pd.DataFrame, n=None, seed: int = 42) -> list:
    """Random documents, in a fixed order. sample_keys(df, 20) is a prefix of sample_keys(df, 60)."""
    keys = np.array(sorted(df["key"].unique()))
    np.random.default_rng(seed).shuffle(keys)
    return list(keys if n is None else keys[:n])


def complete_rows(df: pd.DataFrame, keys=None):
    """Keep T0 rows and paraphrase rows that belong to complete chains.

    Returns (rows, report). `rows` has columns key, source, paraphraser, level, text;
    T0 rows have paraphraser == 'original'. `report` counts chains per paraphraser.
    """
    sub = df[COLS] if keys is None else df.loc[df["key"].isin(set(keys)), COLS]
    t0 = sub[sub["level"] == 0].drop_duplicates(["key", "source"])
    para = sub[sub["level"] > 0].drop_duplicates(CHAIN + ["level"])

    n_levels = para.groupby(CHAIN)["level"].transform("nunique")
    total = para.drop_duplicates(CHAIN).groupby("paraphraser").size()

    para = para[n_levels == 3]
    para = para.merge(t0[["key", "source"]], on=["key", "source"], how="inner")  # needs a T0
    t0 = t0.merge(para[["key", "source"]].drop_duplicates(), on=["key", "source"], how="inner")

    complete = para.drop_duplicates(CHAIN).groupby("paraphraser").size()
    report = pd.DataFrame({"chains_total": total, "chains_complete": complete}).fillna(0).astype(int)
    report["pct_complete"] = (100 * report["chains_complete"] / report["chains_total"]).round(1)
    rows = pd.concat([t0, para], ignore_index=True)
    return rows, report


def build_pairs(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (chain, level 1-3): reference = T0 text, hypothesis = paraphrase."""
    t0 = rows.loc[rows["level"] == 0, ["key", "source", "text"]].rename(columns={"text": "ref"})
    para = rows[rows["level"] > 0].rename(columns={"text": "hyp"})
    pairs = para.merge(t0, on=["key", "source"], how="inner")
    return pairs[["key", "source", "paraphraser", "level", "ref", "hyp"]].reset_index(drop=True)
