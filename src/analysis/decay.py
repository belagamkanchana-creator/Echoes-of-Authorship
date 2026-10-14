"""Turn raw results into decay curves (RQ1).

Two kinds of change are put on one scale so style and content can be compared:

  Retention = (similarity - floor) / (1 - floor)
     similarity : how close the paraphrase is to T0 (1 = identical to T0)
     floor      : similarity between two UNRELATED original texts (0 retention)
  So retention 1 = nothing lost, 0 = as different from T0 as an unrelated text.

  content similarity : SBERT cosine (meaning)
  style similarity   : cosine of z-scored stylometric vectors (writing style)
"""
import glob
import os

import numpy as np
import pandas as pd

ID = ["dataset", "key", "source", "paraphraser", "level"]


def load_results(folder: str, prefix: str, datasets=None) -> pd.DataFrame:
    """Concatenate <folder>/<prefix>_<dataset>.csv for every dataset that exists."""
    frames = []
    for path in sorted(glob.glob(os.path.join(folder, f"{prefix}_*.csv"))):
        name = os.path.basename(path)[len(prefix) + 1:-4]
        if datasets is not None and name not in datasets:
            continue
        df = pd.read_csv(path)
        if "dataset" not in df.columns:
            df.insert(0, "dataset", name)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def with_t0(df: pd.DataFrame, metrics) -> pd.DataFrame:
    """Add level-0 rows where every similarity metric equals 1 (T0 vs itself)."""
    base = df[["dataset", "paraphraser"]].drop_duplicates().assign(level=0)
    for m in metrics:
        base[m] = 1.0
    return pd.concat([base, df], ignore_index=True)


# ------------------------------------------------------------------ style (RQ1)
def style_distance(style: pd.DataFrame, feats) -> pd.DataFrame:
    """|feature(Tk) - feature(T0)| in units of the T0 standard deviation of that dataset."""
    t0 = style[style["level"] == 0].drop(columns=["paraphraser", "level"])
    para = style[style["level"] > 0]
    m = para.merge(t0, on=["dataset", "key", "source"], suffixes=("", "_t0"))
    sd = t0.groupby("dataset")[list(feats)].std().replace(0, np.nan)
    for f in feats:
        m[f] = (m[f] - m[f + "_t0"]).abs() / m["dataset"].map(sd[f])
    return m[ID + list(feats)]


def _zscore(style: pd.DataFrame, feats) -> pd.DataFrame:
    t0 = style[style["level"] == 0]
    mu = t0.groupby("dataset")[list(feats)].mean()
    sd = t0.groupby("dataset")[list(feats)].std().replace(0, np.nan)
    z = (style[list(feats)].to_numpy() - mu.loc[style["dataset"]].to_numpy()) / sd.loc[style["dataset"]].to_numpy()
    out = style[ID].copy()
    out[list(feats)] = np.nan_to_num(z)
    return out


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.where(den > 0, np.sum(a * b, axis=1) / np.where(den > 0, den, 1), 0.0)


def style_similarity(style: pd.DataFrame, feats) -> pd.DataFrame:
    """Cosine similarity between the z-scored style vector of T0 and of each paraphrase."""
    feats = list(feats)
    z = _zscore(style, feats)
    t0 = z[z["level"] == 0].drop(columns=["paraphraser", "level"])
    para = z[z["level"] > 0]
    m = para.merge(t0, on=["dataset", "key", "source"], suffixes=("", "_t0"))
    m["style_cos"] = _cos(m[feats].to_numpy(), m[[f + "_t0" for f in feats]].to_numpy())
    return m[ID + ["style_cos"]]


def style_floor(style: pd.DataFrame, feats, n: int = 5000, seed: int = 42) -> pd.Series:
    """Per dataset: mean style cosine between two original texts of different documents."""
    feats = list(feats)
    z = _zscore(style, feats)
    t0 = z[z["level"] == 0]
    rng = np.random.default_rng(seed)
    out = {}
    for ds, g in t0.groupby("dataset"):
        X, keys = g[feats].to_numpy(), g["key"].to_numpy()
        i, j = rng.integers(0, len(g), n), rng.integers(0, len(g), n)
        ok = keys[i] != keys[j]
        out[ds] = float(np.mean(_cos(X[i[ok]], X[j[ok]])))
    return pd.Series(out, name="style_floor")


# ------------------------------------------------------------------- retention
def retention(sim: pd.Series, floor: pd.Series) -> pd.Series:
    return (sim - floor) / (1 - floor)
