"""Split by document `key`, so no document appears in more than one split.

Why: the same document exists at T0, T1, T2, T3. If T0 of doc X is in train and
T2 of doc X is in test, the classifier has effectively seen the test content.
We therefore split on KEYS, then apply that key partition to every level.
"""
import numpy as np
import pandas as pd


def split_keys(keys, seed=42, train=0.7, val=0.15):
    keys = np.array(sorted(set(keys)))
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n_train = int(len(keys) * train)
    n_val = int(len(keys) * val)
    return {
        "train": set(keys[:n_train]),
        "val": set(keys[n_train:n_train + n_val]),
        "test": set(keys[n_train + n_val:]),
    }


def apply_split(df: pd.DataFrame, key_split: dict) -> dict:
    return {name: df[df["key"].isin(ks)].copy() for name, ks in key_split.items()}


def assert_no_leakage(splits: dict) -> None:
    """Raise if any key appears in two splits. Run this before every experiment."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(splits[a]["key"]) & set(splits[b]["key"])
            assert not overlap, f"Leakage: {len(overlap)} keys shared by {a} and {b}"
    print("No key leakage across splits.")