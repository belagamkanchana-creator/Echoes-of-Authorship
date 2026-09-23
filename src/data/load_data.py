"""Load the Ship of Theseus datasets and parse paraphrase iterations."""

from pathlib import Path

import pandas as pd

from src.utils.config import DATASETS, RAW_DIR, VERSIONS_PER_CHAIN


def _check(dataset: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {DATASETS}.")


def parse_version(version_name: str) -> tuple[str, int]:
    """'dipper(low)_dipper(low)' -> ('dipper(low)', 2); 'original' -> ('original', 0)."""
    if version_name == "original":
        return "original", 0
    steps = version_name.split("_")
    return steps[0], len(steps)


def load_train(dataset: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Original (T0) texts used to train authorship classifiers."""
    _check(dataset)
    return pd.read_csv(raw_dir / dataset / f"{dataset}_train.csv")


def load_paraphrased(dataset: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Test texts at T0–T3, with added `paraphraser` and `iteration` columns."""
    _check(dataset)
    df = pd.read_csv(raw_dir / dataset / f"{dataset}_paraphrased.csv")
    parsed = df["version_name"].map(parse_version)
    df["paraphraser"] = parsed.str[0]
    df["iteration"] = parsed.str[1]
    return df


def complete_chains_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only (source, key) texts that have all 22 versions (T0 + 7 paraphrasers x 3)."""
    counts = df.groupby(["source", "key"])["version_name"].transform("nunique")
    return df[counts == VERSIONS_PER_CHAIN].reset_index(drop=True)
