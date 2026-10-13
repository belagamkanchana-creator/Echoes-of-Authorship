"""Load the Ship of Theseus corpus (tripto03/Ship_of_theseus_paraphrased_copus).

Layout (per dataset folder, e.g. data/xsum/):
  <name>_train.csv        -> original texts (T0), columns: source, key, text
  <name>_paraphrased.csv  -> T0-T3,               columns: source, key, text, version_name

version_name encodes paraphraser and depth:
  original -> T0 | chatgpt -> T1 | chatgpt_chatgpt -> T2 | chatgpt_chatgpt_chatgpt -> T3
  (same for palm, dipper, dipper(low), dipper(high), pegasus(full), pegasus(slight))

Terminology:
  source       = who wrote the T0 text (Human or one of 6 LLMs): the 7 attribution classes
  paraphraser  = which model rewrote it (chatgpt, palm, dipper, pegasus...): RQ3 classes
  key          = the document/prompt id. Many sources share one key, so split by key.
"""
import os
import pandas as pd

from src.utils.config import DATA_DIR

BASE_COLS = ["source", "key", "text"]


def parse_version(version_name: str):
    """'chatgpt_chatgpt' -> ('chatgpt', 2); 'original' -> ('original', 0)."""
    v = str(version_name).strip()
    if v == "original":
        return "original", 0
    tokens = v.split("_")
    return tokens[0], len(tokens)


def load_train(name: str, data_dir: str = DATA_DIR) -> pd.DataFrame:
    """Original (T0) texts only."""
    df = pd.read_csv(os.path.join(data_dir, name, f"{name}_train.csv"))
    _check_cols(df, BASE_COLS, name)
    return df.dropna(subset=["text"]).reset_index(drop=True)


def load_paraphrased(name: str, data_dir: str = DATA_DIR) -> pd.DataFrame:
    """All T0-T3 rows with extra columns: paraphraser, level (int 0-3), t ('T0'...)."""
    df = pd.read_csv(os.path.join(data_dir, name, f"{name}_paraphrased.csv"))
    _check_cols(df, BASE_COLS + ["version_name"], name)
    df = df.dropna(subset=["text"]).copy()
    parsed = df["version_name"].map(parse_version)
    df["paraphraser"] = parsed.map(lambda p: p[0])
    df["level"] = parsed.map(lambda p: p[1])
    df["t"] = "T" + df["level"].astype(str)
    return df.reset_index(drop=True)


def check_versions(df: pd.DataFrame) -> pd.DataFrame:
    """Sanity check: confirm every version_name parsed to the paraphraser/level you expect."""
    return (df.groupby(["version_name", "paraphraser", "level"]).size()
              .rename("rows").reset_index().sort_values(["paraphraser", "level"]))


def get_chain(df: pd.DataFrame, key: str, source: str, paraphraser: str) -> pd.DataFrame:
    """One document's T0 -> T3 chain for one source and one paraphraser."""
    sub = df[(df["key"] == key) & (df["source"] == source)]
    sub = sub[(sub["paraphraser"] == paraphraser) | (sub["level"] == 0)]
    return sub.sort_values("level")


def print_chain(df, key, source, paraphraser, width=300):
    for _, r in get_chain(df, key, source, paraphraser).iterrows():
        print(f"[{r['t']}] ({r['version_name']}) {r['text'][:width]}\n")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Dataset table for the report: rows per paraphraser x level."""
    return df.groupby(["paraphraser", "t"]).size().unstack(fill_value=0)


def _check_cols(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}; found {list(df.columns)}")


if __name__ == "__main__":
    df = load_paraphrased("xsum")
    print(check_versions(df))
    print(summarize(df))
    print("sources:", sorted(df["source"].unique()))
    print("documents (keys):", df["key"].nunique())