"""Run from the repo root:  python run_checks.py
Loads every dataset, prints size tables, builds the key-based split and checks for leakage."""
import pandas as pd
from src.data.load_data import load_paraphrased, summarize, print_chain
from src.data.split_data import split_keys, apply_split, assert_no_leakage
from src.utils.config import DATASETS, DOMAINS

overview = []
for name in DATASETS:
    df = load_paraphrased(name)
    print(f"\n===== {name} ({DOMAINS.get(name, '')}) =====")
    print("rows:", len(df), "| documents:", df["key"].nunique())
    print(summarize(df))
    splits = apply_split(df, split_keys(df["key"]))
    for split_name, part in splits.items():
        print(split_name, "rows:", len(part), "| documents:", part["key"].nunique())
    assert_no_leakage(splits)
    overview.append({
        "dataset": name, "domain": DOMAINS.get(name, ""), "rows": len(df),
        "documents": df["key"].nunique(), "sources": df["source"].nunique(),
        "paraphraser variants": df.loc[df["level"] > 0, "paraphraser"].nunique(),
    })
    if name == DATASETS[0]:
        key = df[(df["source"] == "Human") & (df["paraphraser"] == "chatgpt")]["key"].iloc[0]
        print("\nExample chain:", key)
        print_chain(df, key, "Human", "chatgpt")

print("\n===== OVERVIEW (use for the report's dataset table) =====")
print(pd.DataFrame(overview).to_string(index=False))