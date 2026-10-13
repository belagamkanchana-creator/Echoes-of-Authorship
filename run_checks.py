from src.data.load_data import load_paraphrased, summarize, print_chain
from src.data.split_data import split_keys, apply_split, assert_no_leakage

for name in ["xsum", "yelp"]:
    df = load_paraphrased(name)
    print(f"\n===== {name} =====")
    print("rows:", len(df), "| documents:", df["key"].nunique())
    print(summarize(df))
    splits = apply_split(df, split_keys(df["key"]))
    for split_name, part in splits.items():
        print(split_name, "rows:", len(part), "| documents:", part["key"].nunique())
    assert_no_leakage(splits)

# one example chain for the slides
df = load_paraphrased("xsum")
key = df[(df["source"] == "Human") & (df["paraphraser"] == "chatgpt")]["key"].iloc[0]
print("\nExample chain:", key)
print_chain(df, key, "Human", "chatgpt")