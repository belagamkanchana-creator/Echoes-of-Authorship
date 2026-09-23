"""Write per-iteration files (T0–T3) for a dataset into data/processed/.

Usage:
    python -m src.data.split_data --dataset xsum [--all-chains]
"""

import argparse

from src.data.load_data import complete_chains_only, load_paraphrased
from src.utils.config import DATASETS, PROCESSED_DIR

FOLDERS = {0: "t0_human", 1: "t1_paraphrased", 2: "t2_paraphrased", 3: "t3_paraphrased"}


def split(dataset: str, complete_only: bool = True) -> None:
    df = load_paraphrased(dataset)
    if complete_only:
        df = complete_chains_only(df)
    for iteration, folder in FOLDERS.items():
        out = PROCESSED_DIR / folder / f"{dataset}_t{iteration}.csv"
        part = df[df["iteration"] == iteration]
        part.to_csv(out, index=False)
        print(f"{out.relative_to(PROCESSED_DIR.parent.parent)}: {len(part)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--all-chains", action="store_true",
                        help="Keep texts with missing versions (default: complete chains only)")
    args = parser.parse_args()
    split(args.dataset, complete_only=not args.all_chains)
