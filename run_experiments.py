"""Run the experiments. Examples (from the repo root):

  python run_experiments.py lexical            # BLEU / ROUGE, all documents
  python run_experiments.py style              # stylometric features, all documents
  python run_experiments.py semantic           # SBERT (+ BERTScore), sampled documents
  python run_experiments.py syntax             # spaCy POS + dependency depth, sampled
  python run_experiments.py all                # everything above, in this order

Options:
  --datasets xsum yelp   only these datasets (default: all 7)
  --force                recompute even if the output file already exists
  --keys 10              use only 10 documents per dataset (quick test)
  --no-bertscore         skip BERTScore (it is the slowest step)
Each dataset is saved to its own CSV as soon as it finishes, so you can stop and resume.
"""
import argparse
import os
import time

import pandas as pd

from src.data.chains import build_pairs, complete_rows, sample_keys
from src.data.load_data import load_paraphrased
from src.utils import config as C


def _skip(path, args):
    if os.path.exists(path) and not args.force:
        print(f"   {path} exists, skipping (use --force to recompute)")
        return True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return False


def _prep(df, n_default, args):
    n = args.keys if args.keys is not None else n_default
    rows, report = complete_rows(df, sample_keys(df, n, C.SEED))
    return rows, report


def run_lexical(df, name, args):
    path = f"{args.out}/baseline_results/lexical_{name}.csv"
    if _skip(path, args):
        return
    from src.similarity.lexical import score_pairs

    rows, report = _prep(df, C.N_KEYS_LEXICAL, args)
    report.to_csv(f"{args.out}/baseline_results/chains_{name}.csv")
    print(report.to_string())
    pairs = build_pairs(rows)
    print(f"   {len(pairs):,} (T0, Tk) pairs")
    res = score_pairs(pairs)
    res.insert(0, "dataset", name)
    res.to_csv(path, index=False)


def run_style(df, name, args):
    path = f"{args.out}/stylometry_results/style_{name}.csv"
    if _skip(path, args):
        return
    from src.features.stylometric import style_table

    rows, _ = _prep(df, C.N_KEYS_STYLE, args)
    res = style_table(rows)
    res.insert(0, "dataset", name)
    res.to_csv(path, index=False)


def run_semantic(df, name, args):
    path = f"{args.out}/baseline_results/semantic_{name}.csv"
    if _skip(path, args):
        return
    from src.similarity import semantic as S

    n = args.keys if args.keys is not None else C.N_KEYS_SEMANTIC
    keys = sample_keys(df, n, C.SEED)
    rows, _ = complete_rows(df, keys)
    pairs = build_pairs(rows)
    print(f"   {len(pairs):,} pairs for SBERT")
    sims, emb, index = S.sbert_similarity(pairs["ref"], pairs["hyp"], C.SBERT_MODEL)
    pairs["sbert_cos"] = sims
    pairs["bertscore_f1"] = float("nan")
    if not args.no_bertscore:
        n_b = min(args.keys if args.keys is not None else C.N_KEYS_BERTSCORE, len(keys))
        mask = pairs["key"].isin(set(keys[:n_b]))
        print(f"   {int(mask.sum()):,} pairs for BERTScore")
        pairs.loc[mask, "bertscore_f1"] = S.bertscore_f1(
            pairs.loc[mask, "ref"], pairs.loc[mask, "hyp"], C.BERTSCORE_MODEL)
    t0_rows = rows[rows["level"] == 0]
    floor = S.random_pair_similarity(emb, index, t0_rows, seed=C.SEED)
    bfloor = float("nan") if args.no_bertscore else S.random_pair_bertscore(
        t0_rows, seed=C.SEED, model_type=C.BERTSCORE_MODEL)
    pd.DataFrame({"dataset": [name], "sbert_floor": [floor], "bertscore_floor": [bfloor]}).to_csv(
        f"{args.out}/baseline_results/floor_sbert_{name}.csv", index=False)
    res = pairs.drop(columns=["ref", "hyp"])
    res.insert(0, "dataset", name)
    res.to_csv(path, index=False)


def run_syntax(df, name, args):
    path = f"{args.out}/stylometry_results/syntax_{name}.csv"
    if _skip(path, args):
        return
    import spacy
    from src.features.syntactic import syntax_table

    nlp = spacy.load(C.SPACY_MODEL, disable=["ner", "lemmatizer"])
    rows, _ = _prep(df, C.N_KEYS_SYNTAX, args)
    print(f"   {len(rows):,} texts to parse")
    res = syntax_table(rows, nlp, C.MAX_WORDS)
    res.insert(0, "dataset", name)
    res.to_csv(path, index=False)


STEPS = {"lexical": run_lexical, "style": run_style, "semantic": run_semantic, "syntax": run_syntax}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=list(STEPS) + ["all"])
    p.add_argument("--datasets", nargs="+", default=C.DATASETS)
    p.add_argument("--data-dir", default=C.DATA_DIR)
    p.add_argument("--out", default=C.RESULTS_DIR)
    p.add_argument("--keys", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-bertscore", action="store_true")
    args = p.parse_args()

    steps = list(STEPS) if args.step == "all" else [args.step]
    for name in args.datasets:
        t = time.time()
        print(f"\n===== {name} =====", flush=True)
        df = load_paraphrased(name, args.data_dir)
        for step in steps:
            print(f" -> {step}", flush=True)
            STEPS[step](df, name, args)
        print(f"   done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
