"""Syntactic features from spaCy: POS distribution and dependency depth.

  pos_<TAG>            share of tokens with each universal POS tag (17 tags)
  dep_depth_mean       mean over sentences of the deepest token's distance to the root
                       (how nested the sentence skeleton is)
  dep_depth_token_mean mean distance to the root over all tokens

These need a parser, so they run on a fixed random sample of documents
(config.N_KEYS_SYNTAX per dataset) and on the first MAX_WORDS words of each text.
"""
from collections import Counter

import pandas as pd

UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
        "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]
POS_COLS = [f"pos_{p}" for p in UPOS]
SYNTAX_FEATURES = POS_COLS + ["dep_depth_mean", "dep_depth_token_mean"]


def _depth(tok, limit: int = 200) -> int:
    d = 0
    while tok.head.i != tok.i and d < limit:
        tok = tok.head
        d += 1
    return d


def doc_features(doc) -> dict:
    toks = [t for t in doc if not t.is_space]
    n = max(len(toks), 1)
    counts = Counter(t.pos_ for t in toks)
    feats = {f"pos_{p}": counts.get(p, 0) / n for p in UPOS}
    sent_depths, all_depths = [], []
    for sent in doc.sents:
        depths = [_depth(t) for t in sent if not t.is_space]
        if depths:
            sent_depths.append(max(depths))
            all_depths.extend(depths)
    feats["dep_depth_mean"] = sum(sent_depths) / len(sent_depths) if sent_depths else 0.0
    feats["dep_depth_token_mean"] = sum(all_depths) / len(all_depths) if all_depths else 0.0
    return feats


def truncate_words(text: str, max_words: int) -> str:
    return " ".join(str(text).split()[:max_words])


def syntax_table(rows: pd.DataFrame, nlp, max_words: int = 200, batch_size: int = 64,
                 every: int = 2000) -> pd.DataFrame:
    texts = [truncate_words(t, max_words) for t in rows["text"]]
    feats = []
    for i, doc in enumerate(nlp.pipe(texts, batch_size=batch_size)):
        feats.append(doc_features(doc))
        if every and (i + 1) % every == 0:
            print(f"   parsed {i + 1:,} / {len(texts):,} texts", flush=True)
    f = pd.DataFrame(feats, index=rows.index)
    return pd.concat([rows.drop(columns=["text"]), f], axis=1)
