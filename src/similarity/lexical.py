"""BLEU and ROUGE between the original (T0) and a paraphrase (T1-T3). Pure Python.

Both are LEXICAL (word overlap) metrics. BLEU is NOT a semantic metric: two texts
with the same meaning but different words score low. That is the point of using
them as a baseline next to BERTScore / SBERT.

  bleu    sentence BLEU-4, brevity penalty, add-one smoothing for n >= 2 (NLTK method 2)
  rouge1  unigram F1      rouge2  bigram F1      rougeL  longest-common-subsequence F1
All scores are in [0, 1]; identical texts score 1.
"""
import math
import re
from collections import Counter

import pandas as pd

_WORD = re.compile(r"\w+")


def tokens(text: str) -> list:
    return _WORD.findall(str(text).lower())


def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def bleu(ref: list, hyp: list, max_n: int = 4) -> float:
    if not hyp or not ref:
        return 0.0
    log_p = 0.0
    for n in range(1, max_n + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        match = sum(min(c, r[g]) for g, c in h.items())
        total = max(len(hyp) - n + 1, 0)
        if n == 1:
            if match == 0:
                return 0.0
            p = match / total
        else:
            p = (match + 1) / (total + 1)
        log_p += math.log(p) / max_n
    bp = 1.0 if len(hyp) > len(ref) else math.exp(1 - len(ref) / len(hyp))
    return bp * math.exp(log_p)


def _f1(match, n_ref, n_hyp):
    if match == 0 or n_ref == 0 or n_hyp == 0:
        return 0.0
    p, r = match / n_hyp, match / n_ref
    return 2 * p * r / (p + r)


def rouge_n(ref: list, hyp: list, n: int) -> float:
    r, h = _ngrams(ref, n), _ngrams(hyp, n)
    match = sum(min(c, r[g]) for g, c in h.items())
    return _f1(match, sum(r.values()), sum(h.values()))


def lcs_len(a: list, b: list) -> int:
    """Longest common subsequence length with a bit-parallel algorithm (Hyyro, 2004).
    Much faster than the textbook DP for long texts."""
    if not a or not b:
        return 0
    pos = {}
    for i, t in enumerate(a):
        pos[t] = pos.get(t, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for t in b:
        u = v & pos.get(t, 0)
        v = ((v + u) | (v - u)) & full
    return len(a) - bin(v).count("1")


def rouge_l(ref: list, hyp: list) -> float:
    return _f1(lcs_len(ref, hyp), len(ref), len(hyp))


def score_pair(ref_text: str, hyp_text: str) -> dict:
    ref, hyp = tokens(ref_text), tokens(hyp_text)
    return {"bleu": bleu(ref, hyp), "rouge1": rouge_n(ref, hyp, 1),
            "rouge2": rouge_n(ref, hyp, 2), "rougeL": rouge_l(ref, hyp)}


def score_pairs(pairs: pd.DataFrame, every: int = 20000) -> pd.DataFrame:
    """pairs needs columns ref, hyp. Returns the same rows (without texts) plus the 4 scores."""
    out = []
    for i, (r, h) in enumerate(zip(pairs["ref"], pairs["hyp"])):
        out.append(score_pair(r, h))
        if every and (i + 1) % every == 0:
            print(f"   scored {i + 1:,} / {len(pairs):,} pairs", flush=True)
    scores = pd.DataFrame(out, index=pairs.index)
    return pd.concat([pairs.drop(columns=["ref", "hyp"]), scores], axis=1)
