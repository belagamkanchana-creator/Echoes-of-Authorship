"""Quick correctness checks. Run:  python selftest.py   (takes a few seconds, no data needed)"""
import random
import types

import numpy as np
import pandas as pd

from src.analysis.decay import retention, style_distance, style_floor, style_similarity
from src.data.chains import build_pairs, complete_rows, sample_keys
from src.features.stylometric import STYLE_FEATURES, style_features
from src.features.syntactic import doc_features
from src.similarity.lexical import bleu, lcs_len, rouge_l, rouge_n, tokens


def lcs_dp(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]


def test_lexical():
    random.seed(1)
    for _ in range(300):
        a = [random.choice("abcde") for _ in range(random.randint(0, 40))]
        b = [random.choice("abcde") for _ in range(random.randint(0, 40))]
        assert lcs_len(a, b) == lcs_dp(a, b), (a, b)
    ref, hyp = tokens("The cat sat on the mat"), tokens("The cat is on the mat")
    assert abs(rouge_n(ref, hyp, 1) - 5 / 6) < 1e-9
    assert abs(rouge_n(ref, hyp, 2) - 3 / 5) < 1e-9
    assert abs(rouge_l(ref, hyp) - 5 / 6) < 1e-9
    same = tokens("a b c d e f g")
    assert abs(bleu(same, same) - 1) < 1e-9
    assert bleu(tokens("a b c d"), tokens("x y z w")) == 0.0
    assert bleu(ref, hyp) < 1
    print("lexical metrics OK")


def test_style():
    f = style_features("Hello world. This is a test, really.")
    assert f["n_words"] == 7 and f["sent_len_mean"] == 3.5 and f["sent_len_var"] == 2.25
    assert abs(f["comma_rate"] - 100 / 7) < 1e-9
    assert set(f) == set(STYLE_FEATURES)
    assert all(v == 0 for v in style_features("").values())
    print("stylometric features OK")


def test_depth():
    class Tok:
        def __init__(self, i, pos):
            self.i, self.pos_, self.is_space, self.head = i, pos, False, None

    # "She ate red apples": ate=root; She->ate, apples->ate, red->apples
    t = [Tok(0, "PRON"), Tok(1, "VERB"), Tok(2, "ADJ"), Tok(3, "NOUN")]
    t[0].head, t[1].head, t[2].head, t[3].head = t[1], t[1], t[3], t[1]

    class Doc(list):
        sents = [t]

    f = doc_features(Doc(t))
    assert f["dep_depth_mean"] == 2 and abs(f["dep_depth_token_mean"] - 1.0) < 1e-9
    assert abs(f["pos_NOUN"] - 0.25) < 1e-9
    print("dependency depth / POS OK")


def test_chains():
    rows = []
    for k in ["k1", "k2"]:
        rows.append((k, "Human", "original", 0, f"orig {k}"))
        for p in ["chatgpt", "palm"]:
            for lvl in (1, 2, 3):
                if (k, p, lvl) == ("k2", "palm", 3):   # one missing paraphrase
                    continue
                rows.append((k, "Human", p, lvl, f"{p} {lvl} {k}"))
    rows.append(("k1", "Human", "chatgpt", 1, "duplicate row"))
    df = pd.DataFrame(rows, columns=["key", "source", "paraphraser", "level", "text"])
    out, rep = complete_rows(df)
    assert rep.loc["palm", "chains_complete"] == 1 and rep.loc["palm", "chains_total"] == 2
    assert rep.loc["chatgpt", "chains_complete"] == 2
    pairs = build_pairs(out)
    assert len(pairs) == 3 * 3 and not ((pairs.paraphraser == "palm") & (pairs.key == "k2")).any()
    assert sample_keys(df, 1) == sample_keys(df, 2)[:1]
    print("complete-chain filter OK")


def test_decay():
    rng = np.random.default_rng(0)
    recs = []
    for k in range(40):
        base = rng.normal(size=len(STYLE_FEATURES))
        recs.append(["d", f"k{k}", "Human", "original", 0] + list(base))
        for lvl in (1, 2, 3):   # style drifts further each round
            recs.append(["d", f"k{k}", "Human", "p", lvl] + list(base + rng.normal(scale=0.4 * lvl, size=len(base))))
    style = pd.DataFrame(recs, columns=["dataset", "key", "source", "paraphraser", "level"] + STYLE_FEATURES)
    sim = style_similarity(style, STYLE_FEATURES).groupby("level")["style_cos"].mean()
    assert sim[1] > sim[2] > sim[3]
    dist = style_distance(style, STYLE_FEATURES).groupby("level")[STYLE_FEATURES[0]].mean()
    assert dist[1] < dist[3]
    floor = style_floor(style, STYLE_FEATURES)["d"]
    assert abs(floor) < 0.3
    assert abs(retention(pd.Series([1.0]), pd.Series([0.2])).iloc[0] - 1) < 1e-9
    print("decay analysis OK")


if __name__ == "__main__":
    test_lexical()
    test_style()
    test_depth()
    test_chains()
    test_decay()
    print("\nALL CHECKS PASSED")
