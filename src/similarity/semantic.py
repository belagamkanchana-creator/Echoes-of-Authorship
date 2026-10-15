"""Semantic similarity between T0 and a paraphrase: SBERT cosine and BERTScore.

Both measure MEANING, not word overlap. They need torch (installed with
sentence-transformers / bert-score) and download a small model the first time.
Texts are cut to their first ~200 words (SBERT truncates at 256 word pieces anyway).
"""
import numpy as np
import pandas as pd


def _truncate(text: str, max_words: int) -> str:
    return " ".join(str(text).split()[:max_words])


def sbert_similarity(refs, hyps, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 64,
                     max_words: int = 200):
    """Cosine similarity of SBERT embeddings for each (ref, hyp) pair.
    Returns (similarities, embeddings, text_to_row) so callers can reuse the embeddings."""
    from sentence_transformers import SentenceTransformer

    refs = [_truncate(t, max_words) for t in refs]
    hyps = [_truncate(t, max_words) for t in hyps]
    texts = list(pd.unique(pd.Series(refs + hyps)))
    index = {t: i for i, t in enumerate(texts)}
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True)
    r = emb[[index[t] for t in refs]]
    h = emb[[index[t] for t in hyps]]
    return np.sum(r * h, axis=1), emb, index


def random_pair_similarity(emb, index, t0_rows: pd.DataFrame, n: int = 3000, seed: int = 42,
                           max_words: int = 200) -> float:
    """Mean SBERT cosine between two ORIGINAL texts from different documents.
    This is the 'unrelated text' floor used to normalise similarity curves."""
    rng = np.random.default_rng(seed)
    texts = np.array([_truncate(t, max_words) for t in t0_rows["text"]])
    keys = t0_rows["key"].to_numpy()
    i = rng.integers(0, len(texts), n)
    j = rng.integers(0, len(texts), n)
    ok = keys[i] != keys[j]
    a = emb[[index[t] for t in texts[i[ok]]]]
    b = emb[[index[t] for t in texts[j[ok]]]]
    return float(np.mean(np.sum(a * b, axis=1)))


def bertscore_f1(refs, hyps, model_type: str = "distilbert-base-uncased", num_layers: int = 5,
                 batch_size: int = 32, max_words: int = 200) -> np.ndarray:
    from bert_score import score

    c = [_truncate(t, max_words) for t in hyps]
    r = [_truncate(t, max_words) for t in refs]
    _, _, f1 = score(c, r, model_type=model_type, num_layers=num_layers,
                     batch_size=batch_size, verbose=True)
    return f1.numpy()


def random_pair_bertscore(t0_rows: pd.DataFrame, n: int = 200, seed: int = 42,
                          model_type: str = "distilbert-base-uncased", num_layers: int = 5,
                          batch_size: int = 32, max_words: int = 200) -> float:
    """Mean BERTScore F1 between two ORIGINAL texts from different documents.
    Raw BERTScore stays high even for unrelated texts, so this floor is used to
    rescale it (retention = (F1 - floor) / (1 - floor))."""
    rng = np.random.default_rng(seed)
    texts = t0_rows["text"].to_numpy()
    keys = t0_rows["key"].to_numpy()
    i = rng.integers(0, len(texts), n)
    j = rng.integers(0, len(texts), n)
    ok = keys[i] != keys[j]
    f1 = bertscore_f1(list(texts[i[ok]]), list(texts[j[ok]]), model_type, num_layers, batch_size, max_words)
    return float(np.mean(f1))
