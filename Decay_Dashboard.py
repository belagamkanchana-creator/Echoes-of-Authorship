"""Ship of Theseus: the "Decay" Dashboard.

One self-contained Streamlit app (no project package needed).

    pip install streamlit plotly spacy pandas numpy
    python -m spacy download en_core_web_sm
    streamlit run decay_dashboard.py

Put this file next to:
    Ship_of_theseus_paraphrased_copus/   the corpus (git clone)            -> live Style-Drift page
    results/  figures/                   the notebook's output folders     -> result pages
Paths can also be changed in the sidebar.

Pages
    1. Style-Drift (live): pick any document and compare its T0 with T1/T2/T3 of any paraphraser:
       highlighted word changes, the 28-feature style profile, skeleton vs. skin, and the
       document's own decay curve. Everything is computed live with spaCy.
    2-6. RQ1 / planks / RQ2 / RQ3 / trajectory, read from the notebook's results/ and figures/.
"""
from __future__ import annotations

import difflib
import glob
import html
import math
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Ship of Theseus: Decay Dashboard", page_icon="⛵", layout="wide")

# ============================================================================ constants
DATASETS = ["xsum", "tldr", "sci_gen", "cmv", "wp", "eli5", "yelp"]
PARAPHRASERS = ["chatgpt", "palm", "dipper(low)", "dipper", "dipper(high)", "pegasus(slight)", "pegasus(full)"]
PARA_LABEL = {"chatgpt": "ChatGPT", "palm": "PaLM2", "dipper(low)": "Dipper (low)", "dipper": "Dipper",
              "dipper(high)": "Dipper (high)", "pegasus(slight)": "Pegasus (slight)", "pegasus(full)": "Pegasus (full)"}
PALETTE = {"ChatGPT": "#c9822e", "PaLM2": "#5b8c5a", "Dipper (low)": "#e39a9a", "Dipper": "#c0504d",
           "Dipper (high)": "#6e1414", "Pegasus (slight)": "#8fb3d9", "Pegasus (full)": "#1f4e79"}
LABEL_ORDER = list(PALETTE)
LABELS = ["All"] + LABEL_ORDER
FAMILY_COLOR = {"style": "#c0504d", "structure": "#8e44ad", "lexical": "#7f7f7f", "semantic": "#1f4e79"}
METRIC_INFO = {
    "style_vector": ("style", "Style vector (28 features)"), "pos_cosine": ("style", "POS distribution"),
    "skeleton_dep": ("structure", "Dependency-label sequence"), "skeleton_pos": ("structure", "POS sequence"),
    "skin_rougeL": ("lexical", "Word sequence (structure sample)"), "bleu": ("lexical", "BLEU"),
    "rouge1": ("lexical", "ROUGE-1"), "rouge2": ("lexical", "ROUGE-2"), "rougeL": ("lexical", "ROUGE-L"),
    "sbert_cos": ("semantic", "SBERT cosine"), "bertscore_f1": ("semantic", "BERTScore F1"),
    "entity_recall": ("semantic", "Entity recall"),
}
UPOS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
        "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"]
POS_COLS = [f"pos_{t}" for t in UPOS]
STYLE_COLS = ["dep_depth_mean", "dep_depth_max", "sent_len_mean", "sent_len_std",
              "ttr", "mattr", "word_len_mean", "stop_ratio", "comma_rate", "excl_q_rate", "ent_rate"]
FEATURES = POS_COLS + STYLE_COLS
FEATURE_NAME = {
    "dep_depth_mean": "Parse depth (mean)", "dep_depth_max": "Parse depth (max)", "sent_len_mean": "Sentence length",
    "sent_len_std": "Sentence-length variation", "ttr": "Type-token ratio", "mattr": "Moving-average TTR",
    "word_len_mean": "Word length", "stop_ratio": "Stop-word share", "comma_rate": "Comma rate",
    "excl_q_rate": "! and ? rate", "ent_rate": "Named-entity rate",
    **{f"pos_{t}": f"POS {t}" for t in UPOS},
}
KEY_FEATURES = ["comma_rate", "sent_len_std", "pos_PUNCT", "word_len_mean", "dep_depth_max", "sent_len_mean",
                "stop_ratio", "pos_PRON", "pos_NOUN", "ttr", "pos_PROPN", "ent_rate"]
TS = ["T0", "T1", "T2", "T3"]
COMPARE_COLOR = {0: "#3a3a3a", 1: "#9DB8D3", 2: "#5F87AF", 3: "#1F4E79"}

# ============================================================================ sidebar paths
st.sidebar.header("Data folders")
CORPUS_DIR = st.sidebar.text_input("Corpus CSV folder", "Ship_of_theseus_paraphrased_copus/paraphrased_datasets")
RESULTS_DIR = st.sidebar.text_input("Results folder", "results")
FIG_DIR = st.sidebar.text_input("Figures folder", "figures")


# ============================================================================ text metrics
TOKEN = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu(cand, ref, max_n=4):
    if not cand or not ref:
        return 0.0
    log_p = 0.0
    for n in range(1, max_n + 1):
        c, r = ngrams(cand, n), ngrams(ref, n)
        total = max(sum(c.values()), 1)
        match = sum(min(v, r[g]) for g, v in c.items())
        log_p += math.log((match if match > 0 else 0.1) / total) / max_n
    bp = 1.0 if len(cand) > len(ref) else math.exp(1 - len(ref) / len(cand))
    return bp * math.exp(log_p)


def lcs_len(a, b):
    if not a or not b:
        return 0
    masks = {}
    for i, x in enumerate(a):
        masks[x] = masks.get(x, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for y in b:
        u = v & masks.get(y, 0)
        v = ((v + u) | (v - u)) & full
    return len(a) - bin(v).count("1")


def lcs_f1(cand, ref):
    lcs = lcs_len(ref, cand)
    if lcs == 0:
        return 0.0
    p, r = lcs / len(cand), lcs / len(ref)
    return 2 * p * r / (p + r)


# ============================================================================ spaCy profile
@st.cache_resource(show_spinner="Loading spaCy ...")
def get_nlp():
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    nlp.max_length = 2_000_000
    return nlp


def tree_depths(sent):
    depth = {}
    for tok in sent:
        chain, cur = [], tok
        while cur.i not in depth and cur.head.i != cur.i:
            chain.append(cur)
            cur = cur.head
        base = depth.get(cur.i, 0)
        depth.setdefault(cur.i, base)
        for k, node in enumerate(reversed(chain), start=1):
            depth[node.i] = base + k
    return [depth[t.i] for t in sent]


def mattr(words, window=50):
    if not words:
        return np.nan
    if len(words) <= window:
        return len(set(words)) / len(words)
    counts = Counter(words[:window])
    ratios = [len(counts)]
    for i in range(window, len(words)):
        out = words[i - window]
        counts[out] -= 1
        if counts[out] == 0:
            del counts[out]
        counts[words[i]] += 1
        ratios.append(len(counts))
    return float(np.mean(ratios) / window)


@st.cache_data(show_spinner=False, max_entries=500)
def analyse(text: str) -> dict:
    """28-feature profile plus entity set and word / dependency / POS sequences of one text."""
    doc = get_nlp()(text)
    toks = [t for t in doc if not t.is_space]
    n = len(toks)
    f = dict.fromkeys(FEATURES, np.nan)
    if n:
        pc = Counter(t.pos_ for t in toks)
        for tag in UPOS:
            f[f"pos_{tag}"] = pc.get(tag, 0) / n
        depths, lens = [], []
        for sent in doc.sents:
            ws = [t for t in sent if not (t.is_space or t.is_punct)]
            if ws:
                depths.append(max(tree_depths(sent)))
                lens.append(len(ws))
        if depths:
            f.update(dep_depth_mean=float(np.mean(depths)), dep_depth_max=float(np.max(depths)),
                     sent_len_mean=float(np.mean(lens)), sent_len_std=float(np.std(lens)))
        words = [t.text.lower() for t in toks if t.is_alpha]
        if words:
            f.update(ttr=len(set(words)) / len(words), mattr=mattr(words),
                     word_len_mean=float(np.mean([len(w) for w in words])))
        f["stop_ratio"] = sum(t.is_stop for t in toks) / n
        f["comma_rate"] = sum(t.text == "," for t in toks) / n
        f["excl_q_rate"] = sum(t.text in ("!", "?") for t in toks) / n
        f["ent_rate"] = len(doc.ents) / n
    content = [t for t in doc if not (t.is_space or t.is_punct)]
    return {"features": f,
            "ents": sorted({e.text.lower().strip() for e in doc.ents if e.text.strip()}),
            "seq_words": [t.text.lower() for t in content],
            "seq_dep": [t.dep_ for t in content],
            "seq_pos": [t.pos_ for t in content]}


@st.cache_resource(show_spinner="Loading SBERT ...")
def get_sbert():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception:
        return None


def sbert_cos(a: str, b: str):
    model = get_sbert()
    if model is None:
        return np.nan
    e = model.encode([a, b], normalize_embeddings=True)
    return float((e[0] * e[1]).sum())


# ============================================================================ corpus
VERSION_TOKEN = re.compile(r"[a-z0-9]+(?:\([a-z0-9]+\))?")


def parse_version(v: str):
    v = str(v).strip().lower()
    if v in ("original", "orignal"):
        return "original", 0
    toks = VERSION_TOKEN.findall(v)
    if "_".join(toks) != v or len(set(toks)) != 1:
        return None, None
    return toks[0], len(toks)


def dataset_file(name: str):
    for path in sorted(glob.glob(os.path.join(CORPUS_DIR, "*.csv"))):
        stem = os.path.basename(path).lower().replace("_", "")
        names = sorted(DATASETS, key=len, reverse=True)
        hit = next((d for d in names if d.replace("_", "") in stem), None)
        if hit == name:
            return path
    return None


@st.cache_data(show_spinner="Reading dataset ...")
def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"version_name": "version"}).dropna(subset=["text"])
    parsed = {v: parse_version(v) for v in df["version"].astype(str).unique()}
    df["paraphraser"] = df["version"].astype(str).map(lambda v: parsed[v][0])
    df["t"] = df["version"].astype(str).map(lambda v: parsed[v][1])
    df["key"] = df["key"].astype(str)
    df["text"] = df["text"].astype(str).str.strip()
    return df.dropna(subset=["paraphraser"])


def word_diff_html(a: str, b: str):
    """HTML for T0 (removed words marked) and Tn (added words marked)."""
    wa, wb = a.split(), b.split()
    sm = difflib.SequenceMatcher(a=[w.lower() for w in wa], b=[w.lower() for w in wb], autojunk=False)
    left, right, kept = [], [], 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        seg_a = html.escape(" ".join(wa[i1:i2]))
        seg_b = html.escape(" ".join(wb[j1:j2]))
        if op == "equal":
            kept += i2 - i1
            left.append(seg_a)
            right.append(seg_b)
        else:
            if seg_a:
                left.append(f'<span style="background:#F6D5C3;color:#7A2E0E;text-decoration:line-through;">{seg_a}</span>')
            if seg_b:
                right.append(f'<span style="background:#CFE0F1;color:#14365A;">{seg_b}</span>')
    return " ".join(left), " ".join(right), kept / max(len(wa), 1)


def text_box(inner: str):
    return (f'<div style="border:1px solid #d9d9d9;border-radius:8px;padding:14px 16px;height:340px;'
            f'overflow-y:auto;line-height:1.6;font-size:15px;">{inner}</div>')


def page_style_drift():
    st.subheader("Style-Drift: compare one document’s T0 with its paraphrases")
    if not os.path.isdir(CORPUS_DIR):
        st.warning(f"Corpus folder not found: `{CORPUS_DIR}`. Clone the corpus next to this file or fix the path "
                   "in the sidebar: `git clone --depth 1 https://github.com/tripto03/Ship_of_theseus_paraphrased_copus.git`")
        return
    c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1])
    ds = c1.selectbox("Dataset", DATASETS)
    path = dataset_file(ds)
    if path is None:
        st.warning(f"No CSV for {ds} in `{CORPUS_DIR}`.")
        return
    df = load_dataset(path)
    sources = sorted(df["source"].unique(), key=lambda s: (s != "Human", s))
    src = c2.selectbox("Original author (source)", sources)
    para = c3.selectbox("Paraphraser", PARAPHRASERS, format_func=PARA_LABEL.get)
    tn = c4.radio("Compare T0 with", [3, 2, 1], horizontal=True, format_func=lambda x: f"T{x}")

    sub = df[(df["source"] == src) & ((df["t"] == 0) | (df["paraphraser"] == para))]
    complete = sub.groupby("key")["t"].nunique()
    keys = sorted(complete[complete == 4].index)
    if not keys:
        st.info("No document has T0 to T3 for this choice.")
        return
    state_key = f"doc_{ds}_{src}_{para}"
    if st.button("Random document"):
        st.session_state[state_key] = str(np.random.default_rng().choice(keys))
    default = st.session_state.get(state_key, keys[0])
    key = st.selectbox(f"Document ({len(keys):,} with a complete T0→T3 chain)", keys,
                       index=keys.index(default) if default in keys else 0)
    rows = sub[sub["key"] == key].drop_duplicates("t").set_index("t")["text"].to_dict()
    texts = [rows[t] for t in range(4)]

    with st.spinner("Analysing with spaCy ..."):
        prof = [analyse(t) for t in texts]

    # -------------------------------------------------- side-by-side texts
    left, right, kept = word_diff_html(texts[0], texts[tn])
    a, b = st.columns(2)
    a.markdown(f"**T0: original by {html.escape(src)}**", unsafe_allow_html=True)
    a.markdown(text_box(left), unsafe_allow_html=True)
    b.markdown(f"**T{tn}: after {tn} pass{'es' if tn > 1 else ''} of {PARA_LABEL[para]}**", unsafe_allow_html=True)
    b.markdown(text_box(right), unsafe_allow_html=True)
    st.markdown('<span style="background:#F6D5C3;color:#7A2E0E;text-decoration:line-through;padding:0 4px;">removed from T0</span>'
                '&nbsp;&nbsp;<span style="background:#CFE0F1;color:#14365A;padding:0 4px;">new in the paraphrase</span>'
                f'&nbsp;&nbsp;·&nbsp;&nbsp;{kept:.0%} of the original words survive in place', unsafe_allow_html=True)

    # -------------------------------------------------- headline numbers
    p0, pn = prof[0], prof[tn]
    ents0 = set(p0["ents"])
    ent_rec = len(ents0 & set(pn["ents"])) / len(ents0) if ents0 else np.nan
    m = st.columns(6)
    m[0].metric("BLEU (wording)", f"{bleu(tokenize(texts[tn]), tokenize(texts[0])):.2f}")
    m[1].metric("ROUGE-L (word order)", f"{lcs_f1(pn['seq_words'], p0['seq_words']):.2f}")
    m[2].metric("Dependency order", f"{lcs_f1(pn['seq_dep'], p0['seq_dep']):.2f}")
    m[3].metric("POS order", f"{lcs_f1(pn['seq_pos'], p0['seq_pos']):.2f}")
    m[4].metric("Entity recall (meaning)", "n/a" if np.isnan(ent_rec) else f"{ent_rec:.2f}")
    sb = sbert_cos(texts[0], texts[tn])
    m[5].metric("SBERT cosine (meaning)", "n/a" if np.isnan(sb) else f"{sb:.2f}",
                help="Needs: pip install sentence-transformers")
    st.caption("Raw similarities to this document’s own T0 (1 = identical). The corpus-wide charts on the other pages "
               "use retention, which also subtracts the similarity of unrelated texts.")

    # -------------------------------------------------- style drift chart
    st.markdown("#### Style drift: the 28-feature profile, T0 = 100")
    feats = pd.DataFrame([p["features"] for p in prof], index=TS).T
    show_all = st.toggle("Show all 28 features", value=False)
    chosen = FEATURES if show_all else KEY_FEATURES
    base = feats.loc[chosen, "T0"]
    ok = base.abs() > 1e-9
    idx = (feats.loc[chosen][ok].div(base[ok], axis=0) * 100).round(1)
    idx.index = [FEATURE_NAME[i] for i in idx.index]
    order = (idx[f"T{tn}"] - 100).abs().sort_values().index
    fig = go.Figure()
    for t in [0] + [x for x in (1, 2, 3) if x <= tn]:
        fig.add_trace(go.Bar(y=list(order), x=idx.loc[order, f"T{t}"], orientation="h", name=f"T{t}",
                             marker_color=COMPARE_COLOR[t]))
    fig.add_vline(x=100, line_dash="dot")
    fig.update_layout(barmode="group", height=max(420, 34 * len(order)), xaxis_title="Value as % of T0",
                      legend=dict(orientation="h", y=1.04), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)
    skipped = [FEATURE_NAME[f] for f in base[~ok].index]
    if skipped:
        st.caption("Not shown (zero at T0): " + ", ".join(skipped))

    # -------------------------------------------------- the document's own decay curve
    st.markdown("#### This document’s decay curve, T0 → T3")
    curves = {"Wording · BLEU": [], "Skin · word order": [], "Skeleton · dependency order": [],
              "Skeleton · POS order": [], "Meaning · entity recall": []}
    for t in range(4):
        curves["Wording · BLEU"].append(bleu(tokenize(texts[t]), tokenize(texts[0])))
        curves["Skin · word order"].append(lcs_f1(prof[t]["seq_words"], p0["seq_words"]))
        curves["Skeleton · dependency order"].append(lcs_f1(prof[t]["seq_dep"], p0["seq_dep"]))
        curves["Skeleton · POS order"].append(lcs_f1(prof[t]["seq_pos"], p0["seq_pos"]))
        e = set(prof[t]["ents"])
        curves["Meaning · entity recall"].append(len(ents0 & e) / len(ents0) if ents0 else np.nan)
    colors = {"Wording · BLEU": "#7f7f7f", "Skin · word order": "#b0b0b0", "Skeleton · dependency order": "#8e44ad",
              "Skeleton · POS order": "#c39bd3", "Meaning · entity recall": "#1f4e79"}
    fig = go.Figure()
    for name, ys in curves.items():
        fig.add_trace(go.Scatter(x=TS, y=ys, mode="lines+markers", name=name, line=dict(color=colors[name], width=3)))
    fig.update_layout(height=380, yaxis=dict(range=[0, 1.05], title="Similarity to own T0"),
                      legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("All texts and feature values"):
        for t in range(1, 4):
            st.markdown(f"**T{t}**: {html.escape(texts[t])}", unsafe_allow_html=True)
        st.dataframe(feats.rename(index=FEATURE_NAME).round(4), use_container_width=True)


# ============================================================================ result pages
@st.cache_data
def load(name: str):
    p = os.path.join(RESULTS_DIR, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def figure(name: str, caption: str = ""):
    p = os.path.join(FIG_DIR, name)
    if os.path.exists(p):
        st.image(p, caption=caption, use_container_width=True)


def missing():
    st.info(f"No results found in `{RESULTS_DIR}`. Copy the notebook’s results/ and figures/ folders next to this file.")


def page_rq1():
    long = load("rq1_retention_long.csv")
    if long is None:
        return missing()
    c1, c2, c3 = st.columns([1, 1, 2])
    datasets = ["All"] + sorted(d for d in long["dataset"].unique() if d != "All")
    ds = c1.selectbox("Dataset ", datasets)
    labels = c2.multiselect("Paraphraser", [l for l in LABELS if l in set(long["label"])], default=["All"])
    opts = [m for m in METRIC_INFO if m in set(long["metric"])]
    metrics = c3.multiselect("Metrics", opts, default=opts, format_func=lambda m: f"{METRIC_INFO[m][0]}: {METRIC_INFO[m][1]}")
    d = long[(long["scope"] == ("pooled" if ds == "All" else "dataset")) & (long["dataset"] == ds)
             & long["label"].isin(labels) & long["metric"].isin(metrics)]
    fig = go.Figure()
    for (label, m), g in d.groupby(["label", "metric"]):
        g = g.sort_values("t")
        fam = METRIC_INFO[m][0]
        fig.add_trace(go.Scatter(x=g["t"], y=g["mean"], mode="lines+markers", name=f"{label} · {METRIC_INFO[m][1]}",
                                 line=dict(color=FAMILY_COLOR[fam], dash="dash" if fam == "lexical" else "solid",
                                           width=3 if label == "All" else 1.5),
                                 error_y=dict(type="data", symmetric=False, array=g["hi"] - g["mean"],
                                              arrayminus=g["mean"] - g["lo"], thickness=1)))
    fig.add_hline(y=0, line_dash="dot", annotation_text="unrelated text")
    fig.update_layout(height=520, xaxis=dict(tickvals=[0, 1, 2, 3], ticktext=TS),
                      yaxis_title="Retention (1 = own T0, 0 = unrelated text)")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Colour = family:** red = style, purple = structure, grey dashed = wording, blue = meaning.")
    for name, title in [("rq1_verdict.csv", "Which family decays first?"),
                        ("rq1_decay_rates.csv", "Decay constants, half-lives and T1 share of the loss")]:
        t = load(name)
        if t is not None:
            st.subheader(title)
            st.dataframe(t, use_container_width=True, hide_index=True)
    figure("rq1_skeleton_vs_skin.png", "Skeleton (dependency / POS order) vs. skin (words)")


def page_planks():
    frag = load("rq1_feature_fragility.csv")
    if frag is None:
        return missing()
    c1, c2 = st.columns(2)
    t = c1.radio("Iteration", sorted(frag["t"].unique()), horizontal=True, format_func=lambda x: f"T{x}")
    label = c2.selectbox("Paraphraser ", [l for l in LABELS if l in set(frag["label"])])
    g = frag[(frag["t"] == t) & (frag["label"] == label)].sort_values("replaced_share")
    fig = px.bar(g, x="replaced_share", y="feature", orientation="h", height=750,
                 labels={"replaced_share": "share replaced (1 = like an unrelated document)", "feature": ""})
    fig.add_vline(x=1, line_dash="dot")
    st.plotly_chart(fig, use_container_width=True)
    heat = frag[frag["t"] == t].pivot_table(index="feature", columns="label", values="replaced_share")
    heat = heat[[l for l in LABELS if l in heat.columns]].sort_values("All" if "All" in heat else heat.columns[0])
    st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="Reds", height=750,
                              title=f"Feature replacement at T{t}, every paraphraser"), use_container_width=True)


def page_rq2():
    attr = load("rq2_attribution.csv")
    if attr is None:
        return missing()
    c1, c2 = st.columns(2)
    task = c1.radio("Task", sorted(attr["task"].unique()), horizontal=True,
                    format_func=lambda x: "7-way source" if x == "source" else "Human vs. LLM")
    model = c2.radio("Model", sorted(attr["model"].unique()), horizontal=True)
    g = attr[(attr["task"] == task) & (attr["model"] == model)]
    base = g[g["t"] == 0].iloc[0]
    fig = go.Figure()
    for label in LABEL_ORDER:
        s = g[g["paraphraser"] == label].sort_values("t")
        if len(s):
            fig.add_trace(go.Scatter(x=[0] + s["t"].tolist(), y=[base["macro_f1"]] + s["macro_f1"].tolist(),
                                     mode="lines+markers", name=label, line=dict(color=PALETTE[label])))
    ch = base["chance_f1"]
    fig.add_hline(y=ch, line_dash="dash", annotation_text="chance")
    fig.add_hline(y=ch + (base["macro_f1"] - ch) / 2, line_dash="dot", annotation_text="point-of-no-return threshold")
    fig.update_layout(height=500, yaxis_title="Macro-F1", xaxis=dict(tickvals=[0, 1, 2, 3], ticktext=TS))
    st.plotly_chart(fig, use_container_width=True)
    ponr = load("rq2_point_of_no_return.csv")
    if ponr is not None:
        st.dataframe(ponr[(ponr["task"] == task) & (ponr["model"] == model)], use_container_width=True, hide_index=True)
    figure("rq2_laundering.png", "Laundering: human-written texts still recognised as human")


def page_rq3():
    fp = load("rq3_fingerprints.csv")
    if fp is None:
        return missing()
    st.dataframe(fp, use_container_width=True, hide_index=True)
    prof = load("rq3_paraphraser_profiles.csv")
    if prof is not None:
        prof = prof.set_index(prof.columns[0])
        feat = st.selectbox("Profile feature", list(prof.columns))
        st.plotly_chart(px.bar(prof.reset_index(), x=prof.index.name, y=feat, color=prof.index.name,
                               color_discrete_map=PALETTE, height=380), use_container_width=True)
    figure("rq3_confusion.png", "Confusion matrices: style grain vs. lexical grain")
    figure("rq3_fingerprint_details.png")


def page_trajectory():
    pts = load("trajectory_tsne_points.csv")
    if pts is None:
        return missing()
    label = st.selectbox("Paraphraser  ", [l for l in LABEL_ORDER if l in set(pts["label"])])
    sel = pts[(pts["t"] == 0) | (pts["label"] == label)].copy()
    sel["point"] = [("LLM T0" if g == "LLM" else "Human T0") if t == 0 else f"{label} T{t}"
                    for g, t in zip(sel["group"], sel["t"])]
    cmap = {"LLM T0": "#bbbbbb", "Human T0": "#222222", **{f"{label} T{t}": PALETTE[label] for t in (1, 2, 3)}}
    fig = px.scatter(sel, x="x", y="y", color="point", color_discrete_map=cmap, hover_data=["dataset", "key"],
                     height=650, opacity=0.75)
    cen = sel[sel["group"] == "Human"].groupby("t")[["x", "y"]].mean()
    fig.add_trace(go.Scatter(x=cen["x"], y=cen["y"], mode="lines+markers+text", text=[f"T{t}" for t in cen.index],
                             textposition="top center", name="centroid path", line=dict(color="black", width=4)))
    st.plotly_chart(fig, use_container_width=True)
    t = load("trajectory_metrics.csv")
    if t is not None:
        st.dataframe(t, use_container_width=True, hide_index=True)
    figure("trajectory_pca.png", "PCA trajectory per paraphraser")


# ============================================================================ layout
st.title("⛵ Ship of Theseus: the Linguistic Decay Dashboard")
st.caption("How fast is a human author’s stylistic DNA replaced while the meaning (the hull) is kept? "
           "7 datasets × 7 paraphraser versions × T1–T3.")
tabs = st.tabs(["Style-Drift (live)", "RQ1 · Style vs. content", "RQ1 · Planks", "RQ2 · Point of no return",
                "RQ3 · Fingerprints", "Identity trajectory"])
pages = [page_style_drift, page_rq1, page_planks, page_rq2, page_rq3, page_trajectory]
for tab, page in zip(tabs, pages):
    with tab:
        page()
