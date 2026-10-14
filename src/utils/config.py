"""Central place for paths and constants."""

DATA_DIR = "data"  # repo layout: data/<name>/<name>_train.csv and <name>_paraphrased.csv

# All 7 datasets of the Ship of Theseus corpus (professor: use all, not only two)
DATASETS = ["xsum", "yelp", "eli5", "cmv", "tldr", "wp", "sci_gen"]

DOMAINS = {
    "xsum": "News",
    "yelp": "Reviews",
    "eli5": "Q&A explanations",
    "cmv": "Reddit debates",
    "tldr": "Tech news",
    "wp": "Stories",
    "sci_gen": "Science abstracts",
}

SEED = 42

# ---- where results are saved --------------------------------------------------
RESULTS_DIR = "experiments"
BASELINE_DIR = f"{RESULTS_DIR}/baseline_results"
STYLE_DIR = f"{RESULTS_DIR}/stylometry_results"
FIG_DIR = "figures"

# ---- how many documents (keys) each step uses per dataset ----------------------
# None = every document. The cheap steps (BLEU/ROUGE, stylometric features) use all
# data; the neural / parser steps use a fixed random sample (same seed, nested, so the
# BERTScore sample is a subset of the SBERT sample).
N_KEYS_LEXICAL = None     # BLEU, ROUGE
N_KEYS_STYLE = None       # sentence length, TTR, punctuation, ...
N_KEYS_SEMANTIC = 60      # SBERT cosine
N_KEYS_BERTSCORE = 20     # BERTScore (slowest)
N_KEYS_SYNTAX = 60        # spaCy POS + dependency depth

MAX_WORDS = 200           # texts are cut to their first 200 words for BERTScore and spaCy
SBERT_MODEL = "all-MiniLM-L6-v2"
BERTSCORE_MODEL = "distilbert-base-uncased"
SPACY_MODEL = "en_core_web_sm"
