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