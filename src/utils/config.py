"""Project-wide paths and constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
EXPERIMENTS_DIR = ROOT / "experiments"
FIGURES_DIR = ROOT / "figures"

DATASETS = ["xsum", "yelp", "eli5", "cmv", "tldr", "wp", "sci_gen"]
PRIMARY_DATASET = "xsum"
SECONDARY_DATASET = "yelp"

AUTHORS = ["Human", "OpenAI", "PaLM", "LLAMA", "Tsinghua", "BigScience", "Eleuther-AI"]
PARAPHRASERS = [
    "chatgpt", "palm", "dipper", "dipper(low)", "dipper(high)",
    "pegasus(full)", "pegasus(slight)",
]
ITERATIONS = [0, 1, 2, 3]  # T0 (original) -> T3

# T0 + 7 paraphrasers x 3 iterations
VERSIONS_PER_CHAIN = 1 + len(PARAPHRASERS) * 3

SEED = 42
