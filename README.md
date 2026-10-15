# Echoes of Authorship: Unmasking the Machine in Paraphrased Text

A Ship of Theseus study of iterative LLM paraphrasing: **T0 → T1 → T2 → T3**.

## Team

- Vivida Siddegowda Mallesh [https://github.com/VividaSMallesh]
- Kanchana Mala Belagum ([@belagamkanchana-creator](https://github.com/belagamkanchana-creator))
- Dhanush Murdur Hemath 
- Mansa Vijay Patidar ([@MansaPatidar1](https://github.com/MansaPatidar1))

## Data

All 7 datasets are copied unchanged from [tripto03/Ship_of_theseus_paraphrased_copus](https://github.com/tripto03/Ship_of_theseus_paraphrased_copus), released with Tripto et al., [*A Ship of Theseus: Curious Cases of Paraphrasing in LLM-Generated Texts*](https://aclanthology.org/2024.acl-long.357/) (ACL 2024).

| Folder | Domain |
|---|---|
| `data/xsum/` | News (**primary**) |
| `data/yelp/` | Reviews (**secondary**) |
| `data/eli5/` | Q&A explanations |
| `data/cmv/` | Reddit debates |
| `data/tldr/` | Tech news |
| `data/wp/` | Stories |
| `data/sci_gen/` | Science abstracts |

Each folder has two files:

- `<name>_train.csv`: original texts (T0). Columns: `source, key, text`.
- `<name>_paraphrased.csv`: texts at T0–T3. Columns: `source, key, text, version_name`.

**source:** Human, or one of 6 LLMs (OpenAI, PaLM, LLAMA, Tsinghua, BigScience, Eleuther-AI).

**version_name:** `original` = T0, `chatgpt` = T1, `chatgpt_chatgpt` = T2, `chatgpt_chatgpt_chatgpt` = T3. The same pattern applies to `palm`, `dipper`, `dipper(low)`, `dipper(high)`, `pegasus(full)` and `pegasus(slight)`.
## How to run.
```
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python selftest.py
python run_experiments.py lexical    # BLEU / ROUGE, all documents
python run_experiments.py style      # stylometric features, all documents
python run_experiments.py semantic   # SBERT + BERTScore (sampled)
python run_experiments.py syntax     # POS + dependency depth (sampled)

```
Then run the notebooks in `notebooks/`: 01 data exploration, 02 baseline similarity, 03 stylometry.
The corpus CSVs live in `data/<name>/`; results are written to `experiments/` and `figures/`.


## Where each Project Update 1 requirement lives

| Requirement | Where |
|---|---|
| Corpus ingestion and 3 EDA observations | `notebooks/01_data_exploration.ipynb` (section 10: text shrinks, uneven source coverage, incomplete PaLM chains) |
| Similarity baseline: T0 vs T1, T2, T3 for the 4 paraphrasers, BLEU/ROUGE vs BERTScore | `notebooks/02_baseline_similarity.ipynb` (section 3) and `figures/baseline_table_4_paraphrasers.png` |
| Linguistic delta: style and wording vs meaning | `notebooks/03_stylometry_analysis.ipynb` (section 5) and `figures/decay_curves/rq1_style_vs_content.png` |
| Technical stack and dependency-depth plan | the section below |
| Next steps (Phase II stylometric audit) | the last section below |

## Technical stack
- **Python 3.13**, installed with `pip install -r requirements.txt`, plus the spaCy model: `python -m spacy download en_core_web_sm`.
- **pandas / numpy** for the corpus, **matplotlib** for figures, **Jupyter** notebooks for the analysis.
- **BLEU and ROUGE-1/2/L** (lexical): implemented in `src/similarity/lexical.py`; notebook 02 (section 8) checks them against `rouge-score` and `sacrebleu`.
- **SBERT** (`all-MiniLM-L6-v2`) and **BERTScore** (`distilbert-base-uncased`) for meaning: `src/similarity/semantic.py`.
- **spaCy** (`en_core_web_sm`) for POS tags and dependency parses: `src/features/syntactic.py`.

### Handling the iterative datasets
- Every dataset folder has `<name>_paraphrased.csv`. `version_name` (for example `chatgpt_chatgpt`) is parsed into the paraphraser variant and the round (T0 to T3) in `src/data/load_data.py`.
- A *chain* is one (document, source, paraphraser variant). `src/data/chains.py` keeps only complete chains (T0, T1, T2 and T3 all present), so a drop at T3 never comes from missing documents.
- Train/validation/test splits are made by document `key` (`src/data/split_data.py`), because all sources and rounds share a key. A leakage check runs on every dataset.
- `run_experiments.py` processes one dataset at a time and saves a CSV per dataset, so a long run can be stopped and resumed.
- BLEU, ROUGE and the stylometric features use all documents. SBERT, BERTScore and spaCy use a fixed random sample per dataset (same seed, nested samples) and the first 200 words of each text; the sizes are set in `src/utils/config.py`.
- BERTScore and SBERT are rescaled with a floor, the score between two unrelated original texts, because raw BERTScore stays high even for unrelated text.

### Plan for extracting dependency depths
1. Parse each text with spaCy (`en_core_web_sm`, parser enabled, NER and lemmatizer disabled).
2. The depth of a token is the number of steps from the token to the root of its sentence. The depth of a sentence is its deepest token.
3. Two features per text: `dep_depth_mean` (mean sentence depth) and `dep_depth_token_mean` (mean token depth). POS tag shares (17 universal tags) are extracted in the same pass.
4. Run with `python run_experiments.py syntax`. Results are analysed in notebook 03 (section 4): shift from T0 to T3 per round and per paraphraser.
5. In Phase II these features join the other style features for the attribution and paraphraser-identification classifiers.

## Next steps: Phase II stylometric audit
- **Weeks 7-8:** complete the normalised style feature set (POS distributions, dependency depth, type-token ratio, punctuation, sentence-length variance), run SBERT and BERTScore on larger samples, and finish the style-vs-meaning decay comparison (RQ1).
- **Weeks 9-10:** seven-class source attribution trained on T0 only, with class weights and macro-F1 because the sources are imbalanced, tested on T1 to T3 to find where identity is lost (RQ2).
- **Week 11:** paraphraser identification with a confusion matrix and feature importance (RQ3).
- **Weeks 12-14:** error analysis, a t-SNE trajectory backed by centroid distances, the final paper with limitations, and a decay dashboard if time permits.

