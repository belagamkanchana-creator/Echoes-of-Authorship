# Echoes of Authorship: Unmasking the Machine in Paraphrased Text

*A Ship of Theseus study in computational forensics.*

> "If you replace every plank of this ship, is it still the same ship?"
> For us, the planks are the writer's own words and style.

Each round of AI paraphrasing replaces more of a writer's original words, sentence structure and style, while the meaning survives. We track what is lost across iterative paraphrasing **T0 → T1 → T2 → T3**, when it is lost, and whether we can tell which model did the rewriting.

## Team

| Name | GitHub |
|---|---|
| Vivida Siddegowda Mallesh | _TBD_ |
| Kanchana Mala Belagum | [@belagamkanchana-creator](https://github.com/belagamkanchana-creator) |
| Dhanush Murdur Hemath | _TBD_ |
| Mansa Vijay Patidar | [@MansaPatidar1](https://github.com/MansaPatidar1) |

## Research questions

1. **RQ1: Style vs. content decay.** Which "planks" are replaced first? Compare the decay rate of stylistic features (POS-tag frequencies, dependency depth) against semantic content (SBERT embeddings, BERTScore) across T1, T2 and T3.
2. **RQ2: The point of no return.** At what iteration does a text lose its original identity? Does authorship attribution (AA) performance drop sharply at T1 or gradually across the chain?
3. **RQ3: Paraphraser fingerprints.** Do different paraphrasers (for example ChatGPT and Dipper) leave distinct "wood grains"? Can we identify which model replaced the planks?

## Data

All 7 datasets come from the **Ship of Theseus paraphrased corpus** ([tripto03/Ship_of_theseus_paraphrased_copus](https://github.com/tripto03/Ship_of_theseus_paraphrased_copus)), released with Tripto et al., *A Ship of Theseus: Curious Cases of Paraphrasing in LLM-Generated Texts* (ACL 2024).

- **Primary dataset:** `xsum` (news: factual, structured text)
- **Secondary dataset:** `yelp` (reviews: opinion-based text)
- **Other datasets included:** `eli5`, `cmv`, `tldr`, `wp`, `sci_gen`

| Dataset | Domain | Complete T0→T3 chains |
|---|---|---|
| xsum | News | 93.1% |
| yelp | Reviews | 97.3% |
| eli5 | Q&A explanations | 97.0% |
| tldr | Tech news | 95.5% |
| cmv | Reddit debates | 91.6% |
| wp | Stories | 69.4% |
| sci_gen | Science abstracts | 58.4% |

**Authors (7):** Human plus 6 LLMs (ChatGPT, PaLM2, LLaMA-65B, GLM-130B, BLOOM-7B1, GPT-NeoX-20B).
**Paraphrasers (7 settings):** ChatGPT, PaLM2, Dipper (low, moderate, high) and Pegasus (full, slight), each applied 3 times.

See [data/raw/README.md](data/raw/README.md) for file formats and [data/metadata/](data/metadata/) for label maps and per-dataset counts.

## Repository structure

```
data/          raw datasets, processed T0–T3 splits, metadata
notebooks/     exploration and experiment notebooks (01–05)
src/           data loading, features, similarity, attribution, visualization
experiments/   saved results
figures/       decay curves, t-SNE/UMAP plots, attribution charts
streamlit_app/ optional demo app
paper/         ACL-format LaTeX paper
docs/          proposal, weekly progress, final checklist
```

## Getting started

```bash
git clone https://github.com/belagamkanchana-creator/Echoes-of-Authorship.git
cd Echoes-of-Authorship
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Split a dataset into T0/T1/T2/T3 files under data/processed/
python -m src.data.split_data --dataset xsum
```

```python
from src.data.load_data import load_paraphrased, complete_chains_only

df = complete_chains_only(load_paraphrased("xsum"))
df[df.iteration == 3].head()
```

## Timeline

| Weeks | Phase |
|---|---|
| 3–4 | Literature review and dataset selection |
| 5–7 | Paraphrasing pipeline and baseline experiments |
| 8–11 | Advanced experiments and results analysis |
| 12–14 | Final analysis, report and presentation |

## Citation

```bibtex
@inproceedings{tripto-etal-2024-ship,
  title     = {A Ship of Theseus: Curious Cases of Paraphrasing in {LLM}-Generated Texts},
  author    = {Tripto, Nafis Irtiza and Venkatraman, Saranya and Macko, Dominik and Moro, Robert and Srba, Ivan and Uchendu, Adaku and Le, Thai and Lee, Dongwon},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics},
  year      = {2024},
  url       = {https://aclanthology.org/2024.acl-long.357/}
}
```
