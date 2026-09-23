# Experiments

Save outputs (CSV/JSON metrics, model configs) in the matching folder:

- `baseline_results/`: BLEU, ROUGE, BERTScore, SBERT similarity
- `stylometry_results/`: stylistic feature decay (RQ1)
- `attribution_results/`: AA accuracy per iteration (RQ2) and paraphraser ID (RQ3)

Name files `<dataset>_<experiment>_<date>.csv`, for example `xsum_aa_decay_2026-10-01.csv`.
