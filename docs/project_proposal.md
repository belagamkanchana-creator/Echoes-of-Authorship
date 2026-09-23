# Project Proposal: Echoes of Authorship: Unmasking the Machine in Paraphrased Text

**Team:** Vivida Siddegowda Mallesh, Kanchana Mala Belagum, Dhanush Murdur Hemath, Mansa Vijay Patidar

## Problem

LLMs can repeatedly paraphrase and transform text while preserving much of its meaning. Each round replaces more of the writer's original words, sentence structure and style, while the meaning survives. After several rounds, the text says the same thing but no longer sounds like its author. If every "plank" of a text has been replaced by a machine, does it still belong to the person who wrote it?

## Motivation

AI paraphrasing changes the words, keeps the meaning, and still slips past plagiarism checkers, AI detectors and forensic tools. Detection tools depend on finding author traces; if paraphrasing erases them, these tools can be fooled.

> "Beyond yes-or-no detection: we're asking what's lost, when it's lost, and who's still responsible for the loss."

## Research questions

1. **Style vs. content decay:** which "planks" break first, style or meaning? (T1–T3)
2. **The point of no return:** does authorship attribution collapse sharply at T1, or fade gradually?
3. **Paraphraser fingerprints:** can we identify which AI (ChatGPT, Dipper, etc.) did the rewriting?

## Datasets

Ship of Theseus paraphrased corpus: 7 datasets, 4 paraphrasers, 6 LLM sources plus human, iterative paraphrasing T0 → T1 → T2 → T3.

- **News articles (XSum):** factual and structured text
- **Reviews (Yelp):** opinion-based text

We analyse lexical, semantic, structural and authorship-related features.

## Milestone

Develop and evaluate an end-to-end framework to measure how lexical, semantic, structural and authorship-related features change across iterative LLM paraphrasing stages (T0 → T1 → T2 → T3).

## Timeline

| Weeks | Phase |
|---|---|
| 3–4 | Literature review and dataset selection |
| 5–7 | Paraphrasing pipeline and baseline experiments |
| 8–11 | Advanced experiments and results analysis |
| 12–14 | Final analysis, report and presentation |
