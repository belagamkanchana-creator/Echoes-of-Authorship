## Echoes of Authorship: Unmasking the Machine in Paraphrased Text

What happens to a writer's identity when AI paraphrases their text again and again?

This project applies the Ship of Theseus paradox to text. If every "plank" of a document (its words, punctuation, sentence rhythm and structure) is gradually replaced by an AI paraphraser, is it still the same text, and who is its author?

We measure how fast an author's stylistic DNA is replaced while the meaning (the "hull") is kept, across three rounds of paraphrasing (T0 → T1 → T2 → T3).

Data

The Ship of Theseus paraphrased corpus (Tripto et al., ACL 2024):

7 datasets: xsum, tldr, sci_gen, cmv, wp, eli5, yelp
7 original sources: Human and 6 LLMs
7 paraphraser versions, each applied 3 times: ChatGPT, PaLM2, Dipper (low / default / high), Pegasus (slight / full)
419,953 texts analysed in total

The corpus is not stored in this repo. The notebook downloads it automatically from https://github.com/tripto03/Ship_of_theseus_paraphrased_copus.

Research questions and findings
Question	Finding
## RQ1. Style vs. content decay: which planks are replaced first?	Style goes first. 

After 3 passes, style keeps 0.20 of the original, while meaning keeps 0.69. Comma rate, sentence-length variation, punctuation and word length are replaced first. The sentence skeleton (syntax) changes as much as the words.

## RQ2. The point of no return: when is the original author lost?	

At the first paraphrase (T1). Authorship attribution drops sharply, with 68–95% of the loss happening at T1.

## RQ3. Paraphraser fingerprints: can we tell which AI did the rewriting?	

Yes. The model family is identified 84% of the time (chance: 25%), and 67% from style features alone. The fingerprint grows stronger with every pass.

Our conclusion: paraphrasing keeps the author's ideas but replaces their voice with the machine's. Authorship splits: the human remains the author of the content, and the AI becomes the author of the form.

All results are on one retention scale: 1 = identical to the original, 0 = as different as an unrelated text.

## Repository contents
## File / folder	           
### ship_of_theseus_audit (1).ipynb	                       

The full pipeline: data loading, 28 stylometric features, similarity metrics (BLEU, ROUGE, SBERT, BERTScore),                                                        and the RQ1, RQ2 and RQ3 analyses, with outputs.

### results/	                                             

All result tables (CSV) and FINDINGS.md with the headline numbers

### figures/	                                             

All charts: decay curves, feature fragility, identity trajectory (PCA, t-SNE), attribution and fingerprint                                                           plots.

### Decay_Dashboard.py	                                   

Interactive Streamlit dashboard

## How to run
### The notebook
Open the notebook in Google Colab and set Runtime → Change runtime type → T4 GPU.
Click Runtime → Run all.

The first full run takes several hours (spaCy parsing of ~420k texts). Progress is cached, so later runs are much faster. For a quick test, set KEYS_PER_DATASET = 60 in the Settings cell.

## The Decay Dashboard
bash
pip install streamlit plotly spacy pandas numpy
python -m spacy download en_core_web_sm
git clone --depth 1 https://github.com/tripto03/Ship_of_theseus_paraphrased_copus.git
streamlit run Decay_Dashboard.py --server.fileWatcherType none

### Style-Drift (live): 
pick any document and compare its original (T0) with its paraphrases side by side, with changed words highlighted, a style-drift chart and the document's own decay curve.
### Other tabs: 
the corpus-wide results for RQ1, RQ2 and RQ3, read from results/ and figures/.

### Team

- Vivida Siddegowda Mallesh [https://github.com/VividaSMallesh]
- Kanchana Mala Belagum ([@belagamkanchana-creator](https://github.com/belagamkanchana-creator))
- Dhanush Murdur Hemath 
- Mansa Vijay Patidar ([@MansaPatidar1](https://github.com/MansaPatidar1))
