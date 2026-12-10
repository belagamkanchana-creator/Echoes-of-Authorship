# Ship of Theseus audit: headline numbers

Auto-generated from results/*.csv. Check every number before it goes into the paper.

## RQ1: style vs. content decay

- **All, T1**: retention style 0.51, structure 0.51, lexical 0.48, semantic 0.63 -> decays first: **lexical**
- **All, T3**: retention style 0.32, structure 0.37, lexical 0.36, semantic 0.53 -> decays first: **style**
- **ChatGPT, T1**: retention style 0.55, structure 0.45, lexical 0.38, semantic 0.69 -> decays first: **lexical**
- **ChatGPT, T3**: retention style 0.48, structure 0.37, lexical 0.31, semantic 0.64 -> decays first: **lexical**
- **PaLM2, T1**: retention style 0.65, structure 0.58, lexical 0.55, semantic 0.74 -> decays first: **lexical**
- **PaLM2, T3**: retention style 0.56, structure 0.47, lexical 0.43, semantic 0.67 -> decays first: **lexical**
- **Dipper (low), T1**: retention style 0.73, structure 0.64, lexical 0.64, semantic 0.78 -> decays first: **lexical**
- **Dipper (low), T3**: retention style 0.62, structure 0.49, lexical 0.47, semantic 0.68 -> decays first: **lexical**
- **Dipper, T1**: retention style 0.53, structure 0.32, lexical 0.32, semantic 0.57 -> decays first: **lexical**
- **Dipper, T3**: retention style 0.38, structure 0.22, lexical 0.18, semantic 0.43 -> decays first: **lexical**
- **Dipper (high), T1**: retention style -0.14, structure 0.11, lexical 0.03, semantic 0.02 -> decays first: **style**
- **Dipper (high), T3**: retention style -0.53, structure -0.06, lexical -0.02, semantic -0.05 -> decays first: **style**
- **Pegasus (slight), T1**: retention style 0.84, structure 0.89, lexical 0.89, semantic 0.92 -> decays first: **style**
- **Pegasus (slight), T3**: retention style 0.65, structure 0.73, lexical 0.75, semantic 0.81 -> decays first: **style**
- **Pegasus (full), T1**: retention style 0.42, structure 0.56, lexical 0.59, semantic 0.69 -> decays first: **style**
- **Pegasus (full), T3**: retention style 0.11, structure 0.40, lexical 0.43, semantic 0.57 -> decays first: **style**

Most fragile planks at T1 (share replaced, all paraphrasers): pos_SYM 2.53, comma_rate 0.85, sent_len_std 0.61, pos_PUNCT 0.59, word_len_mean 0.59

## RQ2: point of no return

- human_vs_llm | Lexical (char n-gram SVM) | ChatGPT: F1 0.72 -> 0.58 (T1) -> 0.58 (T3); point of no return **T1**; 98% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Lexical (char n-gram SVM) | PaLM2: F1 0.72 -> 0.59 (T1) -> 0.58 (T3); point of no return **T1**; 89% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Lexical (char n-gram SVM) | Dipper (low): F1 0.72 -> 0.65 (T1) -> 0.63 (T3); point of no return **not reached by T3**; 81% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Lexical (char n-gram SVM) | Dipper: F1 0.72 -> 0.60 (T1) -> 0.57 (T3); point of no return **T1**; 82% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Lexical (char n-gram SVM) | Dipper (high): F1 0.72 -> 0.49 (T1) -> 0.51 (T3); point of no return **T1**; 110% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Lexical (char n-gram SVM) | Pegasus (slight): F1 0.72 -> 0.70 (T1) -> 0.68 (T3); point of no return **not reached by T3**; 41% of the loss at T1 (gradual)
- human_vs_llm | Lexical (char n-gram SVM) | Pegasus (full): F1 0.72 -> 0.62 (T1) -> 0.60 (T3); point of no return **T3**; 83% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Stylometric (LR) | ChatGPT: F1 0.54 -> 0.36 (T1) -> 0.35 (T3); point of no return **T1**; 91% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Stylometric (LR) | PaLM2: F1 0.54 -> 0.48 (T1) -> 0.47 (T3); point of no return **T1**; 81% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Stylometric (LR) | Dipper (low): F1 0.54 -> 0.50 (T1) -> 0.49 (T3); point of no return **T1**; 86% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Stylometric (LR) | Dipper: F1 0.54 -> 0.48 (T1) -> 0.46 (T3); point of no return **T1**; 80% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Stylometric (LR) | Dipper (high): F1 0.54 -> 0.35 (T1) -> 0.36 (T3); point of no return **T1**; 108% of the loss at T1 (sharp (mostly at T1))
- human_vs_llm | Stylometric (LR) | Pegasus (slight): F1 0.54 -> 0.53 (T1) -> 0.51 (T3); point of no return **not reached by T3**; 49% of the loss at T1 (gradual)
- human_vs_llm | Stylometric (LR) | Pegasus (full): F1 0.54 -> 0.51 (T1) -> 0.49 (T3); point of no return **T2**; 75% of the loss at T1 (sharp (mostly at T1))
- source | Lexical (char n-gram SVM) | ChatGPT: F1 0.67 -> 0.28 (T1) -> 0.22 (T3); point of no return **T1**; 88% of the loss at T1 (sharp (mostly at T1))
- source | Lexical (char n-gram SVM) | PaLM2: F1 0.67 -> 0.42 (T1) -> 0.35 (T3); point of no return **T2**; 80% of the loss at T1 (sharp (mostly at T1))
- source | Lexical (char n-gram SVM) | Dipper (low): F1 0.67 -> 0.46 (T1) -> 0.39 (T3); point of no return **T2**; 74% of the loss at T1 (sharp (mostly at T1))
- source | Lexical (char n-gram SVM) | Dipper: F1 0.67 -> 0.34 (T1) -> 0.24 (T3); point of no return **T1**; 78% of the loss at T1 (sharp (mostly at T1))
- source | Lexical (char n-gram SVM) | Dipper (high): F1 0.67 -> 0.16 (T1) -> 0.13 (T3); point of no return **T1**; 95% of the loss at T1 (sharp (mostly at T1))
- source | Lexical (char n-gram SVM) | Pegasus (slight): F1 0.67 -> 0.64 (T1) -> 0.59 (T3); point of no return **not reached by T3**; 37% of the loss at T1 (gradual)
- source | Lexical (char n-gram SVM) | Pegasus (full): F1 0.67 -> 0.47 (T1) -> 0.41 (T3); point of no return **T3**; 76% of the loss at T1 (sharp (mostly at T1))
- source | Stylometric (LR) | ChatGPT: F1 0.61 -> 0.30 (T1) -> 0.25 (T3); point of no return **T1**; 88% of the loss at T1 (sharp (mostly at T1))
- source | Stylometric (LR) | PaLM2: F1 0.61 -> 0.38 (T1) -> 0.33 (T3); point of no return **T2**; 81% of the loss at T1 (sharp (mostly at T1))
- source | Stylometric (LR) | Dipper (low): F1 0.61 -> 0.45 (T1) -> 0.37 (T3); point of no return **T3**; 70% of the loss at T1 (sharp (mostly at T1))
- source | Stylometric (LR) | Dipper: F1 0.61 -> 0.31 (T1) -> 0.25 (T3); point of no return **T1**; 85% of the loss at T1 (sharp (mostly at T1))
- source | Stylometric (LR) | Dipper (high): F1 0.61 -> 0.17 (T1) -> 0.15 (T3); point of no return **T1**; 94% of the loss at T1 (sharp (mostly at T1))
- source | Stylometric (LR) | Pegasus (slight): F1 0.61 -> 0.59 (T1) -> 0.55 (T3); point of no return **not reached by T3**; 34% of the loss at T1 (gradual)
- source | Stylometric (LR) | Pegasus (full): F1 0.61 -> 0.48 (T1) -> 0.41 (T3); point of no return **not reached by T3**; 68% of the loss at T1 (sharp (mostly at T1))

## RQ3: paraphraser fingerprints

- Style grain (RF, 28 features) -> family: accuracy 67.4% (chance 25%), macro-F1 0.629
- Lexical grain (char n-gram SVM) -> family: accuracy 83.9% (chance 25%), macro-F1 0.803
- Style grain (RF, 28 features) -> version: accuracy 53.1% (chance 14%), macro-F1 0.512
- Lexical grain (char n-gram SVM) -> version: accuracy 69.6% (chance 14%), macro-F1 0.687
- leave-one-dataset-out (family): mean accuracy 64.5% vs. in-domain 67.4%
- leave-one-dataset-out (version): mean accuracy 48.8% vs. in-domain 53.3%

## Paraphrasing intensity

| version          |   style_ret_T3 |   structure_ret_T3 |   lexical_ret_T3 |   semantic_ret_T3 |   attr_F1_T1 |   attr_F1_T3 | point_of_no_return   |   dist_to_human_T0_T3 |
|:-----------------|---------------:|-------------------:|-----------------:|------------------:|-------------:|-------------:|:---------------------|----------------------:|
| Dipper (low)     |          0.615 |              0.49  |            0.473 |             0.675 |        0.46  |        0.386 | T2                   |                 0.847 |
| Dipper           |          0.375 |              0.218 |            0.176 |             0.429 |        0.337 |        0.24  | T1                   |                 1.477 |
| Dipper (high)    |         -0.532 |             -0.055 |           -0.019 |            -0.049 |        0.159 |        0.132 | T1                   |                 2.471 |
| Pegasus (slight) |          0.651 |              0.734 |            0.75  |             0.81  |        0.643 |        0.589 | not reached by T3    |                 0.763 |
| Pegasus (full)   |          0.107 |              0.403 |            0.435 |             0.573 |        0.471 |        0.406 | T3                   |                 2.007 |
