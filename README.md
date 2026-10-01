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
