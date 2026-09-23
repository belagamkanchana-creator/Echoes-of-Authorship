# Raw data

Copied unchanged from [tripto03/Ship_of_theseus_paraphrased_copus](https://github.com/tripto03/Ship_of_theseus_paraphrased_copus) (Tripto et al., ACL 2024).

Each folder has two files:

| File | Columns | Contents |
|---|---|---|
| `<name>_train.csv` | `source, key, text` | Original texts only (T0), for training |
| `<name>_paraphrased.csv` | `source, key, text, version_name` | Test texts at T0–T3 |

- **source:** `Human`, `OpenAI`, `PaLM`, `LLAMA`, `Tsinghua`, `BigScience`, `Eleuther-AI`
- **key:** origin article, for example `xsum-100`. LLM texts were generated from the first 30 tokens of that human text.
- **version_name:** `original` (T0), `chatgpt` (T1), `chatgpt_chatgpt` (T2), `chatgpt_chatgpt_chatgpt` (T3). The same pattern applies to `palm`, `dipper`, `dipper(low)`, `dipper(high)`, `pegasus(full)` and `pegasus(slight)`.

| Folder | Domain |
|---|---|
| `xsum/` | News (primary) |
| `yelp/` | Reviews (secondary) |
| `eli5/` | Q&A explanations |
| `cmv/` | Reddit debates |
| `tldr/` | Tech news |
| `wp/` | Writing prompts / stories |
| `sci_gen/` | Scientific abstracts |
