# Evaluation data and licenses

## Bundled (in this directory)

Every bundled file was written for llmscan and is released under the repository's license,
Apache-2.0. Nothing here is copied from an existing benchmark. The texts are produced by the two
authoring scripts, which are the source of truth:

| File | Rows | Content | Written in | License |
|---|---|---|---|---|
| `lm_en.jsonl` | 30 | short English expository passages | `_author_lm.py` | Apache-2.0 |
| `code_lm.jsonl` | 12 | short Python functions | `_author_lm.py` | Apache-2.0 |
| `multilingual_lm.jsonl` | 66 | everyday sentences in 11 languages | `_author_lm.py` | Apache-2.0 |
| `multilingual_mc.jsonl` | 36 | word-translation multiple choice | `_author_lm.py` | Apache-2.0 |
| `gen_prompts.jsonl` | 24 | open prompts for continuation | `_author_lm.py` | Apache-2.0 |
| `facts.jsonl` | 60 | common-knowledge multiple choice, each with paraphrases | `_author_qa.py` | Apache-2.0 |
| `reasoning.jsonl` | 48 | small logic, ordering and common-sense multiple choice | `_author_qa.py` | Apache-2.0 |
| `math.jsonl` | 72 | arithmetic and word problems, generated from a fixed seed | `_author_qa.py` | Apache-2.0 |
| `coding.jsonl` | 24 | Python function stubs with assert tests | `_author_qa.py` | Apache-2.0 |
| `instruct.jsonl` | 32 | instructions with mechanical checks | `_author_qa.py` | Apache-2.0 |

These sets are small and were written by the toolkit's authors, so they measure *change between
versions of a model*, not standing on a public leaderboard. The non-English sentences were written
without review by native speakers.

## Downloaded on demand (never bundled)

The `standard` and `full` tiers fetch rows through the Hugging Face dataset viewer and store them
in the cache (`$LLMSCAN_CACHE/eval` or `~/.cache/llmscan/eval`). The license of each is recorded
in `data.REMOTE` and copied into every result under `data[].license`.

| Key | Dataset | Split | License |
|---|---|---|---|
| `wikitext2` | Salesforce/wikitext (wikitext-2-raw-v1) | test | CC BY-SA 3.0 / GFDL |
| `arc_easy` | allenai/ai2_arc (ARC-Easy) | test | CC BY-SA 4.0 |
| `mmlu` | cais/mmlu (all) | test | MIT |
| `gsm8k` | openai/gsm8k (main) | test | MIT |
| `humaneval` | openai/openai_humaneval | test | MIT |
| `belebele_*` | facebook/belebele (8 languages) | test | CC BY-SA 4.0 |
