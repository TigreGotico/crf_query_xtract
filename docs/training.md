# Training

<!-- agent-hint
covers: what the dataset holds, how it is built, and how to train and use your own models
source: train/build_dataset.py, train/train_from_dataset.py, train/data/stats.json
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' docs/training.md
see: api.md
-->

This page shows how to train a model from the data in the repository, then how that data is made.

## Train a model

Run these commands in a clone of the repository. The data for each language is in `train/data/`.

```bash
uv venv
uv pip install --prerelease=allow -e .
.venv/bin/python train/train_from_dataset.py --langs eu
```

The script writes `train/out/kx_eu.pkl`. It prints exact match and token F1 on the gold rows that have a search term,
and the share of the other gold rows that give `""`. A language with fewer than 40 rows is skipped.
The default for `--langs` is all the languages.

Use the result from a folder or with `load`:

```python
from crf_query_xtract import SearchtermExtractorCRF

kx = SearchtermExtractorCRF.from_pretrained("eu", repo_id="train/out")
# or one file
kx = SearchtermExtractorCRF("eu")
kx.load("train/out/kx_eu.pkl")
```

`python train/push_model_to_hub.py --repo <owner>/<name> --models-dir train/out` uploads the files to a Hugging Face model repository.
It creates a private repository. Add `--public` for a public one. `--dry-run` lists the files and uploads nothing.
It also uploads `train/MODEL_CARD.md` as the repository README, so edit that card first.

## The data

Each line of `train/data/<lang>.jsonl` is one utterance.

| Field | Content |
| :--- | :--- |
| `lang` | Language code. |
| `text` | The tokens joined with spaces. |
| `tokens` | Tokens from `quebra_frases`. |
| `labels` | `B-KW`, `I-KW` or `O` for each token. |
| `keyword` | The search term. It is empty when the utterance has none. |
| `source` | Where the row comes from. |

The training script turns `B-KW` and `I-KW` into one label. `train/data/gold/<lang>.jsonl` holds the evaluation rows,
with `text`, `keyword`, `intent`, `domain` and `source`.

To count the training rows and the gold rows:

```python
from pathlib import Path

for folder in ["train/data", "train/data/gold"]:
    files = Path(folder).glob("*.jsonl")
    print(folder, sum(len(f.read_text(encoding="utf-8").splitlines()) for f in files))
```

```text
train/data 51587
train/data/gold 16264
```

`train/data/stats.json` holds the training count for each language and source.

![Training rows for each language: it has the most, eu and gl have fewer than 1,000.](img/rows_by_lang_source.png)

![Keyword length: most rows have a term of one or two tokens, and some have none.](img/keyword_length.png)

![Token labels: most tokens are O.](img/label_distribution.png)

![Gold split: most gold rows in each language have no search term.](img/gold_split.png)

`train/plots.py` makes these figures from `train/data/`.

The same rows are public as the Hugging Face dataset [TigreGotico/search-term-extraction](https://huggingface.co/datasets/TigreGotico/search-term-extraction),
with one configuration for each language and the splits `train` and `test`. Its license is CC-BY-4.0,
because the `massive` rows come from Amazon's [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) corpus.

## Sources

| `source` | What it is |
| :--- | :--- |
| `slot_filling` | `{query}` templates from [ovos-localize](https://github.com/OpenVoiceOS/ovos-localize), with real entities in the slot. |
| `intents_eval` | [intents-for-eval](https://huggingface.co/datasets/OpenVoiceOS/intents-for-eval) templates and their slot examples. |
| `massive` | [massive-templates](https://huggingface.co/datasets/OpenVoiceOS/massive-templates), the MASSIVE corpus as templates. |
| `music` | [music_queries_templates](https://huggingface.co/datasets/OpenVoiceOS/music_queries_templates), English only. |
| `ocp` | [OCP_templates](https://huggingface.co/datasets/OpenVoiceOS/OCP_templates), media queries, English only. |
| `common_query` | Questions from [ovos-common-query-intents](https://huggingface.co/datasets/OpenVoiceOS/ovos-common-query-intents). A Gemma model marks the term. |
| `generated` | Questions that a Gemma model writes. |

In the two Gemma sources, the term must be a substring of the question. Treat those labels as weak.
Music and media slots take names from [Jarbas/WikidataMediaEntities](https://huggingface.co/datasets/Jarbas/WikidataMediaEntities), without the adult types.
`train/keywords_<lang>.txt` seeds the pool of free search terms.
Content slots such as `song` or `place_name` are part of the term. Time, date and number slots are filled and labelled `O`.
The gold term is the content slot value of the `-test` configurations of intents-for-eval and massive-templates.

## Build the data again

`python train/build_dataset.py` writes `train/data/`. `--langs en,pt` selects languages and `--no-gemma` skips the two Gemma sources.
The Gemma server comes from `LLM_ENDPOINT` and `LLM_MODEL`. The script needs `datasets`, `requests` and `ovos-spec-tools`.

The `slot_filling` source reads an ovos-localize export from a folder outside this repository (`SLOT_FILL_DIR` in the script).
When the folder is absent, the script writes no `slot_filling` rows and gives no error. It overwrites the files in `train/data/`.

---
[← OVOS plugin](opm.md) · [Home](index.md)
