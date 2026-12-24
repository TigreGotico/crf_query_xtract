# Training

<!-- agent-hint
covers: the dataset, how to build it, and how to train, choose and score models
source: train/build_dataset.py, train/train_from_dataset.py, train/select_model.py, train/benchmark.py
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

The script writes `train/out/kx_eu.npz`. It leaves out each training row whose text is also in the gold split.
The default for `--langs` is all the languages.

Use the result from a folder or with `load`:

```python
from crf_query_xtract import SearchtermExtractorCRF

kx = SearchtermExtractorCRF.from_pretrained("eu", repo_id="train/out")
# or one file
kx = SearchtermExtractorCRF("eu")
kx.load("train/out/kx_eu.npz")
```

`python train/push_model_to_hub.py --repo <owner>/<name> --models-dir train/out` uploads the files to a Hugging Face model repository.
It creates a private repository. Add `--public` for a public one. `--dry-run` lists the files and uploads nothing.
It also uploads `train/MODEL_CARD.md` as the repository README, so edit that card first.

## Choose a model

`train/select_model.py` compares configurations on a development split of the training data. It does not read the gold split.
Most training rows come from templates, so the split puts all rows of one sentence frame on the same side.
The frame is the sentence without the term.

The trainer uses `FIT` in `train/common.py`: an L2 penalty of 0.05, at most 200 iterations of L-BFGS,
and a second fit without the features whose label weights spread by 0.05 or less.
`train/selection.jsonl` holds one line for each language and configuration. The means over the 11 languages are:

| Configuration | Line in `selection.jsonl` | exact | F1 | rejection | features |
| :--- | :--- | ---: | ---: | ---: | ---: |
| K/O labels, narrow features (the features of 0.2.1a7) | `ko-narrow` | 0.678 | 0.855 | 0.847 | 17,793 |
| BIO labels, narrow features | `bio-narrow` | 0.682 | 0.855 | 0.861 | 17,793 |
| `StructuredPerceptron`, K/O, narrow features | `perceptron` | 0.686 | 0.864 | 0.819 | 17,793 |
| K/O, narrow features, 2^14 hashed ids | `hash=14` | 0.652 | 0.841 | 0.837 | 16,384 |
| K/O, narrow features, 2^16 hashed ids | `hash=16` | 0.670 | 0.851 | 0.844 | 65,536 |
| K/O, word pairs | `ko-pairs` | 0.684 | 0.859 | 0.873 | 40,387 |
| K/O, word pairs and words 3 places away | `ko-wide` | 0.686 | 0.860 | 0.880 | 45,072 |
| BIO, wide features, L2 0.2 | `prune=0.0` | 0.694 | 0.860 | 0.881 | 45,072 |
| BIO, wide, L2 0.2, pruned at 0.05 | `prune=0.05` | 0.692 | 0.859 | 0.881 | 28,623 |
| BIO, wide, L2 0.2, pruned at 0.1 | `prune=0.1` | 0.691 | 0.859 | 0.882 | 23,663 |
| **BIO, wide, L2 0.05, pruned at 0.05 (the trainer)** | `l2=0.05` | 0.696 | 0.862 | 0.876 | 29,260 |
| BIO, wide, L2 1, pruned at 0.05 | `l2=1` | 0.682 | 0.853 | 0.887 | 26,574 |

The narrow features lose against the wide features in rejection, and BIO labels add exact match to the wide features.
Hashed ids lose exact match at 2^14 and 2^16, so a model file holds its feature strings.
The pruned fit is smaller and its exact match is within 0.003.

## Score a model

`train/benchmark.py predict` writes the terms that a model gives for each gold row. It uses the `crf_query_xtract`
that the interpreter imports, so an older release scores its own files in its own environment.
`train/benchmark.py report` compares the runs on the same rows and writes `train/results.json`,
with 95% bootstrap intervals for each score and for each difference.
`ci95` resamples gold rows. `ci95_by_intent`, for the differences, resamples whole intents, and it is wider in most cases.
Each run in the file names its `quebra_frases` version.

```bash
.venv/bin/python train/benchmark.py predict --models train/out --name new
.venv/bin/python train/benchmark.py report --new new --baselines retrained,published,retrained_same_tokenizer
```

The report needs the predictions of each name. `retrained` is release 0.2.1a7 trained again on the same rows,
and `published` is the pickle files of that release. Both ran with `quebra_frases` 0.3.7.
`retrained_same_tokenizer` is the release trained and run with the `quebra_frases` of the new models, 0.3.8a11.

| Score | Definition |
| :--- | :--- |
| `exact` | The share of the gold rows with a term where the result equals the term, without regard to case. |
| `f1` | F1 of the distinct words of the result and of the term, over the gold rows with a term. |
| `rejection` | The share of the gold rows without a term where the result is `""`. |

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

`train/data/gold/<lang>.jsonl` holds the evaluation rows,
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
train/data/gold 41602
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
The gold split is every row of the `-test` configurations of intents-for-eval and massive-templates, without repeated texts.
The gold term is the value of the content slots. No language model labels a gold row. massive-templates has no `eu` or `gl`.

## Build the data again

The script needs `datasets`, `requests` and `ovos-spec-tools`. `--langs en,pt` selects languages.

```bash
python train/build_dataset.py --gold-only
python train/build_dataset.py --slot-fill-dir <ovos-localize>/data/datasets/slot_filling
```

The first command writes only `train/data/gold/`. The second command writes all of `train/data/`, and it overwrites the files there.

- The `slot_filling` source reads the `data/datasets/slot_filling` folder of an
  [ovos-localize](https://github.com/OpenVoiceOS/ovos-localize) clone. The script stops when a file is absent, or when a language gets no row.
- The two language model sources need `LLM_ENDPOINT`, the URL of an OpenAI-compatible chat completions service.
  `LLM_MODEL` names the model. `--no-gemma` skips both sources.
- `es` and `nl` have no `train/keywords_<lang>.txt`. Their search terms come only from the language model sources,
  so `--no-gemma` stops at these two languages.

A new build does not give the same rows as the files in `train/data/`, because the source templates change.

---
[← OVOS plugin](opm.md) · [Home](index.md)
