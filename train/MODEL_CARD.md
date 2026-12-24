---
license: apache-2.0
language:
- ca
- da
- de
- en
- es
- eu
- fr
- gl
- it
- nl
- pt
pipeline_tag: token-classification
tags:
- keyword-extraction
- search-term-extraction
- crf
- query-understanding
- voice-assistant
- ovos
datasets:
- TigreGotico/search-term-extraction
library_name: crf_query_xtract
---

# crf-query-xtract: multilingual search-term extractor

One conditional random field (CRF) for each language marks the **search term** of a voice-assistant query:
the string to give to a knowledge base or a search engine. *"what is the speed of light"* gives *"speed of light"*,
and a command with no topic (*"set the volume to fifty"*) gives `""`.

## Files

| File | For |
| :--- | :--- |
| `kx_<lang>.npz` | `crf_query_xtract` releases that use nupyml. `lang` is `ca da de en es eu fr gl it nl pt`. |
| `kx_<lang>.pkl` | `crf_query_xtract` 0.2.x. These are pickles: a load can run code, so load them only if you trust this repository. |

A `.npz` file holds arrays and a JSON header. `nupyml.load` runs no code of the file.

## How to use

```bash
uv pip install --prerelease=allow crf_query_xtract
```

```python
from crf_query_xtract import SearchtermExtractorCRF

kx = SearchtermExtractorCRF.from_pretrained("en")
kx.extract_keyword("what is the speed of light")   # 'speed of light'
kx = SearchtermExtractorCRF.from_pretrained("en", repo_id="/path/to/local/dir")
```

## Model

A `LinearChainCRF` of [nupyml](https://github.com/TigreGotico/nupyml) with three labels (outside, first token of a term, later token),
an L2 penalty of 0.05 and L-BFGS. A second fit keeps only the features whose label weights spread by more than 0.05.
The `quebra_frases` tokenizer splits the text. The features of a token are its lower-case form, its first and last 2 and 3 characters,
its shape and case flags, the words up to 3 places away, the word together with each neighbour, and the start and end of the sentence.

## Evaluation

The gold split is every row of the `-test` configurations of intents-for-eval and massive-templates.
No training text is in the gold split, after tokenisation and case folding. Each value has a 95% interval from 2,000 bootstrap samples of the gold rows.

- `exact`: the share of the rows with a term where the result equals the term, without regard to case.
- `F1`: F1 of the distinct words of the result and of the term, over the rows with a term.
- `rejection`: the share of the rows without a term where the result is `""`.

The earlier table of this card scored the 0.2.x pickles on 1,500 gold rows of each language (all rows of `eu` and `gl`).
This table uses the whole split. Outside `eu` and `gl`, most of its rows with a term are MASSIVE rows, which are harder:
the exact match is 0.59 to 0.67 on them and 0.86 to 0.96 on the intents-for-eval rows. Do not compare the two tables.

| lang | rows with a term | rows without | exact | F1 | rejection |
| :--- | ---: | ---: | :--- | :--- | :--- |
| ca | 1,367 | 2,930 | 0.649 (0.622 to 0.675) | 0.786 (0.767 to 0.805) | 0.861 (0.847 to 0.874) |
| da | 1,365 | 2,946 | 0.683 (0.660 to 0.708) | 0.836 (0.821 to 0.852) | 0.873 (0.861 to 0.885) |
| de | 1,362 | 2,973 | 0.653 (0.628 to 0.679) | 0.782 (0.762 to 0.803) | 0.880 (0.868 to 0.891) |
| en | 1,373 | 2,976 | 0.654 (0.629 to 0.678) | 0.798 (0.779 to 0.816) | 0.857 (0.845 to 0.870) |
| es | 1,337 | 2,977 | 0.609 (0.581 to 0.636) | 0.759 (0.738 to 0.780) | 0.844 (0.831 to 0.857) |
| eu | 82 | 1,301 | 0.500 (0.397 to 0.608) | 0.705 (0.611 to 0.786) | 0.988 (0.982 to 0.993) |
| fr | 1,312 | 3,003 | 0.620 (0.594 to 0.645) | 0.777 (0.756 to 0.796) | 0.865 (0.852 to 0.876) |
| gl | 76 | 1,305 | 0.882 (0.803 to 0.948) | 0.966 (0.943 to 0.985) | 0.979 (0.971 to 0.986) |
| it | 1,359 | 2,928 | 0.639 (0.613 to 0.663) | 0.802 (0.784 to 0.820) | 0.851 (0.838 to 0.864) |
| nl | 1,368 | 2,957 | 0.628 (0.603 to 0.653) | 0.781 (0.760 to 0.801) | 0.859 (0.846 to 0.871) |
| pt | 1,363 | 2,942 | 0.623 (0.598 to 0.648) | 0.769 (0.751 to 0.789) | 0.868 (0.856 to 0.880) |

The difference from release 0.2.1a7 (`sklearn_crfsuite`), trained again on the same rows and scored on the same gold rows:

| lang | exact | F1 | rejection |
| :--- | :--- | :--- | :--- |
| ca | +0.037 (+0.019 to +0.056) | +0.020 (+0.008 to +0.032) | +0.023 (+0.012 to +0.034) |
| da | +0.012 (-0.007 to +0.031) | +0.006 (-0.003 to +0.016) | +0.014 (+0.004 to +0.023) |
| de | +0.037 (+0.018 to +0.058) | +0.016 (+0.005 to +0.027) | +0.028 (+0.018 to +0.038) |
| en | +0.022 (+0.002 to +0.042) | +0.018 (+0.006 to +0.029) | +0.029 (+0.018 to +0.040) |
| es | +0.026 (+0.005 to +0.048) | +0.007 (-0.007 to +0.020) | +0.021 (+0.010 to +0.033) |
| eu | +0.024 (+0.000 to +0.063) | -0.008 (-0.038 to +0.012) | +0.011 (+0.005 to +0.019) |
| fr | +0.011 (-0.007 to +0.030) | +0.004 (-0.007 to +0.017) | +0.012 (+0.002 to +0.022) |
| gl | +0.066 (+0.000 to +0.139) | +0.023 (+0.002 to +0.049) | +0.015 (+0.007 to +0.023) |
| it | +0.027 (+0.007 to +0.048) | +0.017 (+0.005 to +0.029) | +0.023 (+0.012 to +0.034) |
| nl | +0.024 (+0.006 to +0.043) | +0.005 (-0.005 to +0.016) | -0.003 (-0.012 to +0.007) |
| pt | +0.040 (+0.020 to +0.060) | +0.027 (+0.015 to +0.040) | +0.029 (+0.018 to +0.040) |

In this comparison, the old pipeline ran with `quebra_frases` 0.3.7 and the new models with 0.3.8a11.
With 0.3.8a11 for both, `ca` changes in 51 rows, and `en` and `fr` in 1 row each. The exact match difference of `ca` is then +0.038.

The intervals above resample gold rows. Rows of one intent share sentence patterns, and the interval that resamples
whole intents is wider. With it, the exact match gain of `en` and the rejection gain of `fr` are not clear of zero.

`train/results.json` in the package repository holds both kinds of interval, the run with one tokenizer
(`retrained_same_tokenizer`), and the scores of the published pickles.

## Limits

- Read the intervals before you compare two languages or two models. Many gold rows come from the same sentence pattern,
  so the intervals are narrower than the real uncertainty.
- `eu` and `gl` have only 82 and 76 gold rows with a term, and no MASSIVE rows. Their intervals are wide.
- The tokenizer keeps a suffix or an elided article in the word (`abiadura-ri`, `d'einstein`), so the model cannot
  return the term without it. In the `eu` gold split, many terms carry a case suffix.
- The model is not an intent classifier. It expects a search query.
- Most training rows come from templates, and a small part has labels from a language model. See the dataset card.
- The probability that the plugin returns is that of the label path. Its calibration is not measured.

## Size

| lang | file, bytes | pickle of 0.2.1a7, bytes |
| :--- | ---: | ---: |
| ca | 1,190,905 | 955,628 |
| da | 1,010,814 | 798,597 |
| de | 1,195,934 | 897,267 |
| en | 1,207,515 | 953,718 |
| es | 1,123,207 | 945,922 |
| eu | 165,864 | 177,982 |
| fr | 1,170,136 | 926,050 |
| gl | 190,278 | 185,173 |
| it | 1,094,110 | 864,456 |
| nl | 1,050,694 | 838,222 |
| pt | 1,137,532 | 916,712 |

## Training

`train/train_from_dataset.py` in the [package repository](https://github.com/TigreGotico/crf_query_xtract) makes these files from the
[training dataset](https://huggingface.co/datasets/TigreGotico/search-term-extraction)
(CC-BY-4.0, because its `massive` rows come from Amazon's [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) corpus).
