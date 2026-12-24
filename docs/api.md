# API

<!-- agent-hint
covers: the classes and functions that the package exports
source: crf_query_xtract/__init__.py, crf_query_xtract/features.py
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' docs/api.md
see: opm.md
-->

This page lists `SearchtermExtractorCRF` and the token features that training and extraction share.

## Example

```python
from crf_query_xtract.features import tokenize, word2features

tokens = tokenize("Who invented the telephone?")
print(tokens)
print(word2features(tokens, 3))
```

```text
['Who', 'invented', 'the', 'telephone', '?']
{'w': 'telephone', 'pre2': 'te', 'pre3': 'tel', 'suf2': 'ne', 'suf3': 'one', 'title': False, 'upper': False, 'digit': False, 'shape': 'xxxxxxxx', '-1:w': 'the', '1:w': '?', '-2:w': 'invented', '-3:w': 'who', '-1|0': 'the|telephone', '0|1': 'telephone|?'}
```

## `SearchtermExtractorCRF`

| Member | What it does |
| :--- | :--- |
| `SearchtermExtractorCRF(lang=None)` | Makes an extractor with no model (`model` is `None`). |
| `SearchtermExtractorCRF.from_pretrained(lang, repo_id=None)` | Makes an extractor and loads `kx_<lang>.npz`. |
| `load(path)` | Loads one model file with `nupyml.load`. It runs no code of the file. |
| `extract_keyword(text)` | Returns the search term, or `""`. |
| `extract_with_probability(text)` | Returns the search term and the probability of its labelling. |
| `lang`, `model`, `vocabulary` | The language code, the `nupyml.sequence.LinearChainCRF` and the id of each feature string. |

`extract_keyword` splits the text into tokens and builds the features of each token.
The CRF gives each token one of three labels: outside the term, the first token of a term, or a later token of a term.
The method joins the tokens of the term with spaces.

`extract_with_probability` also returns the probability of the whole label path: the chance that these tokens, and no other token, are the term.
An empty result has a probability too. A text with no token gives `("", 1.0)`.

On an extractor with no model, `extract_keyword` raises an error. Use `from_pretrained` or `load`.
A language with no model file raises `RemoteEntryNotFoundError` of `huggingface_hub` for a Hugging Face repository, and `FileNotFoundError` for a local folder.

## Features

`crf_query_xtract.features` has these functions.

| Function | Result |
| :--- | :--- |
| `tokenize(text)` | Word and punctuation tokens from `quebra_frases`. |
| `shape(word)` | The pattern of the first 8 characters: `X`, `x`, `d` or `-`. |
| `word2features(tokens, i)` | The features of one token. |
| `sent2features(tokens)` | The features of each token. |
| `feature_strings(tokens)` | The features of each token as strings, without the false flags. |
| `encode(rows, vocabulary)` | The strings as the id matrix that nupyml reads. |

The features are the lower-case word, its first and last 2 and 3 characters, its shape and its case and digit flags.
They also hold the words up to 3 places before and after it, and the word together with each of its two neighbours.
The first token has the feature `BOS`, and the last token has `EOS`.

---
[← Quickstart](quickstart.md) · [Home](index.md) · [OVOS plugin →](opm.md)
