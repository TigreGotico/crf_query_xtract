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
{'w': 'telephone', 'pre2': 'te', 'pre3': 'tel', 'suf2': 'ne', 'suf3': 'one', 'title': False, 'upper': False, 'digit': False, 'shape': 'xxxxxxxx', '-1:w': 'the', '1:w': '?', '-2:w': 'invented'}
```

## `SearchtermExtractorCRF`

| Member | What it does |
| :--- | :--- |
| `SearchtermExtractorCRF(lang=None)` | Makes an extractor with no model (`model` is `None`). |
| `SearchtermExtractorCRF.from_pretrained(lang, repo_id=None)` | Makes an extractor and loads `kx_<lang>.pkl`. |
| `load(path)` | Loads one model file with `joblib`. |
| `extract_keyword(text)` | Returns the search term, or `""`. |
| `lang`, `model` | The language code and the `sklearn_crfsuite.CRF`. |

`extract_keyword` splits the text into tokens and builds the features of each token.
The CRF gives each token a label. Each label other than `O` marks a part of the term, and the method joins those tokens with spaces.

On an extractor with no model, `extract_keyword` raises `AttributeError`. Use `from_pretrained` or `load`.
A language with no model file raises `RemoteEntryNotFoundError` of `huggingface_hub` for a Hugging Face repository, and `FileNotFoundError` for a local folder.

## Features

`crf_query_xtract.features` has these functions.

| Function | Result |
| :--- | :--- |
| `tokenize(text)` | Word and punctuation tokens from `quebra_frases`. |
| `shape(word)` | The pattern of the first 8 characters: `X`, `x`, `d` or `-`. |
| `word2features(tokens, i)` | The features of one token. |
| `sent2features(tokens)` | The features of each token. |

The features are the lower-case word, its first and last 2 and 3 characters, its shape and its case and digit flags.
They also hold the words up to 2 places before and after it.
The first token has the feature `BOS`, and the last token has `EOS`.

---
[← Quickstart](quickstart.md) · [Home](index.md) · [OVOS plugin →](opm.md)
