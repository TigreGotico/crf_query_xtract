# crf_query_xtract documentation

<!-- agent-hint
covers: the reading order of the docs and one line for each page
source: docs/
generated: no
verify: diff <(ls docs/*.md | grep -v index.md | xargs -n1 basename | sort) <(grep -o '([a-z0-9-]*\.md)' docs/index.md | tr -d '()' | sort -u)
see: ../README.md
-->

crf_query_xtract returns the search term of a question, such as `telephone` for "who invented the telephone".

![Training rows for each language: it has the most, eu and gl have fewer than 1,000.](img/rows_by_lang_source.png)

## Quickstart

```bash
uv pip install --prerelease=allow crf_query_xtract
```

```python
from crf_query_xtract import SearchtermExtractorCRF

kx = SearchtermExtractorCRF.from_pretrained("en")
print(kx.extract_keyword("who invented the telephone"))
```

```text
telephone
```

The default models are not public. See [Quickstart](quickstart.md#where-the-models-come-from).

## Pages

| Page | What you get there |
| :--- | :--- |
| [Quickstart](quickstart.md) | Languages, model location and the fallback for an empty result. |
| [API](api.md) | The extractor class and the token features. |
| [OVOS plugin](opm.md) | The keyword extractor plugin for OVOS Plugin Manager. |
| [Training](training.md) | The dataset in `train/`, and how to train and use your own models. |
