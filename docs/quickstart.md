# Extract a search term

<!-- agent-hint
covers: how to get the search term of a question in each language, the limits, and where the models come from
source: crf_query_xtract/__init__.py, crf_query_xtract/opm.py
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' docs/quickstart.md
see: api.md
-->

This page shows how to turn a full question into the words that you give to a search service.

## Example

Load one model for each language, then call `extract_keyword`. The method returns one string.
A term of several tokens comes back with spaces between the tokens.

```python
from crf_query_xtract import SearchtermExtractorCRF

kx = SearchtermExtractorCRF.from_pretrained("pt-BR")
print(kx.lang)
for query in ["qual a velocidade da luz", "qual a capital de Portugal", "quem inventou o telefone"]:
    print(f"{query!r} -> {kx.extract_keyword(query)!r}")
```

```text
pt
'qual a velocidade da luz' -> 'a velocidade da luz'
'qual a capital de Portugal' -> 'Portugal'
'quem inventou o telefone' -> ''
```

The model can miss a term, as in the last line. It returns `""` when it labels no token.
It has no other fallback, so your code must handle the empty string.

```python
from urllib.parse import quote
from crf_query_xtract import SearchtermExtractorCRF

kx = SearchtermExtractorCRF.from_pretrained("en")
query = "who discovered fire"
term = kx.extract_keyword(query) or query
print(f"https://en.wikipedia.org/w/index.php?search={quote(term)}")
```

```text
https://en.wikipedia.org/w/index.php?search=who%20discovered%20fire
```

## Limits

- The model is not an intent classifier. It can return a term for a text that needs no search.
  Send it only the utterances that your intent matcher selected as search questions.
- The Basque (`eu`) and Galician (`gl`) models have little training data, because the dataset has no `massive` rows for them.
- A term inside a longer word stays in that word. The tokenizer does not split a case suffix (`abiadura-ri`) or an elided article (`d'einstein`).
- The evaluation table in `train/MODEL_CARD.md` gives the scores and their intervals for each language.

## Languages

`from_pretrained` keeps the part of the code before `-` and makes it lower case. A region has no model of its own.

| Language | Code to give | Model |
| :--- | :--- | :--- |
| Portuguese (Portugal, Brazil) | `pt-PT`, `pt-BR` | `pt` |
| Spanish (Colombia) | `es-CO` | `es` |
| French | `fr-FR` | `fr` |
| Italian | `it-IT` | `it` |
| German | `de-DE` | `de` |
| Dutch | `nl-NL` | `nl` |
| Danish | `da-DK` | `da` |
| Kabyle | `kab` | not supported |
| Hindi | `hi-IN` | not supported |
| Bengali | `bn-IN` | not supported |
| Marwari | `mwr` | not supported |
| Catalan | `ca` | `ca` |
| English | `en` | `en` |
| Basque | `eu` | `eu` |
| Galician | `gl` | `gl` |

The set comes from `supported_langs` in `crf_query_xtract/opm.py`. To print it, see [OVOS plugin](opm.md).

## Where the models come from

The package holds no model. `from_pretrained(lang, repo_id=None)` reads `kx_<lang>.npz` from one of these places:

1. The `repo_id` argument. It is a Hugging Face model repository or a local folder.
2. The `CRF_QUERY_XTRACT_REPO` environment variable, read when the package is imported.
3. The default repository, `DEFAULT_REPO` in `crf_query_xtract/__init__.py`.

The default repository is [TigreGotico/crf-query-xtract](https://huggingface.co/TigreGotico/crf-query-xtract). It is public, and its license is Apache-2.0.
The download needs no account and stays in the Hugging Face cache. To make your own models, see [Training](training.md).

The default repository also keeps the `kx_<lang>.pkl` files. Releases before 1.0.0 of this package read them, so they stay there.

A model file is a `.npz` file of `nupyml.save`. It holds arrays and a JSON header, and a load runs no code of the file.
See [Save and load](https://github.com/TigreGotico/nupyml/blob/dev/docs/13-save-load.md) of nupyml for what a load checks.

---
[Home](index.md) · [API →](api.md)
