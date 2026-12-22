# crf_query_xtract

<!-- agent-hint
covers: what the library does, how to install it and a first run
source: crf_query_xtract/__init__.py, setup.py
generated: no
verify: python -c 'import re,subprocess as s,sys;b=re.findall(r"```python\n((?:(?!```).)*?)```\n\n```text\n(.*?)```",open(sys.argv[1]).read(),re.S);sys.exit(not b or any(s.run([sys.executable,"-c",k],capture_output=True,text=True).stdout!=o for k,o in b))' README.md
see: docs/index.md
-->

crf_query_xtract takes a spoken or typed question and returns the search term in it.
It serves the [OpenVoiceOS](https://github.com/OpenVoiceOS) skills that send a term to a search service, such as Wikipedia.
A Conditional Random Field (CRF) labels each token, with no part-of-speech tagger and no neural network.

## Install

```bash
uv pip install --prerelease=allow crf_query_xtract
```

The package holds no model. `from_pretrained` downloads `kx_<lang>.pkl` from the Hugging Face repository in
`DEFAULT_REPO` (`crf_query_xtract/__init__.py`). That repository is not public, so the download needs an account
with access. Without access, [train your own models](docs/training.md) and give their folder as `repo_id`.

## Quickstart

```python
from crf_query_xtract import SearchtermExtractorCRF

kx = SearchtermExtractorCRF.from_pretrained("en")
for query in ["who invented the telephone",
              "what is the speed of light",
              "set the volume to fifty"]:
    print(f"{query!r} -> {kx.extract_keyword(query)!r}")
```

```text
'who invented the telephone' -> 'telephone'
'what is the speed of light' -> 'the speed of light'
'set the volume to fifty' -> ''
```

An empty string means that the model found no search term.

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Quickstart](docs/quickstart.md) | Languages, model location and the fallback for an empty result. |
| [API](docs/api.md) | The extractor class and the token features. |
| [OVOS plugin](docs/opm.md) | The keyword extractor plugin for OVOS Plugin Manager. |
| [Training](docs/training.md) | The dataset in `train/`, and how to train and use your own models. |

## License

MIT, as declared in `setup.py`.
