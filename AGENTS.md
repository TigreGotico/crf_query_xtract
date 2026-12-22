# crf_query_xtract

CRF extractor for the search term of a question, and an OVOS Plugin Manager keyword extractor.

## Map

| Path | Content |
| :--- | :--- |
| `crf_query_xtract/__init__.py` | `SearchtermExtractorCRF`. |
| `crf_query_xtract/features.py` | Tokenizer and features, shared by training and extraction. |
| `crf_query_xtract/opm.py` | `CRFBrillKeywordExtractor` plugin. |
| `crf_query_xtract/version.py` | Version. The release workflow writes it. |
| `train/` | Data, dataset builder, trainer, upload scripts and cards. |
| `examples/` | Runnable scripts. |
| `tests/` | Pytest tests. |

## Setup and test

```bash
uv venv
uv pip install --prerelease=allow -e ".[test]"
.venv/bin/pytest tests
```

## Rules

- Branch from `dev` and open the pull request against `dev`.
- Do not edit `crf_query_xtract/version.py` or `CHANGELOG.md`.
- Change `features.py` only with a retrain: the models depend on it.
- The `verify` commands of the docs run the examples. They need access to the default model repository.
