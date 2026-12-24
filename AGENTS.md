# crf_query_xtract

CRF extractor for the search term of a question, and an OVOS Plugin Manager keyword extractor.

## Map

| Path | Content |
| :--- | :--- |
| `crf_query_xtract/__init__.py` | `SearchtermExtractorCRF`. Model files are `nupyml.save` files. |
| `crf_query_xtract/features.py` | Tokenizer and features, shared by training and extraction. |
| `crf_query_xtract/opm.py` | `CRFKeywordExtractor` plugin, also named `CRFBrillKeywordExtractor`. |
| `crf_query_xtract/version.py` | Version. The release workflow writes it. |
| `build_version.py` | Gives that version to `pyproject.toml`. |
| `train/` | Data, dataset builder, trainer, upload scripts and cards. |
| `examples/` | Runnable scripts. |
| `tests/` | Pytest tests. They train a small model, so they need no network, except `test_published_models.py`. |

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
- The `verify` command of each docs page runs each `python` block that a `text` block follows, and compares the output.
  The commands of `README.md`, `docs/index.md`, `docs/quickstart.md` and `docs/opm.md` download models, so they need network access.
