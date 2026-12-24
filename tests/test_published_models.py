"""The real model files. They need the network, or ``CRF_QUERY_XTRACT_REPO``."""
import pytest
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

from crf_query_xtract import SearchtermExtractorCRF


def _load(lang):
    try:
        return SearchtermExtractorCRF.from_pretrained(lang)
    except (EntryNotFoundError, LocalEntryNotFoundError) as e:
        pytest.skip(f"no model file for {lang!r}: {type(e).__name__}")


@pytest.mark.parametrize("lang,query,term", [
    ("en", "who invented the telephone", "telephone"),
    ("pt", "qual é a capital de portugal", "portugal"),
])
def test_published_model(lang, query, term):
    assert _load(lang).extract_keyword(query) == term
