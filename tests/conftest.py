"""A small model, trained in the test run, so that the tests need no network."""
import os
import sys

import nupyml
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "train"))

from common import fit  # noqa: E402
from crf_query_xtract import model_filename  # noqa: E402
from crf_query_xtract.features import tokenize  # noqa: E402

TERMS = ["telephone", "radio", "speed of light", "piano", "moon", "l'estaca"]


def row(frame: str, term: str = "") -> dict:
    """A training row from a frame with ``{}`` in the place of the term."""
    tokens = tokenize(frame.format(term))
    labels = ["O"] * len(tokens)
    if term:
        words = tokenize(term)
        start = next(i for i in range(len(tokens)) if tokens[i:i + len(words)] == words)
        labels[start:start + len(words)] = ["B-KW"] + ["I-KW"] * (len(words) - 1)
    return {"tokens": tokens, "labels": labels, "keyword": term}


ROWS = ([row(frame, term) for term in TERMS
         for frame in ("who invented the {}", "tell me about {} please", "what is {}")]
        + [row(text) for text in ("turn on the lights", "set the volume to fifty",
                                  "stop", "what time is it", "good morning")])


@pytest.fixture(scope="session")
def crf():
    return fit(ROWS, l2=0.1, max_iter=200)


@pytest.fixture(scope="session")
def model_dir(crf, tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    nupyml.save(crf, str(folder / model_filename("en")))
    return str(folder)
