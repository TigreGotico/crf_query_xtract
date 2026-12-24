"""Extract the search term of a query with a linear-chain CRF."""
import os
from typing import Optional, Tuple

import numpy as np
import nupyml
from nupyml.sequence import LinearChainCRF

from crf_query_xtract.features import tokenize, feature_strings, encode

#: Hub repo of the per-language models. The ``CRF_QUERY_XTRACT_REPO``
#: environment variable or the ``repo_id`` argument replaces it.
DEFAULT_REPO = os.environ.get("CRF_QUERY_XTRACT_REPO", "TigreGotico/crf-query-xtract")


def model_filename(lang: str) -> str:
    return f"kx_{lang}.npz"


class SearchtermExtractorCRF:
    """A CRF that labels the search-term tokens of a query.

    ``"what is the speed of light"`` gives ``"speed of light"``.
    Label 0 marks a token outside the term. Labels 1 and 2 mark a token inside
    the term and the first token of the term.
    """

    def __init__(self, lang: str = None):
        self.lang = lang
        self.model = None
        self.vocabulary = None

    @staticmethod
    def from_pretrained(lang: str, repo_id: Optional[str] = None) -> "SearchtermExtractorCRF":
        """Load ``kx_<lang>.npz`` from a Hugging Face repo or a local directory.

        A region in ``lang`` is ignored: ``pt-BR`` loads the ``pt`` model.
        A download stays in the Hugging Face cache.
        """
        lang = lang.split("-")[0].lower()
        repo_id = repo_id or DEFAULT_REPO
        xtractor = SearchtermExtractorCRF(lang)
        if os.path.isdir(repo_id):
            xtractor.load(os.path.join(repo_id, model_filename(lang)))
        else:
            from huggingface_hub import hf_hub_download
            xtractor.load(hf_hub_download(repo_id, model_filename(lang)))
        return xtractor

    def load(self, path):
        """Load one model file. The load runs no code of the file."""
        model = nupyml.load(path)
        if not isinstance(model, LinearChainCRF) or not hasattr(model, "features_"):
            raise ValueError(f"{path} is not a model file of crf_query_xtract")
        self.model = model
        self.vocabulary = {feature: i for i, feature in enumerate(self.model.features_)}

    def extract_keyword(self, text: str) -> str:
        """Return the search term, or ``""`` when there is none."""
        tokens = tokenize(text)
        if not tokens:
            return ""
        return self._term(tokens, self.model.predict([self._ids(tokens)])[0])

    def extract_with_probability(self, text: str) -> Tuple[str, float]:
        """Return the search term and the probability of its labelling.

        The probability is that of the whole label path of the sentence: the
        chance that these tokens, and no other token, are the term.
        """
        tokens = tokenize(text)
        if not tokens:
            return "", 1.0
        X = [self._ids(tokens)]
        labels = self.model.predict(X)[0]
        probability = self._path_probability(self.model.emissions(X)[0], labels)
        return self._term(tokens, labels), probability

    def _ids(self, tokens) -> np.ndarray:
        return encode(feature_strings(tokens), self.vocabulary)

    @staticmethod
    def _term(tokens, labels) -> str:
        return " ".join(t for t, label in zip(tokens, labels) if label)

    def _path_probability(self, emissions, labels) -> float:
        crf = self.model
        forward = crf.start_ + emissions[0]
        for scores in emissions[1:]:
            forward = np.logaddexp.reduce(forward[:, None] + crf.transitions_, axis=0) + scores
        path = (crf.start_[labels[0]] + emissions[np.arange(len(labels)), labels].sum()
                + crf.transitions_[labels[:-1], labels[1:]].sum() + crf.end_[labels[-1]])
        return float(min(1.0, np.exp(path - np.logaddexp.reduce(forward + crf.end_))))
