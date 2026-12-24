"""Tokenisation and CRF features for the search-term extractor.

Training and extraction share these functions, so their tokens and features
are always the same. A model file is valid only for the features that made it.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from quebra_frases import word_tokenize


def tokenize(text: str) -> List[str]:
    """Split into word and punctuation tokens."""
    return word_tokenize(text or "")


def shape(word: str) -> str:
    return "".join("X" if c.isupper() else "x" if c.islower()
                   else "d" if c.isdigit() else "-" for c in word[:8])


def word2features(tokens: List[str], i: int) -> Dict[str, object]:
    w = tokens[i]
    f: Dict[str, object] = {
        "w": w.lower(),
        "pre2": w[:2].lower(), "pre3": w[:3].lower(),
        "suf2": w[-2:].lower(), "suf3": w[-3:].lower(),
        "title": w.istitle(), "upper": w.isupper(), "digit": w.isdigit(),
        "shape": shape(w),
    }
    for d in (-1, 1, -2, 2, -3, 3):
        j = i + d
        if 0 <= j < len(tokens):
            f[f"{d}:w"] = tokens[j].lower()
    previous = tokens[i - 1].lower() if i else "<s>"
    following = tokens[i + 1].lower() if i + 1 < len(tokens) else "</s>"
    f["-1|0"] = f"{previous}|{f['w']}"
    f["0|1"] = f"{f['w']}|{following}"
    if i == 0:
        f["BOS"] = True
    if i == len(tokens) - 1:
        f["EOS"] = True
    return f


def sent2features(tokens: List[str]) -> List[Dict[str, object]]:
    return [word2features(tokens, i) for i in range(len(tokens))]


def feature_strings(tokens: List[str]) -> List[List[str]]:
    """The features of each token as strings; a false flag is no feature."""
    return [[f"{k}={v}" for k, v in word2features(tokens, i).items() if v is not False]
            for i in range(len(tokens))]


#: Columns of the id matrix. A token has at most 19 features, and nupyml needs
#: one width for all sentences of a fit.
ID_SLOTS = 19


def encode(rows: List[List[str]], vocabulary: Dict[str, int],
           width: int = ID_SLOTS) -> np.ndarray:
    """Feature strings of one sentence as the id matrix of nupyml.

    An id of -1 is an empty slot, which also stands for an unknown feature.
    """
    ids = np.full((len(rows), width), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = [vocabulary.get(s, -1) for s in row]
    return ids
