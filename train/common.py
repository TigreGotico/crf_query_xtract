"""Data, fit and scores that the training and benchmark scripts share."""
from __future__ import annotations

import json
import os
import zlib
from typing import Dict, List

import numpy as np
from nupyml.sequence import LinearChainCRF

from crf_query_xtract.features import encode, feature_strings, tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")
LANGS = "ca da de en es eu fr gl it nl pt".split()
LABEL_IDS = {"O": 0, "I-KW": 1, "B-KW": 2}
#: The fit of the trainer, chosen on a development split (``select_model.py``).
FIT = {"l2": 0.05, "max_iter": 200, "prune": 0.05}


def read(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def normal(text: str) -> str:
    """Tokens joined with spaces and case-folded, to compare two texts."""
    return " ".join(tokenize(text)).casefold()


def load(lang: str):
    """``(train rows, gold rows)``; no training text is also a gold text."""
    gold = read(os.path.join(DATA, "gold", f"{lang}.jsonl"))
    seen = {normal(r["text"]) for r in gold}
    train = [r for r in read(os.path.join(DATA, f"{lang}.jsonl"))
             if normal(r["text"]) not in seen]
    return train, gold


def split_by_frame(rows: List[dict]):
    """``(fit rows, development rows)`` with no sentence frame in both.

    The frame is the sentence with its term tokens removed. Most rows come from
    templates, so a split by row puts each template on both sides.
    """
    fit, dev = [], []
    for r in rows:
        frame = " ".join(t.lower() if label == "O" else "_"
                         for t, label in zip(r["tokens"], r["labels"]))
        (dev if zlib.crc32(frame.encode()) % 5 == 0 else fit).append(r)
    return fit, dev


def fit(rows: List[dict], l2: float, max_iter: int,
        prune: float = 0.0) -> LinearChainCRF:
    """A CRF with ``features_``, the feature string of each row of its weights.

    With ``prune``, a second fit keeps only the features whose label weights
    spread by more than that value in the first fit.
    """
    sentences = [feature_strings(r["tokens"]) for r in rows]
    y = [np.array([LABEL_IDS[label] for label in r["labels"]]) for r in rows]

    def train(vocabulary):
        crf = LinearChainCRF(l2=l2, max_iter=max_iter, n_features=len(vocabulary), n_labels=3)
        crf.fit([encode(s, vocabulary) for s in sentences], y)
        crf.features_ = list(vocabulary)
        return crf

    vocabulary: Dict[str, int] = {}
    for sentence in sentences:
        for token in sentence:
            for feature in token:
                vocabulary.setdefault(feature, len(vocabulary))
    crf = train(vocabulary)
    if prune:
        keep = np.ptp(crf.weights_, axis=1) > prune
        kept = (f for f, i in vocabulary.items() if keep[i])
        crf = train({f: i for i, f in enumerate(kept)})
    return crf


def outcomes(rows: List[dict], predictions: List[str]) -> np.ndarray:
    """One line for each row: ``positive, correct, tp, fp, fn``.

    ``correct`` is an exact match on a row with a term, and an empty result on
    another row. The strings are compared lower-cased, and ``tp``, ``fp`` and
    ``fn`` count the distinct words.
    """
    out = np.zeros((len(rows), 5))
    for i, (row, predicted) in enumerate(zip(rows, predictions)):
        gold, got = row["keyword"].lower(), predicted.lower()
        a, b = set(gold.split()), set(got.split())
        out[i] = bool(gold), gold == got, len(a & b), len(b - a), len(a - b)
    return out


def metrics(o: np.ndarray) -> Dict[str, float]:
    positive = o[:, 0] == 1
    tp, fp, fn = o[positive, 2:].sum(axis=0)
    return {"exact": o[positive, 1].mean(), "f1": 2 * tp / (2 * tp + fp + fn),
            "rejection": o[~positive, 1].mean()}
