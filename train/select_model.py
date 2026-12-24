"""Compare model choices on a development split of the training data.

The gold split is not read for a choice. Each line of ``train/selection.jsonl``
is one language and one configuration::

    python train/select_model.py --langs en --configs bio-wide,l2=0.5

A named configuration is ``<labels>-<features>``: labels ``ko`` or ``bio``,
features ``narrow`` (no word pair, no word 3 places away), ``pairs`` or ``wide``
(the features of the package). ``perceptron`` and ``hash=<bits>`` use ``ko``
labels and narrow features, and all named configurations have the L2 penalty of
``START``. ``l2=``, ``prune=`` and ``iter=`` change one value of ``START``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib

import numpy as np
from nupyml.sequence import LinearChainCRF, StructuredPerceptron

from common import HERE, LABEL_IDS, LANGS, fit, load, metrics, outcomes, split_by_frame
from crf_query_xtract.features import ID_SLOTS, encode, feature_strings, tokenize

#: The fit that the comparisons start from. The trainer's ``FIT`` is the choice.
START = {"l2": 0.2, "max_iter": 200, "prune": 0.05}
DROPPED = {"narrow": ("-1|0=", "0|1=", "-3:w=", "3:w="), "pairs": ("-3:w=", "3:w="), "wide": ()}


def term(tokens, labels) -> str:
    return " ".join(t for t, label in zip(tokens, labels) if label)


def variant(name, rows):
    """``(predict(tokens) -> labels, table size)`` of one configuration."""
    if "=" in name and not name.startswith("hash="):
        key, value = name.split("=")
        key = {"iter": "max_iter"}.get(key, key)
        crf = fit(rows, **{**START, key: int(value) if key == "max_iter" else float(value)})
        table = {f: i for i, f in enumerate(crf.features_)}
        return lambda t: crf.predict([encode(feature_strings(t), table)])[0], len(table)

    labels, _, kind = name.partition("-")
    dropped = DROPPED[kind or "narrow"]

    def features(tokens):
        return [[s for s in row if not s.startswith(dropped)] if dropped else row
                for row in feature_strings(tokens)]

    X = [features(r["tokens"]) for r in rows]
    ids = LABEL_IDS if labels == "bio" else {"O": 0, "I-KW": 1, "B-KW": 1}
    y = [np.array([ids[label] for label in r["labels"]]) for r in rows]
    if name.startswith("hash="):
        n = 2 ** int(name.split("=")[1])

        def encoder(sentence):
            out = np.full((len(sentence), ID_SLOTS), -1, dtype=np.int64)
            for i, row in enumerate(sentence):
                out[i, :len(row)] = [zlib.crc32(s.encode()) % n for s in row]
            return out
    else:
        vocabulary = {}
        for sentence in X:
            for token in sentence:
                for feature in token:
                    vocabulary.setdefault(feature, len(vocabulary))
        n = len(vocabulary)

        def encoder(sentence):
            return encode(sentence, vocabulary)

    kwargs = dict(n_features=n, n_labels=3 if labels == "bio" else 2)
    if name == "perceptron":
        model = StructuredPerceptron(max_iter=10, random_state=0, **kwargs)
    else:
        model = LinearChainCRF(l2=START["l2"], max_iter=START["max_iter"], **kwargs)
    model.fit([encoder(s) for s in X], y)
    return (lambda t: model.predict([encoder(features(t))])[0]), n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--configs", required=True)
    args = ap.parse_args()
    for lang in args.langs.split(","):
        rows, dev = split_by_frame(load(lang)[0])
        tokens = [tokenize(r["text"]) for r in dev]
        for name in args.configs.split(","):
            started = time.time()
            predict, size = variant(name, rows)
            seconds = time.time() - started
            scores = metrics(outcomes(dev, [term(t, predict(t)) for t in tokens]))
            line = {"lang": lang, "config": name, "fit_rows": len(rows), "dev_rows": len(dev),
                    "features": size, "seconds": round(seconds, 1),
                    **{k: round(float(v), 4) for k, v in scores.items()}}
            with open(os.path.join(HERE, "selection.jsonl"), "a") as f:
                f.write(json.dumps(line) + "\n")
            print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()
