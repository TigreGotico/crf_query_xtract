"""Train one model for each language from ``train/data``.

A training row whose text is also in the gold split is left out. The files go to
``train/out/kx_<lang>.npz``. ``train/benchmark.py`` scores them.

Run::

    python train/train_from_dataset.py --langs en,pt
"""
from __future__ import annotations

import argparse
import os

import nupyml
import numpy as np

from common import FIT, LANGS, OUT, fit, load
from crf_query_xtract import model_filename


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default=",".join(LANGS))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for lang in args.langs.split(","):
        rows, _ = load(lang)
        crf = fit(rows, **FIT)
        # float32 halves the arrays; the labels of the gold rows stay the same
        for name in ("weights_", "bias_", "transitions_", "start_", "end_"):
            setattr(crf, name, getattr(crf, name).astype(np.float32))
        path = os.path.join(OUT, model_filename(lang))
        nupyml.save(crf, path)
        print(f"{lang}: {len(rows)} rows, {len(crf.features_)} features, "
              f"{os.path.getsize(path)} bytes -> {path}", flush=True)


if __name__ == "__main__":
    main()
