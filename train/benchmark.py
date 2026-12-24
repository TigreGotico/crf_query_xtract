"""Score models on the gold split and compare them on the same rows.

``predict`` uses the ``crf_query_xtract`` that the interpreter imports, so an
older release scores its own files in its own environment::

    python train/benchmark.py predict --models train/out --name new
    PYTHONPATH=<old checkout> <old python> train/benchmark.py predict --models <pickles> --name retrained

``report`` reads those predictions and writes ``train/results.json``::

    python train/benchmark.py report --new new --baselines retrained,published
"""
from __future__ import annotations

import argparse
import json
import os
import time
from importlib.metadata import version

HERE = os.path.dirname(os.path.abspath(__file__))
PREDICTIONS = os.path.join(HERE, "out", "predictions")
LANGS = "ca da de en es eu fr gl it nl pt"
RESAMPLES = 2000


def predict(args) -> None:
    from crf_query_xtract import SearchtermExtractorCRF

    os.makedirs(PREDICTIONS, exist_ok=True)
    for lang in args.langs.split():
        with open(os.path.join(HERE, "data", "gold", f"{lang}.jsonl"), encoding="utf-8") as f:
            texts = [json.loads(line)["text"] for line in f]
        extractor = SearchtermExtractorCRF.from_pretrained(lang, repo_id=args.models)
        started = time.perf_counter()
        terms = [extractor.extract_keyword(text) for text in texts]
        ms = (time.perf_counter() - started) / len(texts) * 1000
        size = next(os.path.getsize(os.path.join(args.models, name))
                    for name in (f"kx_{lang}.npz", f"kx_{lang}.pkl")
                    if os.path.exists(os.path.join(args.models, name)))
        with open(os.path.join(PREDICTIONS, f"{args.name}_{lang}.json"), "w", encoding="utf-8") as f:
            json.dump({"terms": terms, "ms_per_query": ms, "bytes": size,
                       "quebra_frases": version("quebra_frases")}, f, ensure_ascii=False)
        print(f"{args.name} {lang}: {len(terms)} rows, {ms:.3f} ms/query, {size} bytes", flush=True)


def interval(samples):
    import numpy as np
    # a draw of whole intents can hold no row with a term, which gives no score
    return [round(float(v), 4) for v in np.nanpercentile(samples, [2.5, 97.5])]


def report(args) -> None:
    import numpy as np

    from common import load, metrics, outcomes

    names = [args.new] + args.baselines.split(",")
    results = {"resamples": RESAMPLES, "new": args.new, "languages": {}}
    for lang in args.langs.split():
        gold = load(lang)[1]
        positive = sum(bool(r["keyword"]) for r in gold)
        out = {"rows_with_term": positive, "rows_without_term": len(gold) - positive}
        table = {}
        for name in names:
            with open(os.path.join(PREDICTIONS, f"{name}_{lang}.json"), encoding="utf-8") as f:
                run = json.load(f)
            table[name] = outcomes(gold, run["terms"])
            out[name] = {"bytes": run["bytes"], "ms_per_query": round(run["ms_per_query"], 3),
                         "quebra_frases": run["quebra_frases"]}

        rng = np.random.default_rng(0)
        draws = [rng.integers(len(gold), size=len(gold)) for _ in range(RESAMPLES)]
        sampled = {name: [metrics(table[name][d]) for d in draws] for name in names}
        # rows of one intent share sentence patterns: resample whole intents too
        intents = {}
        for i, row in enumerate(gold):
            intents.setdefault(row["intent"], []).append(i)
        groups = list(intents.values())
        grouped = [np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
                   for _ in range(RESAMPLES)]
        by_intent = {name: [metrics(table[name][d]) for d in grouped] for name in names}
        point = {name: metrics(table[name]) for name in names}
        for name in names:
            out[name].update({k: {"value": round(float(v), 4),
                                  "ci95": interval([s[k] for s in sampled[name]])}
                              for k, v in point[name].items()})
        for base in names[1:]:
            out[f"{args.new}_minus_{base}"] = {
                k: {"value": round(float(point[args.new][k] - point[base][k]), 4),
                    "ci95": interval([a[k] - b[k] for a, b in zip(sampled[args.new], sampled[base])]),
                    "ci95_by_intent": interval(
                        [a[k] - b[k] for a, b in zip(by_intent[args.new], by_intent[base])])}
                for k in point[base]}
        results["languages"][lang] = out
        print(lang, {k: v["value"] for k, v in out[f"{args.new}_minus_{names[1]}"].items()}, flush=True)
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
        f.write("\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("predict")
    p.add_argument("--models", required=True, help="folder of kx_<lang> files")
    p.add_argument("--name", required=True)
    p.add_argument("--langs", default=LANGS)
    p.set_defaults(run=predict)
    r = sub.add_parser("report")
    r.add_argument("--new", required=True)
    r.add_argument("--baselines", required=True)
    r.add_argument("--langs", default=LANGS)
    r.set_defaults(run=report)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
