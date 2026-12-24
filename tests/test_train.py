import json
import os
import runpy
import shutil
import sys

import numpy as np
import pytest

import build_dataset
import common
from tests.conftest import row


def test_gold_texts_are_not_trained_on(tmp_path, monkeypatch):
    (tmp_path / "gold").mkdir()
    (tmp_path / "gold" / "en.jsonl").write_text(
        json.dumps({"text": "Who invented  the telephone?", "keyword": "telephone"}) + "\n")
    texts = ["who invented the telephone ?", "who invented the radio"]
    rows = [{"text": t, "keyword": t.split()[3]} for t in texts]
    (tmp_path / "en.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(common, "DATA", str(tmp_path))
    train, gold = common.load("en")
    assert [r["keyword"] for r in train] == ["radio"]
    assert len(gold) == 1


def test_a_frame_is_on_one_side_of_the_split():
    rows = [row(f"frame {i} about {{}}", term) for i in range(100) for term in ("moon", "piano")]
    fit_rows, dev = common.split_by_frame(rows)
    frames = [{tuple(r["tokens"][:2]) for r in part} for part in (fit_rows, dev)]
    assert not frames[0] & frames[1]
    assert len(fit_rows) + len(dev) == 200 and len(dev) > 0


def test_pruning_keeps_the_features_with_the_larger_spread():
    rows = [row(f"tell me about {{}} number {i}", term) for i in range(5) for term in ("moon", "piano")]
    full = common.fit(rows, l2=0.1, max_iter=100)
    spread = dict(zip(full.features_, np.ptp(full.weights_, axis=1)))
    limit = float(np.median(full.weights_.max(axis=1) - full.weights_.min(axis=1)))
    pruned = common.fit(rows, l2=0.1, max_iter=100, prune=limit)
    assert set(pruned.features_) == {f for f, s in spread.items() if s > limit}


@pytest.mark.parametrize("alpha,expected", [(4, "1.2.3a4"), (0, "1.2.3")])
def test_build_version_keeps_the_alpha(tmp_path, alpha, expected):
    shutil.copy(os.path.join(os.path.dirname(__file__), "..", "build_version.py"), tmp_path)
    (tmp_path / "crf_query_xtract").mkdir()
    (tmp_path / "crf_query_xtract" / "version.py").write_text(
        f"VERSION_MAJOR = 1\nVERSION_MINOR = 2\nVERSION_BUILD = 3\nVERSION_ALPHA = {alpha}\n")
    assert runpy.run_path(str(tmp_path / "build_version.py"))["VERSION"] == expected


def test_scores():
    gold = [{"keyword": "speed of light"}, {"keyword": "l'estaca"}, {"keyword": ""}, {"keyword": ""}]
    terms = ["The speed of light", "L'estaca", "", "lights"]
    scores = common.metrics(common.outcomes(gold, terms))
    # one of two terms is exact; 3 + 1 shared words, 1 extra, 0 missing
    assert scores == {"exact": 0.5, "f1": pytest.approx(8 / 9), "rejection": 0.5}


@pytest.mark.parametrize("arguments,message", [
    (["--no-gemma"], "--slot-fill-dir is required"),
    (["--no-gemma", "--slot-fill-dir", "{tmp}/absent"], "missing slot_filling files"),
    (["--slot-fill-dir", "{tmp}"], "set LLM_ENDPOINT"),
])
def test_builder_refuses_to_drop_a_source(tmp_path, monkeypatch, capsys, arguments, message):
    (tmp_path / "en-US.jsonl").write_text("")
    monkeypatch.setattr(build_dataset, "LLM_ENDPOINT", None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--langs", "en"]
                        + [a.format(tmp=tmp_path) for a in arguments])
    with pytest.raises(SystemExit):
        build_dataset.main()
    assert message in capsys.readouterr().err


def test_builder_refuses_an_export_with_no_template(tmp_path):
    (tmp_path / "en-US.jsonl").write_text("")
    pytest.importorskip("ovos_spec_tools")
    with pytest.raises(SystemExit, match="no slot_filling row"):
        build_dataset.build_slot_filling("en", str(tmp_path), ["moon"], cap=10)
