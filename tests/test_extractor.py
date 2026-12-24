import itertools
import os
import pickle
import subprocess
import sys

import numpy as np
import nupyml
import pytest
from nupyml.linear_model import LinearRegression

import crf_query_xtract
from crf_query_xtract import SearchtermExtractorCRF
from crf_query_xtract.features import encode, feature_strings, tokenize


@pytest.fixture(scope="module")
def kx(model_dir):
    return SearchtermExtractorCRF.from_pretrained("en", repo_id=model_dir)


@pytest.mark.parametrize("query,term", [
    ("who invented the telephone", "telephone"),
    ("what is speed of light", "speed of light"),
    ("tell me about l'estaca please", "l'estaca"),
    ("who invented the  radio", "radio"),
    ("what is speed  of light", "speed of light"),
    ("set the volume to fifty", ""),
])
def test_extract_keyword(kx, query, term):
    assert kx.extract_keyword(query) == term


def test_probability_is_that_of_the_label_path(kx):
    query = "what is moon"
    crf = kx.model
    emissions = crf.emissions([encode(feature_strings(tokenize(query)), kx.vocabulary)])[0]

    def score(path):
        total = crf.start_[path[0]] + crf.end_[path[-1]]
        total += sum(emissions[i, label] for i, label in enumerate(path))
        return total + sum(crf.transitions_[a, b] for a, b in zip(path, path[1:]))

    scores = [score(p) for p in itertools.product(range(3), repeat=len(emissions))]
    expected = np.exp(max(scores)) / np.exp(scores).sum()
    term, probability = kx.extract_with_probability(query)
    assert term == "moon"
    assert probability == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("text", ["", "   ", None])
def test_no_token_gives_no_term(kx, text):
    assert kx.extract_with_probability(text) == ("", 1.0)


@pytest.mark.parametrize("text", ["?", "...", "\n\t!", "\U0001F600", "telephone " * 500])
def test_odd_input_gives_words_of_the_input(kx, text):
    term, probability = kx.extract_with_probability(text)
    assert all(word in text for word in term.split())
    assert 0.0 <= probability <= 1.0


def test_punctuation_after_a_number_is_its_own_token():
    # the models depend on this: an older quebra_frases keeps "85," as one token
    assert tokenize("set it to 85, please") == ["set", "it", "to", "85", ",", "please"]


def test_features_of_a_token():
    # a model file is valid only for these strings: a change needs new model files
    assert feature_strings(["Who", "is", "Ada", "Lovelace", "?"])[2] == [
        "w=ada", "pre2=ad", "pre3=ada", "suf2=da", "suf3=ada", "title=True", "shape=Xxx",
        "-1:w=is", "1:w=lovelace", "-2:w=who", "2:w=?", "-1|0=is|ada", "0|1=ada|lovelace"]
    assert feature_strings(["R2", "is", "a", "NATO", "42"]) == [
        ["w=r2", "pre2=r2", "pre3=r2", "suf2=r2", "suf3=r2", "title=True", "upper=True",
         "shape=Xd", "1:w=is", "2:w=a", "3:w=nato", "-1|0=<s>|r2", "0|1=r2|is", "BOS=True"],
        ["w=is", "pre2=is", "pre3=is", "suf2=is", "suf3=is", "shape=xx",
         "-1:w=r2", "1:w=a", "2:w=nato", "3:w=42", "-1|0=r2|is", "0|1=is|a"],
        ["w=a", "pre2=a", "pre3=a", "suf2=a", "suf3=a", "shape=x",
         "-1:w=is", "1:w=nato", "-2:w=r2", "2:w=42", "-1|0=is|a", "0|1=a|nato"],
        ["w=nato", "pre2=na", "pre3=nat", "suf2=to", "suf3=ato", "upper=True", "shape=XXXX",
         "-1:w=a", "1:w=42", "-2:w=is", "-3:w=r2", "-1|0=a|nato", "0|1=nato|42"],
        ["w=42", "pre2=42", "pre3=42", "suf2=42", "suf3=42", "digit=True", "shape=dd",
         "-1:w=nato", "-2:w=a", "-3:w=is", "-1|0=nato|42", "0|1=42|</s>", "EOS=True"]]


def test_an_unknown_feature_is_an_empty_slot():
    assert encode([["w=a", "w=new"]], {"w=a": 0}, width=3).tolist() == [[0, -1, -1]]


def test_load_one_file(model_dir):
    kx = SearchtermExtractorCRF("en")
    kx.load(os.path.join(model_dir, "kx_en.npz"))
    assert kx.extract_keyword("who invented the piano") == "piano"


def test_saved_model_equals_the_fitted_model(kx, crf):
    assert kx.model.features_ == crf.features_
    assert np.array_equal(kx.model.weights_, crf.weights_)


def test_region_of_the_language_is_ignored(model_dir):
    kx = SearchtermExtractorCRF.from_pretrained("EN-gb", repo_id=model_dir)
    assert (kx.lang, kx.extract_keyword("what is piano")) == ("en", "piano")


def test_missing_language_file(model_dir):
    with pytest.raises(FileNotFoundError):
        SearchtermExtractorCRF.from_pretrained("pt", repo_id=model_dir)


def test_a_hub_repository_is_downloaded_by_name(model_dir, monkeypatch):
    calls = []

    def download(repo_id, filename):
        calls.append((repo_id, filename))
        return os.path.join(model_dir, filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    SearchtermExtractorCRF.from_pretrained("en-US", repo_id="me/models")
    assert calls == [("me/models", "kx_en.npz")]


def test_another_nupyml_model_is_refused(tmp_path):
    path = str(tmp_path / "kx_en.npz")
    nupyml.save(LinearRegression().fit([[0.0], [1.0]], [0.0, 1.0]), path)
    with pytest.raises(ValueError, match="not a model file of crf_query_xtract"):
        SearchtermExtractorCRF("en").load(path)


class _Payload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def test_a_pickle_is_refused_and_runs_no_code(tmp_path):
    marker = tmp_path / "ran"
    (tmp_path / "kx_en.npz").write_bytes(pickle.dumps(_Payload(str(marker))))
    with pytest.raises(ValueError):
        SearchtermExtractorCRF.from_pretrained("en", repo_id=str(tmp_path))
    assert not marker.exists()


def test_load_uses_no_pickle_and_no_joblib(model_dir):
    code = """
import pickle, sys
def refuse(*args, **kwargs):
    raise AssertionError("a load used pickle")
from crf_query_xtract import SearchtermExtractorCRF
pickle.load = pickle.loads = pickle.Unpickler = refuse
kx = SearchtermExtractorCRF.from_pretrained("en", repo_id=sys.argv[1])
print(kx.extract_keyword("who invented the radio"), "joblib" in sys.modules)
"""
    run = subprocess.run([sys.executable, "-c", code, model_dir], capture_output=True, text=True)
    assert run.stdout == "radio False\n", run.stderr


def test_repo_variable_sets_the_default(model_dir):
    code = ("from crf_query_xtract import SearchtermExtractorCRF as K;"
            "print(K.from_pretrained('en').extract_keyword('who invented the radio'))")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "CRF_QUERY_XTRACT_REPO": model_dir})
    assert run.stdout == "radio\n", run.stderr


@pytest.fixture
def plugin(model_dir, monkeypatch):
    pytest.importorskip("ovos_plugin_manager.templates.keywords")
    from crf_query_xtract.opm import CRFBrillKeywordExtractor
    monkeypatch.setattr(crf_query_xtract, "DEFAULT_REPO", model_dir)
    return CRFBrillKeywordExtractor(config={"lang": "en-US"})


def test_plugin_score_is_the_probability(plugin, kx):
    term, probability = kx.extract_with_probability("who invented the telephone")
    assert plugin.extract("who invented the telephone") == {term: probability}
    assert term == "telephone" and 0.5 < probability < 1.0
    assert plugin.extract("set the volume to fifty", "en-US") == {}


def test_plugin_keeps_one_model_for_a_language(plugin):
    assert plugin.get_extractor("en-US") is plugin.get_extractor("en-GB")


def test_plugin_loads_the_language_of_the_call_or_of_its_configuration(plugin, monkeypatch):
    from crf_query_xtract import opm
    monkeypatch.setattr(opm.SearchtermExtractorCRF, "from_pretrained", lambda lang: lang)
    assert plugin.get_extractor("pt-BR") == "pt"
    assert opm.CRFKeywordExtractor(config={"lang": "nl-NL"}).get_extractor() == "nl"


def test_plugin_languages(plugin):
    assert plugin.supported_langs == set("ca da de en es eu fr gl it nl pt".split())
    with pytest.raises(ValueError):
        plugin.get_extractor("xx-XX")


def test_plugin_names_are_one_class():
    pytest.importorskip("ovos_plugin_manager.templates.keywords")
    from crf_query_xtract import opm
    assert opm.CRFBrillKeywordExtractor is opm.CRFKeywordExtractor
