"""How the rules and the model share the work (src/pipeline.py): the rules run whatever the model
thinks, except two that need it to have some doubt, and the model speaks for itself only when they
find nothing and it is nearly sure. A stand-in model with a fixed opinion
keeps this fast and independent of any checkpoint; test_pipeline.py runs the real one."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

torch = pytest.importorskip("torch")
pytest.importorskip("spacy")
from error_classifier import MODEL_DOUBT, UNKNOWN  # noqa: E402
from pipeline import SECOND_OPINION, analyze  # noqa: E402


def types(text, p_error):
    """The error types found in text when the model gives every sentence this probability."""
    logits = torch.tensor([[0.0, math.log(p_error / (1 - p_error))]])
    found = analyze(text, lambda *a, **k: {}, lambda **k: SimpleNamespace(logits=logits))
    return [e.error_type for sentence in found for e in sentence["errors"]]


@pytest.mark.parametrize("text", [
    "There are less students in the class this year.",
    "The woman which lives next door is a nurse.",
    "She studies every day, she gets good grades.",
])
def test_rules_run_even_when_the_model_sees_nothing_wrong(text):
    assert types(text, 0.001) and UNKNOWN not in types(text, 0.001)


@pytest.mark.parametrize("text,error", [
    ("She don't like vegetables.", "Subject-verb agreement"),
    ("I have three brother.", "Missing -s ending"),
])
def test_agreement_and_missing_s_need_the_model_to_have_some_doubt(text, error):
    assert error in types(text, MODEL_DOUBT + 0.01)
    assert types(text, MODEL_DOUBT - 0.01) == []


def test_verb_tense_does_not_wait_for_the_model():
    assert types("Yesterday it rains all day.", 0.002) == ["Verb tense error"]


def test_the_model_speaks_only_when_nearly_sure():
    text = "He explained me the problem."   # wrong, and no rule covers it
    assert types(text, 0.99) == [UNKNOWN]
    assert types(text, SECOND_OPINION - 0.05) == []


@pytest.mark.parametrize("text", ["She don't like vegetables.", "She is a honest person."])   # a rule; the article checker
def test_no_second_opinion_on_top_of_an_explained_error(text):
    assert types(text, 0.99) and UNKNOWN not in types(text, 0.99)


def test_each_sentence_gets_its_own_opinion():
    assert types("He explained me the problem. I want that you help me.", 0.99) == [UNKNOWN, UNKNOWN]
