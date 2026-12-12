"""The Spanish-L1 error rules (src/l1_errors.py) and the dataset they build (src/build_c4_l1.py).

The rule tests need spaCy's en_core_web_sm. The data tests run only once
data/processed/c4-l1-v1/manifest.json exists (venv/bin/python src/build_c4_l1.py).
"""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from build_c4_l1 import clean_sentence, norm, split_of  # noqa: E402
from l1_errors import RULES, corrupt  # noqa: E402

DATA = ROOT / "data/processed/c4-l1-v1"


@pytest.fixture(scope="module")
def nlp():
    spacy = pytest.importorskip("spacy")
    return spacy.load("en_core_web_sm", disable=["ner"])


# One clean sentence per rule, and the error it should get.
EXAMPLES = {
    "subject_drop": ("It is raining again today.", "Is raining again today."),
    "third_person": ("She works in a big hospital.", "She work in a big hospital."),
    "article_profession": ("My sister is a doctor.", "My sister is doctor."),
    "article_generic": ("Life is beautiful in the spring.", "The life is beautiful in the spring."),
    "age_have": ("My brother is twenty years old.", "My brother has twenty years."),
    "preposition": ("It depends on the weather.", "It depends of the weather."),
    "double_negative": ("I don't know anything about it.", "I don't know nothing about it."),
    "gerund_infinitive": ("I enjoy swimming in the sea.", "I enjoy to swim in the sea."),
    "question_no_do": ("Where do you live?", "Where you live?"),
    "uncountable_plural": ("She gave me some good advice.", "She gave me some good advices."),
    "very_much_order": ("I like this song very much.", "I like very much this song."),
    "double_comparative": ("This book is bigger than that one.", "This book is more big than that one."),
    "make_do": ("I have to do my homework tonight.", "I have to make my homework tonight."),
    "possessive_gender": ("She shook her head.", "She shook his head."),
    "people_singular": ("People are very friendly here.", "People is very friendly here."),
    "adjective_order": ("She has a red car.", "She has a car red."),
    "be_agree": ("I agree with you.", "I am agree with you."),
    "ed_ing": ("What an interesting book!", "What an interested book!"),
    "stative_progressive": ("I know the answer to that question.", "I am knowing the answer to that question."),
    "want_that": ("I want you to come with me.", "I want that you come with me."),
    "since_present": ("I have lived here for ten years.", "I live here since ten years."),
    "say_tell": ("She told me the truth.", "She said me the truth."),
    "comparative_that": ("He is taller than his father.", "He is taller that his father."),
}


def test_every_rule_has_an_example():
    assert set(EXAMPLES) | {"for_purpose"} == set(RULES)   # for_purpose picks "for" or "for to" at random


@pytest.mark.parametrize("rule", sorted(EXAMPLES))
def test_rule_makes_its_error(nlp, rule):
    clean, wrong = EXAMPLES[rule]
    assert RULES[rule](nlp(clean)) == wrong


def test_for_purpose(nlp):
    out = RULES["for_purpose"](nlp("I went to the shop to buy milk."))
    assert out in ("I went to the shop for buy milk.", "I went to the shop for to buy milk.")


# Sentences a rule must leave alone, because changing them gives good English (a false "error" teaches
# the classifier to flag correct sentences). Each was produced by an earlier version of the rule.
LEAVE_ALONE = [
    ("possessive_gender", "He will visit his uncle."),            # "He will visit her uncle." is fine
    ("possessive_gender", "He never talked about his past."),
    ("possessive_gender", "Tom held her hand."),
    ("ed_ing", "Both Tom and Mary were excited."),                 # "were exciting" is fine
    ("ed_ing", "Never was she so frightened."),
    ("ed_ing", "She had a surprised look on her face."),           # "a surprised look" is right as it is
    ("ed_ing", "It was a relaxing holiday."),                      # "a relaxed holiday" is fine
    ("ed_ing", "I am tired of waiting."),                          # "tiring of" is a verb
    ("question_no_do", "Do you like coffee?"),                     # "You like coffee?" is spoken English
    ("question_no_do", "Why don't you come?"),
    ("double_negative", "For the one who believes, no explanation is necessary: for the one who doesn't, "
                        "any explanation is too many."),
    ("double_negative", "If you don't come, anyone can take your seat."),
    ("double_negative", "I couldn't understand why any company would work that way."),   # "why no company" is fine
    ("article_generic", "You should not keep people waiting."),     # "the people" can be particular people
    ("article_generic", "I like music very much."),                 # "I like the music" is fine about a song
    ("article_profession", "It has been a part of my life."),       # "part of" needs no article
    ("be_agree", "Do you agree with me?"),                          # "Do you are agree" isn't a learner's error
]


@pytest.mark.parametrize("rule,sentence", LEAVE_ALONE)
def test_rule_leaves_good_english_alone(nlp, rule, sentence):
    assert RULES[rule](nlp(sentence)) is None


def test_possessive_gender_with_own_and_fixed_phrases(nlp):
    assert RULES["possessive_gender"](nlp("Tom is old enough to make his own decisions.")) == \
        "Tom is old enough to make her own decisions."
    assert RULES["possessive_gender"](nlp("Mary changed her mind at the last minute.")) == \
        "Mary changed his mind at the last minute."


def test_ed_ing_before_its_preposition(nlp):
    assert RULES["ed_ing"](nlp("He is frightened of dogs.")) == "He is frightening of dogs."
    assert RULES["ed_ing"](nlp("The film was boring.")) == "The film was bored."


def test_corrupt_keeps_the_capital_when_the_first_word_changes(nlp):
    others = {name: 5 for name in RULES if name != "for_purpose"}   # leave only for_purpose open
    doc = nlp("To determine its origin, we must go back to the middle ages.")
    rule, out = corrupt(doc, random.Random(0), others, cap_per_rule=5)
    # for_purpose picks "for" or "for to" at random; either way the sentence keeps its capital
    assert rule == "for_purpose" and out.startswith("For ") and "determine its origin" in out


def test_corrupt_respects_the_cap(nlp):
    doc = nlp("She works in a big hospital.")
    counts = {name: 5 for name in RULES}
    assert corrupt(doc, random.Random(0), counts, cap_per_rule=5) is None
    counts["third_person"] = 0
    assert corrupt(doc, random.Random(0), counts, cap_per_rule=5) == ("third_person", "She work in a big hospital.")


def test_clean_sentence():
    assert clean_sentence("I think we should leave before it rains.")
    assert not clean_sentence("this starts with a small letter and is long enough.")
    assert not clean_sentence("This is is the latest release of the app.")     # doubled word
    assert not clean_sentence("Visit www.example.com for more great deals today.")
    assert not clean_sentence("Too short.")


def test_split_keeps_pairs_together_and_is_stable():
    ids = [f"l1-{i}" for i in range(20000)]
    splits = [split_of(i, 42) for i in ids]
    assert splits == [split_of(i, 42) for i in ids]
    assert 0.015 < splits.count("test") / len(ids) < 0.025


needs_data = pytest.mark.skipif(not (DATA / "manifest.json").exists(), reason="run src/build_c4_l1.py first")


@pytest.fixture(scope="module")
def rows():
    out = {}
    for split in ("train", "validation", "test"):
        with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
            out[split] = [json.loads(line) for line in f]
    return out


@needs_data
def test_every_pair_is_whole_and_in_one_split(rows):
    where = {}
    for split, part in rows.items():
        for r in part:
            assert where.setdefault(r["pair"], split) == split, f"pair {r['pair']} is in two splits"
    for split, part in rows.items():
        labels = {}
        for r in part:
            labels.setdefault(r["pair"], []).append(r["label"])
        assert all(sorted(v) == [0, 1] for v in labels.values()), f"a pair in {split} isn't one error and one clean"


@needs_data
def test_no_sentence_in_two_splits(rows):
    seen = {split: {norm(r["text"]) for r in part} for split, part in rows.items()}
    assert not seen["train"] & seen["test"]
    assert not seen["train"] & seen["validation"]


@needs_data
def test_suite_is_held_out(rows):
    with open(DATA / "suite.jsonl", encoding="utf-8") as f:
        suite = {norm(json.loads(line)["text"]) for line in f}
    assert len(suite) > 150
    for part in rows.values():
        assert not suite & {norm(r["text"]) for r in part}


@needs_data
def test_no_rule_dominates_and_fields_are_there(rows):
    manifest = json.loads((DATA / "manifest.json").read_text())
    per_rule = manifest["sources"]["l1"]["per_rule"]
    total = sum(per_rule.values())
    assert max(per_rule.values()) / total < 0.2
    r = rows["test"][0]
    assert set(r) >= {"text", "label", "source", "rule", "pair", "carrier"}
