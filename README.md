# ESL Error Detector

Flags and explains grammar errors in learner English. More than 30 rules over a spaCy dependency parse
find which error it is, which word is responsible, and why, in plain English. When no rule finds
anything, a fine-tuned RoBERTa classifier gives a second opinion and can mark the sentence as worth
another look. Many of the rules target errors I saw constantly while teaching English in Spain.

![demo](screenshots/ui_screenshot.png)

## How it works

1. **Article checks** on every sentence: a/an, missing, unnecessary and wrong-choice articles.
2. **Rules** on every sentence: they identify the error type and the exact token from the parse. Two that
   misread long sentences (agreement and missing -s) only count if the classifier has some doubt too.
3. **Second opinion.** When neither finds anything, the classifier is asked how likely an error is. At
   0.9 or more the sentence is marked for another look. The threshold is high because there's no
   explanation to give, and a wrong alarm would only confuse the learner.
4. **Output** maps each error to its tokens, highlighted in the web app with an explanation. A sentence
   to look at again gets a dotted line.

## What it catches

- **Agreement and form:** subject–verb agreement (including compound and elided subjects),
  pronoun case, irregular forms, missing plural -s after numbers, double comparatives
- **Tense and aspect:** tense errors, stative verbs in the continuous, *since / for / ago*
- **Verb patterns:** infinitive after a preposition, gerund after *stop, enjoy, avoid*…
- **Structure:** frequency-adverb position, misplaced modifiers, faulty parallelism, doubled
  subjects ("The teacher, she explained"), *I/me* order in lists, comma splices, double negatives
- **Word choice:** prepositions, *interested / interesting*, adjective vs adverb,
  *there / their / they're*, *your / you're*, *its / it's*, spelling

## Results

On the 204-sentence test suite (`python test_pipeline.py`): 101 of 101 errors caught and explained, no
clean sentence given a wrong explanation, and 1 of the 103 clean ones marked for another look. Outside
it, 12 of 250 correct everyday sentences (Tatoeba) and 71 of 250 from news (GlobalVoices) get a wrong
explanation, so it's better suited to learner writing than to journalism.

| Test (sentences) | Result | 95% Wilson interval |
|---|---|---|
| Errors in the suite caught and explained (101) | 100% | 96.3% to 100% |
| Clean suite sentences marked for another look (103) | 1.0% | 0.2% to 5.3% |
| Correct everyday sentences given a wrong explanation, Tatoeba (250) | 4.8% | 2.8% to 8.2% |
| Correct news sentences given a wrong explanation, GlobalVoices (250) | 28.4% | 23.2% to 34.3% |

The suite was written alongside the rules, so its 100% shows the rules do what they were built to do,
not how they'd score on new learner writing. The Tatoeba and GlobalVoices rows are the fairer test,
and they only measure false alarms; a held-out set of real learner errors is the missing piece.

The first classifier, a DistilBERT trained on W&I+LOCNESS (about 38k learner sentences with corrections), on
its held-out 20% split. The app used it until December 2026:

| Accuracy | F1 | Precision | Recall |
|---|---|---|---|
| 76.5% | 0.770 | 0.776 | 0.763 |

## A commercially licensed classifier

W&I+LOCNESS is released for research, so the classifier above can't ship in a product.
`src/build_c4_l1.py` builds training data from sources that allow commercial use, and
`src/train_classifier.py` trains RoBERTa-base on it (`configs/c4_l1_roberta.yaml`, about 45 minutes
on a Colab GPU). RoBERTa is cased, so it can see capitals, which DistilBERT-uncased couldn't.

- **160,000 C4_200M pairs:** web sentences with synthetic errors of every kind, and their
  corrections (Google's C4_200M, CC BY 4.0, on C4 text, ODC-BY). A pair is kept only when the
  corrected side passes strict checks, since web text isn't always clean.
- **90,000 Spanish-speaker errors** from `src/l1_errors.py`: 24 rules for transfer errors I heard
  constantly in class ("I am agree", "people is", "I have twenty years", "I like very much
  football", "for to learn"), each applied to a clean sentence from Tatoeba (CC BY 2.0 FR) or from
  C4. The rules are written so every result is wrong out of context, and the tests hold sentences
  they must leave alone. No rule makes more than 9% of the errors.
- Every example is a minimal pair: the same sentence with and without one error, so the model learns
  where errors are rather than which topics they come from. Both versions land in the same split
  (96/2/2), no sentence is used twice, and the 204 hand-written test-suite sentences are kept out.

Each run reports F1 on its own test split, recall on C4's errors and on the Spanish-speaker errors
separately, recall per rule, and how it does on the hand-written suite. The suite is the fair
comparison: at 0.25 the DistilBERT passes 99% of the suite's error sentences, but also 99% of the
clean ones, so the rules were doing all the work.

**Results** (trained on Colab, Dec 14, 2026; best checkpoint at step 10,000 of 15,000):

| | RoBERTa (now in the app) | DistilBERT (before) |
|---|---|---|
| F1 on its own held-out split | 0.881 | 0.770 |
| Telling the suite's 101 wrong sentences from its 103 clean ones (AUC; 0.5 is guessing) | **0.923** | 0.545 |
| Suite errors passed at 0.5 | 64% | 68% |
| Suite clean sentences passed at 0.5 | **2%** | 67% |

The two F1 scores come from different test sets, so compare the suite rows.

**It works beside the rules, not in front of them.** As a gate that decides when the rules run, it would cut the errors caught
on the suite from 101 to 69, because it misses comma splices, *fewer / less*, *who / which* and pronoun
case, which the rules catch. It catches what they don't: on 21 typical Spanish-speaker mistakes it never
saw in training ("He explained me the problem", "I want that you help me"), it flagged 16 and the rules 4,
and it flagged none of the corrected versions. On 250 correct Tatoeba sentences outside its training data
it flagged 2%. On 250 from GlobalVoices, whose translated news isn't always clean, it flagged 8%.

## Limits

The rules depend on the parser, and parsers are least reliable on short, heavily ungrammatical
sentences, which is exactly what learners write. Out of reach for now:

- errors that need context: a wrong tense with no time marker, or *peoples* meaning individuals
- coreference: *myself* for *me* needs to know what the pronoun refers to
- argument structure: "I was arguing the cashier" parses as valid English
- dialect: *on line* vs *in line* is standard in some varieties

Next: suggested corrections, and a token-level sequence-labelling model in place of the
classifier and rules, which would reach some of the errors above.

## Running it

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python app.py        # web app at http://localhost:5000
python demo.py       # terminal version

# the commercially licensed classifier
python src/build_c4_l1.py                                          # its data (about 20 minutes)
python src/train_classifier.py --config configs/c4_l1_roberta.yaml # on a GPU, e.g. the Helm's Training tab
pytest tests/
```

The trained model isn't in the repo (size). The app loads it from `results/c4_l1_roberta` (set in
`src/config.py`): copy a run's `best_model` folder there. `main.py` and `notebook/train_colab.ipynb` train the
earlier DistilBERT.

**Licence:** MIT ([LICENSE](LICENSE)). The commercially licensed classifier's data: C4_200M (CC BY
4.0), C4 text (ODC-BY) and Tatoeba (CC BY 2.0 FR), credited as their licences ask.
