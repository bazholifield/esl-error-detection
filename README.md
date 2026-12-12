# ESL Error Detector

Flags and explains grammar errors in learner English. A fine-tuned DistilBERT classifier decides
whether a sentence probably contains an error; about 25 rules over a spaCy dependency parse then
find which error it is, which word is responsible, and why, in plain English. Many of the rules
target errors I saw constantly while teaching English in Spain.

![demo](screenshots/ui_screenshot.png)

## How it works

1. **Classifier.** DistilBERT fine-tuned on W&I+LOCNESS (about 38k learner sentences with corrections)
   predicts error / no error. The threshold is 0.25, well below the F1-optimal one, so nearly every
   flawed sentence reaches the rules. A false alarm costs nothing: a sentence only shows an error
   if a rule fires on it.
2. **Article checks** run on every sentence regardless of the classifier: a/an, missing,
   unnecessary and wrong-choice articles.
3. **Rules** identify the error type and the exact token from the parse.
4. **Output** maps each error to its tokens, highlighted in the web app with an explanation.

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

Held-out 20% split, 5 epochs on a Colab GPU:

| Accuracy | F1 | Precision | Recall |
|---|---|---|---|
| 76.5% | 0.770 | 0.776 | 0.763 |

## A commercially licensed classifier (ready to train)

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
separately, recall per rule, and the gate's numbers on the hand-written suite. The suite is the fair
comparison: the DistilBERT gate above lets through 99% of the suite's error sentences at 0.25, but
also 99% of the clean ones, so today the rules do all the work.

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

The trained checkpoint isn't in the repo (size). Train with `python main.py` or, faster, with
`notebook/train_colab.ipynb` on a GPU.

**Licence:** MIT ([LICENSE](LICENSE)). The commercially licensed classifier's data: C4_200M (CC BY
4.0), C4 text (ODC-BY) and Tatoeba (CC BY 2.0 FR), credited as their licences ask.
