# Roadmap

**Goal:** a grammar checker that explains learner errors the way a teacher would, good enough to be lang-feed's writing-feedback engine and to stand alone as a portfolio piece.

**Now:** the app runs on a commercially licensed classifier (Dec 14, 2026). The rules run on every sentence, and the classifier marks the ones they miss for another look (101/101 known errors caught, no clean sentence wrongly explained, 1 of 103 marked for another look). Next: close known gaps and package it so lang-feed can import it properly.

## 1. Classifier, rules and web app · Done
- DistilBERT sentence classifier fine-tuned on learner English (gate threshold 0.25); article checks always run
- About 25 rule-based checks that name the error and the word responsible, with explanations
- Token-level highlighting in the web app (`app.py`) and a CLI demo
- `test_pipeline.py`: 101 sentences with known errors, 103 clean ones

**Done when:** the test suite passes and the web app explains each flagged word. Reached.

## 2. A commercially licensed classifier · Done
- Training data that allows commercial use (W&I+LOCNESS is for research): 160,000 C4_200M pairs (CC BY 4.0) and 90,000 Spanish-speaker errors made by 24 transfer rules (`src/l1_errors.py`) on Tatoeba and C4 sentences, all as minimal pairs (`src/build_c4_l1.py`, data c4-l1-v1, on Drive) *(Dec 2026)*
- Tests for every rule, a list of sentences the rules must leave alone, and checks on the built data: no sentence in two splits, the suite held out, no rule over 20% (`tests/test_l1_errors.py`)
- RoBERTa-base trained on it (`src/train_classifier.py`, `configs/c4_l1_roberta.yaml`), reporting recall per source and per rule, and the gate's numbers on the 204-sentence suite. Baseline: the DistilBERT gate passes 99% of the suite's error sentences at 0.25 and 99% of its clean ones
- Trained *(Dec 14)*: suite AUC 0.923 against 0.545. It passes only 2% of clean sentences, but 67% of the errors at 0.25, so as a gate it takes the pipeline from 101 errors caught to 69. It does flag 16 of 21 unseen Spanish-speaker mistakes where the rules catch 4, including C-001 and C-002
- In the app beside the rules: they run on every sentence, and when none fires but the model is nearly sure (0.9 or more), the sentence is marked for another look *(done Dec 14; suite 101 of 101 caught, 1 clean sentence marked)*

**Done when:** a RoBERTa checkpoint trained only on commercially usable data beats the DistilBERT gate on the suite, and the app can load it. Reached, as a second opinion instead of a gate.

## 3. Close the known gaps · Next
- Fewer false alarms *(first cut done Dec 14)*: the "Vague pronoun reference" rule is gone, and agreement and missing -s need the model to have some doubt (0.05). Wrong explanations fell from 17 to 12 of 250 correct Tatoeba sentences and from 93 to 71 of 250 from GlobalVoices news. Verb tense stays as it was, because the model misses some real tense errors ("Yesterday it rains all day."). The biggest source left is the spelling check, mostly names and foreign words in news
- No rule explains "I am agree with you." (Sea trials case C-001): the app now marks it for another look, without saying why
- A listed rule that doesn't fire: "The film was very interested." (participial adjective, case C-002), also only marked
- The app's model is `results/c4_l1_roberta` *(settled Dec 14)*; the older `checkpoint-3000` and Drive's `checkpoint-1585` run are history
- Grow the test suite with every new miss, so fixes show up as numbers

**Done when:** C-001 and C-002 get an explanation, the test suite has grown, and one checkpoint is documented as the one the app uses.

## 4. Package it for lang-feed · Next
- Turn the repo into an installable package (`pyproject.toml`, a stable `analyze()` entry point) so lang-feed's ML service imports it instead of adding it to `sys.path`
- Return lang-feed's span-based `Feedback` shape directly, or document the adapter
- Pin the spaCy model version the rules were written against
- Model location from config (or the Hugging Face Hub), not a path inside this repo

**Done when:** lang-feed installs it from a path or git URL and its ML tests pass without any `sys.path` change.

## 5. Suggested corrections and more errors · Later
- Suggest a corrected sentence, not only the explanation
- More error types from real learner writing (the README's "Limitations" lists the hard ones: context-dependent tense, coreference, missing prepositions, dialect variation)
- Explore a token-level sequence-labelling model as a replacement for classifier and rules, measured on the same suite

**Done when:** corrections are offered for the most common categories, and any model change is compared against the rules on the same test suite.

## 6. Portfolio polish · Later
- README for outsiders: the teaching story, how it works, results on the test suite, limits
- A short demo (GIF or recording); optionally a Hugging Face Space
- LICENSE and a note on the training data's licence

**Done when:** someone new understands what it does and how well in two minutes from the README.
