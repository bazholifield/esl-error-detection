import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
# The commercially licensed RoBERTa (configs/c4_l1_roberta.yaml). The earlier DistilBERT, trained on
# W&I+LOCNESS for research use, is in results/results/checkpoint-3000.
CHECKPOINT_PATH = os.path.join(RESULTS_DIR, "c4_l1_roberta")

WI_LOCNESS_DATASET = "512duncanl/wi_locness_detokenized"
