"""Train the error / no-error sentence classifier from a config (the Helm's Training tab runs this).

    venv/bin/python src/train_classifier.py --config configs/c4_l1_roberta.yaml

Data: data/processed/c4-l1-v1 from src/build_c4_l1.py (C4_200M plus Spanish-L1 errors; labels 0 OK,
1 ERR, the order pipeline.py and app.py expect). The best checkpoint by validation F1 is saved as
<output_dir>/best_model, loadable the way app.py loads CHECKPOINT_PATH.

At the end it reports, on top of the usual test metrics:
  per source      recall on C4's errors and on the Spanish-L1 errors, separately
  per rule        recall for each L1 rule (which Spanish-speaker errors it misses)
  suite           your 204 hand-written sentences from test_pipeline.py, at the app's gate threshold
                  (0.25: share of error sentences that reach the rules, and clean ones that get through
                  the gate) and at 0.5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

try:  # live curves when launched from the Helm (helm/training/launch.py); a no-op otherwise
    from helm_metrics import emit
except ImportError:
    def emit(record):
        pass

LABELS = {0: "OK", 1: "ERR"}


class Rows(torch.utils.data.Dataset):
    def __init__(self, rows, tok, max_length):
        self.rows = rows
        self.enc = tok([r["text"] for r in rows], truncation=True, max_length=max_length)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.rows[i]["label"]
        return item


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    probs = torch.softmax(torch.tensor(logits), -1)[:, 1].numpy()
    return {"accuracy": float((preds == labels).mean()), "f1": f1_score(labels, preds),
            "precision": precision_score(labels, preds), "recall": recall_score(labels, preds),
            "auc": roc_auc_score(labels, probs)}


@torch.inference_mode()
def p_error(model, tok, texts, max_length, device, batch=64):
    model.eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(device)
        out += torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().tolist()
    return np.array(out)


def breakdown(model, tok, rows, suite, max_length, device, threshold) -> dict:
    probs = p_error(model, tok, [r["text"] for r in rows], max_length, device)
    result = {}
    for source in ("c4", "l1"):
        idx = [i for i, r in enumerate(rows) if r["source"] == source and r["label"] == 1]
        if idx:
            result[f"test_recall_{source}"] = float((probs[idx] >= 0.5).mean())
    for rule in sorted({r["rule"] for r in rows if r["source"] == "l1" and r["label"] == 1}):
        idx = [i for i, r in enumerate(rows) if r["rule"] == rule]
        result[f"rule_recall_{rule}"] = float((probs[idx] >= 0.5).mean())
    sp = p_error(model, tok, [s["text"] for s in suite], max_length, device)
    err = np.array([s["label"] == 1 for s in suite])
    for t in (threshold, 0.5):  # test_ prefix: the Helm's run view shows test_ metrics as result tiles
        result[f"test_suite_recall_at_{t}"] = float((sp[err] >= t).mean())
        result[f"test_suite_false_alarms_at_{t}"] = float((sp[~err] >= t).mean())
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(open(ap.parse_args().config))
    data, out = Path(cfg["data_dir"]), Path(cfg["output_dir"])
    max_length = cfg.get("max_length", 96)
    torch.manual_seed(cfg.get("seed", 42))

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=2, id2label=LABELS, label2id={v: k for k, v in LABELS.items()})
    rows = {s: read_jsonl(data / f"{s}.jsonl") for s in ("train", "validation", "test")}
    if cfg.get("max_train_rows"):
        rows["train"] = rows["train"][:cfg["max_train_rows"]]
    train, val, test = (Rows(rows[s], tok, max_length) for s in ("train", "validation", "test"))
    print(f"rows: train {len(train)}, validation {len(val)}, test {len(test)}")

    args = TrainingArguments(
        output_dir=str(out), num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"] * 2,
        warmup_steps=cfg.get("warmup_ratio", 0.06), weight_decay=cfg.get("weight_decay", 0.01),
        eval_strategy="steps", eval_steps=cfg.get("eval_steps", 2000), save_strategy="steps",
        save_steps=cfg.get("eval_steps", 2000), save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="f1", greater_is_better=True, fp16=torch.cuda.is_available(),
        seed=cfg.get("seed", 42), report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.get("patience", 4))])
    trainer.train()

    best = out / "best_model"
    trainer.save_model(str(best))
    tok.save_pretrained(str(best))
    trainer.remove_callback(EarlyStoppingCallback)
    final = trainer.evaluate(test, metric_key_prefix="test")
    suite = read_jsonl(data / "suite.jsonl")
    final.update(breakdown(trainer.model, tok, rows["test"], suite, max_length, trainer.args.device,
                           cfg.get("threshold", 0.25)))
    emit({k: v for k, v in final.items() if isinstance(v, (int, float))})
    print(json.dumps(final, indent=2))
    (out / "test_results.json").write_text(json.dumps(final, indent=2))
    (best / "training_data.json").write_text(json.dumps({"data": cfg["data_dir"], "labels": LABELS,
                                                         "gate_threshold": cfg.get("threshold", 0.25)}, indent=2))


if __name__ == "__main__":
    main()
