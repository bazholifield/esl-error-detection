"""Build the error / no-error sentence dataset from sources that allow commercial use.

    venv/bin/python src/build_c4_l1.py          # writes data/processed/c4-l1-v1/ (about 20 minutes)

Two halves, each made of minimal pairs (the same sentence with and without one error), so the
classifier learns where errors are rather than which websites or topics they come from:

  c4   C4_200M (Stahlberg and Kumar 2021; edits CC BY 4.0, text from C4, ODC-BY): web sentences with
       synthetic errors of every kind (spelling, agreement, word order, punctuation) and their
       corrected versions. A sample of three shards (data/raw/c4_200m/, fetched from the pre-paired copy
       on Hugging Face). The corrected side is web text and not always clean ("This is is the latest
       release"), so a pair is kept only when its corrected side passes strict checks.
  l1   Errors Spanish speakers make (src/l1_errors.py: 24 rules, from "She is teacher" to "I have
       twenty years"), applied to clean English sentences, whose originals are the clean side. The
       sentences ("carriers") come from Tatoeba first (CC BY 2.0 FR, the OPUS file the MT project
       already has): short everyday sentences like a learner's. Tatoeba runs out at about 40,000 pairs,
       so the rest come from C4_200M corrected sentences the c4 half didn't use: longer web sentences,
       so the errors also appear in the kind of text the c4 half has.

Labels: 0 = OK, 1 = ERR (the order pipeline.py and the app expect).
Split by pair: both versions of a sentence land in the same split (train 96%, validation 2%, test 2%).
The 204 sentences of test_pipeline.py (your hand-written suite) are kept out of every split and saved
as suite.jsonl, so training can report how the classifier does on them.

Output (data/processed/c4-l1-v1/): train.jsonl, validation.jsonl, test.jsonl ({"text", "label",
"source", "rule", "pair", "carrier"}), suite.jsonl, manifest.json (counts per source and rule, licences),
samples.md (random pairs per rule for a human check).
"""
import argparse
import ast
import gzip
import hashlib
import io
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TATOEBA = ROOT.parent / "mt_transformer_model/spanish-english-transformer/data/data/opus/Tatoeba.zip"
C4_DIR = ROOT / "data/raw/c4_200m"
JUNK = re.compile(r"https?://|www\.|@|\[|\]|\||[{}<>]|\.{3,}|#|\d{4,}|^\W|^\d")


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def clean_sentence(s: str, min_words=4, max_words=35) -> bool:
    """A sentence a learner might write: starts with a capital, ends with . ! or ?, no markup, no
    doubled words, mostly letters."""
    words = s.split()
    if not min_words <= len(words) <= max_words or JUNK.search(s):
        return False
    if not s[0].isupper() or s[-1] not in ".!?" or not s.isascii():
        return False
    if re.search(r"\b(\w+) \1\b", s, re.I):
        return False
    return sum(c.isalpha() for c in s) / len(s) > 0.75


def c4_pairs(limit: int, rng: random.Random):
    """(error sentence, corrected sentence) from the C4_200M sample, corrected side checked: the first
    `limit` after shuffling, and the corrected sentences of the rest (spare carriers for the l1 half)."""
    out, read, kept, seen = [], 0, Counter(), set()
    for path in sorted(C4_DIR.glob("*.tsv.gz")):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                read += 1
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 2:
                    continue
                bad, good = (" ".join(p.split()) for p in parts)
                if bad == good or not clean_sentence(good):
                    kept["corrected side failed checks"] += 1
                    continue
                if not bad or abs(len(bad.split()) - len(good.split())) > 6 or not bad.isascii():
                    kept["too different or not ASCII"] += 1
                    continue
                if norm(good) in seen:   # one pair per corrected sentence, so no sentence is in two splits
                    kept["duplicate"] += 1
                    continue
                seen.add(norm(good))
                out.append((bad, good))
    rng.shuffle(out)
    return out[:limit], [good for _, good in out[limit:]], {"read": read, "rejected": dict(kept), "usable": len(out)}


def tatoeba_english() -> list[str]:
    z = zipfile.ZipFile(TATOEBA)
    with io.TextIOWrapper(z.open("Tatoeba.en-es.en"), encoding="utf-8") as f:
        seen, out = set(), []
        for line in f:
            s = " ".join(line.split())
            k = norm(s)
            if k not in seen and clean_sentence(s, min_words=3, max_words=30):
                seen.add(k)
                out.append(s)
    return out


def suite_sentences() -> list[tuple[str, int, str]]:
    """POSITIVE and NEGATIVE from test_pipeline.py, read without running it (it loads the model)."""
    tree = ast.parse((ROOT / "test_pipeline.py").read_text(encoding="utf-8"))
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("POSITIVE", "NEGATIVE"):
            label = 1 if node.targets[0].id == "POSITIVE" else 0
            for item in ast.literal_eval(node.value):
                text = item[0] if isinstance(item, (tuple, list)) else item
                out.append((text, label, item[1] if isinstance(item, (tuple, list)) and len(item) > 1 else ""))
    return out


def split_of(pair_id: str, seed: int) -> str:
    h = int(hashlib.sha1(f"{seed}:{pair_id}".encode()).hexdigest(), 16) % 100
    return "validation" if h < 2 else "test" if h < 4 else "train"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data/processed/c4-l1-v1"))
    ap.add_argument("--c4-pairs", type=int, default=160000)
    ap.add_argument("--l1-pairs", type=int, default=90000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    random.seed(args.seed)   # two rules (preposition, for_purpose) pick with the module's random

    suite = suite_sentences()
    held = {norm(t) for t, _, _ in suite}
    print(f"suite: {sum(l for _, l, _ in suite)} with errors, {sum(1 - l for _, l, _ in suite)} clean")

    rows = []
    # Every sentence, error or clean, is used once: two clean sentences can make the same error ("It is
    # impossible." and "It's impossible." both give "Is impossible."), and that copy could land in test.
    used = set()

    def taken(*texts):
        return any(norm(t) in held or norm(t) in used for t in texts)

    c4, spare, c4_stats = c4_pairs(args.c4_pairs, rng)
    for i, (bad, good) in enumerate(c4):
        if taken(bad, good):
            c4_stats["rejected"]["sentence already used"] = c4_stats["rejected"].get("sentence already used", 0) + 1
            continue
        used |= {norm(bad), norm(good)}
        rows += [{"text": bad, "label": 1, "source": "c4", "rule": "c4", "pair": f"c4-{i}", "carrier": "c4"},
                 {"text": good, "label": 0, "source": "c4", "rule": "", "pair": f"c4-{i}", "carrier": "c4"}]
    c4_kept = sum(1 for r in rows if r["source"] == "c4") // 2
    print(f"c4: {c4_stats}, kept {c4_kept} pairs", flush=True)

    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    from l1_errors import corrupt
    tatoeba = [s for s in tatoeba_english() if norm(s) not in held]
    rng.shuffle(tatoeba)
    spare = [s for s in spare if norm(s) not in held and norm(s) not in used]
    counts: dict[str, int] = {}
    cap = int(args.l1_pairs * 0.09)   # no rule more than 9% of the L1 half
    n, per_carrier = 0, Counter()
    for carrier, sents in (("tatoeba", tatoeba), ("c4", spare)):
        for doc in nlp.pipe(sents, batch_size=1000):
            if n >= args.l1_pairs:
                break
            result = corrupt(doc, rng, counts, cap)
            if result is None:
                continue
            rule, bad = result
            if norm(bad) == norm(doc.text) or taken(bad, doc.text):
                counts[rule] -= 1   # corrupt() counted it
                continue
            used |= {norm(bad), norm(doc.text)}
            rows += [{"text": bad, "label": 1, "source": "l1", "rule": rule, "pair": f"l1-{n}", "carrier": carrier},
                     {"text": doc.text, "label": 0, "source": "l1", "rule": "", "pair": f"l1-{n}", "carrier": carrier}]
            n += 1
            per_carrier[carrier] += 1
        print(f"l1 after {carrier}: {n} pairs", flush=True)
    print(f"l1: {n} pairs ({dict(per_carrier)}); per rule {dict(sorted(counts.items()))}", flush=True)

    splits = {"train": [], "validation": [], "test": []}
    for r in rows:
        splits[split_of(r["pair"], args.seed)].append(r)
    for name, part in splits.items():
        rng.shuffle(part)
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "suite.jsonl", "w", encoding="utf-8") as f:
        for text, label, note in suite:
            f.write(json.dumps({"text": text, "label": label, "note": note}, ensure_ascii=False) + "\n")

    by_rule: dict[str, list] = {}
    for r in rows:
        if r["label"] == 1 and r["source"] == "l1":
            by_rule.setdefault(r["rule"], []).append(r)
    clean_of = {r["pair"]: r["text"] for r in rows if r["label"] == 0}
    lines = ["# c4-l1-v1 samples\n\nError version, then the clean twin.\n"]
    for rule in sorted(by_rule):
        lines.append(f"\n## {rule} ({len(by_rule[rule])})\n")
        for r in rng.sample(by_rule[rule], min(8, len(by_rule[rule]))):
            lines.append(f"- ERR ({r['carrier']}): {r['text']}\n  OK:  {clean_of[r['pair']]}\n")
    c4_err = [r for r in rows if r["source"] == "c4" and r["label"] == 1]
    lines.append("\n## c4\n")
    for r in rng.sample(c4_err, min(12, len(c4_err))):
        lines.append(f"- ERR: {r['text']}\n  OK:  {clean_of[r['pair']]}\n")
    (out / "samples.md").write_text("".join(lines), encoding="utf-8")

    manifest = {
        "built_by": "src/build_c4_l1.py", "seed": args.seed,
        "labels": {"0": "OK", "1": "ERR"},
        "sources": {
            "c4": {"what": "C4_200M synthetic GEC pairs, first 300,000 lines of shards 0, 4 and 8",
                   "url": "https://github.com/google-research-datasets/C4_200M-synthetic-dataset-for-grammatical-error-correction",
                   "copy_used": "https://huggingface.co/datasets/liweili/c4_200m",
                   "license": "edits CC BY 4.0; text from C4 (ODC-BY)", **c4_stats, "pairs": c4_kept},
            "l1": {"what": "Spanish-L1 errors from src/l1_errors.py on Tatoeba English sentences, then on "
                           "C4_200M corrected sentences the c4 half didn't use",
                   "url": "https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/moses/en-es.txt.zip",
                   "license": "CC BY 2.0 FR (Tatoeba), ODC-BY (C4 text); the rules are this project's code",
                   "pairs": n, "per_carrier": dict(per_carrier), "per_rule": dict(sorted(counts.items()))},
        },
        "commercial_use": "yes, with attribution to C4_200M (CC BY 4.0) and Tatoeba (CC BY 2.0 FR)",
        "split": "by pair, 96/2/2", "counts": {k: {"rows": len(v), "errors": sum(r["label"] for r in v)} for k, v in splits.items()},
        "suite": {"file": "suite.jsonl", "from": "test_pipeline.py", "errors": sum(l for _, l, _ in suite),
                  "clean": sum(1 - l for _, l, _ in suite)},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest["counts"]))
    print(f"wrote {out}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    main()
