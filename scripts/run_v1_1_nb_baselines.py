"""Train dependency-free word and character NB baselines on v1.1 development data."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v1_1/frozen/synthetic_v1_1_freeze_1/development_commands.csv"
FREEZE = ROOT / "data/v1_1/frozen/synthetic_v1_1_freeze_1/freeze_manifest.json"
OUTPUT = ROOT / "results/phase2/nb_development_v1_1"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    return [f"w:{t}" for t in tokens] + [f"b:{a}_{b}" for a, b in zip(tokens, tokens[1:])]


def chars(text: str) -> list[str]:
    folded = " " + " ".join(re.findall(r"[a-z0-9]+", text.casefold())) + " "
    return [f"c:{n}:{folded[i:i+n]}" for n in (3, 4, 5) for i in range(len(folded) - n + 1)]


class MultinomialNB:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, texts, labels, analyzer):
        self.analyzer = analyzer
        self.classes = sorted(set(labels))
        self.docs = Counter(labels)
        self.counts = {label: Counter() for label in self.classes}
        self.totals = Counter()
        vocab = set()
        for text, label in zip(texts, labels, strict=True):
            features = analyzer(text); self.counts[label].update(features); vocab.update(features)
        self.vocab_size = len(vocab)
        self.total_docs = len(labels)
        self.totals.update({label: sum(self.counts[label].values()) for label in self.classes})
        return self

    def predict_one(self, text):
        observed = Counter(self.analyzer(text))
        best_label, best_score = None, -math.inf
        for label in self.classes:
            score = math.log(self.docs[label] / self.total_docs)
            denominator = self.totals[label] + self.alpha * self.vocab_size
            counts = self.counts[label]
            score += sum(freq * math.log((counts[token] + self.alpha) / denominator)
                         for token, freq in observed.items())
            if score > best_score:
                best_label, best_score = label, score
        return best_label

    def predict(self, texts):
        return [self.predict_one(text) for text in texts]


def report(gold, predicted):
    labels = sorted(set(gold) | set(predicted))
    per_class = {}
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted, strict=True))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted, strict=True))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label or "<empty>"] = {"precision": precision, "recall": recall, "f1": f1,
                                         "support": sum(g == label for g in gold)}
    return {"accuracy": sum(g == p for g, p in zip(gold, predicted, strict=True)) / len(gold),
            "macro_precision": sum(v["precision"] for v in per_class.values()) / len(per_class),
            "macro_recall": sum(v["recall"] for v in per_class.values()) / len(per_class),
            "macro_f1": sum(v["f1"] for v in per_class.values()) / len(per_class),
            "classes": per_class}


def main():
    manifest = json.loads(FREEZE.read_text(encoding="utf-8"))
    if digest(DATA) != manifest["development"]["sha256"]:
        raise ValueError("Development file does not match frozen manifest")
    with DATA.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if any(r["split"] == "test" for r in rows):
        raise PermissionError("Protected test data found")
    train = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    if (len(train), len(validation)) != (3850, 825):
        raise ValueError("Unexpected development split")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions = {r["command_id"]: {"command_id": r["command_id"], "semantic_group_id": r["semantic_group_id"],
                                      "gold_action": r["action"], "gold_validity": r["validity"]}
                   for r in validation}
    metrics = {}
    for analyzer_name, analyzer in (("word_1_2gram", words), ("char_3_5gram", chars)):
        metrics[analyzer_name] = {}
        model_predictions = {}
        for target in ("action", "validity"):
            model = MultinomialNB(alpha=1.0).fit([r["command_text"] for r in train],
                                                  [r[target] for r in train], analyzer)
            predicted = model.predict([r["command_text"] for r in validation])
            model_predictions[target] = predicted
            metrics[analyzer_name][target] = report([r[target] for r in validation], predicted)
            for row, value in zip(validation, predicted, strict=True):
                predictions[row["command_id"]][f"{analyzer_name}_{target}"] = value
        exact = [pa == r["action"] and pv == r["validity"]
                 for r, pa, pv in zip(validation, model_predictions["action"], model_predictions["validity"], strict=True)]
        metrics[analyzer_name]["joint_exact_match"] = sum(exact) / len(exact)
    prediction_file = OUTPUT / "validation_predictions.csv"
    fields = list(next(iter(predictions.values())).keys())
    with prediction_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(predictions.values())
    summary = {"benchmark": "synthetic-v1.1-freeze-1 development-only",
               "dataset_scope": "researcher-authored controlled synthetic benchmark",
               "train_commands": len(train), "validation_commands": len(validation),
               "protected_test_read": False, "protected_test_predicted": False,
               "development_sha256": digest(DATA), "runner_sha256": digest(Path(__file__)),
               "predictions_sha256": digest(prediction_file), "models": metrics}
    (OUTPUT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, values in metrics.items():
        print(name, {"action_macro_f1": round(values["action"]["macro_f1"], 4),
                     "validity_macro_f1": round(values["validity"]["macro_f1"], 4),
                     "joint_exact_match": round(values["joint_exact_match"], 4)})


if __name__ == "__main__": main()
