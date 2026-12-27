"""Compare review classifiers on one fixed holdout. Defaults to a toy fixture."""
import csv
import sys
from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as source:
        return [(row["review"], row["label"]) for row in csv.DictReader(source)]


def group(rows):
    labels = defaultdict(set)
    for text, label in rows:
        text = " ".join(text.casefold().split())
        if not text or not label.strip():
            raise ValueError("Missing review or label")
        labels[text].add(label.strip())
    return labels


def compare(train, test):
    groups = group(train)
    held_out = group(test)
    if groups.keys() & held_out.keys():
        raise ValueError("Review overlap between train and test")
    if len(held_out) != len(test):
        raise ValueError("Duplicate reviews in holdout")
    cleaned = [(text, next(iter(labels))) for text, labels in groups.items()
               if len(labels) == 1]
    raw = [(" ".join(text.casefold().split()), label.strip()) for text, label in train]
    x_test, y_test = zip(*[(text, next(iter(labels))) for text, labels in held_out.items()])
    classes = set(y_test)
    if len(classes) < 2 or any({y for _, y in rows} != classes for rows in (raw, cleaned)):
        raise ValueError("All partitions need matching classes and at least two labels")
    for variant, rows in [("original", raw), ("deduplicated", cleaned)]:
        x, y = zip(*rows)
        for model in (LogisticRegression(max_iter=2000), LinearSVC(random_state=42)):
            pipeline = make_pipeline(TfidfVectorizer(), model)
            predictions = pipeline.fit(x, y).predict(x_test)
            score = f1_score(y_test, predictions, average="macro", zero_division=0)
            print(variant, type(model).__name__, len(rows), len(test), f"{score:.3f}")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        train, test = map(load, sys.argv[1:])
    elif len(sys.argv) == 1:
        print("Synthetic smoke test only")
        train = [("great issue", "pos"), ("great issue", "pos"),
                 ("excellent writing", "pos"), ("clear reporting", "pos"),
                 ("dull issue", "neg"), ("weak writing", "neg"),
                 ("poor reporting", "neg")]
        test = [("great writing", "pos"), ("poor issue", "neg"),
                ("excellent issue", "pos"), ("dull reporting", "neg")]
    else:
        sys.exit("Usage: python compare.py [train.csv test.csv]")
    print("variant classifier train_rows test_rows macro_F1")
    compare(train, test)
