"""Train a text-only sentiment baseline and evaluate it on a held-out month."""

import argparse
import csv
import hashlib
import json
import platform
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

import joblib
import numpy
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline


LABELS = ("negatif", "neutre", "positif")
TEST_START = date(2026, 9, 1)
TEST_END = date(2026, 10, 1)


def text_key(text):
    """Match the prototype's normalization when checking for overlap."""
    normalized = unicodedata.normalize("NFKD", text.lower())
    return normalized.encode("ascii", "ignore").decode("ascii").strip()


def split_rows(rows):
    """Reserve September and exclude overlapping normalized training texts."""
    cutoff = TEST_START
    test_end = TEST_END
    train_candidates = []
    test = []
    for row in rows:
        received = date.fromisoformat(row["date_avis"][:10])
        if received < cutoff:
            train_candidates.append(row)
        elif received < test_end:
            test.append(row)

    held_out_texts = {text_key(row["texte"]) for row in test}
    train = [
        row for row in train_candidates if text_key(row["texte"]) not in held_out_texts
    ]
    return train, test, train_candidates, held_out_texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.data.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))

    train, test, train_candidates, held_out_texts = split_rows(rows)

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True, strip_accents="ascii", ngram_range=(1, 2), min_df=2
                ),
            ),
            ("classifier", LogisticRegression(C=10, max_iter=1000, random_state=0)),
        ]
    )

    train_labels = [row["label"] for row in train]
    actual = [row["label"] for row in test]
    model.fit([row["texte"] for row in train], train_labels)
    predicted = model.predict([row["texte"] for row in test])
    majority_label = Counter(train_labels).most_common(1)[0][0]

    metrics = {
        "dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "split": {
            "test_start": TEST_START.isoformat(),
            "test_end_exclusive": TEST_END.isoformat(),
            "train_before_overlap_filter": len(train_candidates),
            "removed_for_overlap": len(train_candidates) - len(train),
            "train": len(train),
            "test": len(test),
            "unique_normalized_test_texts": len(held_out_texts),
        },
        "macro_f1": f1_score(actual, predicted, labels=LABELS, average="macro"),
        "majority_baseline": {
            "label": majority_label,
            "macro_f1": f1_score(
                actual, [majority_label] * len(test), labels=LABELS, average="macro"
            ),
        },
        "per_class": classification_report(
            actual, predicted, labels=LABELS, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": LABELS,
        "confusion_matrix_rows_actual_columns_predicted": confusion_matrix(
            actual, predicted, labels=LABELS
        ).tolist(),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output / "sentiment.joblib", compress=3)
    report = json.dumps(metrics, ensure_ascii=False, indent=2)
    (args.output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
