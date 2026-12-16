"""Compare training, September, and the production replay without refitting."""

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np

from train_baseline import split_rows


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def first_predictions(journal: Path, expected_version: str) -> dict[str, str]:
    uri = journal.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as database:
        rows = database.execute("""
            SELECT id_avis, label, model_version FROM predictions
            JOIN (
                SELECT MIN(prediction_id) AS first_id FROM predictions GROUP BY id_avis
            ) AS first ON predictions.prediction_id = first.first_id
        """).fetchall()
    if any(version != expected_version for _, _, version in rows):
        raise ValueError("The journal contains first predictions from a different model version.")
    return {opinion: label for opinion, label, _ in rows}


def token_breakdown(rows, lengths, unknown_by_row, field) -> dict:
    groups = defaultdict(Counter)
    for row, length, unknown in zip(rows, lengths, unknown_by_row):
        counts = groups[row[field] or "<missing>"]
        counts["rows"] += 1
        counts["tokens"] += length
        counts["unknown_tokens"] += unknown
    return {
        group: {
            **counts,
            "unknown_token_share": (
                counts["unknown_tokens"] / counts["tokens"] if counts["tokens"] else None
            ),
        }
        for group, counts in sorted(groups.items())
    }


def profile(rows: list[dict], predictions, vectorizer) -> dict:
    texts = [row["texte"] for row in rows]
    preprocess = vectorizer.build_preprocessor()
    tokenize = vectorizer.build_tokenizer()
    vocabulary = vectorizer.vocabulary_
    lengths = []
    unknown_by_row = []
    for text in texts:
        tokens = tokenize(preprocess(text))
        lengths.append(len(tokens))
        unknown_by_row.append(sum(token not in vocabulary for token in tokens))

    token_count = sum(lengths)
    unknown_total = sum(unknown_by_row)
    vectors = vectorizer.transform(texts)
    return {
        "rows": len(rows),
        "categories": {
            "service": dict(Counter(row["service"] or "<missing>" for row in rows)),
            "canal": dict(Counter(row["canal"] or "<missing>" for row in rows)),
            "prediction": dict(Counter(predictions)),
        },
        "vocabulary_breakdown": {
            field: token_breakdown(rows, lengths, unknown_by_row, field)
            for field in ("service", "canal")
        },
        "missing_texts": sum(not text.strip() for text in texts),
        "token_count": token_count,
        "median_tokens": float(np.median(lengths)),
        "p90_tokens": float(np.quantile(lengths, 0.9)),
        "unknown_token_count": unknown_total,
        "unknown_token_share": unknown_total / token_count if token_count else None,
        "rows_with_unknown_token": sum(count > 0 for count in unknown_by_row),
        "rows_with_empty_vector": int(np.count_nonzero(vectors.getnnz(axis=1) == 0)),
    }


def categorical_change(before: dict, after: dict) -> dict:
    before_total = sum(before.values())
    after_total = sum(after.values())
    if not before_total or not after_total:
        raise ValueError("Both distributions must contain observations.")
    shifts = {
        category: after.get(category, 0) / after_total - before.get(category, 0) / before_total
        for category in sorted(before.keys() | after.keys())
    }
    return {
        "total_variation": sum(abs(shift) for shift in shifts.values()) / 2,
        "share_change_pp": {category: 100 * shift for category, shift in shifts.items()},
    }


def compare(before: dict, after: dict) -> dict:
    left = before["unknown_token_share"]
    right = after["unknown_token_share"]
    return {
        "categories": {
            category: categorical_change(counts, after["categories"][category])
            for category, counts in before["categories"].items()
        },
        "median_tokens_change": after["median_tokens"] - before["median_tokens"],
        "p90_tokens_change": after["p90_tokens"] - before["p90_tokens"],
        "unknown_tokens_change_pp": (
            100 * (right - left) if left is not None and right is not None else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "lot", "journal", "model", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()

    metrics = json.loads(args.model.with_name("metrics.json").read_text(encoding="utf-8"))
    training_file_hash = hashlib.sha256(args.training.read_bytes()).hexdigest()
    if training_file_hash != metrics["dataset_sha256"]:
        raise ValueError("The training data differs from the baseline run.")

    training, holdout, _, _ = split_rows(read_csv(args.training))
    if (len(training), len(holdout)) != (metrics["split"]["train"], metrics["split"]["test"]):
        raise ValueError("The training or holdout split differs from the baseline run.")

    model_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    served = first_predictions(args.journal, model_hash)
    production = read_csv(args.lot)
    ids = {row["id_avis"] for row in production}
    if len(ids) != len(production) or set(served) != ids:
        raise ValueError("The production CSV and journal must contain the same unique opinion IDs.")

    model = joblib.load(args.model)
    vectorizer = model.named_steps["tfidf"]
    groups = {
        "training": profile(training, model.predict([row["texte"] for row in training]), vectorizer),
        "2026-09": profile(holdout, model.predict([row["texte"] for row in holdout]), vectorizer),
    }
    months = defaultdict(list)
    for row in production:
        months[row["date_avis"][:7]].append(row)
    for month, rows in sorted(months.items()):
        groups[month] = profile(rows, [served[row["id_avis"]] for row in rows], vectorizer)

    reference = ["training", "2026-09"]
    production_months = sorted(months)
    pairs = [(left, right) for left in reference for right in production_months]
    pairs.extend(zip(production_months, production_months[1:]))
    result = {
        "model_version": model_hash,
        "training_dataset_sha256": training_file_hash,
        "production_dataset_sha256": hashlib.sha256(args.lot.read_bytes()).hexdigest(),
        "profiles": groups,
        "comparisons": [
            {"from": left, "to": right, **compare(groups[left], groups[right])}
            for left, right in pairs
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote drift profiles for {', '.join(groups)}.")


if __name__ == "__main__":
    main()
