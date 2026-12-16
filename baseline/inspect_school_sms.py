"""Inspect lexical coverage and delayed scores inside the school and SMS segments."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib

from check_drift import first_predictions, read_csv


SCHOOL = "Inscription scolaire en ligne"
SMS = "import_sms"


def load_scores(source):
    result = {}
    for row in read_csv(source):
        opinion = row["id_avis"]
        score = int(row["score_csat"])
        if opinion in result or score not in range(1, 6):
            raise ValueError("Each delayed response must have a unique ID and a score of 1 to 5.")
        result[opinion] = score
    return result


def assess(rows, tokenize, preprocess, vocabulary, served, scores):
    stats = Counter()
    unknown_tokens = Counter()
    unknown_reviews = Counter()
    predictions = Counter()
    csat = Counter()
    csat_by_prediction = defaultdict(Counter)
    csat_by_coverage = defaultdict(Counter)
    for row in rows:
        text_tokens = tokenize(preprocess(row["texte"]))
        missing = [token for token in text_tokens if token not in vocabulary]
        label = served[row["id_avis"]]
        stats["tokens"] += len(text_tokens)
        stats["unknown_tokens"] += len(missing)
        stats["opinions_with_unknown"] += bool(missing)
        unknown_tokens.update(missing)
        unknown_reviews.update(set(missing))
        predictions[label] += 1
        if row["id_avis"] in scores:
            score = scores[row["id_avis"]]
            csat[score] += 1
            csat_by_prediction[label][score] += 1
            csat_by_coverage["with_unknown" if missing else "without_unknown"][score] += 1

    returned = sum(csat.values())
    ordered = sorted(unknown_reviews, key=lambda token: (-unknown_reviews[token], -unknown_tokens[token], token))
    return {
        "opinions": len(rows),
        "tokens": stats["tokens"],
        "unknown_tokens": stats["unknown_tokens"],
        "unknown_token_share": stats["unknown_tokens"] / stats["tokens"] if stats["tokens"] else None,
        "opinions_with_unknown": stats["opinions_with_unknown"],
        "predictions": dict(predictions),
        "responses": returned,
        "without_response": len(rows) - returned,
        "response_rate": returned / len(rows) if rows else None,
        "csat_scores": dict(csat),
        "csat_by_prediction": dict(csat_by_prediction),
        "csat_by_lexical_coverage": dict(csat_by_coverage),
        "frequent_unknown_tokens": [
            {"token": token, "occurrences": unknown_tokens[token], "opinions": unknown_reviews[token]}
            for token in ordered if token.isalpha() and unknown_reviews[token] >= 3
        ][:20],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lot", "csat", "journal", "model", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()

    model_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    served = first_predictions(args.journal, model_hash)
    scores = load_scores(args.csat)
    rows = read_csv(args.lot)
    ids = {row["id_avis"] for row in rows}
    if ids != set(served) or len(ids) != len(rows):
        raise ValueError("The lot and journal must contain the same unique opinion IDs.")
    if not set(scores).issubset(ids):
        raise ValueError("The delayed CSV contains responses that do not match the lot.")

    model = joblib.load(args.model)
    vectorizer = model.named_steps["tfidf"]
    tokenize = vectorizer.build_tokenizer()
    preprocess = vectorizer.build_preprocessor()
    groups = defaultdict(list)
    for row in rows:
        school = row["service"] == SCHOOL
        sms = row["canal"] == SMS
        key = ("school" if school else "other_services") + ("_sms" if sms else "_other_channels")
        groups[key].append(row)
        if school and sms:
            groups["school_sms_" + row["date_avis"][:7]].append(row)

    result = {
        "model_version": model_hash,
        "groups": {
            key: assess(group, tokenize, preprocess, vectorizer.vocabulary_, served, scores)
            for key, group in sorted(groups.items())
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Computed lexical coverage and delayed feedback by service and channel.")


if __name__ == "__main__":
    main()
