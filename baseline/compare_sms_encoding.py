"""Compare an in-memory encoding repair to the original SMS predictions."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import joblib

from check_drift import first_predictions, read_csv


MARKERS = ("Ã", "Â", "â€", "�")
SCHOOL = "Inscription scolaire en ligne"
LABELS = ("negatif", "neutre", "positif")


def marker_count(text: str) -> int:
    return sum(text.count(marker) for marker in MARKERS)


def repair_encoding(text: str) -> tuple[str, str | None]:
    initial_markers = marker_count(text)
    if initial_markers == 0:
        return text, None

    for encoding in ("cp1252", "latin-1"):
        try:
            proposed = text.encode(encoding, errors="strict").decode("utf-8", errors="strict")
        except UnicodeError:
            continue
        # A strict decode cannot insert replacement characters.
        if marker_count(proposed) < initial_markers:
            return proposed, encoding

    return text, None


def text_coverage(texts, vectorizer) -> tuple[dict, Counter]:
    preprocess = vectorizer.build_preprocessor()
    tokenize = vectorizer.build_tokenizer()
    all_tokens = Counter()
    unknown_tokens = Counter()
    with_unknown = 0
    for text in texts:
        tokens = tokenize(preprocess(text))
        unknown = [token for token in tokens if token not in vectorizer.vocabulary_]
        all_tokens.update(tokens)
        unknown_tokens.update(unknown)
        with_unknown += bool(unknown)

    total = all_tokens.total()
    vector_rows = vectorizer.transform(texts)
    return {
        "tokens": total,
        "unknown_tokens": unknown_tokens.total(),
        "unknown_token_share": unknown_tokens.total() / total if total else None,
        "opinions_with_unknown_token": with_unknown,
        "opinions_with_empty_vector": int((vector_rows.getnnz(axis=1) == 0).sum()),
    }, unknown_tokens


def summarize(records: list[dict], vectorizer) -> dict:
    before, tokens_before = text_coverage([row["before_text"] for row in records], vectorizer)
    after, tokens_after = text_coverage([row["after_text"] for row in records], vectorizer)
    diff = tokens_before - tokens_after
    original = Counter(row["before_label"] for row in records)
    repaired = Counter(row["after_label"] for row in records)
    pairs = Counter((row["before_label"], row["after_label"]) for row in records)
    return {
        "opinions": len(records),
        "opinions_with_markers": sum(marker_count(row["before_text"]) > 0 for row in records),
        "opinions_with_markers_after": sum(marker_count(row["after_text"]) > 0 for row in records),
        "repaired_by_encoding": dict(Counter(row["encoding"] for row in records if row["encoding"])),
        "before": {**before, "predicted_labels": dict(original)},
        "after": {**after, "predicted_labels": dict(repaired)},
        "changed_predictions": sum(count for (left, right), count in pairs.items() if left != right),
        "transition_matrix_rows_before_columns_after": {
            left: {right: pairs[left, right] for right in LABELS} for left in LABELS
        },
        "frequent_unknown_forms_remaining": [
            {"token": token, "occurrences": count}
            for token, count in tokens_after.most_common() if token.isalpha() and count >= 4
        ][:15],
        "frequent_unknown_forms_reduced": [
            {"token": token, "before": tokens_before[token], "after": tokens_after[token]}
            for token, count in diff.most_common() if token.isalpha() and count >= 4
        ][:15],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lot", "journal", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    version = hashlib.sha256(args.model.read_bytes()).hexdigest()
    served = first_predictions(args.journal, version)
    lot = read_csv(args.lot)
    ids = {row["id_avis"] for row in lot}
    if len(ids) != len(lot) or ids != set(served):
        raise ValueError("The production lot and the replay journal must have the same unique IDs.")

    sms = [row for row in lot if row["canal"] == "import_sms"]
    if not sms:
        raise ValueError("The production lot does not contain import_sms opinions.")
    original = [row["texte"].strip() for row in sms]
    candidates = [repair_encoding(text) for text in original]
    model = joblib.load(args.model)
    vectorizer = model.named_steps["tfidf"]

    before = model.predict(original)
    after = model.predict([text for text, _ in candidates])
    if list(before) != [served[row["id_avis"]] for row in sms]:
        raise ValueError("The original SMS predictions differ from the replay journal.")

    records = [
        {
            "before_text": text,
            "after_text": candidate,
            "encoding": encoding,
            "before_label": old,
            "after_label": new,
            "school": row["service"] == SCHOOL,
            "month": row["date_avis"][:7],
        }
        for row, text, (candidate, encoding), old, new in zip(sms, original, candidates, before, after)
    ]
    if any(row["before_label"] != row["after_label"] and not row["encoding"] for row in records):
        raise RuntimeError("A prediction changed despite identical input.")

    scopes = {
        "all_sms": records,
        "school_sms": [row for row in records if row["school"]],
        "other_services_sms": [row for row in records if not row["school"]],
    }
    for month in sorted({row["month"] for row in records}):
        scopes[month] = [row for row in records if row["month"] == month]

    result = {
        "model_version": version,
        "production_dataset_sha256": hashlib.sha256(args.lot.read_bytes()).hexdigest(),
        "original_predictions_match_journal": True,
        "groups": {key: summarize(group, vectorizer) for key, group in scopes.items() if group},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Compared {len(sms)} SMS with the fitted model; all original predictions match the journal.")


if __name__ == "__main__":
    main()
