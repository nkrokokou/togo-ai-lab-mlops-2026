"""Explain classification changes in the controlled SMS encoding experiment."""

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import joblib

from check_drift import first_predictions, read_csv
from compare_sms_encoding import repair_encoding


def redact(text):
    return re.sub(r"(?:https?://\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b\S*\d\S*\b)", "[masque]", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lot", "csat", "journal", "model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    version = hashlib.sha256(args.model.read_bytes()).hexdigest()
    served = first_predictions(args.journal, version)

    lot = read_csv(args.lot)
    lot_ids = {row["id_avis"] for row in lot}
    if len(lot) != len(lot_ids) or lot_ids != set(served):
        raise ValueError("Expected a complete replay on the same lot.")
    sms = sorted(
        (row for row in lot if row["canal"] == "import_sms"),
        key=lambda row: datetime.fromisoformat(row["date_avis"]),
    )
    survey_rows = read_csv(args.csat)
    surveys = {row["id_avis"]: int(row["score_csat"]) for row in survey_rows}
    if len(surveys) != len(survey_rows) or any(not 1 <= score <= 5 for score in surveys.values()):
        raise ValueError("Invalid CSAT IDs or scores.")
    originals = [row["texte"].strip() for row in sms]
    candidates = [repair_encoding(text) for text in originals]
    fitted = joblib.load(args.model)
    vectorizer = fitted.named_steps["tfidf"]
    classifier = fitted.named_steps["classifier"]
    vocabulary = vectorizer.get_feature_names_out()
    labels = list(classifier.classes_)
    original_vectors = vectorizer.transform(originals)
    repaired_texts = [text for text, _ in candidates]
    repaired_vectors = vectorizer.transform(repaired_texts)
    before = classifier.predict(original_vectors)
    after = classifier.predict(repaired_vectors)
    if list(before) != [served[row["id_avis"]] for row in sms]:
        raise ValueError("The original predictions do not match the journal.")
    before_scores = classifier.predict_proba(original_vectors)
    after_scores = classifier.predict_proba(repaired_vectors)

    results = []
    for i, (old, new) in enumerate(zip(before, after)):
        if old == new:
            continue

        old_index = labels.index(old)
        new_index = labels.index(new)
        coefficient_gap = classifier.coef_[new_index] - classifier.coef_[old_index]
        intercept = classifier.intercept_[new_index] - classifier.intercept_[old_index]
        left, right = original_vectors[i], repaired_vectors[i]
        feature_before = dict(zip(left.indices, left.data))
        feature_after = dict(zip(right.indices, right.data))
        delta = right - left
        contributions = []
        for j, difference in zip(delta.indices, delta.data):
            effect = float(difference * coefficient_gap[j])
            situation = "gained" if j not in feature_before else "lost" if j not in feature_after else "reweighted"
            contributions.append((redact(vocabulary[j]), effect, situation))
        ranked = sorted(contributions, key=lambda item: item[1], reverse=True)

        margin_before = float((left @ coefficient_gap)[0] + intercept)
        margin_after = float((right @ coefficient_gap)[0] + intercept)
        if not margin_before <= 0 <= margin_after:
            raise RuntimeError("The pairwise margin did not cross the decision boundary.")
        if abs(sum(item[1] for item in ranked) - (margin_after - margin_before)) > 1e-8:
            raise RuntimeError("Feature effects do not reconcile to the margin change.")

        results.append({
            "case": len(results) + 1,
            "month": sms[i]["date_avis"][:7],
            "school": sms[i]["service"] == "Inscription scolaire en ligne",
            "text_repaired": redact(repaired_texts[i]),
            "before": str(old),
            "after": str(new),
            "before_scores": {str(label): round(float(score), 3) for label, score in zip(labels, before_scores[i])},
            "after_scores": {str(label): round(float(score), 3) for label, score in zip(labels, after_scores[i])},
            "pairwise_margin": [round(margin_before, 3), round(margin_after, 3)],
            "main_toward_new": [
                [name, round(effect, 3), situation] for name, effect, situation in ranked if effect > 0
            ][:6],
            "main_toward_old": [
                [name, round(effect, 3), situation]
                for name, effect, situation in reversed(ranked) if effect < 0
            ][:3],
            "csat": surveys.get(sms[i]["id_avis"]),
        })

    print(json.dumps(results, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
