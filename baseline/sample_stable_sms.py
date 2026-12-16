"""Draw a reproducible blind sample from SMS with stable class predictions."""

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import joblib

from check_drift import first_predictions, read_csv
from compare_sms_encoding import repair_encoding


SCHOOL = "Inscription scolaire en ligne"
STRATA = (
    ("school", "repaired"),
    ("school", "unchanged_text"),
    ("other_services", "repaired"),
    ("other_services", "unchanged_text"),
)


def allocate(sizes, target):
    """Allocate proportionally and resolve leftover rows by largest remainder."""
    total = sum(sizes.values())
    if not 0 < target <= total:
        raise ValueError("The requested sample size must be positive and no larger than the population.")
    exact = {name: divmod(target * size, total) for name, size in sizes.items()}
    quotas = {name: integer for name, (integer, _) in exact.items()}
    remaining = target - sum(quotas.values())
    remainder_order = sorted(sizes, key=lambda name: (-exact[name][1], name))
    for name in remainder_order[:remaining]:
        quotas[name] += 1
    return quotas


def mask(text):
    return re.sub(
        r"(?:https?://\S+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b\S*\d\S*\b)",
        "[masque]",
        text,
    )


def prepare(lot_path, journal, model_path, target, seed):
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    served = first_predictions(journal, model_hash)
    lot = read_csv(lot_path)
    ids = {row["id_avis"] for row in lot}
    if len(ids) != len(lot) or ids != set(served):
        raise ValueError("The lot and journal must contain the same unique opinion IDs.")

    sms = sorted(
        (row for row in lot if row["canal"] == "import_sms"),
        key=lambda row: row["id_avis"],
    )
    originals = [row["texte"].strip() for row in sms]
    repaired = [repair_encoding(text) for text in originals]
    model = joblib.load(model_path)
    before = model.predict(originals).tolist()
    after = model.predict([text for text, _ in repaired]).tolist()
    if before != [served[row["id_avis"]] for row in sms]:
        raise ValueError("The initial SMS predictions differ from the replay.")

    groups = defaultdict(list)
    for row, left, right, (text, repair) in zip(sms, before, after, repaired):
        if left != right:
            continue
        stratum = (
            "school" if row["service"] == SCHOOL else "other_services",
            "repaired" if repair else "unchanged_text",
        )
        groups[stratum].append({
            "source_id": row["id_avis"],
            "text": mask(text),
            "prediction": left,
            "stratum": list(stratum),
        })

    sizes = {key: len(groups[key]) for key in STRATA}
    quotas = allocate(sizes, target)
    rng = random.Random(seed)
    picked = [record for key in STRATA for record in rng.sample(groups[key], quotas[key])]
    rng.shuffle(picked)

    private_key = [
        {"id": f"STB-{index:02d}", **record} for index, record in enumerate(picked, start=1)
    ]
    blind = [{"id": row["id"], "text": row["text"]} for row in private_key]
    return blind, private_key, {
        "seed": seed,
        "all_sms": len(sms),
        "stable_sms": sum(sizes.values()),
        "change_in_class": len(sms) - sum(sizes.values()),
        "strata": [
            {"service": key[0], "encoding": key[1], "available": sizes[key], "drawn": quotas[key]}
            for key in STRATA
        ],
        "sample_size": len(blind),
        "unique_display_texts": len({row["text"] for row in blind}),
        "model_version": model_hash,
        "source_sha256": hashlib.sha256(lot_path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lot", "journal", "model", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    blind, key, summary = prepare(args.lot, args.journal, args.model, args.size, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        ("blind_rows.json", blind), ("comparison_key.json", key), ("sampling_summary.json", summary)
    ):
        (args.output / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
