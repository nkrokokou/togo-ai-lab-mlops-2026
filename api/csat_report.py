"""Join delayed survey scores to the first recorded prediction per opinion."""

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path


def summarize_csat(journal: Path, survey: Path) -> dict:
    by_label_and_score = defaultdict(Counter)
    seen_ids = set()
    matched = 0
    journal_uri = journal.resolve().as_uri() + "?mode=ro"
    with (
        closing(sqlite3.connect(journal_uri, uri=True)) as database,
        survey.open(encoding="utf-8-sig", newline="") as source,
    ):
        database.execute("BEGIN")
        for row in csv.DictReader(source):
            opinion = row["id_avis"]
            score = int(row["score_csat"])
            if not opinion or score not in range(1, 6):
                raise ValueError("Each survey row must have an opinion ID and a score from 1 to 5.")
            if opinion in seen_ids:
                raise ValueError("Duplicate opinion ID in delayed surveys.")
            seen_ids.add(opinion)
            first = database.execute(
                """
                SELECT label FROM predictions
                WHERE id_avis = ?
                ORDER BY prediction_id
                LIMIT 1
                """,
                (opinion,),
            ).fetchone()
            if first is not None:
                matched += 1
                by_label_and_score[first[0]][score] += 1

        logged_opinions = database.execute(
            "SELECT COUNT(DISTINCT id_avis) FROM predictions"
        ).fetchone()[0]

    return {
        "logged_opinions": logged_opinions,
        "matched_opinions": matched,
        "logged_opinions_without_survey": logged_opinions - matched,
        "share_of_logged_opinions_with_survey": (
            matched / logged_opinions if logged_opinions else None
        ),
        "survey_opinions": len(seen_ids),
        "survey_opinions_without_prediction": len(seen_ids) - matched,
        "matched_by_label_and_score": dict(by_label_and_score),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--csat", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(summarize_csat(arguments.db, arguments.csat), indent=2))


if __name__ == "__main__":
    main()
