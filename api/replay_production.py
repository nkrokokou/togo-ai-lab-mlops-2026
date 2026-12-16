"""Replay a production CSV sequentially through the sentiment API."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import httpx


def load_opinions(source: Path) -> list[dict]:
    with source.open(encoding="utf-8-sig", newline="") as table:
        rows = list(csv.DictReader(table))
    if not rows:
        raise ValueError("The production CSV has no opinions.")
    ids = set()
    for row in rows:
        opinion_id = row["id_avis"]
        if not opinion_id or not row["texte"].strip():
            raise ValueError("Every opinion must have an ID and non-empty text.")
        if opinion_id in ids:
            raise ValueError("The production CSV contains a duplicate opinion ID.")
        ids.add(opinion_id)

    # Python's stable sort keeps the original file order for tied timestamps.
    return sorted(rows, key=lambda row: datetime.fromisoformat(row["date_avis"]))


def replay(source: Path, api_url: str) -> dict:
    opinions = load_opinions(source)
    last_prediction = 0
    model_version = None
    with httpx.Client(base_url=api_url, trust_env=False, timeout=15) as client:
        client.get("/health").raise_for_status()
        for count, opinion in enumerate(opinions, start=1):
            try:
                response = client.post(
                    "/predict", json={"id_avis": opinion["id_avis"], "text": opinion["texte"]}
                )
                if response.status_code != 200:
                    raise ValueError(f"HTTP {response.status_code}")
                body = response.json()
                if body["id_avis"] != opinion["id_avis"]:
                    raise ValueError("The API returned a different opinion ID.")
                if body["prediction_id"] <= last_prediction:
                    raise ValueError("Prediction IDs did not increase during the replay.")
                if count == 1:
                    model_version = body["model_version"]
                if body["model_version"] != model_version:
                    raise ValueError("The served model changed during the replay.")
                last_prediction = body["prediction_id"]
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                raise RuntimeError(
                    f"Replay stopped on opinion {count} after {count - 1} confirmations. "
                    "Check the server and use a fresh journal for any full redo."
                ) from error

    return {
        "http_200": len(opinions),
        "first_original_date": opinions[0]["date_avis"],
        "last_original_date": opinions[-1]["date_avis"],
        "model_version": model_version,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lot", type=Path, required=True)
    parser.add_argument("--url", required=True)
    arguments = parser.parse_args()
    print(json.dumps(replay(arguments.lot, arguments.url), indent=2))


if __name__ == "__main__":
    main()
