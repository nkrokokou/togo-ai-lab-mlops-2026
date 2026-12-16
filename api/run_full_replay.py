"""Run and verify an isolated, chronological HTTP replay."""

import argparse
import csv
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import mkdtemp
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("api", "lot", "csat", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    api = args.api.resolve()
    lot = args.lot.resolve()
    csat = args.csat.resolve()
    output = args.output.resolve()
    sys.path.insert(0, str(api))
    from csat_report import summarize_csat
    from replay_production import load_opinions

    source_rows = load_opinions(lot)
    expected = [row["id_avis"] for row in source_rows]
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(mkdtemp(prefix="full-replay-", dir=output.parent))
    journal = scratch / "predictions.sqlite3"
    artifact = api.parent / "baseline-311" / "sentiment.joblib"
    environment = dict(os.environ, SENTIMENT_DB_PATH=str(journal), SENTIMENT_MODEL_PATH=str(artifact))
    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        port = probe.getsockname()[1]
    base = f"http://localhost:{port}"
    http = build_opener(ProxyHandler({}))

    with (scratch / "uvicorn.log").open("wb") as log:
        server = subprocess.Popen(
            [sys.executable, "-B", "-m", "uvicorn", "sentiment_api:app",
             "--host", "localhost", "--port", str(port), "--no-access-log"],
            cwd=api, env=environment, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    with http.open(base + "/health", timeout=1) as response:
                        assert json.load(response) == {"status": "ready"}
                    break
                except (OSError, URLError):
                    if server.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f"Uvicorn did not become ready. Check {log.name}.")
                    time.sleep(0.15)

            completed = subprocess.run(
                [sys.executable, "-B", str(api / "replay_production.py"),
                 "--lot", str(lot), "--url", base],
                check=True, text=True, capture_output=True, timeout=150,
            )
            replay = json.loads(completed.stdout)
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=6)

    with closing(sqlite3.connect(journal)) as database:
        rows = database.execute(
            "SELECT id_avis, label, model_version FROM predictions ORDER BY prediction_id"
        ).fetchall()
    actual = [row[0] for row in rows]
    assert actual == expected, "Persisted order differs from source chronology."
    assert len(set(actual)) == len(expected) == replay["http_200"]
    assert {row[2] for row in rows} == {replay["model_version"]}

    with csat.open(encoding="utf-8-sig", newline="") as source:
        survey_ids = {row["id_avis"] for row in csv.DictReader(source)}
    summary = summarize_csat(journal, csat)
    assert summary["matched_opinions"] == len(survey_ids.intersection(actual))
    assert summary["logged_opinions"] == len(actual)

    labels_by_id = {opinion: label for opinion, label, _ in rows}
    months = {}
    for opinion in source_rows:
        opinion_id = opinion["id_avis"]
        month = opinion["date_avis"][:7]
        group = months.setdefault(month, {"opinions": 0, "with_csat": 0, "predicted_labels": Counter()})
        group["opinions"] += 1
        group["with_csat"] += int(opinion_id in survey_ids)
        group["predicted_labels"][labels_by_id[opinion_id]] += 1

    result = {
        "replay": replay,
        "journal_verification": {
            "persisted_rows": len(rows),
            "distinct_opinion_ids": len(set(actual)),
            "matches_original_chronological_order": True,
            "timestamps_shared_by_additional_rows": (
                len(source_rows) - len({row["date_avis"] for row in source_rows})
            ),
        },
        "predicted_labels": dict(Counter(label for _, label, _ in rows)),
        "by_original_month": months,
        "csat": summary,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"journal": str(journal), "results": result}, indent=2))


if __name__ == "__main__":
    main()
