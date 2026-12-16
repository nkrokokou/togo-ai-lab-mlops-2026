"""Test the API, persistent journal, and delayed survey join."""

import hashlib
import os
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from csat_report import summarize_csat
from sentiment_api import DEFAULT_MODEL, app


class SentimentAPITest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.journal = Path(directory) / "predictions.sqlite3"
        self.enterContext(patch.dict(os.environ, {"SENTIMENT_DB_PATH": str(self.journal)}))

    def journal_rows(self):
        with closing(sqlite3.connect(self.journal)) as database:
            database.row_factory = sqlite3.Row
            return [
                dict(row) for row in database.execute("SELECT * FROM predictions ORDER BY prediction_id")
            ]

    def test_predict_persists_metadata_and_survives_restart(self):
        artifact = Path(os.environ.get("SENTIMENT_MODEL_PATH", DEFAULT_MODEL))
        expected_version = hashlib.sha256(artifact.read_bytes()).hexdigest()
        text = "La démarche a été facile et rapide."
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json(), {"status": "ready"})
            model_info = client.get("/model-info").json()
            self.assertEqual(model_info["model_version"], expected_version)
            self.assertEqual(model_info["labels"], ["negatif", "neutre", "positif"])
            response = client.post("/predict", json={"id_avis": "A-01", "text": text})
            self.assertEqual(response.status_code, 200)

        with TestClient(app):
            row, = self.journal_rows()
            self.assertEqual(
                set(row),
                {"prediction_id", "id_avis", "label", "model_version",
                 "predicted_at_utc", "text_length"},
            )
            self.assertEqual(response.json(), {
                "id_avis": "A-01", "prediction_id": row["prediction_id"],
                "label": "positif", "model_version": expected_version,
            })
            self.assertEqual(row["id_avis"], "A-01")
            self.assertEqual(row["label"], "positif")
            self.assertEqual(row["model_version"], expected_version)
            self.assertEqual(row["text_length"], len(text))
            self.assertEqual(datetime.fromisoformat(row["predicted_at_utc"]).tzinfo, timezone.utc)

    def test_text_only_request_gets_an_opinion_id(self):
        with TestClient(app) as client:
            response = client.post("/predict", json={"text": "Le site plante au moment du paiement."})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["id_avis"])
        self.assertEqual(body["label"], "negatif")
        self.assertEqual(self.journal_rows()[0]["id_avis"], body["id_avis"])

    def test_invalid_request_does_not_write_a_record(self):
        with TestClient(app) as client:
            for payload in ({"text": ""}, {"text": "   "}, {"id_avis": "   ", "text": "Avis valide"}):
                with self.subTest(payload=payload):
                    self.assertEqual(client.post("/predict", json=payload).status_code, 422)
        self.assertEqual(self.journal_rows(), [])

    def test_parallel_requests_for_one_opinion_are_all_retained(self):
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=4) as workers:
            def submit(_):
                return client.post("/predict", json={
                    "id_avis": "A-01", "text": "La démarche a été facile et rapide.",
                })
            responses = list(workers.map(submit, range(8)))
        self.assertEqual([response.status_code for response in responses], [200] * 8)
        self.assertEqual(len({response.json()["prediction_id"] for response in responses}), 8)
        self.assertEqual(len(self.journal_rows()), 8)

    def test_prediction_is_not_acknowledged_if_the_journal_fails(self):
        with TestClient(app) as client, patch(
            "sentiment_api.record_prediction", side_effect=sqlite3.OperationalError("test failure")
        ), self.assertLogs("sentiment_api", level="ERROR"):
            response = client.post("/predict", json={"id_avis": "A-01", "text": "Un avis valide"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.journal_rows(), [])

    def test_startup_fails_when_artifact_is_missing(self):
        missing = self.journal.parent / "missing.joblib"
        with patch.dict(os.environ, {"SENTIMENT_MODEL_PATH": str(missing)}):
            with self.assertRaisesRegex(RuntimeError, "Sentiment artifact not found"):
                with TestClient(app):
                    self.fail("Startup should not succeed with a missing artifact")

    def test_csat_join_uses_the_first_prediction_and_counts_unmatched_rows(self):
        with TestClient(app) as client:
            for opinion, text in (
                ("A-01", "La démarche a été facile et rapide."),
                ("A-01", "Le site plante au moment du paiement."),
                ("A-02", "Le site plante au moment du paiement."),
            ):
                self.assertEqual(client.post("/predict", json={"id_avis": opinion, "text": text}).status_code, 200)

        survey = self.journal.parent / "csat.csv"
        survey.write_text("id_avis,score_csat\nA-01,5\nA-03,1\n", encoding="utf-8")
        self.assertEqual(summarize_csat(self.journal, survey), {
            "logged_opinions": 2,
            "matched_opinions": 1,
            "logged_opinions_without_survey": 1,
            "share_of_logged_opinions_with_survey": 0.5,
            "survey_opinions": 2,
            "survey_opinions_without_prediction": 1,
            "matched_by_label_and_score": {"positif": {5: 1}},
        })

    def test_csat_rejects_duplicate_ids(self):
        with TestClient(app):
            pass
        survey = self.journal.parent / "csat.csv"
        survey.write_text("id_avis,score_csat\nA-01,5\nA-01,1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate opinion ID"):
            summarize_csat(self.journal, survey)


if __name__ == "__main__":
    unittest.main()
