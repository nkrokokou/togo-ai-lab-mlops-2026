"""Check Prometheus counters, duration observations and bounded route labels."""

import os
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from sentiment_api import app


def read_samples(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }


def value(samples, name, status, *, route="/predict", method="POST", **extra):
    labels = {"method": method, "route": route, "status_code": str(status), **extra}
    return samples.get((name, tuple(sorted(labels.items()))), 0)


class MetricsTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        journal = Path(directory) / "predictions.sqlite3"
        self.enterContext(patch.dict(os.environ, {"SENTIMENT_DB_PATH": str(journal)}))
        self.client = self.enterContext(TestClient(app))

    def test_success_and_invalid_text_move_counters_and_histogram(self):
        before = read_samples(self.client)
        payload = {"id_avis": "TEST-METRICS-01", "text": "La demarche est facile."}
        self.assertEqual(self.client.post("/predict", json=payload).status_code, 200)
        self.assertEqual(self.client.post("/predict", json={"text": ""}).status_code, 422)
        after = read_samples(self.client)
        duration = "sentiment_http_request_duration_seconds"

        for status in (200, 422):
            with self.subTest(status=status):
                for name, extra in (
                    ("sentiment_http_requests_total", {}),
                    (duration + "_count", {}),
                    (duration + "_bucket", {"le": "+Inf"}),
                ):
                    self.assertEqual(
                        value(after, name, status, **extra) - value(before, name, status, **extra), 1
                    )
                self.assertGreater(value(after, duration + "_sum", status), 0)

        self.assertEqual(value(after, "sentiment_http_errors_total", 200), 0)
        self.assertEqual(value(after, "sentiment_http_errors_total", 422), 1)
        self.assertEqual(read_samples(self.client), after)
        self.assertFalse(any("/metrics" in dict(labels).values() for _, labels in after))

    def test_storage_failure_is_an_http_error(self):
        with (
            patch("sentiment_api.record_prediction", side_effect=sqlite3.OperationalError("test")),
            self.assertLogs("sentiment_api", level="ERROR"),
        ):
            response = self.client.post("/predict", json={"text": "Un avis."})
        self.assertEqual(response.status_code, 503)
        samples = read_samples(self.client)
        self.assertEqual(value(samples, "sentiment_http_errors_total", 503), 1)
        self.assertEqual(value(samples, "sentiment_http_request_duration_seconds_count", 503), 1)

    def test_unknown_routes_fold_into_one_label(self):
        for path in ("/not-a-route-1", "/not-a-route-2"):
            self.assertEqual(self.client.get(path).status_code, 404)
        samples = read_samples(self.client)
        self.assertEqual(
            value(samples, "sentiment_http_requests_total", 404, route="unmatched", method="GET"), 2
        )
        self.assertFalse(any("/not-a-route" in str(labels) for _, labels in samples))


if __name__ == "__main__":
    unittest.main()
