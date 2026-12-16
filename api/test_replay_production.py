"""Regression tests for replay ordering and interrupted requests."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from replay_production import load_opinions, replay


class ReplayTest(unittest.TestCase):
    def production_csv(self, rows):
        folder = self.enterContext(TemporaryDirectory())
        source = Path(folder) / "production.csv"
        with source.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("id_avis", "date_avis", "texte"))
            writer.writerows(rows)
        return source

    def test_sort_is_chronological_and_stable_at_equal_dates(self):
        source = self.production_csv([
            ("B", "2026-10-02 10:00:00", "Second jour"),
            ("A2", "2026-10-01 10:00:00", "Premier jour"),
            ("A1", "2026-10-01 10:00:00", "Même heure"),
        ])
        self.assertEqual([row["id_avis"] for row in load_opinions(source)], ["A2", "A1", "B"])

    def test_duplicate_ids_are_rejected_before_http(self):
        source = self.production_csv([
            ("A", "2026-10-01 10:00:00", "Premier avis"),
            ("A", "2026-10-02 10:00:00", "Avis dupliqué"),
        ])
        with patch("replay_production.httpx.Client") as client:
            with self.assertRaisesRegex(ValueError, "duplicate opinion ID"):
                replay(source, "http://localhost")
            client.assert_not_called()

    def test_failure_stops_replay_without_retrying_or_skipping(self):
        source = self.production_csv([
            ("C", "2026-10-03 10:00:00", "Troisième avis"),
            ("B", "2026-10-02 10:00:00", "Deuxième avis"),
            ("A", "2026-10-01 10:00:00", "Premier avis"),
        ])
        statuses = iter([httpx.Response(200), httpx.Response(
            200, json={"id_avis": "A", "prediction_id": 1, "model_version": "version"}
        ), httpx.Response(503)])

        def respond(_):
            return next(statuses)

        transport = httpx.MockTransport(respond)
        client = httpx.Client(base_url="http://localhost", transport=transport)
        with patch("replay_production.httpx.Client", return_value=client):
            with self.assertRaisesRegex(RuntimeError, "opinion 2 after 1 confirmations"):
                replay(source, "http://localhost")
        self.assertEqual(list(statuses), [])
