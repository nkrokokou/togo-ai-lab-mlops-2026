"""Check drift diagnostics, including new categories and journal integrity."""

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.feature_extraction.text import TfidfVectorizer

from check_drift import categorical_change, first_predictions, profile
from train_baseline import split_rows


class DriftTest(unittest.TestCase):
    def test_split_keeps_same_reference_and_removes_held_out_text(self):
        rows = [
            {"date_avis": "2026-08-01", "texte": "Déjà là"},
            {"date_avis": "2026-08-02", "texte": "Avis distinct"},
            {"date_avis": "2026-09-01", "texte": "deja la"},
            {"date_avis": "2026-10-01", "texte": "Lot production"},
        ]
        train, holdout, train_candidates, normalized_holdout = split_rows(rows)
        self.assertEqual(train, [rows[1]])
        self.assertEqual(holdout, [rows[2]])
        self.assertEqual(len(train_candidates), 2)
        self.assertEqual(normalized_holdout, {"deja la"})

    def test_distribution_distance_includes_categories_missing_from_either_group(self):
        result = categorical_change({"A": 5, "B": 5}, {"B": 4, "C": 6})
        self.assertAlmostEqual(result["total_variation"], 0.6)
        self.assertAlmostEqual(result["share_change_pp"]["A"], -50)
        self.assertAlmostEqual(result["share_change_pp"]["C"], 60)
        identical = categorical_change({"A": 1, "B": 1}, {"A": 10, "B": 10})
        self.assertEqual(identical["total_variation"], 0)

    def test_profile_counts_unknown_tokens_and_empty_vectors(self):
        vectorizer = TfidfVectorizer(strip_accents="ascii", min_df=2, ngram_range=(1, 2))
        vectorizer.fit(["service utile", "service utile"])
        rows = [
            {"texte": "Sérvice nouveau", "service": "A", "canal": "web"},
            {"texte": "inconnu", "service": "B", "canal": ""},
        ]
        result = profile(rows, ["positif", "neutre"], vectorizer)
        self.assertEqual(result["token_count"], 3)
        self.assertEqual(result["unknown_token_share"], 2 / 3)
        self.assertEqual(result["rows_with_unknown_token"], 2)
        self.assertEqual(result["rows_with_empty_vector"], 1)
        self.assertEqual(result["categories"]["canal"]["<missing>"], 1)
        self.assertEqual(result["vocabulary_breakdown"]["service"]["A"]["unknown_token_share"], 0.5)

    def test_journal_rejects_other_model_version_and_uses_first_prediction(self):
        directory = self.enterContext(TemporaryDirectory())
        path = Path(directory) / "journal.sqlite3"
        with closing(sqlite3.connect(path)) as journal, journal:
            journal.executescript("""
                CREATE TABLE predictions (
                    prediction_id INTEGER PRIMARY KEY, id_avis TEXT, label TEXT, model_version TEXT
                );
                INSERT INTO predictions VALUES
                    (1, 'A', 'positif', 'reference'),
                    (2, 'A', 'negatif', 'later');
            """)
        self.assertEqual(first_predictions(path, "reference"), {"A": "positif"})
        with self.assertRaisesRegex(ValueError, "different model version"):
            first_predictions(path, "later")
