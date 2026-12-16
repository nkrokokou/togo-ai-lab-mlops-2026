"""Test guarded repairs and the metrics used by the SMS experiment."""

import unittest

from sklearn.feature_extraction.text import TfidfVectorizer

from compare_sms_encoding import repair_encoding, summarize


class EncodingExperimentTest(unittest.TestCase):
    def test_valid_unicode_remains_identical(self):
        text = "L’école a reçu le dossier. Âge requis : six ans."
        self.assertEqual(repair_encoding(text), (text, None))

    def test_cp1252_mojibake_is_repaired_without_a_second_change(self):
        expected = "Les pièces et le reçu sont disponibles."
        damaged = expected.encode("utf-8").decode("cp1252")
        self.assertEqual(repair_encoding(damaged), (expected, "cp1252"))
        self.assertEqual(repair_encoding(expected), (expected, None))

    def test_latin1_is_used_when_cp1252_cannot_represent_the_input(self):
        expected = "Áge déclaré"
        damaged = expected.encode("utf-8").decode("latin-1")
        self.assertEqual(repair_encoding(damaged), (expected, "latin-1"))

    def test_irreversible_or_mixed_input_is_kept_intact(self):
        for text in ("pi�ces manquantes", "École et reÃ§u"):
            with self.subTest(text=text):
                self.assertEqual(repair_encoding(text), (text, None))

    def test_summary_measures_oov_and_prediction_transitions_separately(self):
        vectorizer = TfidfVectorizer(strip_accents="ascii")
        vectorizer.fit(["reçu dossier", "autre avis"])
        records = [
            {
                "before_text": "reÃ§u dossier",
                "after_text": "reçu dossier",
                "encoding": "cp1252",
                "before_label": "neutre",
                "after_label": "positif",
            },
            {
                "before_text": "autre avis",
                "after_text": "autre avis",
                "encoding": None,
                "before_label": "neutre",
                "after_label": "neutre",
            },
        ]
        summary = summarize(records, vectorizer)
        self.assertGreater(summary["before"]["unknown_tokens"], 0)
        self.assertEqual(summary["after"]["unknown_tokens"], 0)
        self.assertEqual(summary["changed_predictions"], 1)
        self.assertEqual(summary["transition_matrix_rows_before_columns_after"]["neutre"]["positif"], 1)


if __name__ == "__main__":
    unittest.main()
