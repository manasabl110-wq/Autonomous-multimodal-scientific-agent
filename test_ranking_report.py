import csv
import os
import tempfile
import unittest

from literature.ranking_report import export_ranking_report


class TestRankingReport(unittest.TestCase):

    def setUp(self):
        self.results = {
            "average": {
                "accuracy": 1.0,
                "mrr": 1.0,
                "hit_rate_at_3": 1.0,
                "hit_rate_at_5": 1.0,
                "details": [
                    {
                        "query": "How is machine learning used?",
                        "predicted_paper": "paper_1",
                        "relevant_papers": ["paper_1"],
                        "correct": True,
                        "reciprocal_rank": 1.0,
                        "hit_rate_at_3": 1.0,
                        "hit_rate_at_5": 1.0
                    }
                ]
            }
        }

    def test_csv_file_is_created(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "report.csv")

            export_ranking_report(self.results, output_path)

            self.assertTrue(os.path.exists(output_path))

    def test_csv_contains_correct_headers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "report.csv")

            export_ranking_report(self.results, output_path)

            with open(output_path, newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)

                expected_headers = [
                    "strategy",
                    "query",
                    "predicted_paper",
                    "relevant_papers",
                    "correct",
                    "reciprocal_rank",
                    "hit_rate_at_3",
                    "hit_rate_at_5",
                    "accuracy",
                    "mrr",
                    "overall_hit_rate_at_3",
                    "overall_hit_rate_at_5"
                ]

                self.assertEqual(reader.fieldnames, expected_headers)

    def test_csv_contains_evaluation_results(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "report.csv")

            export_ranking_report(self.results, output_path)

            with open(output_path, newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["strategy"], "average")
            self.assertEqual(rows[0]["predicted_paper"], "paper_1")
            self.assertEqual(rows[0]["correct"], "True")
            self.assertEqual(rows[0]["accuracy"], "1.0")
            self.assertEqual(rows[0]["mrr"], "1.0")
            self.assertEqual(rows[0]["hit_rate_at_3"], "1.0")
            self.assertEqual(rows[0]["hit_rate_at_5"], "1.0")
            self.assertEqual(rows[0]["overall_hit_rate_at_3"], "1.0")
            self.assertEqual(rows[0]["overall_hit_rate_at_5"], "1.0")


if __name__ == "__main__":
    unittest.main()