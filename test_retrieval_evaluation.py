import unittest

from literature.retrieval_evaluation import precision_at_k


class TestRetrievalEvaluation(unittest.TestCase):

    def test_all_results_relevant(self):
        retrieved = ["A", "B", "C"]
        relevant = ["A", "B", "C"]

        self.assertEqual(
            precision_at_k(retrieved, relevant, 3), 1.0
        )

    def test_some_results_relevant(self):
        retrieved = ["A", "B", "C"]
        relevant = ["A", "C"]

        self.assertAlmostEqual(
            precision_at_k(retrieved, relevant, 3), 0.6667, places=4
        )

    def test_no_results_relevant(self):
        retrieved = ["A", "B", "C"]
        relevant = ["D", "E"]

        self.assertEqual(
            precision_at_k(retrieved, relevant, 3), 0.0
        )

    def test_empty_retrieval_results(self):
        self.assertEqual(
            precision_at_k([], ["A", "B"], 3), 0.0
        )

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            precision_at_k(["A", "B"], ["A"], 0)

    def test_k_greater_than_results(self):
        retrieved = ["A", "B", "C"]
        relevant = ["A", "C"]

        self.assertAlmostEqual(
            precision_at_k(retrieved, relevant, 5), 2 / 3
        )


if __name__ == "__main__":
    unittest.main()