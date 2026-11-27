import unittest

from literature.retrieval_evaluation import (
    precision_at_k,
    reciprocal_rank
)


class TestRetrievalEvaluation(unittest.TestCase):

    def test_all_relevant(self):
        retrieved = ["A", "B", "C"]
        relevant = ["A", "B", "C"]

        self.assertEqual(
            precision_at_k(retrieved, relevant, 3),
            1.0
        )

    def test_some_relevant(self):
        retrieved = ["A", "B", "C"]
        relevant = ["A", "C"]

        self.assertAlmostEqual(
            precision_at_k(retrieved, relevant, 3),
            2 / 3
        )

    def test_no_relevant(self):
        retrieved = ["A", "B"]
        relevant = ["C"]

        self.assertEqual(
            precision_at_k(retrieved, relevant, 2),
            0.0
        )

    def test_empty_results(self):
        self.assertEqual(
            precision_at_k([], ["A"], 3),
            0.0
        )

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            precision_at_k(["A"], ["A"], 0)

    def test_k_larger_than_results(self):
        self.assertAlmostEqual(
            precision_at_k(["A", "B"], ["A"], 5),
            0.5
        )

    def test_reciprocal_rank_first_position(self):
        self.assertEqual(
            reciprocal_rank(["A", "B"], ["A"]),
            1.0
        )

    def test_reciprocal_rank_second_position(self):
        self.assertEqual(
            reciprocal_rank(["A", "B"], ["B"]),
            0.5
        )

    def test_reciprocal_rank_third_position(self):
        self.assertAlmostEqual(
            reciprocal_rank(["A", "B", "C"], ["C"]),
            1 / 3
        )

    def test_reciprocal_rank_no_relevant_result(self):
        self.assertEqual(
            reciprocal_rank(["A", "B"], ["C"]),
            0.0
        )

    def test_reciprocal_rank_empty_results(self):
        self.assertEqual(
            reciprocal_rank([], ["A"]),
            0.0
        )


if __name__ == "__main__":
    unittest.main()