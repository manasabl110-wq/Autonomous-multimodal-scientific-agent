import unittest

from literature.ranking_evaluation import (
    calculate_reciprocal_rank,
    calculate_hit_rate_at_k
)


class TestRankingEvaluation(unittest.TestCase):

    def setUp(self):
        self.ranked_papers = [
            {"paper_id": "Paper_A"},
            {"paper_id": "Paper_B"},
            {"paper_id": "Paper_C"},
            {"paper_id": "Paper_D"},
            {"paper_id": "Paper_E"},
            {"paper_id": "Paper_F"}
        ]

    def test_relevant_paper_at_rank_one(self):
        result = calculate_reciprocal_rank(
            self.ranked_papers, ["Paper_A"]
        )
        self.assertEqual(result, 1.0)

    def test_relevant_paper_at_rank_two(self):
        result = calculate_reciprocal_rank(
            self.ranked_papers, ["Paper_B"]
        )
        self.assertEqual(result, 0.5)

    def test_relevant_paper_at_rank_three(self):
        result = calculate_reciprocal_rank(
            self.ranked_papers, ["Paper_C"]
        )
        self.assertAlmostEqual(result, 1 / 3)

    def test_no_relevant_paper_found(self):
        result = calculate_reciprocal_rank(
            self.ranked_papers, ["Paper_G"]
        )
        self.assertEqual(result, 0.0)

    def test_empty_ranked_papers(self):
        result = calculate_reciprocal_rank([], ["Paper_A"])
        self.assertEqual(result, 0.0)

    def test_hit_rate_at_three_success(self):
        result = calculate_hit_rate_at_k(
            self.ranked_papers, ["Paper_C"], 3
        )
        self.assertEqual(result, 1.0)

    def test_hit_rate_at_three_failure(self):
        result = calculate_hit_rate_at_k(
            self.ranked_papers, ["Paper_D"], 3
        )
        self.assertEqual(result, 0.0)

    def test_hit_rate_at_five_success(self):
        result = calculate_hit_rate_at_k(
            self.ranked_papers, ["Paper_E"], 5
        )
        self.assertEqual(result, 1.0)

    def test_hit_rate_at_five_failure(self):
        result = calculate_hit_rate_at_k(
            self.ranked_papers, ["Paper_F"], 5
        )
        self.assertEqual(result, 0.0)

    def test_hit_rate_with_empty_results(self):
        result = calculate_hit_rate_at_k([], ["Paper_A"], 3)
        self.assertEqual(result, 0.0)

    def test_hit_rate_invalid_k(self):
        with self.assertRaises(ValueError):
            calculate_hit_rate_at_k(
                self.ranked_papers, ["Paper_A"], 0
            )


if __name__ == "__main__":
    unittest.main()