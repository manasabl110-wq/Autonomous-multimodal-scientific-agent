import unittest

from literature.ranking_evaluation import calculate_reciprocal_rank


class TestRankingEvaluation(unittest.TestCase):

    def setUp(self):
        self.ranked_papers = [
            {"paper_id": "Paper_A"},
            {"paper_id": "Paper_B"},
            {"paper_id": "Paper_C"}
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
            self.ranked_papers, ["Paper_D"]
        )
        self.assertEqual(result, 0.0)

    def test_empty_ranked_papers(self):
        result = calculate_reciprocal_rank([], ["Paper_A"])
        self.assertEqual(result, 0.0)


if __name__ == "__main__":
    unittest.main()