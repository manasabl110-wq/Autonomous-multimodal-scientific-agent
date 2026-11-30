import unittest

from literature.paper_ranker import (
    group_papers,
    rank_papers,
    rank_papers_by_average_distance
)


class TestPaperRanker(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            {"paper_id": "Paper_A", "distance_score": 0.51},
            {"paper_id": "Paper_B", "distance_score": 0.52},
            {"paper_id": "Paper_B", "distance_score": 0.53},
            {"paper_id": "Paper_B", "distance_score": 0.54},
            {"paper_id": "Paper_A", "distance_score": 0.60}
        ]

    def test_average_distance_ranking(self):
        result = rank_papers_by_average_distance(self.chunks)

        self.assertEqual(result[0]["paper_id"], "Paper_B")
        self.assertAlmostEqual(result[0]["average_distance"], 0.53)

    def test_matched_chunk_count(self):
        result = rank_papers_by_average_distance(self.chunks)

        self.assertEqual(result[0]["matched_chunks"], 3)

    def test_empty_input(self):
        result = rank_papers_by_average_distance([])

        self.assertEqual(result, [])

    def test_unknown_paper_is_skipped(self):
        chunks = [
            {"paper_id": "Unknown", "distance_score": 0.40},
            {"paper_id": "Paper_A", "distance_score": 0.50}
        ]

        result = rank_papers_by_average_distance(chunks)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["paper_id"], "Paper_A")

    def test_minimum_distance_strategy(self):
        groups = group_papers(self.chunks)
        result = rank_papers(groups, strategy="minimum")

        self.assertEqual(result[0]["paper_id"], "Paper_A")
        self.assertAlmostEqual(result[0]["ranking_score"], 0.51)

    def test_average_distance_strategy(self):
        groups = group_papers(self.chunks)
        result = rank_papers(groups, strategy="average")

        self.assertEqual(result[0]["paper_id"], "Paper_B")
        self.assertAlmostEqual(result[0]["ranking_score"], 0.53)

    def test_top3_average_strategy(self):
        groups = group_papers(self.chunks)
        result = rank_papers(groups, strategy="top3_average")

        self.assertEqual(result[0]["paper_id"], "Paper_B")
        self.assertAlmostEqual(result[0]["ranking_score"], 0.53)

    def test_invalid_strategy(self):
        groups = group_papers(self.chunks)

        with self.assertRaises(ValueError):
            rank_papers(groups, strategy="invalid")


if __name__ == "__main__":
    unittest.main()