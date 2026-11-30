import unittest

from literature.paper_ranker import rank_papers_by_average_distance


class TestPaperRanker(unittest.TestCase):

    def test_average_distance_ranking(self):
        chunks = [
            {"paper_id": "Paper_A", "distance_score": 0.51},
            {"paper_id": "Paper_B", "distance_score": 0.52},
            {"paper_id": "Paper_B", "distance_score": 0.53},
            {"paper_id": "Paper_B", "distance_score": 0.54},
            {"paper_id": "Paper_A", "distance_score": 0.60}
        ]

        result = rank_papers_by_average_distance(chunks)

        self.assertEqual(result[0]["paper_id"], "Paper_B")
        self.assertAlmostEqual(result[0]["average_distance"], 0.53)

    def test_matched_chunk_count(self):
        chunks = [
            {"paper_id": "Paper_A", "distance_score": 0.40},
            {"paper_id": "Paper_A", "distance_score": 0.50}
        ]

        result = rank_papers_by_average_distance(chunks)

        self.assertEqual(result[0]["matched_chunks"], 2)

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
