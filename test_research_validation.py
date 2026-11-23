import unittest

from literature.research_validation import (
    validate_evidence,
    validate_evidence_record
)


class TestResearchValidation(unittest.TestCase):

    def setUp(self):

        self.valid_record = {

            "chunk_id": "paper_1",

            "paper_id": "paper",

            "source_file": "paper.txt",

            "chunk_number": 1,

            "distance_score": 0.25,

            "research_content": "Machine learning research."

        }

    def test_valid_evidence(self):

        errors = validate_evidence_record(
            self.valid_record
        )

        self.assertEqual(errors, [])

    def test_missing_paper_id(self):

        record = self.valid_record.copy()

        record["paper_id"] = "Unknown"

        errors = validate_evidence_record(record)

        self.assertTrue(
            any("paper_id" in error for error in errors)
        )

    def test_invalid_chunk_number(self):

        record = self.valid_record.copy()

        record["chunk_number"] = -1

        errors = validate_evidence_record(record)

        self.assertIn(
            "Invalid chunk_number.",
            errors
        )

    def test_invalid_distance(self):

        record = self.valid_record.copy()

        record["distance_score"] = float("nan")

        errors = validate_evidence_record(record)

        self.assertIn(
            "Invalid distance_score.",
            errors
        )

    def test_empty_content(self):

        record = self.valid_record.copy()

        record["research_content"] = ""

        errors = validate_evidence_record(record)

        self.assertIn(
            "Research content is empty or invalid.",
            errors
        )

    def test_empty_evidence(self):

        result = validate_evidence([])

        self.assertTrue(result["valid"])

        self.assertEqual(
            result["total_records"],
            0
        )

    def test_invalid_evidence(self):

        result = validate_evidence([
            self.valid_record,
            {"chunk_id": "invalid"}
        ])

        self.assertFalse(result["valid"])

        self.assertEqual(
            result["invalid_records"],
            1
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)