import copy
import unittest
from unittest.mock import patch
from chunker import create_text_units


def block(text, kind="text", page=1, y=10):
    return {"text": text, "type": kind, "page_number": page,
            "bbox_xyxy": [0, y, 100, y + 10], "confidence": 0.8}


class ChunkerTests(unittest.TestCase):
    def test_short_tables_survive_but_text_noise_does_not(self):
        units = create_text_units([block("A | 42", "table"), block("noise")], "sample.pdf")
        self.assertEqual([u["text"] for u in units], ["A | 42"])

    def test_table_threshold_is_inclusive_and_case_insensitive(self):
        units = create_text_units([block("12345", "TABLE"), block("1234", "table")], "x.pdf")
        self.assertEqual(len(units), 1)

    def test_input_is_not_reordered_in_place(self):
        blocks = [block("Second page content", page=2), block("First page content")]
        original = copy.deepcopy(blocks)
        units = create_text_units(blocks, "x.pdf")
        self.assertEqual(blocks, original)
        self.assertEqual([u["page_number"] for u in units], [1, 2])
        self.assertEqual([u["reading_order"] for u in units], [0, 1])

    def test_headers_and_metadata_follow_page_order(self):
        units = create_text_units([block("Sales", "heading", y=0),
                                   block("Long enough body text"),
                                   block("Next page body content", page=2)], "x.pdf")
        self.assertEqual([u["section_header"] for u in units], ["Sales", "Page 2"])
        self.assertEqual(units[0]["bbox_xyxy"], [0, 10, 100, 20])
        self.assertEqual(units[0]["confidence"], 0.8)
        self.assertEqual(units[0]["doc_filename"], "x.pdf")

    def test_paragraph_and_sentence_units_retain_block_identity(self):
        text = "First sentence is long. Second sentence is long.\n\nAnother paragraph is long."
        with patch("chunker.sent_tokenize", return_value=["First sentence is long.", "Second sentence is long."]):
            units = create_text_units([block(text)], "x.pdf")
        self.assertEqual(sum(u["granularity"] == "block" for u in units), 1)
        self.assertEqual(sum(u["granularity"] == "paragraph" for u in units), 2)
        self.assertTrue(all(u["reading_order"] == 0 for u in units))

    def test_missing_tokenizer_data_keeps_block_and_paragraphs(self):
        text = "A sufficiently long paragraph.\n\nAnother sufficiently long paragraph."
        with patch("chunker.sent_tokenize", side_effect=LookupError("missing data")):
            units = create_text_units([block(text)], "x.pdf")
        self.assertEqual([u["granularity"] for u in units], ["block", "paragraph", "paragraph"])

    def test_empty_input(self):
        self.assertEqual(create_text_units([], "empty.pdf"), [])


if __name__ == "__main__":
    unittest.main()
