import json
import tempfile
import unittest
from pathlib import Path
from utils import load_input_json, write_output_json

class InputOutputTests(unittest.TestCase):
    def test_valid_input(self):
        data = {"documents": [{"filename": "sample.pdf"}], "query": "Revenue?"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(load_input_json(path), data)

    def test_invalid_inputs(self):
        for data in ([], {}, {"documents": [], "query": "x"},
                     {"documents": [{}], "query": "x"},
                     {"documents": [{"filename": "a.pdf"}], "query": None},
                     {"documents": [{"filename": "a.pdf"}], "query": " "}):
            with self.subTest(data=data), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "input.json"
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_input_json(path)

    def test_answer_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "output.json"
            write_output_json({"documents": [{"filename": "a.pdf"}]}, [], path,
                              {"answer": "42", "score": 0.8, "source": "a.pdf"})
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["answer"]["text"], "42")
            self.assertEqual(data["answer"]["source"], "a.pdf")
            self.assertEqual(data["extracted_sections"], [])

if __name__ == "__main__":
    unittest.main()
