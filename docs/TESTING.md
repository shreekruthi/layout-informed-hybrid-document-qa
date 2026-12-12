# Lightweight pipeline tests

From the repository root, run:

```sh
python -m pip install "nltk>=3.8,<4"
python -m unittest discover -s tests -v
```

These tests exercise chunk construction and JSON input/output without downloading
OCR, embedding, layout or reader models. Sentence-tokenizer calls are controlled
in the chunker tests, including a missing-resource case; no NLTK data download is
needed for this suite. Full document QA still requires `requirements.txt`, model
weights, OCR tools and PDFs; these tests do not establish answer accuracy.

Table blocks retain text with at least five characters; ordinary text requires
15 characters. This preserves short values such as `A | 42` while discarding
smaller OCR artifacts. Blocks are processed by page and vertical position
without sorting the caller's list in place. Page headers, bounding boxes,
confidence and reading-order identifiers remain attached to emitted units.

CI installs NLTK before discovering tests. This catches table-threshold,
input-mutation and tokenizer-fallback regressions in addition to the existing
input/output validation checks.
