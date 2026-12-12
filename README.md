# Layout-informed hybrid document QA

A Python pipeline for answering questions over documents using layout detection, OCR, hybrid retrieval and extractive question answering.

## Pipeline

1. Detect document regions with YOLOv8.
2. Extract text from regions and create text units.
3. Retrieve candidates with FAISS/BGE embeddings and BM25, combining rankings using reciprocal rank fusion.
4. Score candidates using semantic similarity, lexical overlap, region type and confidence.
5. Rerank using a cross-encoder and refine the selected passages.
6. Extract an answer and write source sections and confidence to JSON.

## Local setup

Use Python 3.10 and install Tesseract OCR and Poppler on your system.

```sh
python -m pip install -r requirements.txt
python -m nltk.downloader punkt stopwords averaged_perceptron_tagger
python download_model.py
```

The downloader saves `models/yolov8n-publaynet.pt`; copy or rename that file to `models/doc-layout-yolov8n.pt`, the path expected by main.py. Model downloads require network access.

Place a PDF in `data/` and create `data/input.json`:

```json
{"documents":[{"filename":"sample.pdf"}],"query":"What is the total revenue?"}
```

Run `python main.py`. Results are written to `output/output.json`.

## Code map

| Module | Responsibility |
| --- | --- |
| layout_detector.py | Region detection |
| text_extractor.py | Text extraction |
| chunker.py | Text units |
| scorer.py | Hybrid retrieval and reranking |
| refiner.py | Passage refinement |
| reader.py | Answer extraction |
| eval_utils.py | ANLS evaluation metric |

## Verification

Run `python -m unittest discover -s tests` for lightweight input/output regression tests. These do not require model downloads. Full document evaluation requires the models, OCR tools and datasets; see the evaluation scripts in the repository.

This is a research prototype. Accuracy depends on document quality and model behavior; confidence scores are not calibrated guarantees.
