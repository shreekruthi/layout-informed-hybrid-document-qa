# evaluate.py
import json
import argparse
import logging
import string
import re
import os
from collections import Counter
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)


# -----------------------------------------------
# Normalization + Metrics
# -----------------------------------------------

def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        return ''.join(ch for ch in text if ch not in string.punctuation)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def exact_match(prediction: str, ground_truths: list) -> float:
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(gt) for gt in ground_truths))


def f1_score(prediction: str, ground_truths: list) -> float:
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0
    best_f1 = 0.0
    for gt in ground_truths:
        gt_tokens = normalize_answer(gt).split()
        if not gt_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gt_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)
    return best_f1


def anls_score(prediction: str, ground_truths: list, threshold: float = 0.5) -> float:
    """
    Average Normalized Levenshtein Similarity.
    Official DocVQA metric — more forgiving than EM for OCR errors.
    Score of 1.0 = perfect, 0.0 = completely wrong.
    """
    try:
        import editdistance
    except ImportError:
        logging.error(
            "editdistance not installed. Run: pip install editdistance"
        )
        return 0.0

    def nls(pred: str, gt: str) -> float:
        pred, gt = pred.lower().strip(), gt.lower().strip()
        dist = editdistance.eval(pred, gt)
        max_len = max(len(pred), len(gt))
        if max_len == 0:
            return 1.0
        nl = dist / max_len
        # If normalized distance > threshold, score is 0 (too different)
        return 0.0 if nl > threshold else 1.0 - nl

    if not ground_truths:
        return 0.0
    return max(nls(prediction, gt) for gt in ground_truths)


# -----------------------------------------------
# Dataset Loaders
# -----------------------------------------------

def load_squad(data_path: str) -> list:
    with open(data_path) as f:
        data = json.load(f)

    samples = []
    for article in data["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                is_impossible = qa.get("is_impossible", False)
                answers = [a["text"] for a in qa.get("answers", [])]
                if is_impossible or not answers:
                    continue
                samples.append({
                    "id": qa["id"],
                    "question": qa["question"],
                    "answers": answers,
                    "context": context
                })
    return samples


def load_docvqa(data_path: str, images_dir: str) -> list:
    """
    Load DocVQA val JSON.

    Expected JSON structure:
    {
        "data": [
            {
                "questionId": 1,
                "question": "What is the date?",
                "image": "documents/abc123.png",
                "answers": ["January 1, 1990"],
                "data_split": "val"
            },
            ...
        ]
    }

    Args:
        data_path:  Path to val.json
        images_dir: Root directory where document images are stored.
                    The "image" field in JSON will be joined to this path.
    """
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    missing_images = 0

    for item in data.get("data", []):
        image_rel_path = item.get("image", "")
        image_full_path = Path(images_dir) / image_rel_path

        # Skip samples whose image file doesn't exist
        if not image_full_path.exists():
            missing_images += 1
            continue

        answers = item.get("answers", [])
        if not answers:
            continue

        samples.append({
            "id": item.get("questionId", ""),
            "question": item["question"],
            "answers": answers,
            "image_path": str(image_full_path),
            "image_rel": image_rel_path
        })

    if missing_images > 0:
        logging.warning(
            f"{missing_images} samples skipped — image files not found. "
            f"Check --images_dir path."
        )

    logging.info(
        f"Loaded {len(samples)} DocVQA samples with valid images."
    )
    return samples


# -----------------------------------------------
# DocVQA full pipeline predict function
# -----------------------------------------------

def make_docvqa_predict_fn(reader, layout_model, pipeline_main, data_path):
    """
    Runs the FULL pipeline for each DocVQA sample:
    image → YOLO layout → fitz/OCR extraction → chunking
    → FAISS+BM25 retrieval → cross-encoder rerank → reader
    """

    def predict(sample: dict) -> str:
        image_path = sample["image_path"]
        question = sample["question"]

        # DocVQA images are single-page document scans.
        # We treat the image path as the "document" filename.
        input_data = {
            "documents": [{"filename": os.path.basename(image_path)}],
            "query": question,
            # Temporarily override DATA_PATH by passing full path
            "_image_full_path": image_path
        }

        try:
            refined = pipeline_main.run_pipeline_from_input(
                input_data,
                layout_model,
                image_full_path=image_path   # pass full path override
            )
        except Exception as e:
            logging.warning(f"Pipeline failed for {image_path}: {e}")
            return ""

        if not refined:
            return ""

        try:
            result = reader.answer_multi_passage(question, refined)
            return result.get("answer", "")
        except Exception as e:
            logging.warning(f"Reader failed for question '{question}': {e}")
            return ""

    return predict


# -----------------------------------------------
# SQuAD predict function (reader only, no pipeline)
# -----------------------------------------------

def make_squad_predict_fn(reader):
    def predict(sample: dict) -> str:
        context = sample.get("context", "")
        question = sample["question"]
        if not context.strip():
            return ""
        fake_sections = [{
            "refined_text": context,
            "doc_filename": "squad_context",
            "page_number": 1,
            "section_header": "Context"
        }]
        result = reader.answer_multi_passage(
            question, fake_sections, top_k_context=1
        )
        return result.get("answer", "")
    return predict


# -----------------------------------------------
# Core evaluation loop
# -----------------------------------------------

def evaluate_pipeline(predict_fn, samples: list, metric: str = "anls") -> dict:
    em_scores, f1_scores, anls_scores = [], [], []
    failed = 0

    for sample in tqdm(samples, desc=f"Evaluating ({metric})"):
        try:
            prediction = predict_fn(sample)
        except Exception as e:
            logging.warning(f"predict_fn raised: {e}")
            prediction = ""
            failed += 1

        ground_truths = sample["answers"]

        em_scores.append(exact_match(prediction, ground_truths))
        f1_scores.append(f1_score(prediction, ground_truths))
        anls_scores.append(anls_score(prediction, ground_truths))

    n = len(em_scores)
    if n == 0:
        logging.error("No samples evaluated.")
        return {}

    results = {
        "num_samples": n,
        "failed_predictions": failed,
        "exact_match": round(100 * sum(em_scores) / n, 2),
        "f1": round(100 * sum(f1_scores) / n, 2),
        "anls": round(100 * sum(anls_scores) / n, 2),
    }
    logging.info(f"Results: {results}")
    return results


# -----------------------------------------------
# Diagnostic: retrieval recall only
# -----------------------------------------------

def evaluate_retrieval_recall(
    retrieve_fn, samples: list, k: int = 10
) -> float:
    """
    Run this BEFORE full eval to check if your retriever
    is even finding the right pages.
    Target: >85% before debugging the reader.
    """
    hits = 0
    for sample in tqdm(samples, desc=f"Retrieval Recall@{k}"):
        try:
            chunks = retrieve_fn(sample)
            retrieved_text = " ".join(
                c.get("text", "") for c in chunks[:k]
            ).lower()
            if any(
                normalize_answer(ans) in retrieved_text
                for ans in sample["answers"] if ans
            ):
                hits += 1
        except Exception as e:
            logging.warning(f"Retrieval failed: {e}")

    recall = hits / len(samples) if samples else 0.0
    logging.info(f"Retrieval Recall@{k}: {100 * recall:.1f}%")
    return recall


# -----------------------------------------------
# CLI
# -----------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate QA pipeline on SQuAD or DocVQA"
    )
    parser.add_argument(
        "--dataset", choices=["squad", "docvqa"], required=True
    )
    parser.add_argument(
        "--data_path", required=True,
        help="Path to val.json (DocVQA) or dev-v2.0.json (SQuAD)"
    )
    parser.add_argument(
        "--images_dir", default="data/docvqa_images",
        help="[DocVQA only] Root directory containing document images"
    )
    parser.add_argument(
        "--metric", default="anls", choices=["em", "f1", "anls"]
    )
    parser.add_argument(
        "--max_samples", type=int, default=100,
        help="Limit samples for quick eval. Use 0 for full dataset."
    )
    parser.add_argument(
        "--retrieval_only", action="store_true",
        help="Only evaluate retrieval recall, skip reader"
    )
    args = parser.parse_args()

    # --- Load dataset ---
    if args.dataset == "squad":
        samples = load_squad(args.data_path)
        logging.info(
            f"Loaded {len(samples)} answerable SQuAD samples"
        )
    else:
        samples = load_docvqa(args.data_path, args.images_dir)

    if not samples:
        logging.error("No samples loaded. Check your data path.")
        return

    if args.max_samples and args.max_samples > 0:
        samples = samples[:args.max_samples]
        logging.info(f"Using {len(samples)} samples for evaluation")

    # --- Load models ---
    from reader import Reader
    reader = Reader()

    if args.dataset == "squad":
        predict_fn = make_squad_predict_fn(reader)
        results = evaluate_pipeline(predict_fn, samples, args.metric)

    else:
        # DocVQA — needs full pipeline
        import layout_detector
        import main as pipeline_main

        layout_model = layout_detector.load_model(
            Path("models/doc-layout-yolov8n.pt")
        )
        if layout_model is None:
            logging.error("Failed to load YOLO model. Exiting.")
            return

        if args.retrieval_only:
            # Diagnostic mode — check retrieval before reader
            def retrieve_fn(sample):
                input_data = {
                    "documents": [{"filename": os.path.basename(sample["image_path"])}],
                    "query": sample["question"]
                }
                return pipeline_main.run_pipeline_from_input(
                    input_data,
                    layout_model,
                    image_full_path=sample["image_path"]
                )
            evaluate_retrieval_recall(retrieve_fn, samples, k=10)
            return

        predict_fn = make_docvqa_predict_fn(
            reader, layout_model, pipeline_main, args.data_path
        )
        results = evaluate_pipeline(predict_fn, samples, args.metric)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()