# benchmark_eval.py
"""
Evaluates pipeline on local benchmark datasets.

Commands:
  python benchmark_eval.py --dataset squad --mode reader_only --max_samples 500
  python benchmark_eval.py --dataset squad --mode full_pipeline --max_samples 200
  python benchmark_eval.py --dataset squad --mode retrieval_recall --max_samples 300
  python benchmark_eval.py --dataset trivia --mode reader_only --max_samples 200
  python benchmark_eval.py --dataset docvqa --mode text_only --max_samples 100
  python benchmark_eval.py --dataset docvqa --mode reader_only --max_samples 100
"""

import json
import argparse
import logging
import string
import re
import time
from collections import Counter
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ── metrics ──────────────────────────────────────────────────────────

def normalize_answer(s: str) -> str:
    s = s.lower().strip().rstrip('.,;:')
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(c for c in s if c not in string.punctuation)
    return ' '.join(s.split())

def exact_match(pred: str, gts: list) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in gts))

def f1_score(pred: str, gts: list) -> float:
    p_tok = normalize_answer(pred).split()
    if not p_tok:
        return 0.0
    best = 0.0
    for gt in gts:
        g_tok = normalize_answer(gt).split()
        if not g_tok:
            continue
        common = Counter(p_tok) & Counter(g_tok)
        n = sum(common.values())
        if n == 0:
            continue
        pr = n / len(p_tok)
        rc = n / len(g_tok)
        best = max(best, 2 * pr * rc / (pr + rc))
    return best

def anls_score(pred: str, gts: list, threshold: float = 0.5) -> float:
    """Official DocVQA metric."""
    try:
        import editdistance
    except ImportError:
        return 0.0

    def nls(p, g):
        p, g = p.lower().strip(), g.lower().strip()
        dist = editdistance.eval(p, g)
        max_len = max(len(p), len(g))
        if max_len == 0:
            return 1.0
        nl = dist / max_len
        return 0.0 if nl > threshold else 1.0 - nl

    if not gts:
        return 0.0
    return max(nls(pred, g) for g in gts)


# ── dataset loaders ───────────────────────────────────────────────────

def load_squad(data_path: str, max_samples: int = 0) -> list:
    path = Path(data_path)
    if not path.exists():
        logging.error(
            f"SQuAD not found: {data_path}\n"
            "Download: https://rajpurkar.github.io/SQuAD-explorer/"
            "dataset/dev-v2.0.json"
        )
        return []

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    for article in data["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                if qa.get("is_impossible", False):
                    continue
                answers = [a["text"] for a in qa.get("answers", [])]
                if not answers:
                    continue
                samples.append({
                    "id": qa["id"],
                    "question": qa["question"],
                    "answers": answers,
                    "context": context,
                    "dataset": "squad"
                })
                if max_samples and len(samples) >= max_samples:
                    return samples
    logging.info(f"Loaded {len(samples)} SQuAD samples")
    return samples


def create_trivia_sample(save_path: Path, n: int = 200):
    """
    Creates a TriviaQA-style sample from SQuAD data.
    No download needed — uses your existing dev-v2.0.json.
    Short factual questions only (answer length <= 5 words).
    """
    squad_path = Path("data/dev-v2.0.json")
    if not squad_path.exists():
        logging.error("data/dev-v2.0.json not found.")
        return False

    with open(squad_path, encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    for article in data["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                if qa.get("is_impossible", False):
                    continue
                answers = [a["text"] for a in qa.get("answers", [])]
                if not answers:
                    continue
                # Keep only short factual answers (trivia-like)
                if max(len(a.split()) for a in answers) > 5:
                    continue
                samples.append({
                    "id": qa["id"],
                    "question": qa["question"],
                    "answers": answers,
                    "context": context,
                    "dataset": "trivia"
                })
                if len(samples) >= n:
                    break
            if len(samples) >= n:
                break
        if len(samples) >= n:
            break

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump({"data": [
            {
                "id": s["id"],
                "question": s["question"],
                "answers": s["answers"],
                "context": s["context"]
            }
            for s in samples
        ]}, f, indent=2)

    logging.info(
        f"Created trivia sample: {len(samples)} questions -> {save_path}"
    )
    return True


def load_trivia(data_path: str, max_samples: int = 200) -> list:
    path = Path(data_path)

    if not path.exists():
        logging.info(
            "trivia_sample.json not found. "
            "Creating from your SQuAD data..."
        )
        ok = create_trivia_sample(path, max_samples)
        if not ok:
            return []

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    samples = []
    for item in raw.get("data", []):
        q = item.get("question", "")
        answers = item.get("answers", [])
        context = item.get("context", "")
        if not q or not answers:
            continue
        samples.append({
            "id": item.get("id", str(len(samples))),
            "question": q,
            "answers": answers,
            "context": context,
            "dataset": "trivia"
        })
        if max_samples and len(samples) >= max_samples:
            break

    logging.info(f"Loaded {len(samples)} TriviaQA-style samples")
    return samples


def load_docvqa(data_path: str, max_samples: int = 100) -> list:
    """
    Load DocVQA from your local val.json.
    Uses gt_text (ground truth words) for text-only evaluation.
    """
    path = Path(data_path)
    if not path.exists():
        logging.error(
            f"DocVQA not found: {data_path}\n"
            "Run download_docvqa.py first to create this file."
        )
        return []

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    skipped = 0

    for item in data.get("data", []):
        question = item.get("question", "").strip()
        answers = item.get("answers", [])
        if isinstance(answers, str):
            answers = [answers]

        # Get ground truth text
        gt_text = item.get("gt_text", "")
        if not gt_text:
            words = item.get("words", [])
            gt_text = " ".join(words) if words else ""

        if not question or not answers:
            skipped += 1
            continue

        samples.append({
            "id": item.get("questionId", str(len(samples))),
            "question": question,
            "answers": answers,
            "context": gt_text,         # gt_text as context
            "gt_text": gt_text,
            "image": item.get("image", ""),
            "dataset": "docvqa"
        })

        if max_samples and len(samples) >= max_samples:
            break

    if skipped:
        logging.warning(f"Skipped {skipped} DocVQA samples (missing data)")
    logging.info(f"Loaded {len(samples)} DocVQA samples")
    return samples


# ── corpus builder ────────────────────────────────────────────────────

def build_corpus(samples: list) -> list:
    """Build retrieval corpus from sample contexts."""
    units = []
    uid = 0
    seen = set()

    for sample in samples:
        ctx = sample.get("context", "").strip()
        if not ctx or ctx in seen:
            continue
        seen.add(ctx)

        paras = [
            p.strip() for p in re.split(r'\n\n|\n', ctx)
            if len(p.strip()) > 20
        ]
        if not paras:
            paras = [ctx]

        for para in paras:
            units.append({
                "doc_filename": sample["id"],
                "page_number": 1,
                "bbox_xyxy": [0, 0, 100, 100],
                "region_type": "Text",
                "section_header": "Context",
                "reading_order": uid,
                "confidence": 1.0,
                "text": para,
                "granularity": "paragraph",
                "embedding": None
            })
            uid += 1

            for sent in re.split(r'(?<=[.!?])\s+', para):
                if len(sent.strip()) >= 15:
                    units.append({
                        "doc_filename": sample["id"],
                        "page_number": 1,
                        "bbox_xyxy": [0, 0, 100, 100],
                        "region_type": "Text",
                        "section_header": "Context",
                        "reading_order": uid,
                        "confidence": 1.0,
                        "text": sent.strip(),
                        "granularity": "sentence",
                        "embedding": None
                    })
                    uid += 1

    logging.info(
        f"Corpus: {len(units)} units from {len(seen)} contexts"
    )
    return units


# ── predict functions ─────────────────────────────────────────────────

def make_reader_predict_fn(reader):
    """Context provided directly — tests reader only."""
    def predict(sample: dict) -> str:
        question = sample["question"]
        context = sample.get("context", "").strip()
        if not context:
            return ""
        fake_sections = [{
            "refined_text": context,
            "doc_filename": "benchmark",
            "page_number": 1,
            "section_header": "Context"
        }]
        try:
            result = reader.answer_multi_passage(
                question, fake_sections, top_k_context=1
            )
            return result.get("answer", "").strip()
        except Exception as e:
            logging.warning(f"Reader failed: {e}")
            return ""
    return predict


def make_pipeline_predict_fn(reader, sc, corpus_units):
    """Full pipeline — retrieval then reader."""
    import refiner as refiner_mod

    def predict(sample: dict) -> str:
        question = sample["question"]
        try:
            candidates = sc.retrieve(
                corpus_units, question, top_k=50
            )
            query_vec = sc.encode_query(question)
            ranked = sc.score_and_rank(
                candidates, question, query_vec=query_vec
            )
            reranked = sc.cross_encoder_rerank(
                ranked[:50], question, top_k=10
            )
            refined = refiner_mod.refine_sections(
                reranked, question, sc.model
            )
            if not refined:
                return ""
            result = reader.answer_multi_passage(
                question, refined, top_k_context=10
            )
            return result.get("answer", "").strip()
        except Exception as e:
            logging.warning(f"Pipeline failed: {e}")
            return ""
    return predict


# ── retrieval recall ──────────────────────────────────────────────────

def evaluate_retrieval_recall(sc, corpus, samples, k=10):
    hits = 0
    for sample in tqdm(samples, desc=f"Retrieval Recall@{k}"):
        try:
            candidates = sc.retrieve(
                corpus, sample["question"], top_k=k
            )
            retrieved = " ".join(
                c.get("text", "") for c in candidates
            ).lower()
            if any(
                normalize_answer(a) in retrieved
                for a in sample["answers"] if a
            ):
                hits += 1
        except Exception:
            pass

    recall = hits / len(samples) if samples else 0.0
    logging.info(f"Retrieval Recall@{k}: {100*recall:.1f}%")
    return recall


# ── evaluation loop ───────────────────────────────────────────────────

def run_evaluation(predict_fn, samples, dataset_name, use_anls=False):
    em_scores, f1_scores, anls_scores = [], [], []
    failed = 0
    times = []

    for sample in tqdm(samples, desc=f"Evaluating {dataset_name}"):
        t0 = time.time()
        try:
            prediction = predict_fn(sample)
        except Exception as e:
            logging.warning(f"Error: {e}")
            prediction = ""
            failed += 1
        times.append(time.time() - t0)

        gt = sample["answers"]
        em_scores.append(exact_match(prediction, gt))
        f1_scores.append(f1_score(prediction, gt))
        if use_anls:
            anls_scores.append(anls_score(prediction, gt))

    n = len(em_scores)
    if n == 0:
        return {}

    results = {
        "dataset": dataset_name,
        "num_samples": n,
        "failed": failed,
        "exact_match_pct": round(100 * sum(em_scores) / n, 2),
        "f1_pct": round(100 * sum(f1_scores) / n, 2),
        "avg_sec_per_sample": round(sum(times) / len(times), 2),
    }
    if use_anls:
        results["anls_pct"] = round(
            100 * sum(anls_scores) / n, 2
        )

    print(f"\n{'='*55}")
    print(f" Results: {dataset_name.upper()}")
    print(f"{'='*55}")
    print(f"  Samples     : {n}")
    print(f"  Exact Match : {results['exact_match_pct']}%")
    print(f"  F1 Score    : {results['f1_pct']}%")
    if use_anls:
        print(f"  ANLS        : {results['anls_pct']}%")
    print(f"  Failed      : {failed}")
    print(f"  Speed       : {results['avg_sec_per_sample']}s/sample")
    print(f"{'='*55}\n")

    return results


# ── main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["squad", "trivia", "docvqa"],
        required=True
    )
    parser.add_argument("--data_path", default=None)
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument(
        "--mode",
        choices=[
            "reader_only",
            "full_pipeline",
            "retrieval_recall",
            "text_only"   # DocVQA: use gt_text, no images
        ],
        default="reader_only"
    )
    parser.add_argument(
        "--output",
        default="output/benchmark_results.json"
    )
    args = parser.parse_args()

    # Default paths
    defaults = {
        "squad":  "data/dev-v2.0.json",
        "trivia": "data/trivia_sample.json",
        "docvqa": "data/docvqa_val.json"
    }
    if args.data_path is None:
        args.data_path = defaults[args.dataset]

    # Load data
    loaders = {
        "squad":  load_squad,
        "trivia": load_trivia,
        "docvqa": load_docvqa
    }
    samples = loaders[args.dataset](args.data_path, args.max_samples)

    if not samples:
        logging.error("No samples loaded.")
        return

    logging.info(
        f"Dataset={args.dataset} | "
        f"Samples={len(samples)} | "
        f"Mode={args.mode}"
    )

    from reader import Reader
    reader = Reader()
    use_anls = (args.dataset == "docvqa")

    # ── text_only: DocVQA with gt_text as context ─────────────────────
    if args.mode == "text_only":
        # Filters to samples that have gt_text
        text_samples = [
            s for s in samples if s.get("gt_text", "").strip()
        ]
        logging.info(
            f"DocVQA text_only: {len(text_samples)} samples "
            f"with ground truth text"
        )
        if not text_samples:
            logging.error(
                "No gt_text found. Re-run download_docvqa.py "
                "to save ground truth words."
            )
            return

        predict_fn = make_reader_predict_fn(reader)
        results = run_evaluation(
            predict_fn, text_samples,
            "docvqa_text_only", use_anls=True
        )
        results["mode"] = "text_only (gt_text as context)"
        results["note"] = (
            "Upper bound — uses ground truth OCR text, "
            "not real OCR pipeline"
        )

    # ── reader_only ───────────────────────────────────────────────────
    elif args.mode == "reader_only":
        predict_fn = make_reader_predict_fn(reader)
        results = run_evaluation(
            predict_fn, samples, args.dataset, use_anls
        )
        results["mode"] = "reader_only"

    # ── retrieval_recall or full_pipeline ─────────────────────────────
    else:
        import scorer as scorer_module
        sc = scorer_module.Scorer("BAAI/bge-base-en-v1.5")

        corpus = build_corpus(samples)
        if not corpus:
            logging.error("Empty corpus — no contexts in samples.")
            return

        logging.info("Building FAISS index...")
        sc.build_index(corpus)
        logging.info("Index ready.")

        if args.mode == "retrieval_recall":
            recall = evaluate_retrieval_recall(sc, corpus, samples)
            results = {
                "dataset": args.dataset,
                "mode": "retrieval_recall",
                "num_samples": len(samples),
                "recall_at_10_pct": round(100 * recall, 2)
            }
        else:
            predict_fn = make_pipeline_predict_fn(reader, sc, corpus)
            results = run_evaluation(
                predict_fn, samples, args.dataset, use_anls
            )
            results["mode"] = "full_pipeline"

    # Save
    Path("output").mkdir(exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logging.info(f"Saved -> {args.output}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()