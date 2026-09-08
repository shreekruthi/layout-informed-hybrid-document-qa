"""
evaluate_squad_answerable.py
────────────────────────────
Evaluates the pipeline on SQuAD v2.0 ANSWERABLE questions only.
Unanswerable questions (is_impossible=True) are completely skipped.

Metrics reported
────────────────
  • Exact Match (EM)  – strict token-normalised string equality
  • F1 Score          – token-level precision / recall harmonic mean
  • ANLS              – Average Normalised Levenshtein Similarity

Usage
─────
  # Quick smoke-test (50 questions)
  python evaluate_squad_answerable.py --data_path data/dev-v2.0.json --max_samples 50

  # Full answerable set (5928 questions)
  python evaluate_squad_answerable.py --data_path data/dev-v2.0.json

  # With verbose per-question output
  python evaluate_squad_answerable.py --data_path data/dev-v2.0.json --max_samples 200 --verbose
"""

import json
import re
import string
import time
import argparse
import logging
from collections import Counter
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s"
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers
# ─────────────────────────────────────────────────────────────────────────────

def normalise(s: str) -> str:
    """
    Lowercase, strip articles and punctuation, collapse whitespace.
    Matches the official SQuAD evaluation script normalisation.
    """
    s = s.lower().strip()
    # remove articles
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # remove punctuation
    s = "".join(c for c in s if c not in string.punctuation)
    # collapse whitespace
    return " ".join(s.split())


def exact_match(prediction: str, ground_truths: list[str]) -> float:
    """1.0 if prediction matches ANY ground truth after normalisation."""
    pred = normalise(prediction)
    return float(any(pred == normalise(gt) for gt in ground_truths))


def f1(prediction: str, ground_truths: list[str]) -> float:
    """
    Maximum token-level F1 across all ground truth answers.
    F1 = 2 * precision * recall / (precision + recall)
    where precision = overlap / |pred|, recall = overlap / |gt|.
    """
    pred_tokens = normalise(prediction).split()
    if not pred_tokens:
        return 0.0
    best = 0.0
    for gt in ground_truths:
        gt_tokens = normalise(gt).split()
        if not gt_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gt_tokens)
        n_common = sum(common.values())
        if n_common == 0:
            continue
        precision = n_common / len(pred_tokens)
        recall    = n_common / len(gt_tokens)
        score = 2 * precision * recall / (precision + recall)
        best = max(best, score)
    return best


def anls(prediction: str, ground_truths: list[str],
         threshold: float = 0.5) -> float:
    """
    Average Normalised Levenshtein Similarity (official DocVQA metric).
    For a single question, returns the MAX similarity over all ground truths.

    NLS(p, g) = 0              if edit_distance(p,g)/max(|p|,|g|) > threshold
              = 1 - edit_dist  otherwise
    """
    try:
        import editdistance
    except ImportError:
        log.warning("editdistance not installed — ANLS will be 0.0 for all samples. "
                    "Run:  pip install editdistance")
        return 0.0

    def nls(p: str, g: str) -> float:
        p, g = p.lower().strip(), g.lower().strip()
        if not p and not g:
            return 1.0
        dist = editdistance.eval(p, g)
        max_len = max(len(p), len(g))
        if max_len == 0:
            return 1.0
        nl = dist / max_len
        return 0.0 if nl > threshold else 1.0 - nl

    if not ground_truths:
        return 0.0
    return max(nls(prediction, gt) for gt in ground_truths)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loader  –  answerable questions ONLY
# ─────────────────────────────────────────────────────────────────────────────

def load_squad_answerable(data_path: str,
                          max_samples: int = 0) -> list[dict]:
    """
    Load SQuAD v2.0 dev set.
    Skips all questions where is_impossible == True.

    Returns a list of dicts:
        {id, question, answers, context}
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"SQuAD file not found: {data_path}\n"
            "Download from:\n"
            "  https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
        )

    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)

    samples = []
    for article in raw["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                # ── SKIP unanswerable ─────────────────────────────────────
                if qa.get("is_impossible", False):
                    continue
                answers = [a["text"] for a in qa.get("answers", [])]
                if not answers:
                    continue
                samples.append({
                    "id":       qa["id"],
                    "question": qa["question"],
                    "answers":  answers,
                    "context":  context,
                })
                if max_samples and len(samples) >= max_samples:
                    log.info(f"Loaded {len(samples)} answerable samples "
                             f"(capped at --max_samples {max_samples})")
                    return samples

    log.info(f"Loaded {len(samples)} answerable samples from {data_path}")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Predict function
# ─────────────────────────────────────────────────────────────────────────────

def make_predict_fn(reader):
    """
    For SQuAD the context is provided directly in the dataset.
    We wrap it as a fake refined section and pass straight to the reader.
    No PDF pipeline, no retrieval — this isolates pure reader quality.
    """
    def predict(sample: dict) -> str:
        question = sample["question"]
        context  = sample["context"]
        if not context.strip():
            return ""
        fake_sections = [{
            "refined_text":   context,
            "doc_filename":   "squad_context",
            "page_number":    1,
            "section_header": "Context",
        }]
        try:
            result = reader.answer_multi_passage(
                question, fake_sections, top_k_context=1
            )
            return result.get("answer", "").strip()
        except Exception as exc:
            log.warning(f"Reader failed: {exc}")
            return ""
    return predict


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(predict_fn,
             samples: list[dict],
             verbose: bool = False) -> dict:
    """
    Run predict_fn on every sample and compute EM / F1 / ANLS.
    Returns a dict with aggregate results.
    """
    em_scores, f1_scores, anls_scores = [], [], []
    failed = 0
    times  = []
    per_q  = []       # per-question records for verbose / JSON output

    for sample in tqdm(samples, desc="Evaluating (answerable only)"):
        t0 = time.time()
        try:
            prediction = predict_fn(sample)
        except Exception as exc:
            log.warning(f"predict_fn raised: {exc}")
            prediction = ""
            failed += 1
        elapsed = time.time() - t0
        times.append(elapsed)

        gts = sample["answers"]
        em  = exact_match(prediction, gts)
        f1s = f1(prediction, gts)
        an  = anls(prediction, gts)

        em_scores.append(em)
        f1_scores.append(f1s)
        anls_scores.append(an)

        record = {
            "id":         sample["id"],
            "question":   sample["question"],
            "ground_truth": gts[0],
            "prediction": prediction,
            "EM":  round(em,  3),
            "F1":  round(f1s, 3),
            "ANLS":round(an,  3),
            "time_sec": round(elapsed, 3),
        }
        per_q.append(record)

        if verbose:
            status = "OK" if em == 1.0 else ("~~" if f1s >= 0.5 else "XX")
            print(f"  [{status}]  Q: {sample['question'][:65]}")
            print(f"        GT : {gts[0]}")
            print(f"        PR : {prediction}")
            print(f"        EM={em:.0f}  F1={f1s:.2f}  ANLS={an:.2f}  ({elapsed:.1f}s)")
            print()

    n = len(em_scores)
    results = {
        "mode":               "answerable_only",
        "num_samples":        n,
        "failed_predictions": failed,
        "exact_match_pct":   round(100 * sum(em_scores)   / n, 2),
        "f1_pct":            round(100 * sum(f1_scores)   / n, 2),
        "anls_pct":          round(100 * sum(anls_scores) / n, 2),
        "avg_sec_per_sample": round(sum(times) / len(times), 3),
        "total_time_min":     round(sum(times) / 60, 2),
        "per_question":       per_q,
    }
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate pipeline on SQuAD v2.0 — answerable questions only"
    )
    parser.add_argument(
        "--data_path",
        default="data/dev-v2.0.json",
        help="Path to SQuAD v2.0 dev JSON (default: data/dev-v2.0.json)"
    )
    parser.add_argument(
        "--max_samples", type=int, default=0,
        help="Max questions to evaluate (0 = all, default: 0)"
    )
    parser.add_argument(
        "--output",
        default="output/squad_answerable_results.json",
        help="Where to save the JSON results file"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print per-question predictions during evaluation"
    )
    args = parser.parse_args()

    # ── Load data ─────────────────────────────────────────────────────────────
    samples = load_squad_answerable(args.data_path, args.max_samples)
    if not samples:
        log.error("No samples loaded. Check --data_path.")
        return

    # ── Load reader ───────────────────────────────────────────────────────────
    log.info("Loading reader model…")
    from reader import Reader
    reader      = Reader()
    predict_fn  = make_predict_fn(reader)

    # ── Run evaluation ────────────────────────────────────────────────────────
    results = evaluate(predict_fn, samples, verbose=args.verbose)

    # ── Print summary ─────────────────────────────────────────────────────────
    n = results["num_samples"]
    print()
    print("=" * 60)
    print("  SQuAD v2.0  —  ANSWERABLE QUESTIONS ONLY")
    print("=" * 60)
    print(f"  Questions evaluated : {n}")
    print(f"  Exact Match         : {results['exact_match_pct']:>6.2f}%")
    print(f"  F1 Score            : {results['f1_pct']:>6.2f}%")
    print(f"  ANLS                : {results['anls_pct']:>6.2f}%")
    print(f"  Failed predictions  : {results['failed_predictions']}")
    print(f"  Speed               : {results['avg_sec_per_sample']:.3f}s / question")
    print(f"  Total time          : {results['total_time_min']:.1f} min")
    print("=" * 60)

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove per_question from top-level summary for a cleaner print
    summary = {k: v for k, v in results.items() if k != "per_question"}
    save_obj = {
        "summary":      summary,
        "per_question": results["per_question"],
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(save_obj, fh, indent=2, ensure_ascii=False)

    log.info(f"Results saved → {out_path}")
    print(f"\n  Full results saved → {out_path}")


if __name__ == "__main__":
    main()