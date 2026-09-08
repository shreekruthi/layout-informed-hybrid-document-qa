"""
squad_eval.py — End-to-end SQuAD v2.0 evaluation for the PDF-QA pipeline.

Evaluates ONLY answerable questions (is_impossible=False) from SQuAD dev-v2.0.
Each question's context paragraph is written to a temporary PDF, then the
full pipeline is run: text extraction → chunking → FAISS+BM25 retrieval →
hybrid scoring → cross-encoder reranking → extractive refinement → DeBERTa reader.

Metrics reported:
  • Exact Match (EM)
  • Token-level F1
  • Answer Found Rate  (pipeline returned a non-empty string)

Usage:
  python squad_eval.py \
      --squad_path   data/dev-v2.0.json \
      --model_dir    models/doc-layout-yolov8n.pt \
      --output_dir   output/ \
      --num_samples  200 \
      --seed         42

  Set --num_samples 0 to run ALL 5928 answerable questions (slow, ~hours).
  Set --top_k_retrieve 100 to match the settings in answer_questions.py.
"""

import argparse
import json
import logging
import math
import random
import re
import string
import tempfile
import time
from collections import Counter
from pathlib import Path

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s | %(message)s"
)

# ── SQuAD metrics (identical to the official eval script) ────────────────────

def normalize_answer(s: str) -> str:
    """Lower-case, remove punctuation/articles/extra whitespace."""
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(c for c in s if c not in string.punctuation)
    return " ".join(s.split())


def compute_em(pred: str, gt: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gt))


def compute_f1(pred: str, gt: str) -> float:
    p_tokens = normalize_answer(pred).split()
    g_tokens = normalize_answer(gt).split()
    if not p_tokens or not g_tokens:
        return 0.0
    common = Counter(p_tokens) & Counter(g_tokens)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0
    precision = n_common / len(p_tokens)
    recall = n_common / len(g_tokens)
    return 2 * precision * recall / (precision + recall)


def best_scores(pred: str, gold_list: list[str]) -> tuple[float, float]:
    """Return best EM and F1 across all gold answers."""
    return (
        max(compute_em(pred, g) for g in gold_list),
        max(compute_f1(pred, g) for g in gold_list),
    )


# ── extract answerable QAs from SQuAD ─────────────────────────────────────────

def load_squad_answerable(squad_path: str) -> list[dict]:
    """
    Return a flat list of dicts, one per answerable question:
      {id, question, context, gold_answers: [str]}
    """
    with open(squad_path, encoding="utf-8") as fh:
        squad = json.load(fh)

    samples = []
    for article in squad["data"]:
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para["qas"]:
                if qa.get("is_impossible", False):
                    continue
                gold = list({a["text"] for a in qa["answers"] if a["text"].strip()})
                if not gold:
                    continue
                samples.append({
                    "id": qa["id"],
                    "question": qa["question"],
                    "context": context,
                    "gold_answers": gold,
                })
    return samples


# ── write context paragraph to a temporary PDF ────────────────────────────────

# ── Unicode font search (resolved once at import time) ────────────────────────
# SQuAD contexts contain –, √, ē, ᵻ, Arabic chars, etc.
# Helvetica (latin-1 only) crashes on these. We prefer DejaVu Sans which
# covers the full Basic Multilingual Plane, then fall back to other system fonts.

_UNICODE_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/Library/Fonts/Arial Unicode.ttf",           # macOS
    "C:/Windows/Fonts/arial.ttf",                 # Windows
]

def _find_unicode_font() -> str | None:
    for p in _UNICODE_FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None

_UNICODE_FONT_PATH = _find_unicode_font()


def context_to_pdf(context: str, path: Path) -> None:
    """
    Write a plain-text context paragraph into a minimal PDF using fpdf2.

    Uses a Unicode TrueType font (DejaVu Sans preferred) so that any character
    found in SQuAD — em-dashes, square-root signs, Arabic letters, IPA symbols,
    etc. — is rendered correctly instead of raising a font-encoding error.

    Falls back chain:
      1. fpdf2  + Unicode TTF   (preferred — silent, handles all BMP chars)
      2. fpdf2  + Helvetica     (latin-1 only — works when no special chars)
      3. reportlab              (handles Unicode natively via its own fonts)
    """
    # ── attempt 1: fpdf2 with Unicode TTF ────────────────────────────
    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.set_margins(15, 15, 15)
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        if _UNICODE_FONT_PATH:
            # fpdf2 >= 2.5: just pass the .ttf path; uni=True is deprecated
            pdf.add_font("UniFont", fname=_UNICODE_FONT_PATH)
            pdf.set_font("UniFont", size=11)
        else:
            # No TTF found — fall back to Helvetica (may crash on exotic chars)
            pdf.set_font("Helvetica", size=11)

        # Replace characters that have no glyph even in DejaVu with close ASCII
        # equivalents, so we never get a hard crash on truly exotic code points.
        safe_context = _sanitize_for_pdf(context)
        pdf.multi_cell(0, 6, safe_context)
        pdf.output(str(path))
        return

    except ImportError:
        pass  # fpdf2 not installed, try reportlab

    # ── attempt 2: reportlab (handles Unicode natively) ──────────────
    try:
        from reportlab.platypus import SimpleDocTemplate, Paragraph
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.pagesizes import letter

        doc = SimpleDocTemplate(str(path), pagesize=letter)
        styles = getSampleStyleSheet()
        safe = _sanitize_for_pdf(context).replace("\n", "<br/>")
        doc.build([Paragraph(safe, styles["Normal"])])
        return

    except ImportError:
        pass

    raise RuntimeError(
        "Neither fpdf2 nor reportlab is installed.\n"
        "Install one:  pip install fpdf2   or  pip install reportlab"
    )


def _sanitize_for_pdf(text: str) -> str:
    """
    Replace code points that are outside the Basic Multilingual Plane
    (U+10000+) with '?' since even DejaVu Sans doesn't cover them.
    Also normalise some common Unicode punctuation to ASCII equivalents
    so they render cleanly even with latin-1 fallback fonts.
    """
    # Common typographic substitutions (keeps meaning, survives any font)
    _REPLACEMENTS = {
        "\u2013": "-",   # en-dash
        "\u2014": "--",  # em-dash
        "\u2018": "'",   # left single quote
        "\u2019": "'",   # right single quote
        "\u201c": '"',   # left double quote
        "\u201d": '"',   # right double quote
        "\u2026": "...", # ellipsis
        "\u00a0": " ",   # non-breaking space
    }
    for src, dst in _REPLACEMENTS.items():
        text = text.replace(src, dst)

    # Drop anything above U+FFFF (surrogate pairs / emoji) — DejaVu can't render them
    text = "".join(c if ord(c) <= 0xFFFF else "?" for c in text)
    return text


# ── single-sample pipeline run ────────────────────────────────────────────────

def run_pipeline_on_context(
    question: str,
    context: str,
    sc,
    reader,
    refiner_module,
    tmp_dir: Path,
    top_k_retrieve: int = 100,
    top_k_rerank: int = 15,
    top_k_context: int = 15,
) -> dict:
    """
    Full pipeline for one (question, context) pair:
      1. Write context to a PDF
      2. Extract text units with fitz (mirrors answer_questions.py)
      3. Build a fresh FAISS+BM25 index
      4. Retrieve → hybrid-score → cross-encoder rerank → refine → read

    Returns {answer: str, score: float, elapsed: float}
    """
    import fitz  # PyMuPDF

    # ── 1. write context to temp PDF ─────────────────────────────────
    pdf_path = tmp_dir / "ctx.pdf"
    context_to_pdf(context, pdf_path)

    # ── 2. extract text units (same logic as answer_questions.py) ────
    doc = fitz.open(str(pdf_path))
    units = []
    uid = 0
    for page_num in range(doc.page_count):
        page = doc[page_num]
        blocks = page.get_text("blocks")
        blocks.sort(key=lambda b: b[1])
        page_texts = []

        for block in blocks:
            text = block[4].strip()
            if not text or len(text) < 3:
                continue
            text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

            units.append({
                "doc_filename": "ctx.pdf",
                "page_number": page_num + 1,
                "bbox_xyxy": list(block[:4]),
                "region_type": "Text",
                "section_header": f"Page {page_num + 1}",
                "reading_order": uid,
                "confidence": 1.0,
                "text": text,
                "granularity": "block",
                "embedding": None,
            })
            uid += 1
            page_texts.append(text)

            for sent in re.split(r"(?<=[.!?])\s+", text):
                sent = sent.strip()
                if len(sent) >= 10:
                    units.append({
                        "doc_filename": "ctx.pdf",
                        "page_number": page_num + 1,
                        "bbox_xyxy": list(block[:4]),
                        "region_type": "Text",
                        "section_header": f"Page {page_num + 1}",
                        "reading_order": uid,
                        "confidence": 1.0,
                        "text": sent,
                        "granularity": "sentence",
                        "embedding": None,
                    })
                    uid += 1

        # sliding window of 3 consecutive blocks
        for i in range(len(page_texts) - 2):
            window = " ".join(page_texts[i : i + 3]).strip()
            if len(window) >= 20:
                units.append({
                    "doc_filename": "ctx.pdf",
                    "page_number": page_num + 1,
                    "bbox_xyxy": [0, 0, 100, 100],
                    "region_type": "Text",
                    "section_header": f"Page {page_num + 1}",
                    "reading_order": uid,
                    "confidence": 0.9,
                    "text": window,
                    "granularity": "paragraph",
                    "embedding": None,
                })
                uid += 1

    doc.close()

    if not units:
        return {"answer": "", "score": 0.0, "elapsed": 0.0}

    # ── 3. build fresh index for this context ────────────────────────
    sc.build_index(units)

    # ── 4. retrieve → score → rerank → refine → read ─────────────────
    t0 = time.time()

    candidates = sc.retrieve(units, question, top_k=top_k_retrieve)
    query_vec = sc.encode_query(question)
    ranked = sc.score_and_rank(candidates, question, query_vec=query_vec)
    reranked = sc.cross_encoder_rerank(ranked[:top_k_retrieve], question, top_k=top_k_rerank)
    refined = refiner_module.refine_sections(reranked, question, sc.model)

    result = reader.answer_multi_passage(question, refined, top_k_context=top_k_context)
    prediction = result.get("answer", "").strip()
    confidence = result.get("score", 0.0)

    # concat-context fallback (mirrors answer_questions.py)
    if not prediction and refined:
        context_str = " ".join(
            s["refined_text"]
            for s in refined[:10]
            if s.get("refined_text", "").strip()
        )
        if context_str.strip():
            r2 = reader._predict_single(question, context_str)
            if r2.get("answer", "").strip():
                prediction = r2["answer"].strip()
                confidence = r2.get("score", 0.0)

    # fix hyphenated line breaks
    prediction = re.sub(r"-\s+", "-", prediction)

    elapsed = time.time() - t0
    return {"answer": prediction, "score": confidence, "elapsed": elapsed}


# ── main evaluation loop ──────────────────────────────────────────────────────

def evaluate(args):
    # ── load pipeline modules ─────────────────────────────────────────
    print("=" * 70)
    print("  SQuAD v2.0 — Answerable Questions — Pipeline Evaluation")
    print("=" * 70)

    print("\n[1/4] Loading pipeline models …")
    t_load = time.time()

    import sys
    # Make sure the project root is on the path so we can import
    # scorer, reader, refiner exactly as the project uses them.
    project_root = Path(args.project_root).resolve()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    import scorer as scorer_module
    import refiner as refiner_module
    from reader import Reader

    sc = scorer_module.Scorer("BAAI/bge-base-en-v1.5")
    reader = Reader()  # deepset/deberta-v3-large-squad2 by default

    print(f"   Models loaded in {time.time() - t_load:.1f}s")

    # ── load SQuAD ────────────────────────────────────────────────────
    print("\n[2/4] Loading SQuAD dev-v2.0 …")
    all_samples = load_squad_answerable(args.squad_path)
    print(f"   Total answerable questions: {len(all_samples)}")

    if args.num_samples and args.num_samples < len(all_samples):
        random.seed(args.seed)
        samples = random.sample(all_samples, args.num_samples)
        print(f"   Sampling {args.num_samples} questions (seed={args.seed})")
    else:
        samples = all_samples
        print(f"   Running ALL {len(samples)} answerable questions")

    # ── run evaluation ────────────────────────────────────────────────
    print(f"\n[3/4] Running pipeline on {len(samples)} questions …\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    em_list, f1_list = [], []
    answered = 0
    errors = 0

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        for i, sample in enumerate(samples):
            qid = sample["id"]
            question = sample["question"]
            context = sample["context"]
            gold = sample["gold_answers"]

            try:
                out = run_pipeline_on_context(
                    question=question,
                    context=context,
                    sc=sc,
                    reader=reader,
                    refiner_module=refiner_module,
                    tmp_dir=tmp_dir,
                    top_k_retrieve=args.top_k_retrieve,
                    top_k_rerank=args.top_k_rerank,
                    top_k_context=args.top_k_context,
                )
                prediction = out["answer"]
                confidence = out["score"]
                elapsed = out["elapsed"]

            except Exception as exc:
                logging.error(f"Q {i+1} ({qid}) failed: {exc}")
                prediction = ""
                confidence = 0.0
                elapsed = 0.0
                errors += 1

            em, f1 = best_scores(prediction, gold)
            em_list.append(em)
            f1_list.append(f1)
            if prediction:
                answered += 1

            # progress log
            n_done = i + 1
            avg_em = 100 * sum(em_list) / n_done
            avg_f1 = 100 * sum(f1_list) / n_done
            status = "✓" if em == 1.0 else ("~" if f1 >= 0.5 else "✗")
            print(
                f"  [{n_done:>4}/{len(samples)}] {status}  "
                f"EM={avg_em:5.1f}%  F1={avg_f1:5.1f}%  "
                f"({elapsed:.1f}s)  Q: {question[:55]}"
            )

            results.append({
                "id": qid,
                "question": question,
                "gold_answers": gold,
                "predicted": prediction,
                "confidence": round(confidence, 4),
                "em": em,
                "f1": round(f1, 3),
                "elapsed_s": round(elapsed, 2),
            })

    # ── summary ───────────────────────────────────────────────────────
    n = len(em_list)
    final_em = 100 * sum(em_list) / n
    final_f1 = 100 * sum(f1_list) / n
    answer_rate = 100 * answered / n
    exact_count = sum(1 for e in em_list if e == 1.0)
    partial_count = sum(1 for r in results if r["f1"] >= 0.5 and r["em"] < 1.0)
    wrong_count = n - exact_count - partial_count

    summary = {
        "dataset": "SQuAD v2.0 (answerable only)",
        "num_questions": n,
        "num_sampled": args.num_samples if args.num_samples else "all",
        "seed": args.seed,
        "exact_match_pct": round(final_em, 2),
        "f1_pct": round(final_f1, 2),
        "answer_found_rate_pct": round(answer_rate, 2),
        "exact_count": exact_count,
        "partial_count": partial_count,
        "wrong_count": wrong_count,
        "errors": errors,
        "pipeline": {
            "retriever": "BAAI/bge-base-en-v1.5 (FAISS dense) + BM25 (RRF fusion)",
            "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "reader": "deepset/deberta-v3-large-squad2",
            "top_k_retrieve": args.top_k_retrieve,
            "top_k_rerank": args.top_k_rerank,
            "top_k_context": args.top_k_context,
        },
    }

    print("\n" + "=" * 70)
    print("  FINAL RESULTS")
    print("=" * 70)
    print(f"  Questions evaluated : {n}")
    print(f"  Exact Match         : {final_em:.2f}%  ({exact_count}/{n})")
    print(f"  Token-level F1      : {final_f1:.2f}%")
    print(f"  Answer Found Rate   : {answer_rate:.2f}%")
    print(f"  [✓] Exact           : {exact_count}")
    print(f"  [~] Partial (F1≥.5) : {partial_count}")
    print(f"  [✗] Wrong/Empty     : {wrong_count}")
    if errors:
        print(f"  [!] Pipeline errors : {errors}")
    print("=" * 70)

    # ── save results ──────────────────────────────────────────────────
    print("\n[4/4] Saving results …")
    out_path = output_dir / "squad_eval_results.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "results": results}, fh, indent=2, ensure_ascii=False)
    print(f"   Saved → {out_path}")

    # also save a compact CSV for quick inspection
    csv_path = output_dir / "squad_eval_results.csv"
    with open(csv_path, "w", encoding="utf-8") as fh:
        fh.write("id,em,f1,predicted,gold\n")
        for r in results:
            pred = r["predicted"].replace('"', "'")
            gold = r["gold_answers"][0].replace('"', "'")
            fh.write(f'"{r["id"]}",{r["em"]},{r["f1"]},"{pred}","{gold}"\n')
    print(f"   Saved → {csv_path}")

    return summary


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="End-to-end SQuAD v2.0 evaluation for the PDF-QA pipeline."
    )
    p.add_argument(
        "--squad_path",
        default="data/dev-v2.0.json",
        help="Path to SQuAD dev-v2.0.json (default: data/dev-v2.0.json)",
    )
    p.add_argument(
        "--project_root",
        default=".",
        help="Root directory of the project (where scorer.py, reader.py etc. live). "
             "Default: current directory.",
    )
    p.add_argument(
        "--output_dir",
        default="output",
        help="Directory to write squad_eval_results.json/.csv (default: output/)",
    )
    p.add_argument(
        "--num_samples",
        type=int,
        default=200,
        help="Number of answerable questions to evaluate. "
             "0 = run all 5928 (default: 200).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42).",
    )
    p.add_argument(
        "--top_k_retrieve",
        type=int,
        default=100,
        help="Number of candidates for initial retrieval (default: 100).",
    )
    p.add_argument(
        "--top_k_rerank",
        type=int,
        default=15,
        help="Number of passages passed to cross-encoder reranker (default: 15).",
    )
    p.add_argument(
        "--top_k_context",
        type=int,
        default=15,
        help="Number of refined passages passed to the reader (default: 15).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)