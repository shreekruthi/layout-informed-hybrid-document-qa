# refiner.py
import numpy as np
import hashlib
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
import logging

MIN_REFINED_LENGTH = 20  # discard refined_text shorter than this


def _stable_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _extract_best_sentences(
    sentences: list[str],
    query_vec: np.ndarray,
    model: SentenceTransformer,
    top_n: int
) -> str:
    """
    Select top_n sentences by similarity, then return them
    in their ORIGINAL ORDER to preserve coherence.
    """
    sent_vecs = model.encode(sentences, normalize_embeddings=True)
    sims = cos_sim(query_vec, sent_vecs)[0].numpy()

    # Get indices of top_n sentences, sorted by original position
    top_indices = sorted(
        np.argsort(sims)[-top_n:].tolist()
    )

    # Check if selected sentences are contiguous — if not,
    # prefer the highest-scoring contiguous window instead
    if len(top_indices) > 1:
        best_window = _best_contiguous_window(sims, top_n)
        return " ".join(sentences[i] for i in best_window)

    return " ".join(sentences[i] for i in top_indices)


def _best_contiguous_window(sims: np.ndarray, window_size: int) -> list[int]:
    """
    Finds the contiguous window of `window_size` sentences
    with the highest total similarity score.
    Produces coherent, readable output vs. scattered sentence picking.
    """
    n = len(sims)
    if window_size >= n:
        return list(range(n))

    best_start = 0
    best_score = float("-inf")

    for start in range(n - window_size + 1):
        window_score = float(np.sum(sims[start: start + window_size]))
        if window_score > best_score:
            best_score = window_score
            best_start = start

    return list(range(best_start, best_start + window_size))


def _sentences_per_granularity(granularity: str) -> int:
    """Return appropriate sentence count based on chunk granularity."""
    return {
        "sentence": 1,
        "paragraph": 3,
        "block": 5,
    }.get(granularity, 3)


def refine_sections(
    ranked_units: list[dict],
    query: str,
    model: SentenceTransformer,
) -> list[dict]:
    """
    Extractive refinement of top-ranked units.
    Keeps original text (no hallucination).
    """
    if not ranked_units:
        logging.warning("refine_sections received empty ranked_units.")
        return []

    query_vec = model.encode(query, normalize_embeddings=True)

    refined_output = []
    seen_text_hashes = set()

    for unit in ranked_units:
        text_hash = _stable_hash(unit["text"])
        if text_hash in seen_text_hashes:
            continue
        seen_text_hashes.add(text_hash)

        # Sentence segmentation
        try:
            sentences = sent_tokenize(unit["text"])
        except Exception as e:
            logging.warning(f"Sentence tokenization failed: {e}")
            sentences = unit["text"].split(". ")

        sentences = [s.strip() for s in sentences if s.strip()]
        if not sentences:
            continue

        # Granularity-aware sentence count
        top_n = _sentences_per_granularity(unit.get("granularity", "block"))

        # Extractive selection
        if len(sentences) <= top_n:
            refined_text = " ".join(sentences)
        else:
            refined_text = _extract_best_sentences(
                sentences, query_vec, model, top_n
            )

        # Skip if result is too short to be useful
        if len(refined_text.strip()) < MIN_REFINED_LENGTH:
            continue

        # Use cross_score as the primary score in rationale if available
        final_score = unit.get("cross_score", unit.get("score", 0.0))

        rationale = (
            f"Semantic score: {unit.get('s_embed', 0.0):.3f}, "
            f"cross-encoder score: {unit.get('cross_score', 'N/A')}. "
            f"Section: '{unit['section_header']}' "
            f"(type: {unit['region_type']}, final score: {final_score:.3f})."
        )

        refined_output.append({
            "doc_filename": unit["doc_filename"],
            "page_number": unit["page_number"],
            "section_header": unit["section_header"],
            "importance_rank": len(refined_output) + 1,
            "refined_text": refined_text,
            "page_constraints": [unit["page_number"]],
            "rationale": rationale
        })

    if not refined_output:
        logging.warning("refine_sections produced no output after filtering.")

    return refined_output