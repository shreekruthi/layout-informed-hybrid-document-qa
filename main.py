# main.py
import time
from pathlib import Path
import logging

import layout_detector
import text_extractor
import chunker
import scorer
import refiner
import utils
from reader import Reader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

DATA_PATH = Path("data")
OUTPUT_PATH = Path("output")
MODEL_PATH = Path("models/doc-layout-yolov8n.pt")
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
TOP_K_RESULTS = 30


def process_documents(documents, layout_model):
    all_text_units = []
    for doc in documents:
        doc_filename = doc["filename"]
        pdf_path = DATA_PATH / doc_filename
        if not pdf_path.exists():
            logging.warning(f"File not found: {pdf_path}")
            continue
        logging.info(f"Processing: {doc_filename}")
        layout_regions = layout_detector.extract_layout(pdf_path, layout_model)
        extracted_blocks = text_extractor.extract_text_from_regions(
            pdf_path, layout_regions
        )
        doc_units = chunker.create_text_units(extracted_blocks, doc_filename)
        all_text_units.extend(doc_units)
    return all_text_units


def run_scoring(all_text_units, query, top_k=TOP_K_RESULTS):
    scorer_instance = scorer.Scorer(EMBEDDING_MODEL)

    logging.info("Building FAISS index...")
    scorer_instance.build_index(all_text_units)

    logging.info("Retrieving candidates...")
    candidate_units = scorer_instance.retrieve(
        all_text_units, query, top_k=200
    )
    logging.info(f"Candidates: {len(candidate_units)}")

    logging.info("Hybrid scoring...")
    # Pass cached query_vec — no re-encoding
    query_vec = scorer_instance.encode_query(query)
    ranked_units = scorer_instance.score_and_rank(
        candidate_units, query, query_vec=query_vec
    )

    logging.info("Cross-encoder reranking...")
    reranked_units = scorer_instance.cross_encoder_rerank(
        ranked_units[:200], query, top_k=top_k
    )

    return reranked_units, scorer_instance


def main():
    logging.info("Starting pipeline")
    start_time = time.time()
    OUTPUT_PATH.mkdir(exist_ok=True)

    input_data = utils.load_input_json(DATA_PATH / "input.json")
    documents = input_data["documents"]
    query = input_data["query"]
    logging.info(f"Query: {query}")

    layout_model = layout_detector.load_model(MODEL_PATH)
    if layout_model is None:
        logging.error("Layout model failed. Exiting.")
        return

    all_text_units = process_documents(documents, layout_model)
    if not all_text_units:
        logging.error("No text units extracted. Exiting.")
        return

    logging.info(f"Total units: {len(all_text_units)}")
    reranked_units, scorer_instance = run_scoring(
        all_text_units, query, TOP_K_RESULTS
    )

    refined_sections = refiner.refine_sections(
        reranked_units, query, scorer_instance.model
    )

    # --- Reader: extract precise answer ---
    reader = Reader()
    answer_result = reader.answer_multi_passage(query, refined_sections)
    logging.info(
        f"Answer: '{answer_result['answer']}' "
        f"(confidence: {answer_result['score']:.3f})"
    )

    output_path = OUTPUT_PATH / "output.json"
    utils.write_output_json(
        input_data, refined_sections, output_path, answer_result
    )

    elapsed = time.time() - start_time
    logging.info(f"Done in {elapsed:.2f}s")


# main.py — update run_pipeline_from_input only
def run_pipeline_from_input(
    input_data,
    layout_model=None,
    image_full_path=None   # NEW: full path override for DocVQA images
):
    documents = input_data.get("documents", [])
    query = input_data.get("query", "")

    if not documents or not query:
        logging.error("Missing 'documents' or 'query'.")
        return []

    if layout_model is None:
        layout_model = layout_detector.load_model(MODEL_PATH)
        if layout_model is None:
            return []

    # If image_full_path is provided (DocVQA mode),
    # bypass DATA_PATH and use the full path directly
    all_text_units = []

    if image_full_path:
        # Single image document — DocVQA mode
        image_path = Path(image_full_path)
        if not image_path.exists():
            logging.error(f"Image not found: {image_full_path}")
            return []

        logging.info(f"Processing image: {image_path.name}")
        layout_regions = layout_detector.extract_layout(
            image_path, layout_model
        )
        extracted_blocks = text_extractor.extract_text_from_regions(
            image_path, layout_regions
        )
        doc_units = chunker.create_text_units(
            extracted_blocks, image_path.name
        )
        all_text_units.extend(doc_units)

    else:
        # Normal PDF mode
        all_text_units = process_documents(documents, layout_model)

    if not all_text_units:
        logging.warning("No text units extracted.")
        return []

    reranked_units, scorer_instance = run_scoring(
        all_text_units, query, TOP_K_RESULTS
    )
    return refiner.refine_sections(
        reranked_units, query, scorer_instance.model
    )

if __name__ == "__main__":
    main()