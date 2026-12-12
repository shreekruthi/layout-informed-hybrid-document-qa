# utils.py
import json
import datetime
from pathlib import Path
import logging

REQUIRED_INPUT_KEYS = {"documents", "query"}


def load_input_json(json_path: Path) -> dict:
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        logging.error(f"input.json not found at: {json_path}")
        raise
    except json.JSONDecodeError as e:
        logging.error(f"input.json is not valid JSON: {e}")
        raise

    if not isinstance(data, dict):
        raise ValueError("input.json must contain an object.")
    missing = REQUIRED_INPUT_KEYS - data.keys()
    if missing:
        raise ValueError(f"input.json missing keys: {missing}")
    if not isinstance(data["documents"], list) or not data["documents"]:
        raise ValueError("'documents' must be a nonempty list.")
    for doc in data["documents"]:
        if not isinstance(doc, dict) or not isinstance(doc.get("filename"), str) or not doc["filename"].strip():
            raise ValueError("Each document must have a nonempty filename.")
    if not isinstance(data["query"], str) or not data["query"].strip():
        raise ValueError("'query' is empty.")

    return data


def write_output_json(
    input_data: dict,
    refined_sections: list[dict],
    output_path: Path,
    answer_result: dict = None   # new: precise answer from reader
):
    if not refined_sections:
        logging.warning("write_output_json: empty refined_sections.")

    output_data = {
        "metadata": {
            "input_documents": input_data.get("documents", []),
            "persona": input_data.get("persona", {}),
            "job_to_be_done": input_data.get("job_to_be_done", {}),
            "processing_timestamp": datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat()
        },
        "extracted_sections": [],
    }

    # Add precise answer at top level if reader was used
    if answer_result:
        output_data["answer"] = {
            "text": answer_result.get("answer", ""),
            "confidence": answer_result.get("score", 0.0),
            "source": answer_result.get("source"),
            "no_answer": answer_result.get("no_answer", False)
        }

    for section in refined_sections:
        output_data["extracted_sections"].append({
            "document": section["doc_filename"],
            "page_number": section["page_number"],
            "section_title": section["section_header"],
            "importance_rank": section["importance_rank"],
            "sub_section_analysis": {
                "refined_text": section["refined_text"],
                "page_constraints": section["page_constraints"],
                "rationale": section["rationale"]
            }
        })

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)
        logging.info(
            f"Output → {output_path} ({len(refined_sections)} sections)"
        )
    except Exception as e:
        logging.error(f"Write failed: {e}")
        raise