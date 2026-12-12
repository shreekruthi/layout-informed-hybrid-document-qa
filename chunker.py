# chunker.py
from nltk.tokenize import sent_tokenize
import logging

HEADER_TYPES = {"title", "section-header", "header", "heading"}
MIN_TEXT_LENGTH = 15  # ignore OCR artifacts shorter than this


def create_text_units(extracted_blocks, doc_filename):
    units = []
    current_section_header = "Document Content"
    current_page = -1
    reading_order = 0

    # Sort by page, then top-to-bottom position
    ordered_blocks = sorted(extracted_blocks, key=lambda b: (b['page_number'], b['bbox_xyxy'][1]))

    for block in ordered_blocks:
        page_num = block['page_number']

        if page_num != current_page:
            current_page = page_num
            current_section_header = f"Page {current_page}"

        region_type = block['type'].lower()
        text = block.get('text', '').strip()

        if not text:
            continue

        # Update section header but don't index header blocks themselves
        if region_type in HEADER_TYPES:
            current_section_header = text
            continue

        # Filter out OCR noise
        min_len = 5 if region_type == 'table' else MIN_TEXT_LENGTH
        if len(text) < min_len:
            continue

        base = {
            "doc_filename": doc_filename,
            "page_number": page_num,
            "bbox_xyxy": block['bbox_xyxy'],
            "region_type": block['type'],
            "section_header": current_section_header,
            "reading_order": reading_order,
            "confidence": block.get("confidence", 0.9)
        }
        reading_order += 1

        # Block-level unit (always add)
        units.append({**base, "text": text, "granularity": "block"})

        # Paragraph-level units (only if block has multiple paragraphs)
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= MIN_TEXT_LENGTH]

        if len(paragraphs) > 1:
            for para in paragraphs:
                units.append({**base, "text": para, "granularity": "paragraph"})

                # Sentence-level units (only if paragraph has multiple sentences)
                try:
                    sentences = [s for s in sent_tokenize(para) if len(s.strip()) >= MIN_TEXT_LENGTH]
                    if len(sentences) > 1:
                        for sent in sentences:
                            units.append({**base, "text": sent, "granularity": "sentence"})
                except Exception:
                    logging.warning(f"Sentence tokenization failed for block on page {page_num}")

    logging.info(f"Created {len(units)} text units from {doc_filename}")
    return units