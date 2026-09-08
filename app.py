# app.py
import os
import re
import fitz
import logging
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

logging.basicConfig(level=logging.INFO)

app = Flask(__name__, static_folder="static")
CORS(app)

UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)
ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg", "tiff", "tif", "bmp"}

_scorer_instance = None
_reader_instance = None
_layout_model = None

# ── Tesseract path ────────────────────────────────────────────────────
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def setup_tesseract():
    import pytesseract
    if os.path.exists(TESSERACT_PATH):
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


def get_layout_model():
    global _layout_model
    if _layout_model is None:
        import layout_detector
        _layout_model = layout_detector.load_model(
            Path("models/doc-layout-yolov8n.pt")
        )
    return _layout_model


def get_scorer():
    global _scorer_instance
    if _scorer_instance is None:
        import scorer as scorer_module
        _scorer_instance = scorer_module.Scorer("BAAI/bge-base-en-v1.5")
    return _scorer_instance


def get_reader():
    global _reader_instance
    if _reader_instance is None:
        from reader import Reader
        _reader_instance = Reader()
    return _reader_instance


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def is_image_file(file_path: Path) -> bool:
    return file_path.suffix.lower() in {
        ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"
    }


def clean_text(text: str) -> str:
    """Normalize OCR and fitz extracted text."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"\n(\s*\n)+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def make_unit(text, filename, page_num, granularity,
              region_type="Text", section_header=None,
              bbox=None, confidence=1.0, uid=0):
    return {
        "doc_filename": filename,
        "page_number": page_num,
        "bbox_xyxy": bbox or [0, 0, 100, 100],
        "region_type": region_type,
        "section_header": section_header or f"Page {page_num}",
        "reading_order": uid,
        "confidence": confidence,
        "text": text,
        "granularity": granularity,
        "embedding": None,
    }


def split_to_sentences(text):
    return [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text)
        if len(s.strip()) >= 10
    ]


def ocr_image_object(img, config="--psm 6 -l eng"):
    """Run Tesseract on a PIL image, return cleaned text."""
    import pytesseract
    setup_tesseract()
    try:
        text = pytesseract.image_to_string(img, config=config)
        return clean_text(text)
    except Exception as e:
        logging.warning(f"Tesseract failed: {e}")
        return ""


# ── Core extraction per page ──────────────────────────────────────────

def extract_page_comprehensive(
    page, page_num: int, filename: str,
    uid_start: int, dpi: int = 200
) -> tuple[list, int]:
    """
    Extracts ALL content from a single PDF page:
    1. fitz text layer (fast, perfect for text)
    2. Rasterize page → OCR (catches images, graphics-based tables)
    3. YOLO region detection on rasterized page (layout-aware)
    4. Embedded image extraction + OCR
    Returns (units, next_uid).
    """
    from PIL import Image
    import io

    units = []
    uid = uid_start
    fname = filename

    # ── Step 1: fitz text layer ───────────────────────────────────────
    fitz_blocks = page.get_text("blocks")
    fitz_blocks.sort(key=lambda b: (b[1], b[0]))  # top-to-bottom, left-to-right

    fitz_texts = []   # keep track to avoid duplicates later
    page_texts = []   # for sliding window

    for block in fitz_blocks:
        raw = block[4].strip()
        if not raw or len(raw) < 3:
            continue
        text = clean_text(raw)
        fitz_texts.append(text[:50])  # fingerprint for dedup
        page_texts.append(text)

        units.append(make_unit(
            text, fname, page_num, "block",
            bbox=list(block[:4]), uid=uid
        ))
        uid += 1

        for sent in split_to_sentences(text):
            units.append(make_unit(
                sent, fname, page_num, "sentence",
                bbox=list(block[:4]), uid=uid
            ))
            uid += 1

    # Sliding window over fitz blocks
    for i in range(len(page_texts) - 2):
        window = " ".join(page_texts[i:i + 3]).strip()
        if len(window) >= 20:
            units.append(make_unit(
                window, fname, page_num, "paragraph", uid=uid
            ))
            uid += 1

    # ── Step 2: Rasterize full page → OCR ────────────────────────────
    # This catches tables rendered as lines+text graphics, and
    # any content fitz's text layer missed
    try:
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img_bytes = pix.tobytes("png")
        page_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_w, img_h = page_img.size

        # Full page OCR
        full_ocr = ocr_image_object(
            page_img, config="--psm 6 -l eng"
        )

        if full_ocr and len(full_ocr) >= 20:
            # Split into blocks
            ocr_blocks = [
                b.strip()
                for b in re.split(r"\n\n+", full_ocr)
                if len(b.strip()) >= 5
            ]

            new_ocr_blocks = []
            for ocr_block in ocr_blocks:
                # Dedup: skip if fitz already captured this
                fp = ocr_block[:50]
                already = any(
                    fp[:30] in ft or ft[:30] in fp
                    for ft in fitz_texts
                )
                if already:
                    continue

                new_ocr_blocks.append(ocr_block)
                units.append(make_unit(
                    ocr_block, fname, page_num, "block",
                    region_type="Text",
                    section_header=f"Page {page_num} (OCR)",
                    confidence=0.85, uid=uid
                ))
                uid += 1

                for sent in split_to_sentences(ocr_block):
                    units.append(make_unit(
                        sent, fname, page_num, "sentence",
                        region_type="Text",
                        section_header=f"Page {page_num} (OCR)",
                        confidence=0.85, uid=uid
                    ))
                    uid += 1

            # Sliding window over new OCR blocks
            for i in range(len(new_ocr_blocks) - 2):
                window = " ".join(new_ocr_blocks[i:i + 3])
                if len(window) >= 20:
                    units.append(make_unit(
                        window, fname, page_num, "paragraph",
                        confidence=0.8, uid=uid
                    ))
                    uid += 1

            # Add full page OCR as one big unit (helps reader with
            # questions that span multiple regions / table rows)
            units.append(make_unit(
                full_ocr[:4000], fname, page_num, "block",
                region_type="Text",
                section_header=f"Page {page_num} (full OCR)",
                confidence=0.7, uid=uid
            ))
            uid += 1

        # ── Step 3: YOLO on rasterized page ──────────────────────────
        layout_model = get_layout_model()
        if layout_model is not None:
            try:
                results = layout_model(page_img, verbose=False)[0]
                boxes = results.boxes.cpu().numpy()
                class_names = layout_model.names

                for box in sorted(
                    boxes,
                    key=lambda b: b.xyxy[0][1]  # top-to-bottom
                ):
                    conf = float(box.conf[0])
                    if conf < 0.3:
                        continue

                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    class_id = int(box.cls[0])
                    class_name = class_names.get(class_id, "Text")

                    # Only process regions likely to have missed content
                    # Tables and figures are the key targets
                    if class_name.lower() not in {
                        "table", "figure", "picture",
                        "list-item", "formula"
                    }:
                        continue

                    pad = 8
                    crop = page_img.crop((
                        max(0, x1 - pad), max(0, y1 - pad),
                        min(img_w, x2 + pad), min(img_h, y2 + pad)
                    ))

                    # Table: use grid-aware config
                    if class_name.lower() == "table":
                        region_ocr = ocr_image_object(
                            crop, "--psm 6 -l eng"
                        )
                    else:
                        region_ocr = ocr_image_object(
                            crop, "--psm 6 -l eng"
                        )

                    if not region_ocr or len(region_ocr) < 5:
                        continue

                    # Scale bbox back to PDF coordinates
                    scale = 72.0 / dpi
                    pdf_bbox = [
                        x1 * scale, y1 * scale,
                        x2 * scale, y2 * scale
                    ]

                    units.append(make_unit(
                        region_ocr, fname, page_num, "block",
                        region_type=class_name,
                        section_header=f"Page {page_num} ({class_name})",
                        bbox=pdf_bbox,
                        confidence=conf, uid=uid
                    ))
                    uid += 1

                    for sent in split_to_sentences(region_ocr):
                        units.append(make_unit(
                            sent, fname, page_num, "sentence",
                            region_type=class_name,
                            section_header=f"Page {page_num} ({class_name})",
                            bbox=pdf_bbox,
                            confidence=conf, uid=uid
                        ))
                        uid += 1

            except Exception as e:
                logging.warning(f"YOLO on page {page_num} failed: {e}")

        # ── Step 4: Extract embedded images from PDF ──────────────────
        try:
            image_list = page.get_images(full=True)
            for img_index, img_info in enumerate(image_list):
                xref = img_info[0]
                try:
                    base_img = page.parent.extract_image(xref)
                    img_bytes_data = base_img["image"]
                    embedded_img = Image.open(
                        io.BytesIO(img_bytes_data)
                    ).convert("RGB")

                    # Only OCR if image is large enough to contain text
                    if (embedded_img.width < 50 or
                            embedded_img.height < 50):
                        continue

                    img_ocr = ocr_image_object(
                        embedded_img, "--psm 6 -l eng"
                    )

                    if img_ocr and len(img_ocr) >= 10:
                        units.append(make_unit(
                            img_ocr, fname, page_num, "block",
                            region_type="Picture",
                            section_header=(
                                f"Page {page_num} (embedded image)"
                            ),
                            confidence=0.8, uid=uid
                        ))
                        uid += 1

                        for sent in split_to_sentences(img_ocr):
                            units.append(make_unit(
                                sent, fname, page_num, "sentence",
                                region_type="Picture",
                                section_header=(
                                    f"Page {page_num} (embedded image)"
                                ),
                                confidence=0.8, uid=uid
                            ))
                            uid += 1

                except Exception:
                    continue

        except Exception as e:
            logging.warning(f"Embedded image extraction failed: {e}")

    except Exception as e:
        logging.warning(f"Page rasterization failed: {e}")

    return units, uid


# ── Top-level extractors ──────────────────────────────────────────────

def extract_from_pdf(file_path: Path) -> tuple[list, str]:
    """
    Comprehensive PDF extraction:
    - All pages get fitz text + OCR + YOLO + embedded image OCR
    - Works for native, scanned, and mixed PDFs
    """
    doc = fitz.open(str(file_path))
    all_units = []
    uid = 0

    logging.info(
        f"Processing PDF: {file_path.name} "
        f"({doc.page_count} pages)"
    )

    for page_num in range(doc.page_count):
        page = doc[page_num]
        page_units, uid = extract_page_comprehensive(
            page, page_num + 1, file_path.name, uid
        )
        all_units.extend(page_units)
        logging.info(
            f"  Page {page_num + 1}: "
            f"{len(page_units)} units extracted"
        )

    doc.close()

    # Determine method description
    fitz_count = sum(
        1 for u in all_units
        if "OCR" not in u.get("section_header", "")
        and u["granularity"] == "block"
    )
    ocr_count = sum(
        1 for u in all_units
        if "OCR" in u.get("section_header", "")
        and u["granularity"] == "block"
    )
    method = (
        f"fitz ({fitz_count} text blocks) + "
        f"OCR ({ocr_count} OCR blocks) + "
        f"YOLO region detection"
    )

    return all_units, method


def extract_from_image(file_path: Path) -> tuple[list, str]:
    """Extract from a standalone image file."""
    from PIL import Image
    import pytesseract
    setup_tesseract()

    img = Image.open(str(file_path)).convert("RGB")
    img_w, img_h = img.size

    units = []
    uid = 0
    fname = file_path.name

    # Full image OCR
    full_ocr = ocr_image_object(img, "--psm 6 -l eng")
    method = "Tesseract OCR"

    if full_ocr and len(full_ocr) >= 10:
        blocks = [
            b.strip()
            for b in re.split(r"\n\n+", full_ocr)
            if len(b.strip()) >= 5
        ]

        for block_text in blocks:
            units.append(make_unit(
                block_text, fname, 1, "block",
                bbox=[0, 0, img_w, img_h],
                confidence=0.85, uid=uid
            ))
            uid += 1
            for sent in split_to_sentences(block_text):
                units.append(make_unit(
                    sent, fname, 1, "sentence",
                    bbox=[0, 0, img_w, img_h],
                    confidence=0.85, uid=uid
                ))
                uid += 1

        # Sliding window
        for i in range(len(blocks) - 2):
            window = " ".join(blocks[i:i + 3])
            if len(window) >= 20:
                units.append(make_unit(
                    window, fname, 1, "paragraph",
                    confidence=0.8, uid=uid
                ))
                uid += 1

        # Full document unit
        units.append(make_unit(
            full_ocr[:4000], fname, 1, "block",
            section_header="Full Document",
            confidence=0.7, uid=uid
        ))
        uid += 1

    # YOLO regions
    layout_model = get_layout_model()
    if layout_model is not None:
        try:
            results = layout_model(img, verbose=False)[0]
            boxes = results.boxes.cpu().numpy()
            class_names = layout_model.names

            for box in sorted(boxes, key=lambda b: b.xyxy[0][1]):
                conf = float(box.conf[0])
                if conf < 0.3:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                class_id = int(box.cls[0])
                class_name = class_names.get(class_id, "Text")

                pad = 5
                crop = img.crop((
                    max(0, x1 - pad), max(0, y1 - pad),
                    min(img_w, x2 + pad), min(img_h, y2 + pad)
                ))
                region_ocr = ocr_image_object(crop)
                if not region_ocr or len(region_ocr) < 5:
                    continue

                units.append(make_unit(
                    region_ocr, fname, 1, "block",
                    region_type=class_name,
                    section_header=f"Region ({class_name})",
                    bbox=[x1, y1, x2, y2],
                    confidence=conf, uid=uid
                ))
                uid += 1
                method = "Tesseract OCR + YOLO regions"

        except Exception as e:
            logging.warning(f"YOLO on image failed: {e}")

    return units, method


# ── Document store ────────────────────────────────────────────────────
document_store = {}


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/upload", methods=["POST"])
def upload_document():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename or not allowed_file(file.filename):
        return jsonify({
            "error": "Invalid file. Allowed: PDF, PNG, JPG, JPEG, TIFF"
        }), 400

    filename = secure_filename(file.filename)
    save_path = UPLOAD_FOLDER / filename
    file.save(save_path)

    try:
        if is_image_file(save_path):
            units, method = extract_from_image(save_path)
        else:
            # PDFs always go through comprehensive extraction
            units, method = extract_from_pdf(save_path)

        if not units:
            return jsonify({
                "error": (
                    "No text extracted. Check that Tesseract "
                    "is installed and the file is readable."
                )
            }), 422

        sc = get_scorer()
        sc.build_index(units)
        document_store[filename] = units

        page_count = max(u["page_number"] for u in units)
        logging.info(
            f"Done: {filename} | "
            f"{len(units)} units | "
            f"{page_count} pages | {method}"
        )

        return jsonify({
            "success": True,
            "filename": filename,
            "page_count": page_count,
            "text_units": len(units),
            "extraction_method": method,
            "message": (
                f"Extracted {len(units)} text units "
                f"from {page_count} page(s).\n{method}"
            )
        })

    except Exception as e:
        logging.error(f"Upload error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask_question():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON body"}), 400

    filename = data.get("filename", "").strip()
    question = data.get("question", "").strip()

    if not filename:
        return jsonify({"error": "No filename"}), 400
    if not question:
        return jsonify({"error": "No question"}), 400
    if filename not in document_store:
        return jsonify({
            "error": "Document not found. Please re-upload."
        }), 404

    import time
    import refiner as refiner_module

    t0 = time.time()
    units = document_store[filename]

    try:
        sc = get_scorer()
        reader = get_reader()

        candidates = sc.retrieve(units, question, top_k=100)
        query_vec = sc.encode_query(question)
        ranked = sc.score_and_rank(
            candidates, question, query_vec=query_vec
        )
        reranked = sc.cross_encoder_rerank(
            ranked[:100], question, top_k=15
        )
        refined = refiner_module.refine_sections(
            reranked, question, sc.model
        )

        result = reader.answer_multi_passage(
            question, refined, top_k_context=15
        )
        answer = result.get("answer", "").strip()
        confidence = result.get("score", 0.0)

        # Concat fallback
        if not answer and refined:
            context = " ".join(
                s["refined_text"] for s in refined[:10]
                if s.get("refined_text", "").strip()
            )
            if context.strip():
                r2 = reader._predict_single(question, context)
                if r2.get("answer", "").strip():
                    answer = r2["answer"].strip()
                    confidence = r2.get("score", 0.0)

        # Term-overlap fallback — last resort
        if not answer or confidence < 0.05:
            q_words = set(question.lower().split())
            block_units = [
                u for u in units
                if u.get("granularity") == "block"
                and len(u.get("text", "")) >= 30
            ]
            scored_blocks = sorted(
                block_units,
                key=lambda u: len(
                    q_words & set(u["text"].lower().split())
                ),
                reverse=True
            )
            if scored_blocks:
                ctx = " ".join(
                    u["text"] for u in scored_blocks[:5]
                )[:4000]
                r3 = reader._predict_single(question, ctx)
                if r3.get("answer", "").strip():
                    a3, s3 = r3["answer"].strip(), r3.get("score", 0.0)
                    if s3 > confidence:
                        answer, confidence = a3, s3

        answer = re.sub(r"-\s+", "-", answer)
        elapsed = round(time.time() - t0, 2)

        sources = []
        seen_pages = set()
        for sec in (refined or [])[:5]:
            pg = sec.get("page_number", 0)
            if pg not in seen_pages:
                seen_pages.add(pg)
                excerpt = sec.get("refined_text", "")
                sources.append({
                    "page": pg,
                    "section": sec.get("section_header", ""),
                    "excerpt": (
                        excerpt[:150] + "..."
                        if len(excerpt) > 150 else excerpt
                    ),
                })

        logging.info(
            f"Q: {question[:55]} | "
            f"A: {answer[:35]} | "
            f"conf={confidence:.3f} | {elapsed}s"
        )

        return jsonify({
            "answer": answer or "No answer found in document.",
            "confidence": round(float(confidence), 4),
            "confidence_pct": round(float(confidence) * 100, 1),
            "elapsed_sec": elapsed,
            "sources": sources,
            "no_answer": not answer,
        })

    except Exception as e:
        logging.error(f"Ask error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/documents", methods=["GET"])
def list_documents():
    docs = []
    for fname, units in document_store.items():
        page_count = max(
            u["page_number"] for u in units
        ) if units else 0
        docs.append({
            "filename": fname,
            "pages": page_count,
            "units": len(units),
        })
    return jsonify({"documents": docs})


@app.route("/clear", methods=["POST"])
def clear_document():
    data = request.get_json() or {}
    filename = data.get("filename", "")
    if filename in document_store:
        del document_store[filename]
        p = UPLOAD_FOLDER / filename
        if p.exists():
            p.unlink()
        return jsonify({"success": True})
    return jsonify({"error": "Not found"}), 404


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Document QA — Comprehensive Extraction")
    print("  Open: http://localhost:5000")
    print("=" * 55 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5000)