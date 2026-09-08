# layout_detector.py
from pathlib import Path
from pdf2image import convert_from_path
from PIL import Image
from ultralytics import YOLO
import fitz
import logging

PDF2IMAGE_DPI = 200
CONFIDENCE_THRESHOLD = 0.5
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp'}


def load_model(model_path):
    if not Path(model_path).exists():
        logging.error(f"Model file not found at: {model_path}")
        return None
    try:
        model = YOLO(model_path)
        logging.info(f"Model loaded. Class names: {model.names}")
        return model
    except Exception as e:
        logging.error(f"Error loading YOLO model: {e}")
        return None


def _is_image_file(path) -> bool:
    return Path(str(path)).suffix.lower() in IMAGE_EXTENSIONS


def _extract_layout_from_pdf_fitz(pdf_path: Path) -> list:
    """
    For text-layer PDFs: extract layout regions directly using fitz.
    No Poppler needed. Much faster than YOLO on images.
    Treats each text block on each page as a detected region.
    """
    regions = []
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as e:
        logging.error(f"fitz failed to open {pdf_path}: {e}")
        return []

    try:
        for page_num in range(doc.page_count):
            page = doc[page_num]
            blocks = page.get_text("dict")["blocks"]

            for block in blocks:
                if block.get("type") != 0:  # 0 = text block
                    continue

                bbox = block["bbox"]  # (x0, y0, x1, y1)
                lines = block.get("lines", [])
                if not lines:
                    continue

                # Guess region type from font size of first span
                region_type = "Text"
                try:
                    first_span = lines[0]["spans"][0]
                    font_size = first_span.get("size", 10)
                    flags = first_span.get("flags", 0)
                    is_bold = bool(flags & 2**4)

                    if font_size >= 16:
                        region_type = "Title"
                    elif font_size >= 13 or is_bold:
                        region_type = "Section-header"
                    else:
                        region_type = "Text"
                except (IndexError, KeyError):
                    region_type = "Text"

                regions.append({
                    "doc_filename": pdf_path.name,
                    "page_number": page_num + 1,
                    "type": region_type,
                    "bbox_xyxy": list(bbox),
                    "normalized_bbox": [0, 0, 1, 1],
                    "confidence": 1.0  # fitz extraction is certain
                })
    finally:
        doc.close()

    logging.info(
        f"fitz extracted {len(regions)} regions from {pdf_path.name}"
    )
    return regions


def extract_layout(pdf_path: Path, model: YOLO) -> list[dict]:
    pdf_path = Path(pdf_path)

    # For image files — use YOLO (needs no Poppler)
    if _is_image_file(pdf_path):
        try:
            image = Image.open(str(pdf_path)).convert("RGB")
            images = [image]
        except Exception as e:
            logging.error(f"Failed to open image {pdf_path}: {e}")
            return []

        all_regions = []
        class_names = model.names
        img_w, img_h = images[0].size

        results = model(images[0], verbose=False)[0]
        boxes = results.boxes.cpu().numpy()

        for box in boxes:
            confidence = float(box.conf[0])
            if confidence < CONFIDENCE_THRESHOLD:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            class_id = int(box.cls[0])
            class_name = class_names.get(class_id, "unknown")

            all_regions.append({
                "doc_filename": pdf_path.name,
                "page_number": 1,
                "type": class_name,
                "bbox_xyxy": [x1, y1, x2, y2],
                "normalized_bbox": [
                    x1 / img_w, y1 / img_h,
                    x2 / img_w, y2 / img_h
                ],
                "confidence": confidence
            })
        return all_regions

    # For PDFs — use fitz directly, no Poppler needed
    return _extract_layout_from_pdf_fitz(pdf_path)