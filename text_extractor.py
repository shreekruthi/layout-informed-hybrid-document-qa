# text_extractor.py
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from pdf2image import convert_from_path
from PIL import Image
from pathlib import Path   # ← moved to top
import re
import logging
import os
import fitz

PDF2IMAGE_DPI = 200
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp'}


def normalize_whitespace(text: str) -> str:
    text = re.sub(r'\n(\s*\n)+', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


def get_ocr_config(region_type):
    if region_type.lower() == "table":
        return "--psm 6"
    elif region_type.lower() in {"title", "section-header"}:
        return "--psm 7"
    else:
        return "--psm 6"


def _is_image_file(file_path) -> bool:
    return Path(str(file_path)).suffix.lower() in IMAGE_EXTENSIONS


def _scale_bbox_to_fitz(bbox, dpi):
    scale = 72.0 / dpi
    x1, y1, x2, y2 = bbox
    return fitz.Rect(x1 * scale, y1 * scale, x2 * scale, y2 * scale)


def _load_page_images(file_path) -> list:
    file_path_str = str(file_path)
    if _is_image_file(file_path_str):
        return [Image.open(file_path_str).convert("RGB")]
    else:
        return convert_from_path(file_path_str, dpi=PDF2IMAGE_DPI)


def _ocr_region(image: Image.Image, bbox: list, region_type: str) -> str:
    padded_bbox = (
        max(bbox[0] - 5, 0),
        max(bbox[1] - 5, 0),
        min(bbox[2] + 5, image.width),
        min(bbox[3] + 5, image.height)
    )
    cropped = image.crop(padded_bbox)
    ocr_config = get_ocr_config(region_type)
    try:
        text = pytesseract.image_to_string(
            cropped, config=f"{ocr_config} -l eng"
        )
        return normalize_whitespace(text)
    except Exception as e:
        logging.warning(f"Tesseract failed: {e}")
        return ""


# In extract_text_from_regions — PDFs now get text from fitz directly
# The existing fitz path already handles this correctly.
# Just make sure PDF2IMAGE_DPI fallback is never triggered for PDFs
# that already have text — add this check at the top of extract_text_from_regions:

def extract_text_from_regions(file_path, regions):
    if not regions:
        return []

    file_path_str = str(file_path)
    extracted = []

    # Image files — go straight to OCR
    if _is_image_file(file_path_str):
        try:
            page_images = _load_page_images(file_path_str)
        except Exception as e:
            logging.error(f"Failed to load image {file_path_str}: {e}")
            return []

        image = page_images[0]
        for region in regions:
            text = _ocr_region(image, region['bbox_xyxy'], region['type'])
            if text:
                block = region.copy()
                block['text'] = normalize_whitespace(text)
                extracted.append(block)
        return extracted

    # PDFs — use fitz, no Poppler needed at all
    try:
        doc = fitz.open(file_path_str)
    except Exception as e:
        logging.error(f"fitz could not open {file_path_str}: {e}")
        return []

    try:
        for region in regions:
            page_idx = region['page_number'] - 1
            if page_idx < 0 or page_idx >= doc.page_count:
                continue

            page = doc[page_idx]
            rect = _scale_bbox_to_fitz(region['bbox_xyxy'], PDF2IMAGE_DPI)
            text = page.get_text("text", clip=rect).strip()

            # For fitz-extracted regions, bbox is already in fitz coords
            # so try full page text clip first, then direct bbox
            if not text:
                # bbox from fitz regions is already in pt space — use directly
                direct_rect = fitz.Rect(region['bbox_xyxy'])
                text = page.get_text("text", clip=direct_rect).strip()

            if text:
                block = region.copy()
                block['text'] = normalize_whitespace(text)
                extracted.append(block)
    finally:
        doc.close()

    return extracted