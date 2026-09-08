# import logging
# import os
# import torch
# from datasets import load_dataset
# from eval_utils import compute_anls

# # Import your existing pipeline modules
# import layout_detector
# import text_extractor
# import chunker
# from scorer import Scorer

# # Configuration
# MODEL_PATH = "models/doc-layout-yolov8n.pt"
# EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
# NUM_SAMPLES = 100  # Start with 100 for testing, use 1000+ for paper results

# logging.basicConfig(level=logging.INFO, format='%(message)s')

# def main():
#     # 1. Load Dataset (Validation split contains the ground truth answers)
#     hf_token = os.getenv("HF_TOKEN")
#     print("🚀 Loading DocVQA Validation Set...")
#     # Change handle in evaluate_docvqa.py
#     dataset = load_dataset("pixparse/infographicvqa-wds", split="validation", streaming=True, token=hf_token)
    
#     # 2. Init Model
#     yolo_model = layout_detector.load_model(MODEL_PATH)
#     scorer_instance = Scorer(EMBEDDING_MODEL)
    
#     total_anls = 0.0
#     em_count = 0
#     processed = 0

#     print(f"📊 Starting Evaluation on {NUM_SAMPLES} samples...")

#     for item in dataset:
#         if processed >= NUM_SAMPLES:
#             break
            
#         question = item['question']
#         ground_truths = item['answers'] 
#         image = item['image'] # PIL Image
        
#         # Save temp image because your text_extractor expects a path
#         temp_path = "data/temp_eval.png"
#         image.save(temp_path)

#         # --- PHASE 1: LAYOUT & OCR ---
#         # Run YOLOv8 on the DocVQA image
#         results = yolo_model(image, verbose=False)
#         layout_regions = []
#         for box in results[0].boxes.cpu().numpy():
#             layout_regions.append({
#                 "page_number": 1,
#                 "type": yolo_model.names[int(box.cls[0])],
#                 "bbox_xyxy": box.xyxy[0].tolist()
#             })

#         # Run your existing OCR logic
#         blocks = text_extractor.extract_text_from_regions(temp_path, layout_regions)
        
#         # --- PHASE 2: PAMG-CR SCORING ---
#         # Convert blocks to units (Sentence/Paragraph/Block)
#         units = chunker.create_text_units(blocks, "docvqa_sample.pdf")
        
#         if not units:
#             processed += 1
#             continue

#         # Use your hybrid scorer (Without Persona context as per your requirement)
#         # We pass a generic researcher role to the scorer
#         ranked_units = scorer_instance.score_and_rank(
#             units, 
#             query=question, 
#             persona={"role": "Researcher"}, 
#             job={"task": question}
#         )

#         # --- PHASE 3: METRICS ---
#         prediction = ranked_units[0]['text'] # Top-ranked result
        
#         # Calculate ANLS
#         score = compute_anls(prediction, ground_truths)
#         total_anls += score
        
#         # Exact Match check
#         if any(prediction.lower().strip() == gt.lower().strip() for gt in ground_truths):
#             em_count += 1
            
#         processed += 1
#         if processed % 10 == 0:
#             print(f"✅ Processed {processed}/{NUM_SAMPLES} | Running ANLS: {total_anls/processed:.4f}")

#     # Final Summary
#     print("\n" + "="*50)
#     print("FINAL RESEARCH METRICS")
#     print("="*50)
#     print(f"Average ANLS Score: {total_anls/NUM_SAMPLES:.4f}")
#     print(f"Exact Match (EM):   {(em_count/NUM_SAMPLES)*100:.2f}%")
#     print("="*50)

#     if os.path.exists(temp_path):
#         os.remove(temp_path)

# if __name__ == "__main__":
#     main()


import json
import numpy as np
from sentence_transformers import SentenceTransformer, util

PRED_FILE = "predictions/preds.json"
GT_FILE = "data/annotations.json"

TOP_K = 5
SEMANTIC_THRESHOLD = 0.75

model = SentenceTransformer("all-MiniLM-L6-v2")


def normalize(text):
    return text.lower().strip()


def semantic_match(pred_text, gt_answers):
    pred_emb = model.encode(pred_text, normalize_embeddings=True)
    for ans in gt_answers:
        ans_emb = model.encode(ans, normalize_embeddings=True)
        if util.cos_sim(pred_emb, ans_emb).item() >= SEMANTIC_THRESHOLD:
            return True
    return False


def evaluate():
    with open(PRED_FILE) as f:
        preds = json.load(f)

    with open(GT_FILE) as f:
        gt_data = json.load(f)["data"]

    precision_1 = 0
    recall_k = 0
    rr_sum = 0
    total = 0

    for item in gt_data:
        qid = item["questionId"]
        answers = [normalize(a) for a in item["answers"]]

        if qid not in preds:
            continue

        retrieved = preds[qid]
        total += 1

        found_rank = None

        for i, pred in enumerate(retrieved[:TOP_K]):
            pred_text = normalize(pred["text"])

            # Exact / substring match
            if any(ans in pred_text for ans in answers):
                found_rank = i + 1
                break

            # Semantic fallback
            if semantic_match(pred_text, answers):
                found_rank = i + 1
                break

        if found_rank:
            recall_k += 1
            rr_sum += 1 / found_rank
            if found_rank == 1:
                precision_1 += 1

    print("\n📊 DocVQA Evaluation Results")
    print("----------------------------")
    print(f"Total samples : {total}")
    print(f"Precision@1   : {precision_1 / total:.4f}")
    print(f"Recall@{TOP_K}      : {recall_k / total:.4f}")
    print(f"MRR           : {rr_sum / total:.4f}")


if __name__ == "__main__":
    evaluate()
