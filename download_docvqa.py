# download_docvqa.py
from datasets import load_dataset
import json
from pathlib import Path

dataset = load_dataset("nielsr/docvqa_1200_examples", split="test")

Path("data/docvqa_images/documents").mkdir(parents=True, exist_ok=True)

samples = []
for i, item in enumerate(dataset):
    img_filename = f"doc_{i:04d}.png"
    img_path = f"data/docvqa_images/documents/{img_filename}"
    item["image"].save(img_path)

    # query is a dict — use English version
    query = item["query"]
    if isinstance(query, dict):
        question = query.get("en", list(query.values())[0])
    else:
        question = str(query)

    # answers is a list of strings
    answers = item.get("answers", [])
    if isinstance(answers, str):
        answers = [answers]

    samples.append({
        "questionId": item.get("id", i),
        "question": question,
        "answers": answers,
        "image": f"documents/{img_filename}"
    })

    if (i + 1) % 50 == 0:
        print(f"Saved {i + 1}/{len(dataset)} images...")

with open("data/docvqa_val.json", "w") as f:
    json.dump({"data": samples}, f, indent=2)

print(f"Done. Saved {len(samples)} samples.")