import os
from huggingface_hub import hf_hub_download

REPO_ID = "BramVanherle/yolov8n-publaynet"
FILENAME = "yolov8n-publaynet.pt"
MODEL_DIR = "models"

# Create the models directory if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)
model_path = os.path.join(MODEL_DIR, FILENAME)

print(f"Downloading {FILENAME} to {MODEL_DIR} folder...")

if not os.path.exists(model_path):
    try:
        hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            local_dir=MODEL_DIR,
            local_dir_use_symlinks=False
        )
        print(f"\nSuccessfully downloaded {FILENAME} to {model_path}")
    except Exception as e:
        print(f"\nError downloading model: {e}")
        print("Please ensure you have 'huggingface-hub' installed (`pip install huggingface-hub`)")
        print("and a stable internet connection.")
else:
    print(f"\n{FILENAME} already exists. Skipping download.")