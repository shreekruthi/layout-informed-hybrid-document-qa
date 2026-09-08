# Use a slim Python image for a smaller footprint
FROM python:3.10-slim-bookworm

# 1. Install system-level dependencies for PDF processing, OCR, and OpenCV
RUN apt-get update && apt-get install -y \
    poppler-utils \
    tesseract-ocr \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy your requirements.txt first to leverage Docker's cache
COPY requirements.txt .

# 4. Install Python dependencies
# Using the CPU-only torch index to keep the image size manageable
RUN pip install --no-cache-dir -r requirements.txt

# 5. Pre-download NLTK data needed for chunking
RUN python -c "import nltk; nltk.download('punkt')"

# 6. Copy the rest of your project code
COPY . .

# 7. Set the command to run your new evaluation script
CMD ["python", "evaluate_docvqa.py"]