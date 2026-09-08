# Start from the stable Debian 12 "Bookworm" image
FROM python:3.10-slim-bookworm

# Set the working directory
WORKDIR /app

# Install system-level dependencies
# - poppler-utils: for pdf2image
# - tesseract-ocr: for pytesseract (our OCR engine)
# - libgl*: for OpenCV (a dependency of ultralytics)
RUN apt-get update && apt-get install -y \
    poppler-utils \
    tesseract-ocr \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file and install Python packages
COPY requirements.txt .

# --- ADD THIS LINE ---
# Upgrade pip first to ensure it supports all syntax
RUN pip install --upgrade pip

# Now run the requirements install
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data for sentence tokenization
# This "bakes" it into the image to avoid runtime internet access
# Download NLTK data (for sentence tokenization, stop words, and POS tagging)
RUN python -m nltk.downloader punkt stopwords averaged_perceptron_tagger

# Copy the rest of the application code into the container
COPY . /app