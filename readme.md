# Layout-Informed Hybrid Semantic Retrieval for Document QA

## Overview

An end-to-end document question-answering system designed to
retrieve reliable, source-attributed answers from complex PDFs,
scanned documents, images, and tables.

## Motivation

Traditional text-only document QA systems can fail when important
information is present in scanned pages, images, tables, or complex
document layouts.

This project addresses these limitations using multi-layer document
extraction and hybrid retrieval.

## Architecture

PDF / Document
       ↓
Document Extraction
       ↓
OCR + Layout Detection
       ↓
Structure-Aware Chunking
       ↓
Dense Retrieval ─────┐
(BGE + FAISS)        │
                     ├──→ Reciprocal Rank Fusion
Sparse Retrieval ────┘
(BM25)
       ↓
Cross-Encoder Reranking
       ↓
Answer Extraction
       ↓
Source-Attributed Answer

## Key Components

### 1. Document Extraction

- PyMuPDF
- Tesseract OCR
- Embedded image OCR
- YOLOv8-based layout/region detection

### 2. Retrieval

- Dense retrieval using BGE + FAISS
- Sparse retrieval using BM25
- Reciprocal Rank Fusion

### 3. Reranking

Cross-encoder based reranking is used to improve
the relevance of retrieved passages.

### 4. Chunking

The system supports multiple granularities:

- Block
- Paragraph
- Sentence
- Sliding window

### 5. Evaluation

The repository contains evaluation scripts for:

- Accuracy evaluation
- Document QA evaluation
- SQuAD evaluation
- Benchmark evaluation

## Tech Stack

Python  
PyMuPDF  
Tesseract  
YOLOv8  
FAISS  
BM25  
BGE  
DeBERTa  
Flask

## Running the Project

### Install dependencies

```bash
pip install -r requirements.txt