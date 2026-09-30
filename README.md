
---
# Fruit Grading System — Backend

FastAPI backend for fruit classification and quality grading using deep learning.

## Features

- Fruit image classification
- Quality grading
- EfficientNet + ConvNeXt + Swin Transformer ensemble
- Confidence and entropy analysis
- Unknown Fruit filtering
- REST API
- Swagger documentation

## Tech Stack

- Python
- FastAPI
- PyTorch
- timm
- Torchvision
- NumPy
- Pillow
- Scikit-learn

## Supported Fruits

Apple, Banana, Grape, Guava, Lime, Mango, Orange and Pomegranate.

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8000
