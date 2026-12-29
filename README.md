# Fruit Grading Backend

FastAPI inference server for multi-task fruit classification and quality grading using an ensemble of three PyTorch/`timm` models.

## Models

- **EfficientNet-B0** (`models/efficientnet_model.pth`)
- **ConvNeXt-Tiny** (`models/convnext_model.pth`)
- **Swin-Tiny** (`models/swin_model.pth`)

Each model predicts:
- **Fruit class (8 classes):** Apple, Banana, Grape, Guava, Lime, Mango, Orange, Pomegranate
- **Quality grade (3 classes):** `good`, `bad`, `mixed`

To stay within Render's 512 MB CPU memory limit, models are loaded sequentially one at a time using `mmap=True` + `assign=True`, serialized with a `threading.Lock`, and released immediately after inference.

## Local Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload
```

The API will be available at `http://localhost:8000` (interactive docs at `/docs`).

## Endpoints

- `GET /` — Service status message
- `GET /health` — Health check (`{"status": "ok"}`)
- `POST /predict` — Multipart image upload (`file`, max 10 MB). Returns ensemble prediction, quality grade, confidence scores, entropy, model agreement, and per-model breakdown.
