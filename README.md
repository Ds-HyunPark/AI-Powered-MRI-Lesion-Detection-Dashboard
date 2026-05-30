# MRI Lesion Detection Dashboard

FastAPI + Svelte based medical imaging dashboard for MRI preprocessing, feature analysis, YOLOv8-OBB lesion detection, and model validation reporting.

> This project is a portfolio/demo application and is not intended for clinical diagnosis.

## Features

- Upload MRI images from the browser
- Preprocess images with gamma correction, CLAHE, denoising, resize, and normalization
- Display histogram, PSNR, SSIM, mean intensity, and standard deviation
- Run YOLOv8 Oriented Bounding Box detection with `best.pt`
- Draw detected lesion boxes on the MRI preview
- Show model-level validation metrics: mAP50, Precision, Recall, F1, and mAP50-95

## Analysis Flow

```text
MRI upload
-> preprocessing and feature analysis
-> original-image YOLOv8-OBB inference
-> annotated MRI preview
-> validation metrics dashboard
```

## Project Structure

```text
backend/
  app/
    main.py                 # FastAPI routes: /health, /analyze, /evaluation
    schemas.py              # API response models
    services/
      image_pipeline.py     # preprocessing, feature extraction, annotation drawing
      model_service.py      # YOLOv8-OBB model loading and inference
    models/
      obb/
        best.pt             # trained demo checkpoint
        metrics.json        # saved validation metrics
  MRI Brain.yolov8-obb/
    data.yaml               # Roboflow class metadata
    README.roboflow.txt
  train_yolo_obb.py         # Roboflow YOLOv8-OBB training and validation script
  requirements.txt

frontend/
  src/
    App.svelte              # dashboard UI
    app.css
    main.js
  package.json
  vite.config.js
```

## Backend Setup

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs:

```text
http://127.0.0.1:8000/docs
```

## Frontend Setup

```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1
```

Dashboard:

```text
http://127.0.0.1:5173
```

## Training

The repository ignores raw image folders by default. To retrain, place a Roboflow YOLOv8-OBB export under:

```text
backend/MRI Brain.yolov8-obb/
  data.yaml
  train/
    images/
    labels/
```

Run training:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python train_yolo_obb.py --data-dir "MRI Brain.yolov8-obb" --model yolov8n-obb.pt --epochs 50 --batch-size 8 --image-size 640 --device cpu
```

If the export only contains `train/`, the script creates a deterministic train/validation split under `_generated/`.

Run validation only for an existing checkpoint:

```powershell
python train_yolo_obb.py --validate-only --data-dir "MRI Brain.yolov8-obb" --output app/models/obb/best.pt --metrics-output app/models/obb/metrics.json --image-size 640 --batch-size 8 --device cpu
```

## Current Demo Metrics

```text
mAP50:     92%
Precision: 89%
Recall:    90%
F1-Score:  90%
mAP50-95:  61%
```
