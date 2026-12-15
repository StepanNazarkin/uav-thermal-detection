# UAV Thermal Object Detection & Classification

An end-to-end Computer Vision service that detects and classifies objects (`Person`, `Car`, `Bicycle`, `OtherVehicle`) in high-altitude infrared thermal UAV imagery, served via a **FastAPI** REST API and an interactive **Streamlit** web UI (image and video detection).

## Table of Contents

- [Problem Description](#problem-description)
- [Project Structure](#project-structure)
- [Dataset & Reproducibility](#dataset--reproducibility)
- [EDA & Modeling Overview](#eda--modeling-overview)
- [Environment Setup & Dependency Management](#environment-setup--dependency-management)
- [Training & Testing](#training--testing)
- [Running Locally (API & Web UI)](#running-locally-api--web-ui)
- [Containerization (Docker & Docker Compose)](#containerization-docker--docker-compose)
- [Local Cloud Deployment (Kubernetes)](#local-cloud-deployment-kubernetes)

---

## Problem Description

Unmanned Aerial Vehicles (UAVs) equipped with thermal cameras are widely used for nighttime traffic monitoring, search-and-rescue, and perimeter surveillance, where standard RGB cameras fail in darkness, fog, or glare. High-altitude thermal frames present specific challenges: low contrast, single-channel grayscale imagery, severe class imbalance, and tiny targets (median `Person` box is only `12×19 px`).

**How this solution is used:**
- **REST API (`FastAPI`):** Accepts thermal images and returns structured JSON bounding-box predictions (`/predict`) or annotated JPEG overlays (`/predict/image`), with configurable confidence thresholds (`conf`, default `0.35`).
- **Web UI (`Streamlit`):** Supports side-by-side image inspection with per-class counts, frame-by-frame video detection with H.264 MP4 export, and optional false-color to grayscale (White-Hot) conversion.

**Operating Domain & Limitations:**
- Trained on **HIT-UAV** high-altitude (`60–130 m`), `640×512` 8-bit grayscale (White-Hot) aerial imagery across 4 classes. Performance degrades under strong domain shift (e.g., close-up ground-level viewpoints or non-monotonic false-color colormaps).

---

## Project Structure

```text
uav-thermal-detection/
├── .github/
│   └── workflows/ci.yml              # GitHub Actions CI (ruff lint & format checks)
├── .streamlit/
│   └── config.toml                   # Streamlit upload size configuration
├── checkpoints/
│   └── best_yolo.pt                  # Trained champion YOLO11s weights (19.2 MB)
├── docs/
│   ├── k8s_deployment.png            # Kubernetes deployment & API/UI verification
│   ├── ui_demo1.png                  # Streamlit UI: side-by-side thermal detection
│   ├── ui_demo2.png                  # Streamlit UI: per-class metrics & detection table
│   ├── yolo_f1_curve.png             # F1-Confidence curve (optimal threshold ~0.35)
│   └── yolo_training_curves.png      # Champion YOLO11s 50-epoch training curves
├── k8s/
│   ├── api-deployment.yaml           # FastAPI Deployment (readiness & liveness probes)
│   ├── api-service.yaml              # Internal ClusterIP Service for FastAPI backend
│   ├── ui-deployment.yaml            # Streamlit UI Deployment
│   └── ui-service.yaml               # NodePort Service (30851) for Streamlit UI
├── notebooks/
│   ├── dataset_eda.ipynb             # EDA: distributions, bbox sizes, quality checks
│   └── models_training.ipynb         # 15 experiments across Faster R-CNN, FCOS & YOLO11
├── scripts/
│   ├── download_dataset.py           # Reproducible HIT-UAV v1.2.1 downloader
│   ├── prepare_dataset.py            # Raw JSON -> clean COCO & YOLO format converter
│   └── train.py                      # Standalone training, evaluation & weight export
├── src/uav_thermal_detection/
│   ├── api/
│   │   ├── deps.py                   # FastAPI dependencies & 503 model-readiness guard
│   │   ├── main.py                   # App entrypoint & lifespan model loader
│   │   ├── router.py                 # /health, /ready, /predict, /predict/image routes
│   │   ├── schema.py                 # Pydantic v2 response schemas
│   │   └── service.py                # YOLO11 inference & JPEG annotation wrapper
│   ├── data/dataset.py               # PyTorch Dataset, Albumentations & collate_fn
│   ├── models/factory.py             # Faster R-CNN v2 & FCOS model builders
│   ├── training/
│   │   ├── engine.py                 # FP16 AMP training loop & TorchMetrics mAP eval
│   │   └── runner.py                 # Experiment runner with AdamW & CosineAnnealingLR
│   └── ui/
│       ├── app.py                    # Streamlit UI (Image & Video detection pages)
│       └── client.py                 # HTTP API client, grayscale & video pipeline
├── tests/
│   ├── test_api.py                   # FastAPI endpoint tests with mocked detector
│   └── test_dataset.py               # PyTorch dataset & bbox conversion unit tests
├── .dockerignore
├── .gitignore
├── .python-version
├── Dockerfile.api                    # Slim CPU container for FastAPI inference service
├── Dockerfile.ui                     # Lightweight container for Streamlit web UI
├── docker-compose.yml                # Multi-container orchestration (API + UI)
├── pyproject.toml                    # Project metadata & dependencies
└── uv.lock                           # Locked dependency versions
```

---

## Dataset & Reproducibility

This project uses the **HIT-UAV High-Altitude Infrared Thermal Dataset** (`v1.2.1`, `normal_json` horizontal bounding boxes):
- **Source:** [HIT-UAV Infrared Thermal Dataset (GitHub Releases)](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset/releases)
- **Splits:** `2,898` total `640×512` grayscale images (`2,029` train / `290` val / `579` test), `0` corrupted files, `0` cross-split duplicates.

### Download & Prepare Data

```bash
uv run python scripts/download_dataset.py
uv run python scripts/prepare_dataset.py
```

`prepare_dataset.py` fixes non-standard raw COCO keys (`annotation` → `annotations`, `filename` → `file_name`, adds `iscrowd: 0`), drops the ambiguous `DontCare` class (`~0.5%`), and exports clean datasets to both `data/processed/coco/` and `data/processed/yolo/`.

*(Note: The trained champion weights are already included at `checkpoints/best_yolo.pt`, so the API, UI, Docker, and Kubernetes deployments can be run immediately without retraining, or reproduced from scratch using the steps below.)*

---

## EDA & Modeling Overview

- **EDA (`notebooks/dataset_eda.ipynb`):**
  - Strong class imbalance across the 4 target classes (`Person`, `Car`, `Bicycle`, and rare `OtherVehicle` at ~0.6% of annotations).
  - Dominated by small objects: **99.75%** of `Person` instances and **65.3%** of `Bicycle` instances fall into the COCO `small` (`<32×32 px`) category.
- **Model Selection & Tuning (`notebooks/models_training.ipynb`):**
  - Benchmarked **3 architectures** across 15 runs (initial hyperparameter & augmentation tuning on learning rate, backbone unfreezing, image resolution, and optimizer, followed by an extended finalist round with cosine LR scheduling):

| Finalist Model | Config | Val `mAP@50` | Val `mAP@50:95` | `Person` | `Car` | `Bicycle` | `OtherVehicle` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11s (Selected)** | `imgsz=800`, `AdamW`, `lr=5e-4`, `50 ep` | **0.9238** | **0.6320** | **0.5170** | **0.7489** | **0.5728** | **0.6894** |
| Faster R-CNN ResNet50-FPN v2 | `min_size=640`, `AdamW`, `lr=5e-5`, `20 ep` | 0.8831 | 0.5720 | 0.4788 | 0.7120 | 0.5178 | 0.5795 |
| FCOS ResNet50-FPN | `min_size=640`, `AdamW`, `lr=5e-5`, `20 ep` | 0.8368 | 0.5259 | 0.4397 | 0.6969 | 0.4629 | 0.5043 |

- **Hold-out Test Evaluation (Champion `YOLO11s`, `579` unseen images, `4,780` instances):**
  - **Test `mAP@50`:** `0.8803` | **Test `mAP@50:95`:** `0.6023`
  - **Per-class `AP@50:95` (`AP@50`):** `Person`: `0.5379` (`0.941`), `Car`: `0.7476` (`0.976`), `Bicycle`: `0.6003` (`0.923`), `OtherVehicle`: `0.5236` (`0.682`, 34 instances).
  - Compact checkpoint (`19.2 MB`), fast inference (~4–6 ms/img on GPU, ~150 ms/img on CPU), and peak F1 (`0.88`) at `conf ≈ 0.35`.

### Key Visuals

**YOLO11s Training & Validation Curves (50 Epochs)**

![YOLO11s Training Curves](docs/yolo_training_curves.png)

**F1-Confidence Curve (Optimal Threshold `conf = 0.35`)**

![F1 Confidence Curve](docs/yolo_f1_curve.png)

**Streamlit Web UI Detection Demo**

![Streamlit UI Demo](docs/ui_demo1.png)

![Streamlit UI Demo](docs/ui_demo2.png)

---

## Environment Setup & Dependency Management

This project uses Python **3.12+** and [`uv`](https://docs.astral.sh/uv/) for deterministic dependency management.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/StepanNazarkin/uav-thermal-detection.git
   cd uav-thermal-detection
   ```

2. **Install `uv` (if not installed):**
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

3. **Create the virtual environment and install locked dependencies:**
   ```bash
   uv sync --frozen
   ```

4. **Activate the virtual environment (optional when using `uv run`):**
   - **Linux / macOS:** `source .venv/bin/activate`
   - **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`

---

## Training & Testing

### Train & Export the Champion Model

Reproduces the `YOLO11s` training pipeline, evaluates on both `val` and `test`, saves metrics to `outputs/train_metrics.json`, and exports weights to `checkpoints/best_yolo.pt`:

```bash
uv run python scripts/train.py
```

Optional flags (`--epochs`, `--imgsz`, `--lr0`, `--batch`, `--output`) are supported, e.g., for a quick 1-epoch smoke test:
```bash
uv run python scripts/train.py --epochs 1 --output checkpoints/smoke_test.pt
```

### Run Tests & Linter

```bash
uv run pytest -v
uv run ruff check . && uv run ruff format --check .
```

---

## Running Locally (API & Web UI)

1. **Start the FastAPI backend:**
   ```bash
   uv run uvicorn uav_thermal_detection.api.main:app --host 0.0.0.0 --port 8000
   ```
   - Swagger UI: `http://127.0.0.1:8000/docs`
   - Health & readiness probes: `GET /uav-thermal-detector/health`, `GET /uav-thermal-detector/ready`

2. **Start the Streamlit web interface** in a second terminal:
   ```bash
   uv run streamlit run src/uav_thermal_detection/ui/app.py
   ```
   - Open `http://127.0.0.1:8501` in a browser.

### Testing Inference via `curl`

**JSON detections:**
```bash
curl -X POST "http://127.0.0.1:8000/uav-thermal-detector/predict?conf=0.35" \
  -F "file=@data/processed/yolo/images/test/0_80_50_0_06960.jpg"
```

**Example Response (`200 OK`):**
```json
{
  "image_width": 640,
  "image_height": 512,
  "inference_time_ms": 48.2,
  "num_detections": 12,
  "detections": [
    {
      "class_id": 1,
      "class_name": "Car",
      "confidence": 0.9146,
      "bbox": [390.06, 119.29, 441.65, 198.7]
    }
  ]
}
```

**Annotated JPEG image:**
```bash
curl -X POST "http://127.0.0.1:8000/uav-thermal-detector/predict/image?conf=0.35" \
  -F "file=@data/processed/yolo/images/test/0_80_50_0_06960.jpg" \
  --output detected.jpg
```

---

## Containerization (Docker & Docker Compose)

The FastAPI backend (`Dockerfile.api`, CPU PyTorch + Ultralytics) and Streamlit frontend (`Dockerfile.ui`, lightweight client without PyTorch) are packaged as separate non-root Python 3.12 containers and orchestrated with `docker-compose.yml` (the UI waits for the API `/ready` healthcheck).

1. **Build and start both services:**
   ```bash
   docker compose up --build
   ```
   - Web UI: `http://127.0.0.1:8501`
   - FastAPI Swagger UI: `http://127.0.0.1:8000/docs`

2. **Stop containers:**
   ```bash
   docker compose down
   ```

3. **Build images individually (optional):**
   ```bash
   docker build -f Dockerfile.api -t uav-thermal-api:v1 .
   docker build -f Dockerfile.ui -t uav-thermal-ui:v1 .
   ```

---

## Local Cloud Deployment (Kubernetes)

Manifests in `k8s/` deploy the FastAPI backend (`ClusterIP` service with readiness/liveness probes on `/uav-thermal-detector/ready` and `/health`) and the Streamlit UI (`NodePort` service on `30851` with probes on `/_stcore/health`, communicating with the backend over internal cluster DNS `http://uav-thermal-detector-service:8000`).

1. **Create a local Kubernetes cluster with `kind`:**
   ```bash
   kind create cluster --name uav-cluster
   ```

2. **Build and load both Docker images into the cluster:**
   ```bash
   docker compose build
   kind load docker-image uav-thermal-api:v1 --name uav-cluster
   kind load docker-image uav-thermal-ui:v1 --name uav-cluster
   ```

3. **Apply manifests and verify pods are ready:**
   ```bash
   kubectl apply -f k8s/
   kubectl get pods -w
   ```

4. **Forward the UI (or API) service port to localhost:**
   ```bash
   kubectl port-forward svc/uav-thermal-detector-ui-service 8501:8501
   ```
   Open `http://127.0.0.1:8501` in a browser.

### Deployment Verification

![Kubernetes Deployment Verification](docs/k8s_deployment.png)
