# PlantCare AI — Plant Disease Detection

PlantCare AI classifies photos of pepper, potato and tomato leaves into 15 classes (12 diseases or pests and 3 healthy classes) using a convolutional neural network that runs entirely on a laptop CPU. It is an end-to-end machine learning portfolio project. It covers dataset auditing with leakage-aware splitting, three model experiments (a CNN from scratch, ResNet18 transfer learning and MobileNetV3), honest evaluation, a FastAPI inference service and a Next.js web interface.

> **Educational use only.** Predictions are not an agricultural diagnosis. The model was trained on lab-style photos and is expected to perform worse on real field photos (see [Limitations](#model-limitations)).

## Main features

- **Dataset tooling:** automatic discovery, validation of every image, duplicate and near-duplicate detection, and a reproducible group-aware train/val/test split with a generated report ([docs/dataset_report.md](docs/dataset_report.md)).
- **Three experiments:** a small CNN trained from scratch, ResNet18 and MobileNetV3-Large (two-phase transfer learning), all trained on CPU with early stopping, best-checkpoint saving and interrupt-safe history.
- **Evaluation:** accuracy, macro and weighted precision/recall/F1, per-class metrics, confusion matrices, parameter counts, checkpoint size and single-image CPU latency at several thread counts ([results/comparison.md](results/comparison.md)).
- **Model selection on validation data only:** the test set never influences which model ships.
- **FastAPI service:** the model is loaded once at startup, with upload size, MIME-type and real-content validation, consistent JSON errors, and a clear model-not-ready state (no fake predictions).
- **Next.js interface:** one-screen, minimal design in **Uzbek and English** (Uzbek by default), with a 3-step guide, drag-and-drop upload, scanning animation, confidence ring, short advice, alternatives, expandable sourced details and plain-language errors. Animations use `motion` and respect reduced-motion settings.

## Screenshots

| Desktop (Uzbek) | Phone (English) |
|---|---|
| ![PlantCare AI result for a tomato leaf, Uzbek interface](docs/screenshots/result.png) | ![PlantCare AI result on a phone, English interface](docs/screenshots/result-mobile.png) |

Real predictions from the served model. The leaf photo comes from the PlantVillage dataset.

## Technology stack

| Area | Tools |
|---|---|
| Machine learning | Python 3.14, PyTorch 2.15 (CPU build), torchvision, scikit-learn, NumPy, Pillow, Matplotlib |
| Backend | FastAPI, Uvicorn, Pydantic, python-multipart |
| Frontend | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS 4, motion, lucide-react |
| Testing | pytest, FastAPI TestClient, Vitest, Testing Library, ESLint, `tsc` |

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (ml/src)"]
        D[(Leaf images)] --> I[inspect_data.py<br/>validate + split]
        I --> S[artifacts/split.csv]
        S --> T[train.py<br/>CNN / ResNet18 / MobileNetV3]
        T --> C[artifacts/experiments/*.pth]
        C --> E[evaluate.py<br/>test metrics + latency]
        E --> M[compare_models.py<br/>select on validation]
        M --> F[artifacts/model.pth]
    end
    subgraph Online["Online"]
        U[Browser<br/>Next.js UI] -- "POST /predict (image)" --> A[FastAPI<br/>backend/app]
        A -- JSON result --> U
        F -. loaded once at startup .-> A
        K[disease_info.json] --> A
    end
```

Preprocessing (`backend/app/ml/preprocessing.py`) and model definitions (`backend/app/ml/model.py`) live in one place and are shared by training, evaluation and the API, so inference uses exactly the same resize, crop and normalisation as validation. Every checkpoint stores its architecture, class list, class-to-index mapping, image size and normalisation values.

```text
backend/app/          FastAPI app: main.py, api/routes.py, schemas/, ml/ (model, preprocessing, predict),
                      disease_info.py + data/disease_info.json (sourced reference text)
ml/src/               data.py (discovery, validation, splitting, Dataset), inspect_data.py, train.py,
                      evaluate.py, compare_models.py
frontend/             Next.js app: app/, components/, lib/ (API client, upload validation), __tests__/
tests/                pytest suite (data, preprocessing, prediction, API)
artifacts/            split.csv (committed); model.pth and experiments/ (git-ignored weights)
results/              metrics, confusion matrices, comparison charts (generated)
docs/                 dataset_report.md, PROJECT_GUIDE.md, screenshots/
dataset/              where to put the images (git-ignored, see dataset/README.md)
```

## Dataset requirements

Any image-classification dataset laid out as `<class>/<images>` or `train|val|test/<class>/<images>` works. Class names are read from the folder names and are never hard-coded. Results in this repository come from a 15-class PlantVillage subset (20,638 images, all 256×256). Placement instructions are in [dataset/README.md](dataset/README.md).

## Installation (Manjaro / Linux)

Requirements: Python 3.12+ (tested on 3.14), Node.js 24.15+ (tested on 24.21), about 2 GB of disk space for dependencies. No GPU or CUDA is needed: the requirements pull CPU-only PyTorch wheels.

```bash
sudo pacman -S --needed python nodejs npm     # if not already installed

git clone <repository-url> plantcare-ai && cd plantcare-ai
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt           # ML + backend + test tools
# Serving only (no training):  pip install -r backend/requirements.txt

cd frontend && npm install && cd ..
```

## Workflow

Run every Python command from the project root with the virtual environment active.

### 1. Inspect the dataset

```bash
python -m ml.src.inspect_data                       # auto-discovers dataset/ or archive/
python -m ml.src.inspect_data --data-dir /path/to/dataset --workers 4 --seed 42
```

This validates every image, detects duplicates, writes the split to `artifacts/split.csv` and regenerates `docs/dataset_report.md` (about 13 s for 20,638 images).

### 2. Train

```bash
python -m ml.src.train --arch resnet18 --smoke      # ~30 s check of the whole pipeline
python -m ml.src.train --arch resnet18              # recommended model
python -m ml.src.train --arch all                   # simple_cnn, resnet18, mobilenet_v3_large
```

| Option | Default | Meaning |
|---|---|---|
| `--arch` | `resnet18` | `simple_cnn`, `resnet18`, `mobilenet_v3_large` or `all` |
| `--image-size` | `160` | Input resolution |
| `--batch-size` | `32` | Batch size |
| `--epochs` | 12 / 6 / 6 | Total epochs (CNN / ResNet18 / MobileNetV3) |
| `--head-epochs` | `2` | Frozen-backbone epochs before fine-tuning (pretrained models) |
| `--lr`, `--backbone-lr-factor` | `1e-3`, `0.1` | New-layer LR; pretrained layers use `lr × factor` |
| `--patience` | `3` | Early-stopping patience (validation accuracy) |
| `--num-workers` | `2` | DataLoader processes; use `0` if multiprocessing causes problems |
| `--threads` | `8` | PyTorch CPU threads |

Press `Ctrl+C` to stop early: the best checkpoint so far is kept and the history is saved. Checkpoints go to `artifacts/experiments/<arch>.pth` and histories to `results/<arch>/history.json`.

### 3. Evaluate and select

```bash
python -m ml.src.evaluate                           # all trained models, held-out test split
python -m ml.src.compare_models                     # comparison table/charts + export final model
```

`compare_models` copies the model with the best **validation** accuracy to `artifacts/model.pth` and writes `artifacts/class_names.json`.

### 4. Start the backend

```bash
uvicorn backend.app.main:app --reload               # http://localhost:8000, docs at /docs
```

| Variable | Default | Purpose |
|---|---|---|
| `PLANTCARE_MODEL_PATH` | `artifacts/model.pth` | Checkpoint to serve |
| `PLANTCARE_NUM_THREADS` | `2` | Inference threads (2 was as fast as 8 for MobileNetV3 in our benchmark) |
| `PLANTCARE_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed browser origins |

Without a model file the API still starts: `/health` reports `model_loaded: false` and `/predict` returns `503`.

### 5. Start the frontend

```bash
cd frontend
cp .env.example .env.local                          # set NEXT_PUBLIC_API_URL if the API is not on :8000
npm run dev                                         # http://localhost:3000
# Production: npm run build && npm start
```

### 6. Use inference from Python

```python
from pathlib import Path
from PIL import Image
from backend.app.ml.predict import Predictor

predictor = Predictor(Path("artifacts/model.pth"))
result = predictor.predict(Image.open("leaf.jpg"))
print(result.prediction.class_name, result.prediction.confidence, result.warning)
```

### 7. Run the tests

```bash
python -m pytest                                    # backend + ML pipeline
cd frontend && npm test && npm run typecheck && npm run lint && npm run build
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | `{"status": "ok", "model_loaded": true}` |
| `GET` | `/model-info?lang=en\|uz` | Architecture, model id, class names and readable labels, input size, upload limits, warning threshold, `model_ready` |
| `POST` | `/predict?lang=en\|uz` | Multipart form field `file` (JPEG, PNG or WebP, ≤ 10 MB, ≤ 40 MP). `lang` picks the language of plant, condition and advice text (default `en`) |

Example:

```bash
curl -F "file=@leaf.jpg;type=image/jpeg" http://localhost:8000/predict
```

```jsonc
{
  "success": true,
  "prediction": {"class_name": "Tomato_Early_blight", "plant": "Tomato", "condition": "Early blight",
                 "is_healthy": false, "confidence": 0.97},
  "alternatives": [{"class_name": "Tomato__Target_Spot", "...": "..."}],
  "warning": null,                     // set when confidence < 0.60
  "inference_time_ms": 12.6,
  "model_id": "mobilenet_v3_large-20261203-191647",
  "disease_info": {"description": "...", "symptoms": ["..."], "prevention": ["..."],
                   "sources": [{"title": "...", "url": "..."}]}
}
```

(Values above illustrate the shape only.) Errors always use `{"success": false, "detail": "<message>"}`:

| Status | When |
|---|---|
| `413` | Upload larger than 10 MB |
| `415` | Content type is not JPEG, PNG or WebP |
| `422` | No file, empty file, not a real image, corrupted/truncated, unsupported decoded format or more than 40 megapixels |
| `503` | No model loaded |
| `500` | Unexpected error (details are logged server-side, never returned) |

## Results

All numbers come from [results/comparison.md](results/comparison.md), measured on the held-out test split (3,089 images that share no leaf with training data) on an Intel Core Ultra 7 155U CPU.

| Model | Val acc | Test acc | Macro F1 | Params | Size | Latency (2 threads) | Train time |
|---|---|---|---|---|---|---|---|
| ResNet18 | 0.9809 | **0.9815** | 0.9798 | 11.18 M | 44.8 MB | 22.6 ms | 28 min |
| **MobileNetV3-Large (served)** | **0.9822** | 0.9812 | 0.9791 | 4.22 M | 17.1 MB | **12.6 ms** | 13 min |
| SimpleCNN (scratch) | 0.9406 | not evaluated | – | 0.98 M | – | – | stopped at epoch 6 |

- **Selection.** MobileNetV3 was chosen on **validation** accuracy. It matches ResNet18 on test to within 0.03 points while being 2.6× smaller and about 1.8× faster.
- **Weakest classes:** Tomato early blight (F1 0.937), target spot (0.947) and mosaic virus (0.948). The most common confusion is target spot predicted as spider mites.
- **SimpleCNN.** Training was stopped early by choice, so the scratch CNN has no test score.

![Validation accuracy per epoch](results/training_curves.png)

## Deployment

The API ships as a Docker image (`docker build -t plantcare-api .`, about 320 MB RAM when running). The site deploys to Vercel with `frontend` as the root directory. Step-by-step instructions for Hugging Face Spaces and Vercel are in [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md#6-deployment-).

## Model limitations

- **Domain shift.** Every training image is a single detached leaf on a plain background under controlled light. Field photos (soil, several leaves, shadows, blur) are out of distribution, and published work on PlantVillage-trained models reports large accuracy drops on such images. The test accuracy here describes lab-style photos only.
- **Closed set.** The model knows only these 15 classes. A photo of any other plant, disease or object is still assigned one of them. The low-confidence warning catches some of these cases, not all.
- **Uncalibrated scores.** The confidence value is a softmax score, not the probability of being correct.
- **Class imbalance.** Potato healthy (152 images) and tomato mosaic virus (373) have few examples, so their per-class metrics rest on few test images (22 and 55).
- **Single label.** Multiple simultaneous problems, nutrient deficiencies and abiotic damage are not modelled.
- **Dataset bias.** All images come from one data-collection effort, with its own cultivars, cameras and backgrounds. The model may partly rely on these background or capture cues instead of the symptoms.

## Future improvements

- Evaluate on an in-the-wild test set (e.g. PlantDoc) to measure the real-world accuracy gap, and fine-tune on field photos.
- Add background/lighting augmentation, or leaf segmentation, to reduce reliance on the lab setting.
- Calibrate scores (temperature scaling) and add out-of-distribution detection to refuse non-leaf images.
- Export to ONNX or TorchScript and quantise for faster CPU inference.
- Grad-CAM heatmaps in the UI to show which regions drove the prediction.
- More crops and classes; class-balanced sampling or loss weighting for rare classes.

## License

Code: MIT ([LICENSE](LICENSE)). The dataset is not included and has its own licence terms; see [dataset/README.md](dataset/README.md).
