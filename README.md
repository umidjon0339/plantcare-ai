# PlantCare AI — Plant Disease Detection

PlantCare AI recognises **15 conditions** of pepper, potato and tomato leaves (12 diseases or pests and 3 healthy classes) from a single photo. The model was trained on a laptop CPU and runs **inside the visitor's browser**, so photos never leave the device and the website needs no server. The interface is in **Uzbek and English**.

> **Educational use only.** A prediction is not an agricultural diagnosis. The model was trained on lab photos of single leaves and is less accurate on field photos (see [Limitations](#limitations)).

| Desktop (Uzbek) | Phone (English) |
|---|---|
| ![Result for a tomato leaf, Uzbek interface](docs/screenshots/result.png) | ![Result on a phone, English interface](docs/screenshots/result-mobile.png) |

---

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [How it works](#how-it-works)
3. [Tools and technologies](#tools-and-technologies)
4. [Dataset](#dataset)
5. [Models](#models)
6. [Training and fine-tuning](#training-and-fine-tuning)
7. [Step-by-step implementation](#step-by-step-implementation)
8. [Project structure](#project-structure)
9. [Run it locally](#run-it-locally)
10. [Deploy](#deploy)
11. [Limitations](#limitations)

---

## Results at a glance

Measured on a held-out test set of **3,089 images**, which shares no leaf with the training data. CPU: Intel Core Ultra 7 155U.

| Model | Val accuracy | **Test accuracy** | Macro F1 | Parameters | Size | Latency* | Training time |
|---|---|---|---|---|---|---|---|
| ResNet18 | 98.09% | **98.15%** | 0.980 | 11.2 M | 44.8 MB | 22.6 ms | 28 min |
| **MobileNetV3-Large (deployed)** | **98.22%** | **98.12%** | 0.979 | 4.2 M | 17.1 MB | **12.6 ms** | 13 min |
| SimpleCNN (from scratch) | 94.06% | not evaluated† | – | 1.0 M | – | – | stopped at epoch 6 |

\* Median time for one image, preprocessing plus model, with 2 CPU threads in PyTorch.
† Training was stopped early on purpose, so this model has no test result.

- **Choice of model.** MobileNetV3 was chosen on **validation** accuracy; the test set played no part in the choice. It matches ResNet18 within 0.03 points while being 2.6× smaller and about 1.8× faster.
- **Hardest classes:** tomato early blight (F1 0.937), target spot (0.947) and mosaic virus (0.948).

![Validation accuracy per epoch](results/training_curves.png)

---

## How it works

```mermaid
flowchart LR
    subgraph Offline["Offline (Python, ml/src)"]
        D[(Leaf images)] --> I[inspect_data.py<br/>validate + split]
        I --> T[train.py<br/>3 models]
        T --> E[evaluate.py<br/>test metrics]
        E --> C[compare_models.py<br/>pick best on validation]
        C --> X[export_onnx.py<br/>ONNX + verification]
    end
    subgraph Browser["Visitor's browser (Vercel static site)"]
        U[Photo] --> P[Preprocess<br/>resize, crop, normalise]
        P --> R[ONNX Runtime Web<br/>WebAssembly]
        R --> S[Softmax → top 3<br/>+ EN/UZ advice]
    end
    X -- "model.onnx + model.json" --> R
```

1. The user picks or drops a leaf photo.
2. The browser resizes it to 160 × 160, crops the centre and normalises the colours, exactly as during training.
3. ONNX Runtime Web runs the MobileNetV3 model on the device. On a laptop, the whole step takes about 0.1 s.
4. Softmax turns the outputs into scores. The top 3 classes are shown with advice in the chosen language. A warning appears when the top score is below 60%.

---

## Tools and technologies

| Area | Tools | Used for |
|---|---|---|
| Deep learning | **PyTorch 2.15 (CPU)**, **torchvision 0.29** | Models, training, pretrained ImageNet weights, augmentation |
| Data and metrics | NumPy, Pillow, scikit-learn, Matplotlib | Image loading, deduplication, metrics, charts |
| Model export | **ONNX**, onnxscript, **ONNX Runtime** | Converting and verifying the model for the browser |
| Browser inference | **ONNX Runtime Web** (WebAssembly) | Running the model on the user's device |
| Frontend | **Next.js 16**, React 19, TypeScript, Tailwind CSS 4, motion, lucide-react | One-screen interface, animations, icons |
| Optional API | **FastAPI**, Uvicorn, Pydantic, Docker | Server version of the same model |
| Testing | pytest, Vitest, Testing Library, ESLint, headless Chromium | Unit, interface and in-browser accuracy tests |
| Hosting | Vercel (site), GitHub | Free static hosting, source code |

---

## Dataset

A 15-class **PlantVillage** subset: 20,638 valid images, all 256 × 256 pixels, each showing one leaf on a plain background.

| Step | What was done |
|---|---|
| Validation | Every image was opened and checked. One empty file was skipped, and a duplicate copy of the whole folder was ignored. |
| Duplicates | Images were grouped by exact file hash (MD5), perceptual hash (dHash) and PlantVillage source ID, so photos of the same leaf are kept together. |
| Split | 70 / 15 / 15, stratified by class and group (seed 42): **train 14,452 · validation 3,097 · test 3,089** |
| Imbalance | 21 : 1. Potato healthy has 152 images; tomato yellow leaf curl virus has 3,208. |

Keeping related images together prevents **data leakage**: no test photo is a near-copy of a training photo. Full statistics are in [docs/dataset_report.md](docs/dataset_report.md). The images are not in this repository; see [dataset/README.md](dataset/README.md).

---

## Models

| | SimpleCNN | ResNet18 | MobileNetV3-Large |
|---|---|---|---|
| Type | Trained from scratch | Transfer learning | Transfer learning |
| Pretrained weights | None | ImageNet (IMAGENET1K_V1) | ImageNet (IMAGENET1K_V2) |
| Main idea | 5 blocks: Conv 3×3 → BatchNorm → ReLU → MaxPool (32 → 256 channels) | Residual connections: `output = F(x) + x` | Depthwise-separable convolutions with squeeze-and-excitation blocks, built for phones |
| Classifier head | Global average pool → Dropout 0.3 → Linear(256 → 15) | Linear(512 → 15) | Linear(960 → 1280) → Hardswish → Dropout 0.2 → Linear(1280 → 15) |
| Parameters | 0.98 M | 11.18 M | 4.22 M |

### Activation functions

| Function | Formula | Where it is used |
|---|---|---|
| **ReLU** | `max(0, x)` | All of SimpleCNN and ResNet18; the early blocks of MobileNetV3 |
| **Hardswish** | `x · ReLU6(x + 3) / 6` | The later blocks and classifier head of MobileNetV3. It is a fast approximation of Swish that runs well on phones. |
| **Hardsigmoid** | `ReLU6(x + 3) / 6` | The squeeze-and-excitation gates in MobileNetV3, which re-weight each channel between 0 and 1 |
| **Softmax** | `eᶻⁱ / Σ eᶻʲ` | The final output: turns the 15 raw scores into probabilities. The training loss applies it internally. |

---

## Training and fine-tuning

### Fine-tuning types used

| Type | Applied to | What is trained |
|---|---|---|
| **Training from scratch** | SimpleCNN | All weights, starting from random values |
| **Feature extraction** (phase 1, 2 epochs) | ResNet18, MobileNetV3 | Only the new classifier head. The pretrained backbone is frozen, and its BatchNorm layers keep their ImageNet statistics. |
| **Partial fine-tuning** (phase 2, up to 4 epochs) | ResNet18, MobileNetV3 | The last blocks plus the head. ResNet18: `layer3`, `layer4`, `fc` (10.5 M of 11.2 M parameters). MobileNetV3: `features[12–16]` and the classifier (3.8 M of 4.2 M). The early layers, which detect generic edges and textures, stay frozen. |
| **Discriminative learning rates** | Phase 2 | New head: 1e-3. Pretrained layers: 1e-4 (10× lower), so pretrained features adapt gently instead of being overwritten. |

The first phase stops the randomly initialised head from sending large, noisy gradients into the pretrained layers. The second phase then adapts the high-level features to leaf diseases.

### Training settings

| Setting | Value |
|---|---|
| Input size | 160 × 160 (1.9× faster than 224 on CPU, measured) |
| Batch size | 32 |
| Loss | Cross-entropy |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning-rate schedule | Cosine annealing, restarted for each phase |
| Epochs | ResNet18 / MobileNetV3: 6 (2 head + 4 fine-tune). SimpleCNN: up to 12. |
| Early stopping | Validation accuracy, patience 3; the best checkpoint is kept |
| Hardware | CPU only, 8 threads, under 1 GB RAM |
| Reproducibility | Fixed seed 42 |

**Augmentation (training only):**
- random resized crop (scale 0.75–1.0);
- horizontal and vertical flips;
- rotation ±15°;
- light colour jitter (brightness, contrast, saturation 0.2; hue 0.02).

**Validation, test and inference:** resize to 160 → centre crop → normalise with the ImageNet mean and standard deviation, with no randomness.

---

## Step-by-step implementation

### Step 1 — Environment
- Created a Python virtual environment.
- Installed the **CPU-only** PyTorch wheels, which avoids gigabytes of CUDA libraries.
- Measured the laptop's speed to choose the settings: 8 threads, batch size 32, image size 160.

### Step 2 — Dataset audit and leakage-safe split (`ml/src/data.py`, `inspect_data.py`)
- Found the dataset folder automatically. Class names come from the folder names and are never hard-coded.
- Opened every image and skipped broken files.
- Grouped duplicates and near-duplicates with union-find over MD5 hashes, dHash and source IDs.
- Split by group into train, validation and test, saved the split to `artifacts/split.csv`, and generated the dataset report.

### Step 3 — Shared preprocessing and models (`backend/app/ml/`)
- **One preprocessing module** serves training, evaluation and inference, so all three see images the same way.
- **One model module** builds the three architectures.
- Each checkpoint stores its architecture, class list, image size and normalisation values.

### Step 4 — Training (`ml/src/train.py`)
- Two-phase transfer learning for the pretrained models; plain training for SimpleCNN.
- Early stopping on validation accuracy.
- Checkpoints are saved atomically. `Ctrl+C` stops safely and keeps the best model.

### Step 5 — Evaluation (`ml/src/evaluate.py`)
- Computed metrics on the test split: accuracy, macro and weighted precision, recall and F1, per-class scores, a confusion matrix, model size, and single-image latency at 1, 2, 4 and 8 threads.

### Step 6 — Model selection (`ml/src/compare_models.py`)
- Picked the model with the best **validation** accuracy, with ties going to the faster one. The test set is never used to choose.
- Exported the winner to `artifacts/model.pth` and drew the comparison charts.

### Step 7 — Export to the browser (`ml/src/export_onnx.py`)
- Converted the model to **ONNX** (opset 18).
- Checked it with ONNX Runtime against PyTorch on **all 3,089 test images**. Both gave the same answer every time, with the same accuracy of 98.12%.
- Also tried an **int8 quantised** copy (4.7 MB). It lost 9.2 accuracy points, so it was rejected automatically and the full 17 MB model is used.
- Wrote `model.json`, which holds the preprocessing settings, the class list and the disease text in English and Uzbek.

### Step 8 — In-browser inference (`frontend/lib/`)
- `preprocess.ts` copies Pillow's bilinear resize, including its fixed-point maths and pass order. Tests confirm it matches PIL **pixel for pixel**.
- `classifier.ts` downloads the model once, shows progress, and runs it with ONNX Runtime Web (WebAssembly).
- In a real headless Chromium, the site agreed with Python on **150 of 150** test photos, with identical percentages.

### Step 9 — Interface (`frontend/`)
- One screen, no scrolling, with a 3-step guide: upload → check → result.
- Uzbek (default) and English, switchable instantly.
- A scanning animation while the model works, a confidence ring and a "what to do" list.
- Expandable details with sources from university extension services.
- Plain-language error messages, and a reduced-motion setting is respected.

### Step 10 — Optional API (`backend/`)
- A FastAPI service with `/health`, `/model-info` and `/predict?lang=uz|en`.
- Checks upload size, file type and image content, and returns consistent JSON errors.
- A Dockerfile was built and tested; the container uses about 323 MB RAM.

### Step 11 — Testing
- **52 pytest tests:** data splitting, preprocessing, prediction, API and translations.
- **26 Vitest tests:** interface flows, the pixel-exact resize and the model manifest.
- Lint, type checking and a production build.

### Step 12 — Deployment
- The website, including the model, is a static site on **Vercel**; the source is on GitHub.

---

## Project structure

```text
backend/app/          Optional FastAPI service
  ml/                 model.py (architectures, checkpoints), preprocessing.py, predict.py
  data/               disease_info.json (EN + UZ text, sources)
ml/src/               data.py, inspect_data.py, train.py, evaluate.py, compare_models.py, export_onnx.py
frontend/             Next.js website
  components/         Analyzer, TopBar, Stepper, UploadPanel, ResultPanel, InfoDialog, LeafArt
  lib/                classifier.ts (ONNX Runtime Web), preprocess.ts, i18n.ts (UZ/EN), upload.ts
  public/model/       <model_id>.onnx + model.json (the deployed model)
tests/                pytest suite
artifacts/            split.csv (in git); model.pth and experiment checkpoints (not in git)
results/              metrics, confusion matrices, charts, onnx_export.json
docs/                 dataset_report.md, PROJECT_GUIDE.md, screenshots/
dataset/              where to put the images (not in git)
Dockerfile            Image for the optional API
```

---

## Run it locally

**Website only (model already included):**

```bash
cd frontend
npm install
npm run build && npm start        # http://localhost:3000
```

**Full machine-learning pipeline** (Python 3.12+, run from the project root):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt -r ml/requirements.txt

python -m ml.src.inspect_data            # validate images, split, report
python -m ml.src.train --arch all        # train the three models
python -m ml.src.evaluate                # test metrics and latency
python -m ml.src.compare_models          # pick the best on validation
python -m ml.src.export_onnx             # export + verify for the browser

python -m pytest                         # backend and ML tests
cd frontend && npm test                  # frontend tests
```

**Optional API:**

```bash
uvicorn backend.app.main:app --port 8000          # docs at http://localhost:8000/docs
docker build -t plantcare-api . && docker run -p 8000:8000 plantcare-api
```

---

## Deploy

The website is static, so it can be hosted **free on Vercel**:

1. Sign in at [vercel.com](https://vercel.com) with GitHub.
2. Choose **Add New → Project** and import this repository.
3. Set **Root Directory** to `frontend`. No environment variables are needed.
4. Click **Deploy**. Every later `git push` redeploys automatically.

Visitors download the model (17 MB) and the WebAssembly runtime (15 MB) once, and their browser caches both. More detail, including hosting the optional API, is in [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md).

---

## Limitations

- **Lab photos only.** The training images show single leaves on plain backgrounds, so field photos (soil, many leaves, shadows) will be less accurate.
- **Closed set.** The model knows only these 15 classes and will answer with one of them for any image, even one that is not a leaf.
- **Scores are not probabilities of being right.** The confidence value is a softmax score and is not calibrated.
- **Few examples for some classes.** Potato healthy (152 images) and mosaic virus (373) have the least data.
- **One problem at a time.** Several simultaneous diseases, nutrient deficiencies and chemical damage are not recognised.

Possible next steps:
- test on field photos (for example the PlantDoc dataset) and fine-tune on them;
- calibrate the scores;
- detect images that are not leaves;
- add Grad-CAM heatmaps that show which part of the leaf drove the prediction;
- add more crops.

---

## License

Code: MIT ([LICENSE](LICENSE)). The dataset is not included and has its own licence; see [dataset/README.md](dataset/README.md).
