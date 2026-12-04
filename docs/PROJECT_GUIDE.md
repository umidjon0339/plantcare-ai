# PlantCare AI — Project Guide

One-page guide to what was built, how the model works, where everything lives and how to deploy it.

> **Status key:** ✅ done and verified · ⚠️ partial · 📋 plan only (described here, not built yet)

---

## 1. What the project does

A user uploads a photo of a pepper, potato or tomato leaf. The app returns:

- one of **15 classes** (12 diseases or pests and 3 healthy classes);
- a confidence score and the next 2 most likely classes;
- a warning when confidence is below 60%;
- a sourced description, symptoms and prevention tips.

Everything runs on a **CPU**; no GPU is needed. The website runs the model **in the visitor's browser**, so the photo never leaves the device.

```
Browser: Next.js UI ──► ONNX Runtime Web ──► MobileNetV3 (model .onnx) ──► result + EN/UZ advice
Optional server:  FastAPI /predict ──► same model (artifacts/model.pth)
```

---

## 2. The data

| Item | Value |
|---|---|
| Source | PlantVillage subset (pepper, potato, tomato) |
| Images | 20,638 valid images, 256×256, 15 classes |
| Imbalance | 21:1 (Potato healthy has 152 images; Tomato YLCV has 3,208) |
| Split | 70 / 15 / 15 → **train 14,452 · val 3,097 · test 3,089** (seed 42) |

**Leakage protection.** PlantVillage has several photos of the same leaf. Related images are grouped by:

- exact file hash (MD5);
- perceptual hash (dHash);
- PlantVillage source ID.

Each group goes entirely into one split, so the test set never contains a copy of a training leaf. Full report: [dataset_report.md](dataset_report.md).

---

## 3. The models

### How the trained models work

All three take a 160×160 RGB image normalised with ImageNet mean/std and output 15 scores. Softmax turns the scores into probabilities.

| Model | Idea | Status |
|---|---|---|
| **SimpleCNN** (from scratch) | 5 blocks of Conv → BatchNorm → ReLU → MaxPool (32→256 channels), then global average pool, dropout 0.3 and a linear layer. 0.98 M params. It learns every feature from zero. | ⚠️ Stopped at your request in epoch 6. Best val acc 0.9406 (epoch 5). Not test-evaluated. |
| **ResNet18** (transfer learning) | 18-layer network pretrained on ImageNet. *Residual connections* (`output = layer(x) + x`) let gradients flow through deep stacks. The last layer is replaced with a 15-class head. | ✅ Trained and evaluated |
| **MobileNetV3-Large** (transfer learning) | Network built for phones. It uses *depthwise-separable convolutions* (much cheaper than normal convolutions) plus *squeeze-and-excitation* blocks that re-weight channels. ImageNet pretrained, with a new 15-class head. | ✅ Trained, evaluated and **deployed** |

### Training recipe (both pretrained models)

1. **Phase 1, head only (2 epochs).** The backbone is frozen. Only the new classifier learns, so the random head can't damage the pretrained features.
2. **Phase 2, fine-tuning.** The last blocks are unfrozen: ResNet18 `layer3`, `layer4` and `fc`; MobileNet `features[12:]` and the classifier. The pretrained layers use 10× lower learning rate than the head.

Settings:
- AdamW optimizer, learning rate 1e-3, weight decay 1e-4.
- Cosine learning-rate schedule.
- Batch size 32, 8 CPU threads.

Training augmentation:
- random resized crop;
- horizontal and vertical flips;
- ±15° rotation;
- mild colour jitter.

Inference uses **no augmentation**, only resize, centre crop and normalise.

Safeguards:
- **Early stopping** on validation accuracy (patience 3).
- **Best checkpoint** is saved atomically.
- `Ctrl+C` keeps the best model and the history.

### Results (held-out test set, 3,089 images)

| Model | Val acc | **Test acc** | Macro F1 | Params | Size | Latency (2 threads) | Train time |
|---|---|---|---|---|---|---|---|
| ResNet18 | 0.9809 | **0.9815** | 0.9798 | 11.18 M | 44.8 MB | 22.6 ms | 28 min |
| MobileNetV3-Large | **0.9822** | **0.9812** | 0.9791 | 4.22 M | 17.1 MB | **12.6 ms** | 13 min |

**Why MobileNetV3 was chosen.** It had the higher **validation** accuracy; the test set is never used for the choice. On test it matches ResNet18 within 0.03 percentage points, while being 2.6× smaller and about 1.8× faster. Model ID: `mobilenet_v3_large-20261203-191647`.

- **Weakest classes:** Tomato Early blight (F1 0.937), Target Spot (0.947) and Mosaic virus (0.948).
- **Most common mistake:** Target Spot predicted as Spider mites (11 images).
- Charts and confusion matrices are in [`results/`](../results/comparison.md).

### Honest limits

- **Lab photos only.** Accuracy on real field photos (soil, several leaves, shadows) will be lower.
- **Closed set.** Any image, even a cat, is forced into one of the 15 classes.
- **Not calibrated.** Confidence is a softmax score, not a true probability.
- **Educational use only.** This is not an agricultural diagnosis.

---

## 4. Project structure

```text
Plant Disease Detection AI/
├── backend/app/                  FastAPI service
│   ├── main.py                   app factory, CORS, error handlers, loads model once at startup
│   ├── api/routes.py             GET /health, GET /model-info, POST /predict (+ upload validation)
│   ├── schemas/prediction.py     Pydantic response models
│   ├── ml/
│   │   ├── model.py              SimpleCNN, ResNet18, MobileNetV3 builders; save/load checkpoints
│   │   ├── preprocessing.py      image loading/validation + train/eval transforms (shared!)
│   │   └── predict.py            Predictor: image → top-k classes + low-confidence warning
│   ├── disease_info.py           looks up disease text in English or Uzbek (?lang=uz)
│   └── data/disease_info.json    descriptions, symptoms, prevention (EN + UZ), university sources
├── ml/src/                       offline ML pipeline
│   ├── data.py                   dataset discovery, validation, dedup grouping, split, Dataset
│   ├── inspect_data.py           → artifacts/split.csv + docs/dataset_report.md
│   ├── train.py                  training CLI (all 3 architectures)
│   ├── evaluate.py               test metrics, confusion matrix, latency benchmark
│   ├── compare_models.py         pick winner on validation → artifacts/model.pth
│   └── export_onnx.py            → frontend/public/model/ (+ verification on the test split)
├── frontend/                     Next.js 16 + React 19 + Tailwind 4
│   ├── app/                      page.tsx, layout.tsx (language provider), globals.css
│   ├── components/               Analyzer (one-screen app + state), TopBar, Stepper, UploadPanel,
│   │                             ResultPanel, InfoDialog, LeafArt (animated SVG), LanguageProvider
│   ├── lib/                      classifier.ts (ONNX Runtime Web), preprocess.ts (exact PIL resize),
│   │                             upload.ts (file checks), i18n.ts (UZ/EN text)
│   ├── public/model/             exported model (.onnx) + model.json (classes, EN/UZ text)
│   └── __tests__/                Vitest tests (26), incl. pixel-exact checks against PIL
├── tests/                        pytest suite (52): data, preprocessing, prediction, API, translations
├── artifacts/                    split.csv, class_names.json, model.pth (git-ignored weights)
├── results/                      metrics.json, confusion matrices, comparison charts
├── docs/                         dataset_report.md, this guide
└── dataset/                      put images here (git-ignored)
```

**Key design rule.** `preprocessing.py` and `model.py` are shared by training, evaluation and the API, so the deployed model sees images exactly as it did during validation. Each checkpoint stores its own architecture, class names, image size and normalisation values, so no class names are hard-coded anywhere.

---

## 5. Running locally ✅

```bash
cd frontend && npm install && npm run build && npm start   # site → http://localhost:3000 (model runs in the browser)
# Optional API: source .venv/bin/activate && uvicorn backend.app.main:app --port 8000
```

Tests: `python -m pytest` (52 passing), then `cd frontend && npm test` (26 passing).

---

## 6. Deployment

The whole app runs as a **static website on Vercel (free)**. The model runs in the visitor's browser, so there is no server to pay for or wake up.

```
Vercel (static files)                     Visitor's browser
index page, JS  ────────────────────►     Next.js UI
model/<id>.onnx (17 MB, cached 1 year) ►  ONNX Runtime Web (WebAssembly)
model/model.json, ort/*.wasm ──────────►  photo → preprocessing → model → result
                                          (the photo never leaves the device)
```

**How it was verified.**
- `ml/src/export_onnx.py` checked the ONNX model against PyTorch on all 3,089 test images: 100% agreement, 98.12% accuracy for both.
- In headless Chromium, the real site agreed with Python on 150 of 150 test photos, with identical displayed percentages.
- Median time from click to result was 0.13 s, on the machine used for these tests.

### Deploy on Vercel

1. Sign in at vercel.com with GitHub. Choose **Add New → Project** and import `umidjon0339/plantcare-ai`.
2. Set **Root Directory** to `frontend`. The framework is detected as Next.js, and no environment variables are needed.
3. Press **Deploy**. You get an address like `https://plantcare-ai.vercel.app`.

Every `git push` to `main` redeploys automatically. `npm run build` first copies ONNX Runtime's WebAssembly file into `public/ort/` (`scripts/copy-ort-wasm.mjs`).

### Updating the model

```bash
python -m ml.src.train --arch mobilenet_v3_large    # or any architecture
python -m ml.src.evaluate && python -m ml.src.compare_models
python -m ml.src.export_onnx                        # writes frontend/public/model/
git add frontend/public/model results/onnx_export.json && git commit -m "New model" && git push
```

The model file is named after its model id, so browsers fetch the new file instead of using a stale cached copy.

### Optional: the FastAPI server

`backend/` is still a working API (`/health`, `/model-info`, `/predict?lang=uz|en`) for other apps, such as a future native mobile app. The site does not need it. To host it:
- **Container:** the [`Dockerfile`](../Dockerfile) was built and tested locally. Running, it used about 323 MB RAM, and it reads the host's `$PORT`.
- **Free hosts with 512 MB:** Render, Koyeb. Copy `artifacts/model.pth` into the build; it is not in git.
- **Allowed origins:** set `PLANTCARE_CORS_ORIGINS` to the addresses allowed to call it.

### Mobile 📋 (no native app exists yet)

| Level | How | Effort |
|---|---|---|
| **1. Mobile web** (works today) | The UI is responsive. On a phone, open the deployed URL. The file picker offers **camera or gallery**, and the model runs on the phone itself. | none |
| **2. Add to Home Screen** (ready) | The site now has a web manifest and app icons, so phones can add it to the home screen with the PlantCare icon. It still needs internet. | none |
| **3. Native app, server model** | Build a React Native/Expo or Flutter app that takes a photo and calls the same `POST /predict`. The backend stays unchanged. | medium |
| **4. Native app, on-device model (offline)** | Reuse the ONNX file the website already uses (ONNX Runtime Mobile), or export to **ExecuTorch / Core ML / TFLite**. Run it in the app with the same preprocessing: resize 160, centre crop, ImageNet mean/std. Ship `class_names.json` and `disease_info.json` with the app. No server needed, and it works in the field without signal. | larger |

Recommended order: **1 → 2** for a portfolio demo, then **4** if offline field use matters.

---

## 7. Checklist

| Item | Status |
|---|---|
| Dataset inspection, leakage-safe split, report | ✅ |
| ResNet18 and MobileNetV3 trained, evaluated, compared | ✅ |
| SimpleCNN | ⚠️ partially trained (stopped at epoch 6), not test-evaluated |
| FastAPI backend with validation, error handling, EN/UZ text | ✅ tested (52 pytest) and verified live |
| Next.js frontend (one screen, UZ/EN, animations) | ✅ tests (26), lint, typecheck, build pass; checked in headless Chromium at 1440×900 and 390×844 |
| Browser end-to-end screenshot | ❌ not taken |
| Model card, README results section | ❌ not written yet |
| In-browser model (ONNX + WebAssembly) | ✅ exported and verified: 3,089/3,089 agreement with PyTorch; 150/150 in a real browser |
| Deployment files (icons, manifest, cache headers, optional Dockerfile) | ✅ production build tested; Docker image built and tested |
| Vercel deployment, native mobile app | 📋 steps above, not done |
