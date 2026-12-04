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

Everything runs on a **CPU**; no GPU is needed.

```
Browser (Next.js)  ──POST /predict (image)──►  FastAPI  ──►  MobileNetV3 model (artifacts/model.pth)
       ▲                                          │
       └──────────── JSON result ◄────────────────┘  + disease_info.json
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
│   └── compare_models.py         pick winner on validation → artifacts/model.pth
├── frontend/                     Next.js 16 + React 19 + Tailwind 4
│   ├── app/                      page.tsx, layout.tsx (language provider), globals.css
│   ├── components/               Analyzer (one-screen app + state), TopBar, Stepper, UploadPanel,
│   │                             ResultPanel, InfoDialog, LeafArt (animated SVG), LanguageProvider
│   ├── lib/                      api.ts (API client), upload.ts (file checks), i18n.ts (UZ/EN text)
│   └── __tests__/                Vitest tests (17)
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
source .venv/bin/activate
uvicorn backend.app.main:app --port 8000        # API → http://localhost:8000/docs
cd frontend && npm run build && npm start       # UI  → http://localhost:3000
```

Tests: `python -m pytest` (52 passing), then `cd frontend && npm test` (17 passing).

---

## 6. Deployment 📋

Ready to deploy: a [`Dockerfile`](../Dockerfile) and [`.dockerignore`](../.dockerignore) for the API, plus icons and a web manifest for the site. Nothing is online yet.

The site and the API are deployed **separately**:

```
Vercel (free)                         Hugging Face Space (free, Docker)
Next.js site  ──HTTPS /predict──►     FastAPI + MobileNetV3 (artifacts/model.pth)
```

**Why these hosts.**
- The running API uses about **430 MB RAM**, measured locally. Free Render instances have 512 MB, which is too tight.
- Free Hugging Face CPU Spaces have far more memory and are made for ML demos.
- Vercel is built by the Next.js team.

### Step 1: Put the code on GitHub

```bash
cd "Plant Disease Detection AI"
git init && git add . && git status    # check: no archive/, .venv/, *.pth, node_modules/
git commit -m "PlantCare AI"
# Create an empty repo on github.com, then:
git remote add origin https://github.com/<you>/plantcare-ai.git
git branch -M main && git push -u origin main
```

`.gitignore` already keeps out the dataset, the virtual environment, `node_modules` and model weights. `artifacts/model.pth` is uploaded separately in step 2.

### Step 2: Backend on a Hugging Face Space

1. Create a free account at huggingface.co, then **New → Space**.
   - **SDK:** Docker, Blank template.
   - **Hardware:** CPU basic (free).
   - **Name:** for example `plantcare-api`.
2. Upload these into the Space, keeping the paths:
   - `Dockerfile`
   - `.dockerignore`
   - `backend/` (whole folder)
   - `artifacts/model.pth`

   Use the web UI (**Files → Add file → Upload files**) or the CLI:
   ```bash
   pip install -U huggingface_hub && hf auth login
   hf upload <you>/plantcare-api . . --repo-type=space \
     --include "Dockerfile" ".dockerignore" "backend/**" "artifacts/model.pth" --exclude "**/__pycache__/**"
   ```
3. Open the Space's `README.md`. In its header between the `---` lines, set:
   ```yaml
   sdk: docker
   app_port: 8000
   ```
4. Under **Settings → Variables**, add `PLANTCARE_CORS_ORIGINS`. Its value is your Vercel address from step 3, for example `https://plantcare-ai.vercel.app`. Come back to set it once you have that address.
5. Wait for the build, which takes a few minutes. Then test it:
   ```bash
   curl https://<you>-plantcare-api.hf.space/health      # {"status":"ok","model_loaded":true}
   ```

The site needs the Space to be **Public**: a private Space blocks visitors' browsers. Free Spaces sleep after a period without use, so the first visit after a pause takes a moment to wake.

Other hosts work with the same Dockerfile: Railway, Fly.io (1 GB machine), or a VPS with `docker run`. The image reads `$PORT` when the host sets it.

### Step 3: Frontend on Vercel

1. At vercel.com, choose **Add New → Project** and import the GitHub repo.
2. Set **Root Directory** to `frontend`. The framework is detected as Next.js automatically.
3. Under **Environment Variables**, add `NEXT_PUBLIC_API_URL` = `https://<you>-plantcare-api.hf.space`.
4. Press **Deploy**. You get an address like `https://plantcare-ai.vercel.app`.
5. Return to step 2.4 and put this address in `PLANTCARE_CORS_ORIGINS`. The Space restarts automatically.

Each `git push` to `main` redeploys the site. `NEXT_PUBLIC_API_URL` is built into the page, so **redeploy** after changing it. Vercel preview deployments have different addresses; add those to `PLANTCARE_CORS_ORIGINS`, separated by commas, if you want them to work too.

### Step 4: Check the live site

- Open the Vercel address. The dot in the top bar should be green ("Model tayyor").
- Upload a leaf photo and check that a result appears in both languages.
- If the dot is red, check three things: the Space is running, the API URL has no trailing typo, and the CORS value matches the site address exactly (`https://`, no trailing slash).

### Mobile 📋 (no native app exists yet)

| Level | How | Effort |
|---|---|---|
| **1. Mobile web** (works today) | The UI is responsive. On a phone, open the deployed URL. The file picker offers **camera or gallery**, and the image is sent to the same API. | none |
| **2. Add to Home Screen** (ready) | The site now has a web manifest and app icons, so phones can add it to the home screen with the PlantCare icon. It still needs internet. | none |
| **3. Native app, server model** | Build a React Native/Expo or Flutter app that takes a photo and calls the same `POST /predict`. The backend stays unchanged. | medium |
| **4. Native app, on-device model (offline)** | Export MobileNetV3 (picked partly because it was designed for phones) to **ExecuTorch / TorchScript**, or to **ONNX → TFLite / Core ML**. Run it in the app with the same preprocessing: resize 160, centre crop, ImageNet mean/std. Ship `class_names.json` and `disease_info.json` with the app. No server needed, and it works in the field without signal. | larger |

Recommended order: **1 → 2** for a portfolio demo, then **4** if offline field use matters.

---

## 7. Checklist

| Item | Status |
|---|---|
| Dataset inspection, leakage-safe split, report | ✅ |
| ResNet18 and MobileNetV3 trained, evaluated, compared | ✅ |
| SimpleCNN | ⚠️ partially trained (stopped at epoch 6), not test-evaluated |
| FastAPI backend with validation, error handling, EN/UZ text | ✅ tested (52 pytest) and verified live |
| Next.js frontend (one screen, UZ/EN, animations) | ✅ tests (17), lint, typecheck, build pass; checked in headless Chromium at 1440×900 and 390×844 |
| Browser end-to-end screenshot | ❌ not taken |
| Model card, README results section | ❌ not written yet |
| Deployment files (Dockerfile, icons, manifest) | ✅ written; start command tested locally; Docker image **not built here** (Docker engine was not running) |
| Cloud deployment, native mobile app | 📋 steps above, not done |
