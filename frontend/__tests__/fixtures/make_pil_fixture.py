"""Regenerate pil_fixture.json (run from the project root with the venv):
    PYTHONPATH=. python frontend/__tests__/fixtures/make_pil_fixture.py

Reference outputs from PIL/torchvision for the browser preprocessing tests.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from backend.app.ml.preprocessing import build_eval_transform

rng = np.random.default_rng(0)
cases = []
for (w, h), (ow, oh) in [((9, 6), (4, 5)), ((5, 4), (13, 7)), ((31, 20), (17, 11)), ((40, 40), (16, 16)),
                             ((12, 30), (8, 20)), ((24, 35), (43, 7)), ((52, 50), (50, 19)), ((46, 42), (29, 12))]:
    pixels = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    out = np.asarray(Image.fromarray(pixels).resize((ow, oh), Image.BILINEAR))
    cases.append({"width": w, "height": h, "data": pixels.flatten().tolist(),
                  "out_width": ow, "out_height": oh, "expected": out.flatten().tolist()})

transforms = []
for w, h in [(23, 17), (12, 30), (16, 16), (9, 40), (300, 200)]:
    pixels = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    tensor = build_eval_transform(8)(Image.fromarray(pixels)).numpy()
    transforms.append({"width": w, "height": h, "data": pixels.flatten().tolist(), "size": 8,
                       "expected": [round(float(v), 6) for v in tensor.flatten()]})

Path(__file__).with_name("pil_fixture.json").write_text(json.dumps({"resize": cases, "transform": transforms}))
