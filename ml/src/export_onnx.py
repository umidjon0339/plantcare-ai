"""Export the selected model to ONNX for in-browser inference and verify it.

Usage:
    python -m ml.src.export_onnx                 # artifacts/model.pth -> frontend/public/model/
    python -m ml.src.export_onnx --quantize      # also try an int8 copy; used only if accuracy holds

Writes:
    frontend/public/model/<model_id>[.int8].onnx  network: image (N,3,S,S) float32 -> logits (N,C)
    frontend/public/model/model.json              preprocessing, class list and EN/UZ disease text
    results/onnx_export.json                      measured agreement and test accuracy

Verification runs the ONNX model with ONNX Runtime on the full held-out test
split, using the exact same preprocessing as PyTorch evaluation, and compares
predictions with the PyTorch model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from backend.app.disease_info import _entries
from backend.app.ml.model import load_checkpoint
from backend.app.ml.predict import LOW_CONFIDENCE_THRESHOLD
from backend.app.ml.preprocessing import build_eval_transform
from ml.src.data import ARTIFACTS_DIR, PROJECT_ROOT, RESULTS_DIR, read_split, resolve_data_dir, rows_for

OUT_DIR = PROJECT_ROOT / "frontend" / "public" / "model"
OPSET = 18
# Largest test-accuracy drop (percentage points) accepted for the int8 copy.
MAX_QUANT_DROP_PP = 0.3


def export(model: torch.nn.Module, image_size: int, path: Path) -> None:
    dummy = torch.zeros(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        (dummy,),
        path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=64)}},
        opset_version=OPSET,
        external_data=False,
        dynamo=True,
    )


def batches(data_dir: Path, rows: list[dict], transform, class_names: list[str], size: int = 64):
    index = {name: i for i, name in enumerate(class_names)}
    for start in range(0, len(rows), size):
        chunk = rows[start : start + size]
        tensors = []
        for row in chunk:
            with Image.open(data_dir / row["path"]) as image:
                tensors.append(transform(image.convert("RGB")))
        yield torch.stack(tensors), np.array([index[r["class_name"]] for r in chunk])


def evaluate(session: ort.InferenceSession, model: torch.nn.Module, data_dir, rows, transform, class_names) -> dict:
    y_true, onnx_pred, torch_pred, max_diff = [], [], [], 0.0
    for x, y in batches(data_dir, rows, transform, class_names):
        onnx_logits = session.run(["logits"], {"image": x.numpy()})[0]
        with torch.inference_mode():
            torch_logits = model(x).numpy()
        max_diff = max(max_diff, float(np.abs(onnx_logits - torch_logits).max()))
        y_true.append(y)
        onnx_pred.append(onnx_logits.argmax(1))
        torch_pred.append(torch_logits.argmax(1))
    y_true, onnx_pred, torch_pred = map(np.concatenate, (y_true, onnx_pred, torch_pred))
    return {
        "test_images": int(len(y_true)),
        "test_accuracy": float((onnx_pred == y_true).mean()),
        "pytorch_test_accuracy": float((torch_pred == y_true).mean()),
        "top1_agreement_with_pytorch": float((onnx_pred == torch_pred).mean()),
        "max_abs_logit_diff": max_diff,
    }


def quantize(fp32_path: Path, int8_path: Path, data_dir, calib_rows, transform, class_names) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = (x.numpy() for x, _ in batches(data_dir, calib_rows, transform, class_names, size=16))

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"image": x}

    prepped = int8_path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_path), str(prepped))
    quantize_static(str(prepped), str(int8_path), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    prepped.unlink()


def disease_text(class_name: str) -> dict:
    """English and Uzbek text for one class, from backend/app/data/disease_info.json."""
    entry = _entries().get(class_name)
    if entry is None:
        return {}
    keys = ("plant", "condition", "description", "symptoms", "prevention")
    en = {k: entry[k] for k in keys}
    uz = {**en, **{k: v for k, v in entry.get("uz", {}).items() if k in keys}}
    return {"is_healthy": entry["is_healthy"], "sources": entry["sources"], "en": en, "uz": uz}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ARTIFACTS_DIR / "model.pth")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--quantize", action="store_true", help="Also build an int8 model and keep it if accurate")
    args = parser.parse_args()

    model, meta = load_checkpoint(args.checkpoint)
    class_names, size = meta["class_names"], meta["image_size"]
    model_id = meta.get("model_id", meta["architecture"])
    transform = build_eval_transform(size, tuple(meta["mean"]), tuple(meta["std"]))
    data_dir = resolve_data_dir(args.data_dir)
    split = read_split()
    test_rows = rows_for(split, "test")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.onnx"):
        old.unlink()
    fp32_path = OUT_DIR / f"{model_id}.onnx"
    print(f"Exporting {model_id} -> {fp32_path.relative_to(PROJECT_ROOT)}")
    export(model, size, fp32_path)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    session = ort.InferenceSession(str(fp32_path), options, providers=["CPUExecutionProvider"])
    start = time.perf_counter()
    report = {"model_id": model_id, "fp32": {"file": fp32_path.name, "mb": round(fp32_path.stat().st_size / 1e6, 2),
                                             **evaluate(session, model, data_dir, test_rows, transform, class_names)}}
    print(f"fp32: {report['fp32']} ({time.perf_counter() - start:.0f} s)")
    chosen = fp32_path

    if args.quantize:
        int8_path = OUT_DIR / f"{model_id}.int8.onnx"
        # Calibrate on training images only (never the test split).
        calib = rows_for(split, "train")[:: max(1, len(rows_for(split, "train")) // 320)][:320]
        quantize(fp32_path, int8_path, data_dir, calib, transform, class_names)
        q_session = ort.InferenceSession(str(int8_path), options, providers=["CPUExecutionProvider"])
        q = {"file": int8_path.name, "mb": round(int8_path.stat().st_size / 1e6, 2),
             **evaluate(q_session, model, data_dir, test_rows, transform, class_names)}
        drop_pp = (report["fp32"]["test_accuracy"] - q["test_accuracy"]) * 100
        q["accuracy_drop_pp"] = round(drop_pp, 3)
        q["accepted"] = drop_pp <= MAX_QUANT_DROP_PP
        report["int8"] = q
        print(f"int8: {q}")
        if q["accepted"]:
            chosen = int8_path
            fp32_path.unlink()
        else:
            int8_path.unlink()
            print(f"int8 rejected: accuracy drop {drop_pp:.2f} pp > {MAX_QUANT_DROP_PP} pp; keeping fp32.")

    manifest = {
        "model_id": model_id,
        "architecture": meta["architecture"],
        "file": chosen.name,
        "precision": "int8" if chosen.name.endswith(".int8.onnx") else "fp32",
        "image_size": size,
        "mean": list(meta["mean"]),
        "std": list(meta["std"]),
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "class_names": class_names,
        "classes": {name: disease_text(name) for name in class_names},
    }
    (OUT_DIR / "model.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    report["served_file"] = chosen.name
    (RESULTS_DIR / "onnx_export.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Serving {chosen.name} ({chosen.stat().st_size / 1e6:.1f} MB); wrote model.json and results/onnx_export.json")


if __name__ == "__main__":
    main()
