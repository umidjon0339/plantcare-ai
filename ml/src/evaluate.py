"""Evaluate trained checkpoints on the held-out test split.

Usage:
    python -m ml.src.evaluate                      # every trained experiment
    python -m ml.src.evaluate --arch resnet18
    python -m ml.src.evaluate --latency-threads 1 2 4 8

Writes results/<arch>/metrics.json and results/<arch>/confusion_matrix.png.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Headless: render straight to files.
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

from backend.app.ml.model import ARCHITECTURES, count_parameters
from backend.app.ml.predict import Predictor
from ml.src.data import ARTIFACTS_DIR, RESULTS_DIR, LeafDataset, read_split, resolve_data_dir, rows_for
from ml.src.train import make_loader

LATENCY_WARMUP_RUNS = 5
LATENCY_RUNS = 50
TEXT_PRIMARY, TEXT_SECONDARY = "#191919", "#666666"


def checkpoint_path(architecture: str) -> Path:
    return ARTIFACTS_DIR / "experiments" / f"{architecture}.pth"


def test_predictions(predictor: Predictor, data_dir: Path, rows: list[dict], args) -> tuple[np.ndarray, np.ndarray]:
    """Batched forward pass over the test split using the checkpoint's own preprocessing."""
    dataset = LeafDataset(data_dir, rows, predictor.class_names, predictor.transform)
    loader = make_loader(dataset, args.batch_size, False, args.num_workers, seed=0)
    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, labels in loader:
            y_pred.append(predictor.model(images).argmax(dim=1).numpy())
            y_true.append(labels.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def measure_latency(predictor: Predictor, images: list[Image.Image], threads: int) -> dict:
    """End-to-end single-image latency (preprocessing + forward), as the API serves it."""
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    for image in images[:LATENCY_WARMUP_RUNS]:
        predictor.predict(image)
    timings = []
    for image in images[:LATENCY_RUNS]:
        start = time.perf_counter()
        predictor.predict(image)
        timings.append((time.perf_counter() - start) * 1000)
    torch.set_num_threads(previous)
    timings.sort()
    return {
        "threads": threads,
        "mean_ms": round(statistics.mean(timings), 2),
        "median_ms": round(statistics.median(timings), 2),
        "p95_ms": round(timings[int(0.95 * (len(timings) - 1))], 2),
        "runs": len(timings),
    }


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, path: Path) -> None:
    # Row-normalised so small classes are as readable as large ones; counts are annotated.
    normalised = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    image = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    ticks = range(len(class_names))
    ax.set_xticks(ticks, class_names, rotation=60, ha="right", fontsize=8, color=TEXT_SECONDARY)
    ax.set_yticks(ticks, class_names, fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlabel("Predicted class", color=TEXT_PRIMARY)
    ax.set_ylabel("True class", color=TEXT_PRIMARY)
    ax.set_title(title, color=TEXT_PRIMARY, loc="left")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if normalised[i, j] > 0.5 else TEXT_PRIMARY)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.04, label="Share of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_architecture(architecture: str, args) -> dict:
    path = checkpoint_path(architecture)
    predictor = Predictor(path)
    data_dir = resolve_data_dir(args.data_dir)
    split_rows = read_split()
    test_rows = rows_for(split_rows, "test")
    print(f"Evaluating {architecture} on {len(test_rows):,} test images ...")

    start = time.perf_counter()
    y_true, y_pred = test_predictions(predictor, data_dir, test_rows, args)
    eval_seconds = time.perf_counter() - start

    names = predictor.class_names
    labels = list(range(len(names)))
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, labels=labels, target_names=names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    latency_images = []
    for row in test_rows[: LATENCY_WARMUP_RUNS + LATENCY_RUNS]:
        with Image.open(data_dir / row["path"]) as image:
            latency_images.append(image.convert("RGB"))
    latency = [measure_latency(predictor, latency_images, t) for t in args.latency_threads]

    meta = predictor.metadata
    metrics = {
        "architecture": architecture,
        "model_id": predictor.model_id,
        "image_size": predictor.image_size,
        "best_epoch": meta.get("epoch"),
        "val_accuracy": meta.get("val_accuracy"),
        "test_images": int(len(y_true)),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(macro[0]),
        "recall_macro": float(macro[1]),
        "f1_macro": float(macro[2]),
        "precision_weighted": float(weighted[0]),
        "recall_weighted": float(weighted[1]),
        "f1_weighted": float(weighted[2]),
        "per_class": {name: report[name] for name in names},
        "confusion_matrix": cm.tolist(),
        "class_names": names,
        "parameters": count_parameters(predictor.model),
        "checkpoint_mb": round(path.stat().st_size / 1e6, 2),
        "batch_eval_seconds": round(eval_seconds, 1),
        "latency": latency,
    }

    out_dir = RESULTS_DIR / architecture
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion_matrix(cm, names, f"{architecture} — test confusion matrix (n={len(y_true):,})",
                          out_dir / "confusion_matrix.png")
    print(f"  accuracy {metrics['test_accuracy']:.4f}  macro F1 {metrics['f1_macro']:.4f}  "
          + "  ".join(f"{l['threads']}T {l['median_ms']:.1f} ms" for l in latency))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", choices=[*ARCHITECTURES, "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8, help="Threads for the batched test pass")
    parser.add_argument("--latency-threads", type=int, nargs="+", default=[1, 2, 4, 8],
                        help="Thread counts at which to benchmark single-image latency")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    architectures = ARCHITECTURES if args.arch == "all" else (args.arch,)
    available = [a for a in architectures if checkpoint_path(a).is_file()]
    for missing in sorted(set(architectures) - set(available)):
        print(f"Skipping {missing}: no checkpoint at {checkpoint_path(missing)} (train it first).")
    if not available:
        raise SystemExit("No trained checkpoints found. Run `python -m ml.src.train` first.")
    for architecture in available:
        evaluate_architecture(architecture, args)


if __name__ == "__main__":
    main()
