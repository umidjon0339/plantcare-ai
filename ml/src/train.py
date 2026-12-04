"""Train one or all model architectures on CPU.

Usage:
    python -m ml.src.train --arch resnet18
    python -m ml.src.train --arch all
    python -m ml.src.train --arch simple_cnn --smoke     # ~1 minute pipeline check

Pretrained models train in two phases: first only the new classifier head with
the backbone frozen, then selected deeper layers are unfrozen and fine-tuned
with a smaller learning rate. The best epoch by validation accuracy is saved.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from backend.app.ml.model import ARCHITECTURES, build_model, classifier_head, save_checkpoint
from backend.app.ml.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_eval_transform,
    build_train_transform,
)
from ml.src.data import (
    ARTIFACTS_DIR,
    DEFAULT_SEED,
    RESULTS_DIR,
    LeafDataset,
    class_names_from_split,
    read_split,
    resolve_data_dir,
    rows_for,
)

PRETRAINED = {"resnet18", "mobilenet_v3_large"}
# Parameter-name prefixes trained during fine-tuning. Earlier layers detect
# generic edges/textures and stay frozen; this also roughly halves backward cost.
FINETUNE_PREFIXES = {
    "resnet18": ("layer3.", "layer4.", "fc."),
    "mobilenet_v3_large": tuple(f"features.{i}." for i in range(12, 17)) + ("classifier.",),
}
# From-scratch models need more epochs than fine-tuned pretrained ones.
DEFAULT_EPOCHS = {"simple_cnn": 12, "resnet18": 6, "mobilenet_v3_large": 6}
LOG_EVERY_BATCHES = 50
SMOKE_IMAGES_PER_CLASS = {"train": 16, "val": 8}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=[*ARCHITECTURES, "all"], default="resnet18")
    p.add_argument("--data-dir", type=Path, default=None, help="Dataset root (auto-discovered if omitted)")
    p.add_argument("--image-size", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=None, help="Total epochs (default depends on --arch)")
    p.add_argument("--head-epochs", type=int, default=2, help="Frozen-backbone epochs for pretrained models")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate for new layers")
    p.add_argument("--backbone-lr-factor", type=float, default=0.1, help="Pretrained-layer LR = lr * factor")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=3, help="Early-stopping patience in epochs")
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes (0 = main process)")
    p.add_argument("--threads", type=int, default=8, help="PyTorch CPU threads (8 was fastest on a 155U)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--smoke", action="store_true", help="Tiny subset, one epoch per phase: checks the pipeline end-to-end")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _worker_init(_: int) -> None:
    torch.set_num_threads(1)  # Workers only decode/augment; avoid oversubscribing cores.


def make_loader(dataset: LeafDataset, batch_size: int, shuffle: bool, workers: int, seed: int) -> DataLoader:
    workers = max(0, min(workers, os.cpu_count() or 1))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        persistent_workers=workers > 0,
        worker_init_fn=_worker_init if workers > 0 else None,
        generator=torch.Generator().manual_seed(seed),
    )


def subsample(rows: list[dict], per_class: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    counts: dict[str, int] = {}
    keep = []
    for row in shuffled:
        if counts.get(row["class_name"], 0) < per_class:
            counts[row["class_name"]] = counts.get(row["class_name"], 0) + 1
            keep.append(row)
    return keep


def set_trainable(model: nn.Module, architecture: str, phase: str) -> None:
    """phase: 'full' (everything), 'head' (classifier only) or 'finetune' (selected layers)."""
    head_params = {id(p) for p in classifier_head(model, architecture).parameters()}
    for name, param in model.named_parameters():
        if phase == "full":
            param.requires_grad = True
        elif phase == "head":
            param.requires_grad = id(param) in head_params
        else:
            param.requires_grad = name.startswith(FINETUNE_PREFIXES[architecture])


def make_optimizer(model: nn.Module, architecture: str, args: argparse.Namespace) -> torch.optim.Optimizer:
    head_params = {id(p) for p in classifier_head(model, architecture).parameters()}
    trainable = [p for p in model.parameters() if p.requires_grad]
    new = [p for p in trainable if id(p) in head_params or architecture not in PRETRAINED]
    pretrained = [p for p in trainable if id(p) not in {id(q) for q in new}]
    groups = [{"params": new, "lr": args.lr}]
    if pretrained:
        groups.append({"params": pretrained, "lr": args.lr * args.backbone_lr_factor})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def freeze_untrained_batchnorm(model: nn.Module) -> None:
    """Keep running statistics of frozen BatchNorm layers fixed to their pretrained values."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(p.requires_grad for p in module.parameters()):
            module.eval()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    label: str,
) -> tuple[float, float]:
    """One pass over ``loader``; trains when an optimizer is given. Returns (loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    if training:
        freeze_untrained_batchnorm(model)

    total_loss, correct, seen = 0.0, 0, 0
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for step, (images, labels) in enumerate(loader, start=1):
            logits = model(images)
            loss = criterion(logits, labels)  # CrossEntropyLoss takes raw logits.
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)
            if step % LOG_EVERY_BATCHES == 0:
                rate = seen / (time.perf_counter() - start)
                eta = (len(loader.dataset) - seen) / rate
                print(f"  {label} {step}/{len(loader)}  loss {total_loss / seen:.4f}  "
                      f"acc {correct / seen:.4f}  {rate:.0f} img/s  eta {eta:.0f}s", flush=True)
    return total_loss / seen, correct / seen


def train_architecture(architecture: str, args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    data_dir = resolve_data_dir(args.data_dir)
    rows = read_split()
    class_names = class_names_from_split(rows)
    train_rows, val_rows = rows_for(rows, "train"), rows_for(rows, "val")
    if args.smoke:
        train_rows = subsample(train_rows, SMOKE_IMAGES_PER_CLASS["train"], args.seed)
        val_rows = subsample(val_rows, SMOKE_IMAGES_PER_CLASS["val"], args.seed)

    run_name = f"{architecture}_smoke" if args.smoke else architecture
    checkpoint_path = ARTIFACTS_DIR / "experiments" / f"{run_name}.pth"
    history_path = RESULTS_DIR / run_name / "history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = LeafDataset(data_dir, train_rows, class_names, build_train_transform(args.image_size))
    val_ds = LeafDataset(data_dir, val_rows, class_names, build_eval_transform(args.image_size))
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, args.seed)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers, args.seed)

    pretrained = architecture in PRETRAINED
    model = build_model(architecture, len(class_names), pretrained=pretrained)
    if args.smoke:  # One epoch per phase, so both training phases are exercised.
        head_epochs = 1 if pretrained else 0
        epochs = head_epochs + 1
    else:
        epochs = args.epochs or DEFAULT_EPOCHS[architecture]
        head_epochs = min(args.head_epochs, epochs) if pretrained else 0
    criterion = nn.CrossEntropyLoss()
    model_id = f"{architecture}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(arch=architecture, epochs=epochs, head_epochs=head_epochs)

    print(f"\n=== {run_name}: {len(train_ds):,} train / {len(val_ds):,} val images, "
          f"{len(class_names)} classes, {epochs} epochs, image {args.image_size}px ===")
    history: dict = {"model_id": model_id, "config": config, "epochs": [], "interrupted": False}
    best_acc, best_loss, stale = -1.0, float("inf"), 0
    phase, optimizer, scheduler = None, None, None
    run_start = time.perf_counter()

    try:
        for epoch in range(1, epochs + 1):
            wanted = "full" if not pretrained else ("head" if epoch <= head_epochs else "finetune")
            if wanted != phase:  # New phase: change trainable layers, rebuild optimizer.
                phase = wanted
                set_trainable(model, architecture, phase)
                optimizer = make_optimizer(model, architecture, args)
                phase_epochs = head_epochs if phase == "head" else epochs - head_epochs
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, phase_epochs))
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(f"-- phase '{phase}': {trainable:,} trainable parameters")

            epoch_start = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, f"[{epoch}/{epochs}] train")
            val_loss, val_acc = run_epoch(model, val_loader, criterion, None, f"[{epoch}/{epochs}] val")
            scheduler.step()
            seconds = time.perf_counter() - epoch_start

            improved = val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss)
            history["epochs"].append({
                "epoch": epoch, "phase": phase, "lr": lr, "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc, "seconds": round(seconds, 1), "best": improved,
            })
            print(f"epoch {epoch}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f} | {seconds:.0f}s{'  * best' if improved else ''}")

            if improved:
                best_acc, best_loss, stale = val_acc, val_loss, 0
                save_checkpoint(checkpoint_path, model, {
                    "architecture": architecture, "class_names": class_names, "image_size": args.image_size,
                    "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "model_id": model_id, "epoch": epoch,
                    "val_accuracy": val_acc, "val_loss": val_loss, "config": config,
                })
            else:
                stale += 1
                if stale >= args.patience:
                    print(f"Early stopping: no validation improvement for {args.patience} epochs.")
                    break
    except KeyboardInterrupt:
        history["interrupted"] = True
        print("\nInterrupted. The best checkpoint so far is kept.")
    finally:
        history["best_val_acc"] = best_acc
        history["total_seconds"] = round(time.perf_counter() - run_start, 1)
        history["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        history["checkpoint"] = str(checkpoint_path.relative_to(ARTIFACTS_DIR.parent))
        history_path.write_text(json.dumps(history, indent=2))

    print(f"Best val acc {best_acc:.4f}; checkpoint {checkpoint_path}; history {history_path}")
    if history["interrupted"]:
        raise SystemExit(130)
    return checkpoint_path


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    architectures = ARCHITECTURES if args.arch == "all" else (args.arch,)
    for architecture in architectures:
        train_architecture(architecture, args)


if __name__ == "__main__":
    main()
