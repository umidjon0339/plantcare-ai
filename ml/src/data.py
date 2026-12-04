"""Dataset discovery, validation, leakage-aware splitting and loading."""

from __future__ import annotations

import csv
import hashlib
import random
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
SPLIT_FILE = ARTIFACTS_DIR / "split.csv"
# Where a downloaded dataset is looked for when --data-dir is not given.
SEARCH_ROOTS = (PROJECT_ROOT / "dataset", PROJECT_ROOT / "archive")
DISCOVERY_MAX_DEPTH = 3

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = ("train", "val", "test")
SPLIT_DIR_ALIASES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
DEFAULT_SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
DEFAULT_SEED = 42

# PlantVillage names files "<uuid>___<source id>.JPG"; the source id identifies
# the photographed leaf, and " Day N" marks repeat photos of that leaf.
SOURCE_ID_PATTERN = re.compile(r"^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}___(.+)$", re.I)
REPEAT_SUFFIX_PATTERN = re.compile(r"\s+Day\s+\d+$", re.I)
DHASH_SIZE = 8  # 8x8 = 64-bit difference hash.


# --------------------------------------------------------------------------- discovery


def _has_images(directory: Path) -> bool:
    return any(p.suffix.lower() in IMAGE_EXTENSIONS for p in directory.iterdir() if p.is_file())


def _class_dirs(directory: Path) -> list[Path]:
    return sorted(d for d in directory.iterdir() if d.is_dir() and _has_images(d))


def _split_dirs(directory: Path) -> dict[str, Path]:
    """Map canonical split names to subdirectories, e.g. {'train': .../train}."""
    found = {}
    for d in directory.iterdir():
        split = SPLIT_DIR_ALIASES.get(d.name.lower())
        if d.is_dir() and split and len(_class_dirs(d)) >= 2:
            found[split] = d
    return found


def is_dataset_root(directory: Path) -> bool:
    return len(_class_dirs(directory)) >= 2 or "train" in _split_dirs(directory)


def find_dataset_roots(search_roots=SEARCH_ROOTS, max_depth=DISCOVERY_MAX_DEPTH) -> list[Path]:
    """Breadth-first search for directories laid out as <class>/<images>."""
    roots: list[Path] = []
    frontier = [(r, 0) for r in search_roots if r.is_dir()]
    while frontier:
        directory, depth = frontier.pop(0)
        if is_dataset_root(directory):
            roots.append(directory)
            continue  # Don't descend into class folders.
        if depth < max_depth:
            frontier += [(d, depth + 1) for d in sorted(directory.iterdir()) if d.is_dir()]
    return roots


def resolve_data_dir(data_dir: Path | None) -> Path:
    if data_dir is not None:
        if not is_dataset_root(data_dir):
            raise FileNotFoundError(
                f"{data_dir} is not a dataset root: expected <class>/<image> folders "
                "or train/val/test folders containing them."
            )
        return data_dir
    roots = find_dataset_roots()
    if not roots:
        raise FileNotFoundError(
            "No dataset found. Place it under dataset/ (see dataset/README.md) "
            "or pass --data-dir."
        )
    return roots[0]


# --------------------------------------------------------------------------- inspection


@dataclass
class FileInfo:
    relpath: str
    class_name: str
    official_split: str | None
    ok: bool
    error: str | None = None
    width: int = 0
    height: int = 0
    image_format: str | None = None
    mode: str | None = None
    md5: str | None = None
    dhash: int | None = None


def list_files(data_dir: Path) -> tuple[list[tuple[Path, str, str | None]], list[Path]]:
    """Return (candidate image files with class and official split, skipped non-image files)."""
    splits = _split_dirs(data_dir)
    layout = splits.items() if "train" in splits else [(None, data_dir)]
    candidates, skipped = [], []
    for split, split_dir in layout:
        for class_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            for path in sorted(class_dir.iterdir()):
                if not path.is_file():
                    continue
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    candidates.append((path, class_dir.name, split))
                else:
                    skipped.append(path)
    return candidates, skipped


def _dhash(image: Image.Image) -> int:
    gray = image.convert("L").resize((DHASH_SIZE + 1, DHASH_SIZE), Image.Resampling.BILINEAR)
    px = list(gray.get_flattened_data())
    bits = 0
    for row in range(DHASH_SIZE):
        for col in range(DHASH_SIZE):
            left = px[row * (DHASH_SIZE + 1) + col]
            bits = (bits << 1) | (left > px[row * (DHASH_SIZE + 1) + col + 1])
    return bits


def inspect_file(args: tuple[Path, Path, str, str | None]) -> FileInfo:
    path, data_dir, class_name, split = args
    info = FileInfo(str(path.relative_to(data_dir)), class_name, split, ok=False)
    try:
        data = path.read_bytes()
        if not data:
            info.error = "empty file"
            return info
        info.md5 = hashlib.md5(data).hexdigest()
        with Image.open(path) as image:
            image.load()  # Full decode: catches truncated files that verify() misses.
            info.width, info.height = image.size
            info.image_format, info.mode = image.format, image.mode
            info.dhash = _dhash(image)
        info.ok = True
    except (OSError, SyntaxError, ValueError) as exc:  # Pillow's decode error types.
        info.error = f"{type(exc).__name__}: {exc}"
    return info


def inspect_files(data_dir: Path, workers: int = 4) -> tuple[list[FileInfo], list[Path]]:
    candidates, skipped = list_files(data_dir)
    jobs = [(path, data_dir, cls, split) for path, cls, split in candidates]
    if workers > 0:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            infos = list(pool.map(inspect_file, jobs, chunksize=64))
    else:
        infos = [inspect_file(job) for job in jobs]
    return infos, skipped


# --------------------------------------------------------------------------- splitting


def source_id(relpath: str) -> str | None:
    match = SOURCE_ID_PATTERN.match(Path(relpath).stem)
    return REPEAT_SUFFIX_PATTERN.sub("", match.group(1)).strip() if match else None


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def group_related_images(infos: list[FileInfo]) -> list[int]:
    """Assign a group id so that related images always land in the same split.

    Images are related if they share a source leaf id, identical bytes (MD5) or
    an identical perceptual hash (near-duplicate re-encodes / resizes).
    """
    uf = _UnionFind(len(infos))
    first_seen: dict[tuple, int] = {}
    for i, info in enumerate(infos):
        keys = [("md5", info.md5), ("dhash", info.dhash)]
        sid = source_id(info.relpath)
        if sid:
            keys.append(("source", info.class_name, sid))
        for key in keys:
            if key in first_seen:
                uf.union(i, first_seen[key])
            else:
                first_seen[key] = i
    return [uf.find(i) for i in range(len(infos))]


def make_split(
    infos: list[FileInfo],
    fractions: tuple[float, float, float] = DEFAULT_SPLIT_FRACTIONS,
    seed: int = DEFAULT_SEED,
) -> list[dict]:
    """Group-aware, per-class stratified train/val/test split of valid images.

    An official split, when present, is preserved; if it lacks a validation set,
    one is carved out of the training portion in a group-aware way.
    """
    valid = [info for info in infos if info.ok]
    groups = group_related_images(valid)
    rng = random.Random(seed)

    has_official = any(info.official_split for info in valid)
    if has_official and any(info.official_split == "val" for info in valid):
        assignment = {i: info.official_split for i, info in enumerate(valid)}
    else:
        if has_official:
            # Keep official test; split the official train into train/val.
            pool = [i for i, info in enumerate(valid) if info.official_split == "train"]
            train_frac = fractions[0] / (fractions[0] + fractions[1])
            targets = (train_frac, 1 - train_frac, 0.0)
            assignment = {i: "test" for i, info in enumerate(valid) if info.official_split == "test"}
        else:
            pool = list(range(len(valid)))
            targets = fractions
            assignment = {}

        # A group is assigned with the class of its first member.
        groups_by_class: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
        group_class: dict[int, str] = {}
        for i in pool:
            group_class.setdefault(groups[i], valid[i].class_name)
            groups_by_class[group_class[groups[i]]][groups[i]].append(i)

        for class_name in sorted(groups_by_class):
            class_groups = list(groups_by_class[class_name].values())
            rng.shuffle(class_groups)
            total = sum(len(g) for g in class_groups)
            boundaries = (targets[0] * total, (targets[0] + targets[1]) * total)
            seen = 0
            for members in class_groups:
                split = "train" if seen < boundaries[0] else "val" if seen < boundaries[1] else "test"
                for i in members:
                    assignment[i] = split
                seen += len(members)

    return [
        {"path": valid[i].relpath, "class_name": valid[i].class_name, "split": assignment[i], "group": groups[i]}
        for i in sorted(assignment)
    ]


def write_split(rows: list[dict], path: Path = SPLIT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "class_name", "split", "group"])
        writer.writeheader()
        writer.writerows(rows)


def read_split(path: Path = SPLIT_FILE) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Split file {path} not found. Run `python -m ml.src.inspect_data` first."
        )
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def class_names_from_split(rows: list[dict]) -> list[str]:
    """Sorted class names; the sort order defines the class index mapping."""
    return sorted({row["class_name"] for row in rows})


# --------------------------------------------------------------------------- loading


class LeafDataset(Dataset):
    """Reads images lazily from disk so the dataset never has to fit in RAM."""

    def __init__(
        self,
        data_dir: Path,
        rows: list[dict],
        class_names: list[str],
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        index = {name: i for i, name in enumerate(class_names)}
        self.samples = [(data_dir / row["path"], index[row["class_name"]]) for row in rows]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[i]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def rows_for(rows: list[dict], split: str) -> list[dict]:
    return [row for row in rows if row["split"] == split]
