"""Dataset discovery and leakage-safe splitting, on a synthetic folder tree."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from PIL import Image

from ml.src.data import (
    FileInfo,
    LeafDataset,
    class_names_from_split,
    find_dataset_roots,
    inspect_files,
    make_split,
    source_id,
)
from backend.app.ml.preprocessing import build_eval_transform

UUID = "0a0dbf1f-1131-496f-b337-169ec6693e6f"


def make_tree(root: Path, counts: dict[str, int]) -> None:
    for class_name, n in counts.items():
        (root / class_name).mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (16, 16), (i * 7 % 255, 100, 50)).save(root / class_name / f"img{i}.jpg")


def test_discovers_class_folder_root(tmp_path):
    make_tree(tmp_path / "download" / "PlantVillage", {"A_healthy": 2, "A_sick": 2})
    assert find_dataset_roots([tmp_path]) == [tmp_path / "download" / "PlantVillage"]


def test_discovers_official_split_layout(tmp_path):
    for split in ("train", "val", "test"):
        make_tree(tmp_path / "ds" / split, {"A": 1, "B": 1})
    assert find_dataset_roots([tmp_path]) == [tmp_path / "ds"]


def test_inspection_flags_corrupt_and_non_image_files(tmp_path):
    make_tree(tmp_path, {"A": 2, "B": 2})
    (tmp_path / "A" / "broken.jpg").write_bytes(b"not an image")
    (tmp_path / "B" / "notes.txt").write_text("x")
    infos, skipped = inspect_files(tmp_path, workers=0)
    assert sum(i.ok for i in infos) == 4
    assert [i.relpath for i in infos if not i.ok] == ["A/broken.jpg"]
    assert skipped == [tmp_path / "B" / "notes.txt"]


def test_source_id_strips_repeat_photo_suffix():
    assert source_id(f"A/{UUID}___GHLB_PS Leaf 23.5 Day 13.JPG") == "GHLB_PS Leaf 23.5"
    assert source_id("A/random_name.jpg") is None


def _info(i: int, class_name: str, md5: str | None = None, name: str | None = None) -> FileInfo:
    return FileInfo(relpath=f"{class_name}/{name or f'img{i}.jpg'}", class_name=class_name,
                    official_split=None, ok=True, md5=md5 or f"md5-{i}", dhash=i)


def test_split_keeps_related_images_together_and_is_reproducible():
    infos = [_info(i, "A" if i % 2 else "B") for i in range(200)]
    infos += [_info(1000, "A", md5="dup"), _info(1001, "A", md5="dup")]  # Exact duplicates.
    infos += [_info(2000, "B", name=f"{UUID}___Leaf 9 Day 1.jpg"),
              _info(2001, "B", name=f"{UUID}___Leaf 9 Day 2.jpg")]  # Same leaf, two days.

    rows = make_split(infos, seed=1)
    splits_by_group = defaultdict(set)
    for row in rows:
        splits_by_group[row["group"]].add(row["split"])
    assert all(len(s) == 1 for s in splits_by_group.values())  # No group crosses splits.

    by_path = {r["path"]: r["split"] for r in rows}
    assert by_path["A/img1000.jpg"] == by_path["A/img1001.jpg"]
    assert make_split(infos, seed=1) == rows
    assert {r["split"] for r in rows} == {"train", "val", "test"}


def test_split_excludes_invalid_files():
    infos = [_info(i, "A" if i % 2 else "B") for i in range(20)]
    infos.append(FileInfo("A/bad.jpg", "A", None, ok=False, error="broken"))
    assert all(r["path"] != "A/bad.jpg" for r in make_split(infos))


def test_split_preserves_official_split():
    infos = [FileInfo(f"{s}/A/{i}.jpg", "A", s, True, md5=f"{s}{i}", dhash=hash((s, i)))
             for s in ("train", "val", "test") for i in range(3)]
    rows = make_split(infos)
    assert all(r["path"].split("/")[0] == r["split"] for r in rows)


def test_leaf_dataset_loads_lazily_with_correct_labels(tmp_path):
    make_tree(tmp_path, {"A": 1, "B": 1})
    rows = [{"path": "B/img0.jpg", "class_name": "B"}, {"path": "A/img0.jpg", "class_name": "A"}]
    dataset = LeafDataset(tmp_path, rows, class_names_from_split(rows), build_eval_transform(8))
    tensor, label = dataset[0]
    assert tensor.shape == (3, 8, 8)
    assert label == 1  # 'B' is index 1 in sorted class order.
