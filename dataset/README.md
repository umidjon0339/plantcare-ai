# Dataset

Images are **not** stored in the repository. Download them separately and place them here.

## Expected layout

Either one folder per class:

```text
dataset/
└── PlantVillage/
    ├── Tomato_Early_blight/
    │   ├── 0a1b...___RS_Erly.B 7712.JPG
    │   └── ...
    ├── Tomato_healthy/
    └── ...
```

or an existing official split (preserved as-is; `valid/` or `validation/` also work, and a missing
validation folder is carved out of `train/`):

```text
dataset/my-dataset/
├── train/<class>/<images>
├── val/<class>/<images>
└── test/<class>/<images>
```

Supported image types: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp` (any case).

## Discovery

`python -m ml.src.inspect_data` searches `dataset/` and then `archive/` (up to three levels deep)
and uses the first folder that matches one of the layouts above. To use a dataset elsewhere, pass
`--data-dir /path/to/dataset` to `inspect_data`, `train` and `evaluate`.

## Dataset used for the published results

A 15-class PlantVillage subset (pepper, potato and tomato), downloaded as `archive.zip` and extracted
to `archive/PlantVillage/`. See
[`docs/dataset_report.md`](../docs/dataset_report.md) for measured statistics. PlantVillage images were
released by Hughes & Salathé (2015, arXiv:1511.08060); check the licence on the page you download from
before redistributing images.
