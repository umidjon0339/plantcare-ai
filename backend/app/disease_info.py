"""Human-readable names and reference information for model classes.

Entries are English; an optional "uz" block holds the Uzbek translation of
plant, condition, description, symptoms and prevention. Missing translations
fall back to English.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

DISEASE_INFO_PATH = Path(__file__).parent / "data" / "disease_info.json"
Language = Literal["en", "uz"]
LANGUAGES: tuple[Language, ...] = ("en", "uz")
_TRANSLATABLE = ("plant", "condition", "description", "symptoms", "prevention")


@lru_cache(maxsize=1)
def _entries() -> dict[str, dict]:
    return json.loads(DISEASE_INFO_PATH.read_text(encoding="utf-8"))["classes"]


def _entry(class_name: str, lang: Language) -> dict | None:
    entry = _entries().get(class_name)
    if entry is None:
        return None
    translation = entry.get(lang, {}) if lang != "en" else {}
    return {**entry, **{k: translation[k] for k in _TRANSLATABLE if k in translation}}


def _parse_label(class_name: str) -> tuple[str, str]:
    """Fallback for labels without an entry: 'Tomato___Leaf_Mold' -> ('Tomato', 'Leaf Mold')."""
    plant, _, rest = class_name.partition("_")
    condition = re.sub(r"_+", " ", rest).strip() or class_name
    return plant.strip() or class_name, condition


def describe(class_name: str, lang: Language = "en") -> dict:
    """Return plant, condition and is_healthy for a label."""
    entry = _entry(class_name, lang)
    if entry:
        return {"plant": entry["plant"], "condition": entry["condition"], "is_healthy": entry["is_healthy"]}
    plant, condition = _parse_label(class_name)
    return {"plant": plant, "condition": condition, "is_healthy": "healthy" in condition.lower()}


def disease_info(class_name: str, lang: Language = "en") -> dict | None:
    entry = _entry(class_name, lang)
    if entry is None:
        return None
    return {key: entry[key] for key in ("description", "symptoms", "prevention", "sources")}
