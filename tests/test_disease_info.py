from __future__ import annotations

from backend.app.disease_info import LANGUAGES, _entries, describe, disease_info


def test_every_entry_has_a_complete_uzbek_translation():
    for name, entry in _entries().items():
        uz = entry["uz"]
        assert len(uz["symptoms"]) == len(entry["symptoms"]), name
        assert len(uz["prevention"]) == len(entry["prevention"]), name
        assert uz["condition"] and uz["description"] and uz["plant"], name


def test_language_selection_and_fallback():
    assert describe("Tomato_healthy", "uz") == {"plant": "Pomidor", "condition": "Sogʻlom", "is_healthy": True}
    assert describe("Tomato_healthy", "en")["condition"] == "Healthy"
    # Unknown labels still get a readable name in every language.
    for lang in LANGUAGES:
        assert describe("Corn___Rust", lang) == {"plant": "Corn", "condition": "Rust", "is_healthy": False}
        assert disease_info("Corn___Rust", lang) is None
