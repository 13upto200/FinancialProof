"""Contract and fallback guards for the Streamlit translation boundary."""
import json
from pathlib import Path

from translator import (
    FALLBACK_CHAIN,
    PLANNED_LANGUAGES,
    SUPPORTED_LANGUAGES,
    TranslationSystem,
)


ROOT = Path(__file__).resolve().parents[1]


def _contract():
    return json.loads((ROOT / "locales" / "contract.json").read_text(encoding="utf-8"))


def test_contract_matches_runtime_language_boundary():
    contract = _contract()
    assert tuple(contract["active_locales"]) == SUPPORTED_LANGUAGES
    assert tuple(contract["planned_locales"]) == PLANNED_LANGUAGES
    assert tuple(contract["fallback_chain"]) == FALLBACK_CHAIN
    assert contract["encoding"] == "UTF-8"


def test_catalog_uses_namespaced_non_empty_de_en_entries():
    catalog = json.loads((ROOT / "locales" / "translations.json").read_text(encoding="utf-8"))
    assert catalog
    for key, entry in catalog.items():
        assert key.startswith(("ui.", "analysis.")), key
        assert set(entry) == {"de", "en"}, key
        assert all(isinstance(entry[language], str) and entry[language] for language in SUPPORTED_LANGUAGES)


def test_fallback_is_current_then_en_then_de_then_key(tmp_path):
    translations_dir = tmp_path / "locales"
    translations_dir.mkdir()
    (translations_dir / "translations.json").write_text(
        json.dumps(
            {
                "ui.only_de": {"de": "Nur Deutsch", "en": ""},
                "ui.only_en": {"de": "Deutsch", "en": "English"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    translator = TranslationSystem("en", app_dir=tmp_path)
    assert translator.t("ui.only_de") == "Nur Deutsch"
    assert translator.t("ui.only_en") == "English"
    assert translator.t("ui.missing") == "ui.missing"
    translator.set_language("es")
    assert translator.get_language() == "en"


def test_legal_contract_forbids_machine_translation():
    legal = _contract()["legal_terminology"]
    assert legal["policy"] == "canonical-de-only"
    assert legal["machine_translation"] is False
    assert "Keine Anlageberatung" in legal["required_phrases"]
