# I18N-Vertrag und Sprachkatalog

Stand: 2026-08-11 · Vertrag: `contract.json`

## Verbindliche Regeln

- Aktive Streamlit-Sprachen sind **DE** und **EN**. **ES**, **zh-Hans**, **JA**
  und **RU** sind vorbereitete Zielsprachen, aber noch keine behauptete
  Streamlit-Übersetzung.
- Neue kuratierte Schlüssel verwenden einen Namespace (`ui.*`, `analysis.*`);
  vom bisherigen Scanner erzeugte Quelltext-Schlüssel bleiben während der
  Migration als Legacy-Schlüssel erkennbar.
- Die Auflösung lautet immer: aktuelle Sprache → EN → DE → Schlüssel. Leere
  Werte zählen als nicht übersetzt und lösen den Fallback aus.
- Alle Katalogdateien sind UTF-8 ohne automatische Transliteration. Umlaute,
  CJK- und kyrillische Zeichen werden als echte Zeichen gespeichert.
- Rechtliche No-Advice-Texte bleiben deutsch-kanonisch. Es gibt keine
  maschinelle Übersetzung oder automatische Umformulierung rechtlicher Texte;
  jede spätere Sprachfassung braucht eine fachlich autorisierte Freigabe.

## Statusgrenzen

`locales/translations.json` enthält den kleinen, kuratierten DE/EN-Katalog für
neue UI-Schlüssel. Die große Streamlit-Oberfläche enthält weiterhin historische
deutsche Quelltext-Beschriftungen; das ist als offene Migration dokumentiert
und wird nicht durch einen Blind-Scan als „vollständig übersetzt“ ausgegeben.
Der Web/PWA-Companion hat seinen eigenen vollständigen DE/EN-Katalog und bleibt
vom Streamlit-Katalog getrennt.

Prüfung:

```text
python -m pytest tests/test_i18n_contract.py tests/test_translator.py -q
```
