# Historische Korrelationssicht

Die Korrelationssicht ist eine rein deskriptive Darstellung der gemeinsamen
historischen Renditebewegung einer vom Aufrufer gelieferten Watchlist. Sie
lädt keine Daten und erzeugt keine Portfolio-Gewichte, Ranglisten, Orders oder
Anlageempfehlungen.

## Vertrag

| Aspekt | Festlegung |
|---|---|
| Eingabe | Mapping `Symbol -> adjusted-close-Serie` oder DataFrame mit einer Spalte je Symbol |
| Rendite | einfache prozentuale Änderung; keine Vorwärtsauffüllung |
| Fenster | je Paar die letzten 252 gemeinsamen Preisbeobachtungen; kleineres Fenster explizit konfigurierbar |
| Fehlwerte | je Paar erst auf gemeinsame Tage ausrichten, dann Fenster, dann Renditen; keine erfundenen Kurse |
| Mindestmenge | standardmäßig 30 Beobachtungen je Paar; darunter `NaN` statt Scheingenauigkeit |
| Maß | Pearson, alternativ Spearman für eine robuste Rangsicht |
| Darstellung | symmetrische Matrix mit neutraler Legende und Beobachtungsmetadaten |
| Optionaler Score | `1 - Mittelwert(abs(Off-Diagonal-Korrelation))`, auf `[0, 1]` begrenzt; nur Anzeigehilfe, kein Ranking |

Die Matrix darf nur als historische Rückschau bezeichnet werden. Begriffe wie
„optimal“, „sicher“, „Kauf“, „Verkauf“ oder „empfohlen“ sind für diese Sicht
nicht zulässig. Der rechtliche Hinweis bleibt in der UI sichtbar und wird nicht
in den JSON-Workspace-Export aufgenommen; die Sicht ist kein neuer Export-
oder Brokerpfad.

## Determinismus und Tests

`analysis.correlation.historical` ist datenfrei und deterministisch. Synthetische
Tests decken Gleichlauf, Gegenlauf, Fensterbegrenzung, paarweise Fehlwerte,
Mindestbeobachtungen und ungültige Parameter ab. `ui.correlation_view` prüft
die neutrale Darstellung und den sichtbaren No-Advice-Hinweis.

```text
python -m pytest tests/test_historical_correlation.py tests/test_correlation_view.py -q
python -m py_compile analysis/correlation/historical.py ui/correlation_view.py
```
