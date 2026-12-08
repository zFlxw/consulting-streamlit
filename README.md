# SaaS-Preismodell-Simulator

Monte-Carlo-Simulation der Auswirkungen von Seat-basierten, nutzungsbasierten und hybriden
Preismodellen auf den Vertriebsprozess eines B2B-SaaS-Anbieters. Programmteil der Hausarbeit
„Nutzungs- vs. Seat-basierte Preismodelle im B2B-SaaS“.

## Start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/streamlit run app.py
```

## Struktur

| Pfad | Inhalt |
|---|---|
| `app.py` | Streamlit-Oberfläche (Präsentationsschicht) |
| `sim/config.py` | Parameter und Standardannahmen |
| `sim/scenarios.py` | Vordefinierte Szenarien S1–S5 |
| `sim/runner.py` | Simulationsschleife und Monte-Carlo-Steuerung |
| `sim/funnel.py` | Leads, Opportunities, Sales Cycle, Win/Loss |
| `sim/accounts.py` | Kunden-Agenten (Größe, Rollout, Verbrauch) |
| `sim/pricing.py` | Preismodelle (Strategy Pattern) |
| `sim/kpis.py` | Kennzahlen |
| `sim/sensitivity.py` | Tornado-Sensitivitätsanalyse |
| `scripts/export_results.py` | Erzeugt Abbildungen und CSV-Ergebnisse für die Dokumentation |
| `tests/` | Validierungstests (`.venv/bin/pytest`) |

## Ergebnisse für die Dokumentation neu erzeugen

```bash
.venv/bin/python -m scripts.export_results
```

Schreibt nach `../abbildungen/` und `../ergebnisse/`. Die Typst-Dokumentation liest die
Kennzahlen direkt aus `../ergebnisse/kpis_szenarien.csv`.

## Deployment

Streamlit Community Cloud: Repository verbinden, `simulator/app.py` als Einstiegspunkt wählen.
`simulator/requirements.txt` wird automatisch installiert.
