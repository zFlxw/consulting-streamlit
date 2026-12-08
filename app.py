"""Streamlit-Oberfläche des Preismodell-Simulators.

Start lokal: streamlit run app.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sim.config import (
    MODEL_LABELS, MODELS, SEGMENT_LABELS, SEGMENTS, config_from_dict, config_to_dict,
)
from sim.kpis import KPI_LABELS
from sim.runner import run_monte_carlo
from sim.scenarios import SCENARIOS, build
from sim.sensitivity import tornado

COLORS = {"seat": "#2a78d6", "usage": "#eb6834", "hybrid": "#1baf7a"}

st.set_page_config(page_title="SaaS-Preismodell-Simulator", layout="wide")


# Caching über serialisierte Konfiguration, damit gleiche Eingaben nicht neu rechnen
@st.cache_data(show_spinner="Simulation läuft …")
def simulate(cfg_json: str, n_runs: int, seed: int):
    res = run_monte_carlo(config_from_dict(json.loads(cfg_json)), n_runs=n_runs, seed=seed)
    return {m: (r.arr_band(), r.summary(), r.customers, r.kpis) for m, r in res.items()}


@st.cache_data(show_spinner="Sensitivitätsanalyse läuft …")
def sensitivity(cfg_json: str, model: str, swing: float):
    return tornado(config_from_dict(json.loads(cfg_json)), model=model, swing=swing)


def fmt(value: float, unit: str) -> str:
    if value is None or not np.isfinite(value):
        return "–"
    if unit == "EUR":
        return f"{value / 1e6:,.2f} Mio. €" if abs(value) >= 1e6 else f"{value:,.0f} €"
    if unit == "%":
        return f"{value:.1f} %"
    if unit == "x":
        return f"{value:.1f}x"
    return f"{value:,.1f} {unit}".strip()


# --- Sidebar: Eingaben ---------------------------------------------------------------

st.sidebar.title("Parameter")
scenario = st.sidebar.selectbox(
    "Szenario", list(SCENARIOS), format_func=lambda k: SCENARIOS[k][0],
    help="Lädt einen vordefinierten Parametersatz. Alle Werte darunter lassen sich anpassen.",
)
cfg = build(scenario)

with st.sidebar.expander("Simulation", expanded=True):
    cfg.months = st.slider("Zeithorizont (Monate)", 24, 60, cfg.months, step=12)
    n_runs = st.slider("Monte-Carlo-Läufe", 20, 500, 100, step=20,
                       help="Mehr Läufe = stabilere Ergebnisse, aber längere Rechenzeit.")
    seed = st.number_input("Zufalls-Seed", value=42, step=1,
                           help="Gleicher Seed = exakt reproduzierbare Ergebnisse.")

with st.sidebar.expander("Preisgestaltung"):
    cfg.price_per_seat = st.number_input("Preis je Seat und Monat (€)", value=cfg.price_per_seat, step=5.0)
    cfg.price_parity = st.slider(
        "Preisparität Usage/Seat", 0.5, 1.5, cfg.price_parity, 0.05,
        help="1,0 = ein voll aktiver Nutzer kostet im Usage-Modell genauso viel wie ein Seat.")
    cfg.hybrid_commit_share = st.slider(
        "Hybrid: Inklusivvolumen in % des erwarteten Verbrauchs", 0.0, 1.0, cfg.hybrid_commit_share, 0.05)
    cfg.hybrid_commit_discount = st.slider(
        "Hybrid: Rabatt auf das Inklusivvolumen", 0.0, 0.4, cfg.hybrid_commit_discount, 0.05)

with st.sidebar.expander("Kundenverhalten"):
    cfg.usage_volatility = st.slider("Nutzungsvolatilität (σ)", 0.0, 0.6, cfg.usage_volatility, 0.05)
    cfg.seasonality = st.slider("Saisonalität (Amplitude)", 0.0, 0.4, cfg.seasonality, 0.05)
    cfg.adoption_rate = st.slider("Rollout-Geschwindigkeit je Monat", 0.0, 0.15, cfg.adoption_rate, 0.01)
    cfg.upsell_probability = st.slider("Wahrscheinlichkeit Account-Gespräch je Quartal", 0.0, 1.0,
                                       cfg.upsell_probability, 0.05)
    cfg.ai_seat_decline = st.slider("KI: Rückgang benötigter Seats p. a.", 0.0, 0.4, cfg.ai_seat_decline, 0.05)

with st.sidebar.expander("Wirtschaftlichkeit"):
    cfg.gross_margin = st.slider("Bruttomarge", 0.5, 0.95, cfg.gross_margin, 0.01)
    cfg.cost_per_sales_hour = st.number_input("Kosten je Vertriebsstunde (€)", value=cfg.cost_per_sales_hour)

# --- Hauptbereich ---------------------------------------------------------------------

st.title("Seat- vs. nutzungsbasierte Preismodelle im B2B-SaaS")
st.caption(
    "Monte-Carlo-Simulation der Auswirkungen des Preismodells auf Funnel, Umsatz und "
    "Planbarkeit eines fiktiven SaaS-Anbieters. Ergebnisse zeigen Wirkungsrichtungen, keine Prognosen."
)

tab_cmp, tab_arr, tab_funnel, tab_sens, tab_params, tab_help = st.tabs(
    ["Vergleich", "ARR-Verlauf", "Funnel", "Sensitivität", "Annahmen", "Methodik"]
)

with tab_params:
    st.subheader("Segmentparameter (Basis: Seat-Modell)")
    seg_df = pd.DataFrame({s: vars(cfg.segments[s]) for s in SEGMENTS})
    seg_df = st.data_editor(seg_df, width="stretch", key=f"seg_{scenario}")
    for s in SEGMENTS:
        for field, value in seg_df[s].items():
            setattr(cfg.segments[s], field, float(value))

    st.subheader("Effekte der Preismodelle (Multiplikatoren ggü. Seat)")
    st.caption("Je Segment: SMB / MM / ENT. 1,0 = kein Unterschied zum Seat-Modell.")
    rows = []
    for m in ("usage", "hybrid"):
        eff = cfg.effects[m]
        for field in ("conversion", "win_rate", "cycle", "sales_effort"):
            for s, v in zip(SEGMENTS, getattr(eff, field)):
                rows.append({"Modell": m, "Effekt": field, "Segment": s, "Wert": v})
        for field in ("entry_scale", "adoption_speed", "churn"):
            rows.append({"Modell": m, "Effekt": field, "Segment": "alle", "Wert": getattr(eff, field)})
    eff_df = st.data_editor(pd.DataFrame(rows), disabled=["Modell", "Effekt", "Segment"],
                            width="stretch", hide_index=True, key=f"eff_{scenario}")
    for m in ("usage", "hybrid"):
        sub = eff_df[eff_df["Modell"] == m]
        eff = cfg.effects[m]
        for field in ("conversion", "win_rate", "cycle", "sales_effort"):
            vals = sub[sub["Effekt"] == field].set_index("Segment").loc[list(SEGMENTS), "Wert"]
            setattr(eff, field, tuple(float(v) for v in vals))
        for field in ("entry_scale", "adoption_speed", "churn"):
            setattr(eff, field, float(sub[sub["Effekt"] == field]["Wert"].iloc[0]))

cfg_json = json.dumps(config_to_dict(cfg))
results = simulate(cfg_json, n_runs, int(seed))

with tab_cmp:
    cols = st.columns(3)
    seat_rev = results["seat"][1].loc["revenue_last12", "median"]
    for col, m in zip(cols, MODELS):
        summary = results[m][1]
        rev = summary.loc["revenue_last12", "median"]
        delta = None if m == "seat" else f"{(rev / seat_rev - 1) * 100:+.1f} % ggü. Seat"
        col.metric(f"{MODEL_LABELS[m]}: Umsatz letzte 12 M.", fmt(rev, "EUR"), delta)

    groups = {
        "Wachstum": ["revenue_last12", "arr_end", "customers_end", "nrr", "grr"],
        "Vertriebseffizienz": ["new_customers", "win_rate", "sales_cycle", "initial_mrr", "cac",
                               "cac_payback", "ltv36_cac", "sales_fte"],
        "Planbarkeit": ["volatility", "forecast_error", "arr_spread_pct"],
    }
    for title, keys in groups.items():
        st.subheader(title)
        table = pd.DataFrame(
            {MODEL_LABELS[m]: [fmt(results[m][1].loc[k, "median"], KPI_LABELS[k][1]) for k in keys]
             for m in MODELS},
            index=[KPI_LABELS[k][0] for k in keys],
        )
        st.table(table)
    st.caption(f"Median über {n_runs} Läufe. Volatilität, Forecast-Fehler und ARR-Streuung: niedriger = besser planbar.")

    csv = pd.concat({m: results[m][3] for m in MODELS}, names=["modell", "lauf"]).to_csv()
    st.download_button("Rohdaten aller Läufe (CSV)", csv, "simulation.csv", "text/csv")

with tab_arr:
    fig = go.Figure()
    for m in MODELS:
        band = results[m][0]
        c = COLORS[m]
        fig.add_trace(go.Scatter(x=band.month, y=band.p90 / 1e6, line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=band.month, y=band.p10 / 1e6, fill="tonexty", line=dict(width=0),
                                 fillcolor=c + "33", showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=band.month, y=band.p50 / 1e6, name=MODEL_LABELS[m],
                                 line=dict(color=c, width=2.5)))
    fig.update_layout(yaxis_title="ARR (Mio. €)", xaxis_title="Monat", hovermode="x unified",
                      height=480, legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    st.caption("Linie = Median, Fläche = 10.–90. Perzentil über alle Läufe.")

    fig2 = go.Figure()
    for m in MODELS:
        fig2.add_trace(go.Scatter(y=np.median(results[m][2], axis=0), name=MODEL_LABELS[m],
                                  line=dict(color=COLORS[m])))
    fig2.update_layout(yaxis_title="Aktive Kunden", xaxis_title="Monat", height=320)
    st.plotly_chart(fig2, width="stretch")

with tab_funnel:
    st.subheader("Vertriebsprozess je Preismodell (Median)")
    keys = ["new_customers", "win_rate", "sales_cycle", "initial_mrr", "cac", "sales_fte"]
    data =pd.DataFrame({MODEL_LABELS[m]: [results[m][1].loc[k, "median"] for k in keys] for m in MODELS},
                        index=[f"{KPI_LABELS[k][0]} ({KPI_LABELS[k][1]})" for k in keys])
    base = data[MODEL_LABELS["seat"]]
    rel = data.div(base, axis=0) * 100
    fig = go.Figure([go.Bar(name=c, x=rel.index, y=rel[c], marker_color=COLORS[m])
                     for m, c in zip(MODELS, rel.columns)])
    fig.update_layout(barmode="group", yaxis_title="Index (Seat = 100)", height=420)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(data.round(1), width="stretch")

with tab_sens:
    st.write(
        "Wie stark hängt der Umsatzvorteil eines Modells gegenüber Seat von einzelnen Annahmen ab? "
        "Jede Annahme bzw. ihre Abweichung vom Seat-Modell wird einzeln abgeschwächt und verstärkt."
    )
    c1, c2 = st.columns(2)
    model = c1.selectbox("Modell", ["usage", "hybrid"], format_func=MODEL_LABELS.get)
    swing = c2.slider("Variation (±)", 0.1, 0.9, 0.5, 0.1)
    if st.button("Sensitivitätsanalyse starten"):
        ref, df = sensitivity(cfg_json, model, swing)
        fig = go.Figure()
        fig.add_trace(go.Bar(y=df.parameter, x=df.low - ref, base=ref, orientation="h",
                             name=f"−{swing:.0%}", marker_color="#9aa5b1"))
        fig.add_trace(go.Bar(y=df.parameter, x=df.high - ref, base=ref, orientation="h",
                             name=f"+{swing:.0%}", marker_color=COLORS[model]))
        fig.add_vline(x=ref, line_dash="dash")
        fig.update_layout(barmode="overlay", height=460,
                          xaxis_title=f"Umsatzvorteil {MODEL_LABELS[model]} ggü. Seat (%)")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Referenz: {ref:+.1f} %")

with tab_help:
    st.markdown(
        """
**Modell.** Jeder gewonnene Kunde ist ein Agent mit Segment, Organisationsgröße, Wachstum und
Rollout-Fortschritt. Je Monat werden Leads erzeugt, in Opportunities umgewandelt und nach einem
zufälligen Sales Cycle gewonnen oder verloren. Danach rechnet das Preismodell den Umsatz ab:

* **Seat:** Lizenzen × Preis. Mehr Lizenzen gibt es nur über ein Account-Gespräch (Upsell) oder
  beim jährlichen Renewal, das auch Kündigung und Re-Sizing umfasst.
* **Nutzungsbasiert:** Verbrauch × Preis je Einheit. Der Umsatz folgt direkt der Nutzung, die
  monatlich schwankt; gekündigt werden kann jederzeit.
* **Hybrid:** rabattierte Grundgebühr für ein fest zugesagtes Inklusivvolumen plus Mehrverbrauch
  zum Listenpreis, jährliches Renewal mit Anpassung des Inklusivvolumens.

**Kennzahlen.** NRR/GRR über 12 Monate (3-Monats-Mittel), CAC = Marketing- und
Vertriebskosten je Neukunde, CAC Payback und LTV(36)/CAC aus der Neukunden-Kohorte des ersten
Jahres, Forecast-Fehler = mittlere Abweichung einer trendbereinigten Run-Rate-Prognose über 3 Monate.

**Grenzen.** Die Parameter sind begründete Annahmen und keine Unternehmensdaten. Die Ergebnisse
zeigen, in welche Richtung und wie stark Effekte wirken, keine exakten Werte.
"""
    )
