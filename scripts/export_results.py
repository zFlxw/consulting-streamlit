"""Erzeugt alle Ergebnisse und Abbildungen für die Dokumentation.

Aufruf (aus simulator/): .venv/bin/python -m scripts.export_results
Ausgabe: ../abbildungen/*.png und ../ergebnisse/*.csv
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sim.config import MODEL_LABELS, MODELS
from sim.runner import run_monte_carlo
from sim.scenarios import SCENARIOS, build
from sim.sensitivity import tornado

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "abbildungen"
OUT = ROOT / "ergebnisse"
N_RUNS = 200
SEED = 42

COLORS = {"seat": "#2a78d6", "usage": "#eb6834", "hybrid": "#1baf7a"}
SHORT = {"base": "S1 Basis", "smb": "S2 SMB", "enterprise": "S3 Enterprise",
         "volatile": "S4 Volatilität", "ai": "S5 KI-Disruption"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def save(fig, name: str) -> None:
    fig.savefig(FIG / name)
    plt.close(fig)


def scenario_results() -> dict[str, dict]:
    results = {}
    for key in SCENARIOS:
        print(f"Szenario {key} …")
        results[key] = run_monte_carlo(build(key), n_runs=N_RUNS, seed=SEED)
    return results


def kpi_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for key, res in results.items():
        for m in MODELS:
            s = res[m].summary()
            row = {"szenario": key, "modell": m}
            row.update(s["median"].to_dict())
            row.update({f"{k}_p10": v for k, v in s["p10"].dropna().items()})
            row.update({f"{k}_p90": v for k, v in s["p90"].dropna().items()})
            rows.append(row)
    return pd.DataFrame(rows)


def fig_arr_band(res: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    for m in MODELS:
        band = res[m].arr_band()
        ax.fill_between(band.month, band.p10 / 1e6, band.p90 / 1e6, color=COLORS[m], alpha=0.15, lw=0)
        ax.plot(band.month, band.p50 / 1e6, color=COLORS[m], lw=2, label=MODEL_LABELS[m])
    ax.set_xlabel("Monat")
    ax.set_ylabel("ARR (Mio. €)")
    ax.set_xlim(1, 48)
    ax.legend(loc="upper left")
    save(fig, "arr_verlauf_basis.png")


def fig_scenario_index(table: pd.DataFrame) -> None:
    pivot = table.pivot(index="szenario", columns="modell", values="revenue_last12").loc[list(SCENARIOS)]
    idx = pivot.div(pivot["seat"], axis=0) * 100
    x = np.arange(len(idx))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    for i, m in enumerate(MODELS):
        bars = ax.bar(x + (i - 1) * w, idx[m], w - 0.03, color=COLORS[m], label=MODEL_LABELS[m])
        if m != "seat":
            ax.bar_label(bars, fmt="%.0f", fontsize=7, color=INK, padding=2)
    ax.axhline(100, color=MUTED, lw=0.8)
    ax.set_xticks(x, [SHORT[k] for k in idx.index], fontsize=8)
    ax.set_ylabel("Umsatz letzte 12 M.\n(Index, Seat = 100)")
    ax.set_ylim(0, idx.values.max() * 1.15)
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    save(fig, "szenarien_umsatzindex.png")


def fig_planbarkeit(table: pd.DataFrame) -> None:
    pivot = table.pivot(index="szenario", columns="modell", values="forecast_error").loc[list(SCENARIOS)]
    x = np.arange(len(pivot))
    w = 0.26
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for i, m in enumerate(MODELS):
        bars = ax.bar(x + (i - 1) * w, pivot[m], w - 0.03, color=COLORS[m], label=MODEL_LABELS[m])
        ax.bar_label(bars, fmt="%.1f", fontsize=7, color=INK, padding=2)
    ax.set_xticks(x, [SHORT[k] for k in pivot.index], fontsize=8)
    ax.set_ylabel("Forecast-Fehler 3 M. (%)")
    ax.set_ylim(0, pivot.values.max() * 1.18)
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    save(fig, "szenarien_forecastfehler.png")


def fig_tornado() -> pd.DataFrame:
    print("Sensitivitätsanalyse …")
    ref, df = tornado(build("base"), model="usage", swing=0.5, n_runs=150, seed=SEED)
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    y = np.arange(len(df))
    ax.barh(y, df.low - ref, left=ref, color="#9aa5b1", height=0.6, label="Effekt −50 %")
    ax.barh(y, df.high - ref, left=ref, color=COLORS["usage"], height=0.6, label="Effekt +50 %")
    ax.axvline(ref, color=INK, lw=0.8, ls="--")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, df.parameter)
    ax.set_xlabel("Umsatzvorteil nutzungsbasiert ggü. Seat (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "sensitivitaet_tornado.png")
    df.insert(0, "referenz", ref)
    return df


def fig_hybrid_commit() -> pd.DataFrame:
    print("Hybrid-Grundgebühr …")
    rows = []
    for share in np.linspace(0.0, 1.0, 6):
        cfg = build("volatile")
        cfg.hybrid_commit_share = float(share)
        res = run_monte_carlo(cfg, models=("seat", "hybrid"), n_runs=60, seed=SEED)
        k = res["hybrid"].kpis
        rows.append({
            "commit_share": share,
            "forecast_error": k["forecast_error"].median(),
            "revenue_index": k["revenue_last12"].median() / res["seat"].kpis["revenue_last12"].median() * 100,
            "seat_forecast_error": res["seat"].kpis["forecast_error"].median(),
        })
    df = pd.DataFrame(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
    a1.plot(df.commit_share * 100, df.forecast_error, color=COLORS["hybrid"], lw=2, marker="o", ms=4)
    a1.axhline(df.seat_forecast_error.mean(), color=COLORS["seat"], lw=1.2, ls="--")
    a1.text(2, df.seat_forecast_error.mean() + 0.6, "Seat", color=INK, fontsize=8)
    a1.set_xlabel("Inklusivvolumen (% des erw. Verbrauchs)")
    a1.set_ylabel("Forecast-Fehler 3 M. (%)")
    a1.set_ylim(0, None)
    a2.plot(df.commit_share * 100, df.revenue_index, color=COLORS["hybrid"], lw=2, marker="o", ms=4)
    a2.axhline(100, color=COLORS["seat"], lw=1.2, ls="--")
    a2.set_xlabel("Inklusivvolumen (% des erw. Verbrauchs)")
    a2.set_ylabel("Umsatz (Index, Seat = 100)")
    fig.tight_layout()
    save(fig, "hybrid_grundgebuehr.png")
    return df


def main() -> None:
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    results = scenario_results()
    table = kpi_table(results)
    table.to_csv(OUT / "kpis_szenarien.csv", index=False, float_format="%.3f")
    fig_arr_band(results["base"])
    fig_scenario_index(table)
    fig_planbarkeit(table)
    fig_tornado().to_csv(OUT / "sensitivitaet.csv", index=False, float_format="%.3f")
    fig_hybrid_commit().to_csv(OUT / "hybrid_grundgebuehr.csv", index=False, float_format="%.3f")
    print("fertig")


if __name__ == "__main__":
    main()
