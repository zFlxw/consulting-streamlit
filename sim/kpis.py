"""Kennzahlen zu Wachstum, Effizienz und Planbarkeit eines Simulationslaufs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .runner import RunResult

KPI_LABELS = {
    "arr_end": ("ARR am Ende", "EUR"),
    "revenue_last12": ("Umsatz letzte 12 Monate", "EUR"),
    "customers_end": ("Kunden am Ende", ""),
    "new_customers": ("Neukunden gesamt", ""),
    "win_rate": ("Win Rate", "%"),
    "sales_cycle": ("Ø Sales Cycle", "Monate"),
    "initial_mrr": ("Ø Start-MRR je Neukunde", "EUR"),
    "cac": ("Customer Acquisition Cost", "EUR"),
    "cac_payback": ("CAC Payback", "Monate"),
    "ltv36_cac": ("LTV(36 M.)/CAC", "x"),
    "nrr": ("Net Revenue Retention", "%"),
    "grr": ("Gross Revenue Retention", "%"),
    "sales_fte": ("Ø Vertriebskapazität", "FTE"),
    "volatility": ("Monatl. Schwankung Bestandsumsatz", "%"),
    "forecast_error": ("Forecast-Fehler (3 M.)", "%"),
    "arr_spread_pct": ("ARR-Streuung (P90-P10)/P50", "%"),
}


def _alive_mask(run: RunResult, t: int) -> np.ndarray:
    return (run.signed <= t) & ((run.churned < 0) | (run.churned > t))


def retention(run: RunResult, end: int) -> tuple[float, float]:
    """NRR und GRR über 12 Monate, geglättet über 3-Monats-Durchschnitte."""
    start = end - 12
    cohort = (run.signed <= start - 2) & ((run.churned < 0) | (run.churned > start))
    if not cohort.any():
        return np.nan, np.nan
    r0 = run.revenue[cohort, start - 2 : start + 1].mean(axis=1)
    r1 = run.revenue[cohort, end - 2 : end + 1].mean(axis=1)
    base = r0.sum()
    return r1.sum() / base * 100, np.minimum(r0, r1).sum() / base * 100


def volatility(run: RunResult) -> float:
    """Standardabweichung der monatlichen Veränderung des Bestandsumsatzes in %."""
    changes = []
    for t in range(12, run.config.months):
        c = (run.signed <= t - 1) & _alive_mask(run, t)
        prev = run.revenue[c, t - 1].sum()
        if prev > 0:
            changes.append(np.log(run.revenue[c, t].sum() / prev))
    return float(np.std(changes) * 100) if changes else np.nan


def forecast_error(run: RunResult) -> float:
    """Mittlerer absoluter Fehler einer trendbereinigten Run-Rate-Prognose des Bestandsumsatzes.

    Prognose für t+h: aktueller Umsatz x (Wachstum der letzten 3 Monate)^(h/3).
    """
    h = run.config.forecast_horizon
    errors = []
    for t in range(12, run.config.months - h):
        c = (run.signed <= t - 3) & _alive_mask(run, t)
        now, before = run.revenue[c, t].sum(), run.revenue[c, t - 3].sum()
        actual = run.revenue[c, t + h].sum()
        if before > 0 and actual > 0:
            forecast = now * (now / before) ** (h / 3)
            errors.append(abs(actual - forecast) / actual)
    return float(np.mean(errors) * 100) if errors else np.nan


def unit_economics(run: RunResult, cac: float) -> tuple[float, float]:
    """CAC Payback und LTV/CAC anhand der Neukunden-Kohorte des ersten Jahres (36 Monate)."""
    cfg = run.config
    horizon = 36
    cohort = np.flatnonzero(run.signed < 12)
    if cohort.size == 0 or cfg.months < 12 + horizon or not np.isfinite(cac):
        return np.nan, np.nan
    by_age = np.zeros((cohort.size, horizon))
    for j, i in enumerate(cohort):
        s = run.signed[i]
        by_age[j] = run.revenue[i, s : s + horizon]
    cum_gp = np.cumsum(by_age.mean(axis=0) * cfg.gross_margin)
    reached = np.flatnonzero(cum_gp >= cac)
    payback = float(reached[0] + 1) if reached.size else np.nan
    return payback, float(cum_gp[-1] / cac)


def compute_kpis(run: RunResult) -> dict[str, float]:
    cfg, f = run.config, run.funnel
    last = cfg.months - 1
    new = len(run.signed)
    sales_cost = f.marketing_cost + f.sales_hours * cfg.cost_per_sales_hour
    cac = sales_cost / new if new else np.nan
    nrr, grr = retention(run, last)
    payback, ltv_cac = unit_economics(run, cac)
    first_month = run.revenue[np.arange(new), run.signed] if new else np.array([np.nan])
    return {
        "arr_end": run.revenue[:, last].sum() * 12,
        "revenue_last12": run.revenue[:, -12:].sum(),
        "customers_end": int(_alive_mask(run, last).sum()),
        "new_customers": new,
        "win_rate": f.won / max(1, f.won + f.lost) * 100,
        "sales_cycle": float(np.mean(f.won_cycle_months)) if f.won_cycle_months else np.nan,
        "initial_mrr": float(np.mean(first_month)),
        "cac": cac,
        "cac_payback": payback,
        "ltv36_cac": ltv_cac,
        "nrr": nrr,
        "grr": grr,
        "sales_fte": (f.sales_hours + run.am_hours) / (cfg.months * cfg.hours_per_fte_month),
        "volatility": volatility(run),
        "forecast_error": forecast_error(run),
    }
