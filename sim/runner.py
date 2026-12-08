"""Steuerung der Simulation: ein Lauf je Preismodell und Monte-Carlo-Wiederholungen."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .accounts import AccountBook
from .config import MODELS, SimulationConfig
from .funnel import FunnelStats, Pipeline
from .kpis import compute_kpis
from .pricing import PRICING_MODELS


@dataclass
class RunResult:
    config: SimulationConfig
    model: str
    revenue: np.ndarray  # Kunden x Monate (MRR in EUR)
    segment: np.ndarray
    signed: np.ndarray
    churned: np.ndarray
    funnel: FunnelStats
    am_hours: float

    @property
    def mrr(self) -> np.ndarray:
        return self.revenue.sum(axis=0)

    @property
    def customers(self) -> np.ndarray:
        months = np.arange(self.config.months)
        active = (self.signed[:, None] <= months) & (
            (self.churned[:, None] < 0) | (self.churned[:, None] > months)
        )
        return active.sum(axis=0)


def run_single(config: SimulationConfig, model: str, seed: int) -> RunResult:
    # Getrennte Zufallsströme: Funnel, Kundeneigenschaften, Nutzungsschwankung und
    # Vertriebsentscheidungen beeinflussen sich nicht gegenseitig (Common Random Numbers)
    funnel_rng, account_rng, usage_rng, pricing_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    )
    pipeline = Pipeline(config, model, funnel_rng)
    book = AccountBook(config, model, account_rng, usage_rng)
    pricing = PRICING_MODELS[model](config, pricing_rng)

    for t in range(config.months):
        pipeline.generate(t)
        new = book.add(pipeline.closed_won(t), t)
        pricing.on_signing(book, new, t)
        idx = np.flatnonzero(book.alive[: book.n])
        if idx.size:
            book.revenue[idx, t] = pricing.step(book, idx, t)

    n = book.n
    return RunResult(
        config=config, model=model, revenue=book.revenue[:n].copy(),
        segment=book.segment[:n].copy(), signed=book.signed[:n].copy(),
        churned=book.churned[:n].copy(), funnel=pipeline.stats, am_hours=pricing.am_hours,
    )


@dataclass
class MonteCarloResult:
    model: str
    arr: np.ndarray  # Läufe x Monate
    customers: np.ndarray  # Läufe x Monate
    kpis: pd.DataFrame  # eine Zeile je Lauf

    def arr_band(self) -> pd.DataFrame:
        q = np.percentile(self.arr, [10, 50, 90], axis=0)
        return pd.DataFrame({"month": np.arange(1, self.arr.shape[1] + 1),
                             "p10": q[0], "p50": q[1], "p90": q[2]})

    def summary(self) -> pd.DataFrame:
        k = self.kpis
        out = pd.DataFrame({"median": k.median(), "p10": k.quantile(0.1), "p90": k.quantile(0.9)})
        end = self.arr[:, -1]
        p10, p50, p90 = np.percentile(end, [10, 50, 90])
        out.loc["arr_spread_pct"] = [(p90 - p10) / p50 * 100, np.nan, np.nan]
        return out


def run_monte_carlo(
    config: SimulationConfig,
    models: tuple[str, ...] = MODELS,
    n_runs: int = 100,
    seed: int = 42,
) -> dict[str, MonteCarloResult]:
    results = {}
    for model in models:
        arr, cust, rows = [], [], []
        for r in range(n_runs):
            # Gleiche Seeds je Modell (Common Random Numbers) für einen faireren Vergleich
            run = run_single(config, model, seed + r)
            arr.append(run.mrr * 12)
            cust.append(run.customers)
            rows.append(compute_kpis(run))
        results[model] = MonteCarloResult(model, np.array(arr), np.array(cust), pd.DataFrame(rows))
    return results
