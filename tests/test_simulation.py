"""Validierung des Simulationsmodells über Extremwert- und Konsistenztests (vgl. Law 2015)."""

import numpy as np
import pytest

from sim.config import MODELS, ModelEffects, SimulationConfig
from sim.kpis import compute_kpis
from sim.runner import run_monte_carlo, run_single


def test_no_leads_means_no_revenue():
    cfg = SimulationConfig()
    for seg in cfg.segments.values():
        seg.leads_per_month = 0
    for model in MODELS:
        run = run_single(cfg, model, seed=1)
        assert run.mrr.sum() == 0


def test_same_seed_is_reproducible():
    cfg = SimulationConfig()
    a = run_single(cfg, "usage", seed=3).mrr
    b = run_single(cfg, "usage", seed=3).mrr
    np.testing.assert_array_equal(a, b)


def test_neutral_effects_make_usage_converge_to_seat():
    """Ohne Modelleffekte, ohne Schwankung und mit sofortigem Upsell muss Usage ~ Seat sein."""
    cfg = SimulationConfig(usage_volatility=0.0, upsell_probability=1.0)
    cfg.effects["usage"] = ModelEffects()
    for seg in cfg.segments.values():
        seg.annual_churn = 0.0
    res = run_monte_carlo(cfg, models=("seat", "usage"), n_runs=10)
    seat = res["seat"].kpis["revenue_last12"].median()
    usage = res["usage"].kpis["revenue_last12"].median()
    # Restabweichung nur durch ganzzahlige Lizenzen und quartalsweise Upsells (< 5 %)
    assert usage == pytest.approx(seat, rel=0.05)


def test_zero_churn_gives_full_gross_retention_for_seat():
    cfg = SimulationConfig()
    for seg in cfg.segments.values():
        seg.annual_churn = 0.0
    kpis = compute_kpis(run_single(cfg, "seat", seed=5))
    assert kpis["grr"] == pytest.approx(100.0, abs=0.5)


def test_volatility_increases_forecast_error_for_usage():
    low = SimulationConfig(usage_volatility=0.05)
    high = SimulationConfig(usage_volatility=0.40)
    err_low = run_monte_carlo(low, models=("usage",), n_runs=10)["usage"].kpis["forecast_error"].median()
    err_high = run_monte_carlo(high, models=("usage",), n_runs=10)["usage"].kpis["forecast_error"].median()
    assert err_high > err_low


def test_ai_decline_hits_seat_but_not_usage():
    base = run_monte_carlo(SimulationConfig(), n_runs=10)
    ai = run_monte_carlo(SimulationConfig(ai_seat_decline=0.15), n_runs=10)
    assert ai["seat"].kpis["revenue_last12"].median() < base["seat"].kpis["revenue_last12"].median()
    np.testing.assert_allclose(ai["usage"].arr, base["usage"].arr)


def test_revenue_is_never_negative():
    cfg = SimulationConfig(usage_volatility=0.5)
    run = run_single(cfg, "hybrid", seed=11)
    assert (run.revenue >= 0).all()
