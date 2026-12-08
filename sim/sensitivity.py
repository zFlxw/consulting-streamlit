"""Sensitivitätsanalyse: Welche Annahmen treiben den Vorteil eines Modells gegenüber Seat?"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .config import SimulationConfig
from .runner import run_monte_carlo


def _scale_tuple(values: tuple[float, ...], factor: float) -> tuple[float, ...]:
    # Nur die Abweichung vom Seat-Modell (1.0) wird skaliert, damit 1.0 neutral bleibt
    return tuple(1.0 + (v - 1.0) * factor for v in values)


def _effect_setter(model: str, attr: str) -> Callable[[SimulationConfig, float], None]:
    def apply(cfg: SimulationConfig, factor: float) -> None:
        eff = cfg.effects[model]
        value = getattr(eff, attr)
        if isinstance(value, tuple):
            setattr(eff, attr, _scale_tuple(value, factor))
        else:
            setattr(eff, attr, 1.0 + (value - 1.0) * factor)
    return apply


def _global_setter(attr: str) -> Callable[[SimulationConfig, float], None]:
    def apply(cfg: SimulationConfig, factor: float) -> None:
        setattr(cfg, attr, getattr(cfg, attr) * factor)
    return apply


# Die Preisparität ist bewusst nicht enthalten: Der Umsatz ist linear im Preis, ihr Einfluss
# wäre trivial proportional und würde alle Prozesseffekte überdecken.
def parameters(model: str) -> dict[str, Callable[[SimulationConfig, float], None]]:
    return {
        "Conversion-Effekt": _effect_setter(model, "conversion"),
        "Win-Rate-Effekt": _effect_setter(model, "win_rate"),
        "Sales-Cycle-Effekt": _effect_setter(model, "cycle"),
        "Einstiegsgröße (Land)": _effect_setter(model, "entry_scale"),
        "Adoptionsgeschwindigkeit": _effect_setter(model, "adoption_speed"),
        "Churn-Aufschlag": _effect_setter(model, "churn"),
        "Rollout-Rate (alle Modelle)": _global_setter("adoption_rate"),
        "Upsell-Wahrscheinlichkeit Seat": _global_setter("upsell_probability"),
    }


def _advantage(cfg: SimulationConfig, model: str, n_runs: int, seed: int) -> float:
    res = run_monte_carlo(cfg, models=("seat", model), n_runs=n_runs, seed=seed)
    seat = np.median(res["seat"].kpis["revenue_last12"])
    other = np.median(res[model].kpis["revenue_last12"])
    return (other / seat - 1) * 100


def tornado(
    base: SimulationConfig, model: str = "usage", swing: float = 0.5, n_runs: int = 40, seed: int = 7
) -> tuple[float, pd.DataFrame]:
    """Umsatzvorteil (letzte 12 Monate) von `model` ggü. Seat, wenn jeder Parameter
    bzw. seine Abweichung vom Seat-Modell um ±swing variiert wird."""
    reference = _advantage(base, model, n_runs, seed)
    rows = []
    for name, apply in parameters(model).items():
        values = []
        for factor in (1 - swing, 1 + swing):
            cfg = base.copy()
            apply(cfg, factor)
            values.append(_advantage(cfg, model, n_runs, seed))
        rows.append({"parameter": name, "low": values[0], "high": values[1]})
    df = pd.DataFrame(rows)
    df["range"] = (df["high"] - df["low"]).abs()
    return reference, df.sort_values("range", ascending=True).reset_index(drop=True)
