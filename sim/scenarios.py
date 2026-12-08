"""Vordefinierte Szenarien für die Analyse (Kapitel 5 der Dokumentation)."""

from __future__ import annotations

from typing import Callable

from .config import SimulationConfig


def _base(cfg: SimulationConfig) -> SimulationConfig:
    return cfg


def _smb_focus(cfg: SimulationConfig) -> SimulationConfig:
    cfg.segments["SMB"].leads_per_month = 700
    cfg.segments["MM"].leads_per_month = 60
    cfg.segments["ENT"].leads_per_month = 0
    return cfg


def _enterprise_focus(cfg: SimulationConfig) -> SimulationConfig:
    cfg.segments["SMB"].leads_per_month = 0
    cfg.segments["MM"].leads_per_month = 40
    cfg.segments["ENT"].leads_per_month = 60
    return cfg


def _high_volatility(cfg: SimulationConfig) -> SimulationConfig:
    cfg.usage_volatility = 0.35
    cfg.seasonality = 0.20
    return cfg


def _ai_disruption(cfg: SimulationConfig) -> SimulationConfig:
    cfg.ai_seat_decline = 0.15
    return cfg


SCENARIOS: dict[str, tuple[str, Callable[[SimulationConfig], SimulationConfig]]] = {
    "base": ("S1 Basisszenario (gemischter Kundenmix)", _base),
    "smb": ("S2 SMB-Fokus", _smb_focus),
    "enterprise": ("S3 Enterprise-Fokus", _enterprise_focus),
    "volatile": ("S4 Hohe Nutzungsvolatilität + Saisonalität", _high_volatility),
    "ai": ("S5 KI-Disruption (-15 % Seats p. a.)", _ai_disruption),
}


def build(key: str) -> SimulationConfig:
    return SCENARIOS[key][1](SimulationConfig())
