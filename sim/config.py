"""Parameter der Simulation.

Alle Standardwerte sind Annahmen, die in der Dokumentation (Anhang, Parametertabelle)
mit Quellen bzw. Begründung hinterlegt sind. Sie bilden einen fiktiven, typischen
B2B-SaaS-Anbieter ab und sind über die Oberfläche frei veränderbar.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

SEGMENTS = ("SMB", "MM", "ENT")
SEGMENT_LABELS = {"SMB": "Small Business", "MM": "Mid-Market", "ENT": "Enterprise"}

MODELS = ("seat", "usage", "hybrid")
MODEL_LABELS = {"seat": "Seat-basiert", "usage": "Nutzungsbasiert", "hybrid": "Hybrid"}


@dataclass
class SegmentParams:
    """Funnel-, Kunden- und Kostenparameter je Kundensegment (bezogen auf das Seat-Modell)."""

    leads_per_month: float
    lead_to_opp: float  # Conversion Lead -> Opportunity
    win_rate: float  # Anteil gewonnener Opportunities
    cycle_months: float  # Ø Sales-Cycle in Monaten
    team_median: float  # Median der adressierbaren Nutzer je Kunde
    team_growth: float  # Ø monatliches Wachstum der Kundenorganisation
    team_growth_sd: float
    initial_coverage: float  # Anteil der Nutzer, die beim Abschluss ausgerollt werden
    annual_churn: float  # Basis-Kündigungsrate pro Jahr
    cost_per_lead: float  # Marketingkosten je Lead in EUR
    sales_hours_per_opp: float  # Vertriebsaufwand je Opportunity in Stunden
    am_hours_per_event: float  # Account-Management-Aufwand je Upsell-/Renewal-Gespräch


@dataclass
class ModelEffects:
    """Wirkung eines Preismodells auf den Vertriebsprozess.

    Faktoren sind Multiplikatoren relativ zum Seat-Modell (1.0 = kein Unterschied),
    Tupel gelten je Segment in der Reihenfolge SMB, MM, ENT.
    """

    conversion: tuple[float, float, float] = (1.0, 1.0, 1.0)
    win_rate: tuple[float, float, float] = (1.0, 1.0, 1.0)
    cycle: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sales_effort: tuple[float, float, float] = (1.0, 1.0, 1.0)
    entry_scale: float = 1.0  # Größe des Einstiegs (Land) relativ zum Seat-Deal
    adoption_speed: float = 1.0  # Geschwindigkeit des Rollouts im Kunden
    churn: float = 1.0  # Multiplikator auf die Kündigungsrate


def default_segments() -> dict[str, SegmentParams]:
    return {
        "SMB": SegmentParams(
            leads_per_month=400, lead_to_opp=0.06, win_rate=0.25, cycle_months=1.0,
            team_median=12, team_growth=0.015, team_growth_sd=0.015, initial_coverage=0.8,
            annual_churn=0.25, cost_per_lead=80, sales_hours_per_opp=6, am_hours_per_event=1.5,
        ),
        "MM": SegmentParams(
            leads_per_month=120, lead_to_opp=0.10, win_rate=0.22, cycle_months=3.0,
            team_median=80, team_growth=0.010, team_growth_sd=0.010, initial_coverage=0.6,
            annual_churn=0.12, cost_per_lead=250, sales_hours_per_opp=25, am_hours_per_event=6,
        ),
        "ENT": SegmentParams(
            leads_per_month=25, lead_to_opp=0.15, win_rate=0.18, cycle_months=7.0,
            team_median=600, team_growth=0.005, team_growth_sd=0.005, initial_coverage=0.4,
            annual_churn=0.06, cost_per_lead=800, sales_hours_per_opp=80, am_hours_per_event=20,
        ),
    }


def default_effects() -> dict[str, ModelEffects]:
    return {
        "seat": ModelEffects(),
        "usage": ModelEffects(
            conversion=(1.40, 1.25, 1.05),
            win_rate=(1.25, 1.15, 0.95),
            cycle=(0.50, 0.65, 0.90),
            sales_effort=(0.40, 0.70, 0.95),
            entry_scale=0.5,
            adoption_speed=1.5,
            churn=1.3,
        ),
        "hybrid": ModelEffects(
            conversion=(1.20, 1.15, 1.05),
            win_rate=(1.15, 1.10, 1.05),
            cycle=(0.70, 0.80, 0.90),
            sales_effort=(0.70, 0.85, 0.95),
            entry_scale=0.75,
            adoption_speed=1.25,
            churn=1.0,
        ),
    }


@dataclass
class SimulationConfig:
    months: int = 48
    segments: dict[str, SegmentParams] = field(default_factory=default_segments)
    effects: dict[str, ModelEffects] = field(default_factory=default_effects)

    # Preisgestaltung
    price_per_seat: float = 40.0  # EUR je Nutzer und Monat
    units_per_user: float = 1000.0  # Verbrauchseinheiten je aktivem Nutzer und Monat
    price_parity: float = 1.0  # Usage-Preis so, dass 1 Nutzer-Äquivalent = parity x Seat-Preis
    hybrid_commit_share: float = 0.8  # Inklusivvolumen in % des erwarteten Verbrauchs
    hybrid_commit_discount: float = 0.15  # Rabatt auf das fest zugesagte Inklusivvolumen

    # Kundenverhalten
    usage_volatility: float = 0.15  # Sigma der monatlichen Nutzungsschwankung (lognormal)
    seasonality: float = 0.0  # Amplitude eines saisonalen Nutzungsmusters
    adoption_rate: float = 0.04  # monatliche Schließung der Lücke zur Vollausrollung
    upsell_probability: float = 0.5  # Wahrscheinlichkeit eines Seat-Upsells je Quartal
    ai_seat_decline: float = 0.0  # jährlicher Rückgang benötigter Seats durch KI-Automatisierung
    churn_utilization_sensitivity: float = 1.0  # Churn-Aufschlag bei ungenutzten Lizenzen

    # Wirtschaftlichkeit
    gross_margin: float = 0.78
    cost_per_sales_hour: float = 90.0
    hours_per_fte_month: float = 140.0
    forecast_horizon: int = 3

    @property
    def price_per_unit(self) -> float:
        return self.price_per_seat * self.price_parity / self.units_per_user

    def copy(self) -> SimulationConfig:
        return copy.deepcopy(self)


def config_to_dict(cfg: SimulationConfig) -> dict:
    return asdict(cfg)


def config_from_dict(data: dict) -> SimulationConfig:
    data = copy.deepcopy(data)
    data["segments"] = {k: SegmentParams(**v) for k, v in data["segments"].items()}
    data["effects"] = {
        k: ModelEffects(**{f: tuple(x) if isinstance(x, list) else x for f, x in v.items()})
        for k, v in data["effects"].items()
    }
    return SimulationConfig(**data)
