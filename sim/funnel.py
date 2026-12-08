"""Neukundengewinnung: Leads -> Opportunities -> Abschluss (Won/Lost)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import SEGMENTS, SimulationConfig


@dataclass
class FunnelStats:
    leads: int = 0
    opportunities: int = 0
    won: int = 0
    lost: int = 0
    won_cycle_months: list[int] = field(default_factory=list)
    marketing_cost: float = 0.0
    sales_hours: float = 0.0


class Pipeline:
    """Verwaltet offene Opportunities und liefert je Monat die gewonnenen Deals."""

    def __init__(self, config: SimulationConfig, model: str, rng: np.random.Generator):
        self.config = config
        self.effects = config.effects[model]
        self.rng = rng
        horizon = config.months
        # wins[t][s] = Anzahl der im Monat t gewonnenen Deals im Segment s
        self.wins = np.zeros((horizon, len(SEGMENTS)), dtype=int)
        self.stats = FunnelStats()

    def generate(self, t: int) -> None:
        """Erzeugt die Opportunities des Monats t und plant deren Abschlusszeitpunkt."""
        cfg, eff, rng = self.config, self.effects, self.rng
        for s, name in enumerate(SEGMENTS):
            seg = cfg.segments[name]
            leads = rng.poisson(seg.leads_per_month)
            conv = min(1.0, seg.lead_to_opp * eff.conversion[s])
            n_opp = rng.binomial(leads, conv)
            self.stats.leads += leads
            self.stats.opportunities += n_opp
            self.stats.marketing_cost += leads * seg.cost_per_lead
            self.stats.sales_hours += n_opp * seg.sales_hours_per_opp * eff.sales_effort[s]
            if n_opp == 0:
                continue
            # Sales Cycle: Gamma-verteilt (Form 2), damit lange Ausreißer möglich sind
            mean_cycle = seg.cycle_months * eff.cycle[s]
            cycles = np.rint(rng.gamma(2.0, mean_cycle / 2.0, size=n_opp)).astype(int)
            won = rng.random(n_opp) < min(1.0, seg.win_rate * eff.win_rate[s])
            self.stats.won += int(won.sum())
            self.stats.lost += int((~won).sum())
            for c in cycles[won]:
                close = t + c
                if close < cfg.months:
                    self.wins[close, s] += 1
                    self.stats.won_cycle_months.append(int(c))

    def closed_won(self, t: int) -> np.ndarray:
        return self.wins[t]
