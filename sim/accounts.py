"""Kunden-Agenten: Organisationsgröße, Rollout (Adoption), Seat-Bedarf und Verbrauch."""

from __future__ import annotations

import numpy as np

from .config import SEGMENTS, SimulationConfig


class AccountBook:
    """Spaltenorientierte Ablage aller Kunden (ein Index = ein Kunde)."""

    def __init__(
        self,
        config: SimulationConfig,
        model: str,
        rng: np.random.Generator,
        usage_rng: np.random.Generator | None = None,
    ):
        self.config = config
        self.effects = config.effects[model]
        self.rng = rng
        self.usage_rng = usage_rng or rng
        self.n = 0
        cap = 256
        self.segment = np.zeros(cap, dtype=int)
        self.signed = np.zeros(cap, dtype=int)
        self.churned = np.full(cap, -1, dtype=int)
        self.team0 = np.zeros(cap)
        self.growth = np.zeros(cap)
        self.adopt0 = np.zeros(cap)
        self.alive = np.zeros(cap, dtype=bool)
        # Vertragszustand, wird vom Preismodell gepflegt
        self.seats = np.zeros(cap)
        self.included = np.zeros(cap)  # Inklusivvolumen (Hybrid) zum Listenpreis bewertet
        self.usage_avg = np.zeros(cap)
        self.revenue = np.zeros((cap, config.months))

    def _grow(self, needed: int) -> None:
        cap = len(self.segment)
        if needed <= cap:
            return
        new_cap = max(needed, cap * 2)
        for name in ("segment", "signed", "churned", "team0", "growth", "adopt0",
                     "alive", "seats", "included", "usage_avg"):
            old = getattr(self, name)
            fill = -1 if name == "churned" else 0
            arr = np.full(new_cap, fill, dtype=old.dtype)
            arr[:cap] = old
            setattr(self, name, arr)
        rev = np.zeros((new_cap, self.config.months))
        rev[:cap] = self.revenue
        self.revenue = rev

    def add(self, counts: np.ndarray, t: int) -> np.ndarray:
        """Legt die im Monat t gewonnenen Kunden an und gibt ihre Indizes zurück."""
        total = int(counts.sum())
        if total == 0:
            return np.empty(0, dtype=int)
        self._grow(self.n + total)
        idx = np.arange(self.n, self.n + total)
        segs = np.repeat(np.arange(len(SEGMENTS)), counts)
        cfg, eff, rng = self.config, self.effects, self.rng
        for s, name in enumerate(SEGMENTS):
            sel = idx[segs == s]
            if sel.size == 0:
                continue
            seg = cfg.segments[name]
            self.team0[sel] = seg.team_median * rng.lognormal(0.0, 0.6, sel.size)
            self.growth[sel] = rng.normal(seg.team_growth, seg.team_growth_sd, sel.size)
            self.adopt0[sel] = min(1.0, seg.initial_coverage * eff.entry_scale)
        self.segment[idx] = segs
        self.signed[idx] = t
        self.alive[idx] = True
        self.n += total
        return idx

    def active_users(self, idx: np.ndarray, t: int) -> np.ndarray:
        """Nutzer, die das Produkt tatsächlich verwenden (Organisationsgröße x Adoption)."""
        age = t - self.signed[idx]
        team = self.team0[idx] * np.exp(self.growth[idx] * age)
        rate = self.config.adoption_rate * self.effects.adoption_speed
        adoption = 1.0 - (1.0 - self.adopt0[idx]) * np.exp(-rate * age)
        return team * adoption

    def needed_seats(self, idx: np.ndarray, t: int) -> np.ndarray:
        """Benötigte Lizenzen; KI-Automatisierung senkt den Bedarf an menschlichen Nutzern."""
        ai_factor = (1.0 - self.config.ai_seat_decline) ** (t / 12.0)
        return np.maximum(1.0, self.active_users(idx, t) * ai_factor)

    def expected_units(self, idx: np.ndarray, t: int) -> np.ndarray:
        """Erwarteter Verbrauch ohne Zufallsschwankung (die Arbeit fällt auch bei KI-Nutzung an)."""
        return self.active_users(idx, t) * self.config.units_per_user

    def units(self, idx: np.ndarray, t: int) -> np.ndarray:
        cfg = self.config
        sigma = cfg.usage_volatility
        noise = self.usage_rng.lognormal(-0.5 * sigma**2, sigma, idx.size) if sigma > 0 else 1.0
        season = 1.0 + cfg.seasonality * np.sin(2 * np.pi * t / 12.0)
        return self.expected_units(idx, t) * noise * season
