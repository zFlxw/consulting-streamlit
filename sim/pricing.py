"""Preismodelle (Strategy Pattern).

Jedes Preismodell bestimmt, wie aus Nutzung und Vertragszustand Umsatz wird und
wie Upsell, Renewal und Kündigung ablaufen. Neue Modelle (z. B. Outcome-Based
Pricing) lassen sich durch eine weitere Unterklasse ergänzen.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .accounts import AccountBook
from .config import SEGMENTS, SimulationConfig


class PricingModel(ABC):
    key: str

    def __init__(self, config: SimulationConfig, rng: np.random.Generator):
        self.config = config
        self.effects = config.effects[self.key]
        self.rng = rng
        self.am_hours = 0.0
        self.am_hours_by_segment = np.array(
            [config.segments[s].am_hours_per_event for s in SEGMENTS]
        )
        self.annual_churn = np.array([config.segments[s].annual_churn for s in SEGMENTS])

    def on_signing(self, book: AccountBook, idx: np.ndarray, t: int) -> None:
        """Vertragsbeginn: Initialen Vertragszustand festlegen."""

    @abstractmethod
    def step(self, book: AccountBook, idx: np.ndarray, t: int) -> np.ndarray:
        """Berechnet den Monatsumsatz der aktiven Kunden idx im Monat t."""

    # Gemeinsame Bausteine -------------------------------------------------

    def _check_ins(self, book: AccountBook, idx: np.ndarray, t: int, exclude: np.ndarray) -> np.ndarray:
        """Quartalsweise Account-Gespräche (QBR); gibt die Maske der geführten Gespräche zurück."""
        age = t - book.signed[idx]
        due = (age > 0) & (age % 3 == 0) & ~exclude
        talks = due & (self.rng.random(idx.size) < self.config.upsell_probability)
        self.am_hours += self.am_hours_by_segment[book.segment[idx[talks]]].sum()
        return talks

    def _renewals(self, book: AccountBook, idx: np.ndarray, t: int) -> np.ndarray:
        age = t - book.signed[idx]
        return (age > 0) & (age % 12 == 0)

    def _churn(self, book: AccountBook, idx: np.ndarray, t: int, prob: np.ndarray) -> np.ndarray:
        churn = self.rng.random(idx.size) < np.clip(prob, 0.0, 1.0)
        book.alive[idx[churn]] = False
        book.churned[idx[churn]] = t
        return churn


class SeatPricing(PricingModel):
    """Preis je lizenziertem Nutzer; Lizenzmenge ändert sich nur durch Vertriebsaktivität."""

    key = "seat"

    def on_signing(self, book, idx, t):
        book.seats[idx] = np.ceil(book.needed_seats(idx, t))

    def step(self, book, idx, t):
        need = np.ceil(book.needed_seats(idx, t))
        renew = self._renewals(book, idx, t)

        # Upsell nur, wenn ein Gespräch stattfindet und Mehrbedarf besteht
        talks = self._check_ins(book, idx, t, exclude=renew)
        up = idx[talks]
        book.seats[up] = np.maximum(book.seats[up], need[talks])

        # Renewal: Kündigungsrisiko steigt mit ungenutzten Lizenzen (Shelfware)
        if renew.any():
            r_idx = idx[renew]
            self.am_hours += self.am_hours_by_segment[book.segment[r_idx]].sum()
            util = np.minimum(1.0, need[renew] / book.seats[r_idx])
            prob = (self.annual_churn[book.segment[r_idx]] * self.effects.churn
                    * (1 + self.config.churn_utilization_sensitivity * (1 - util)))
            churned = self._churn(book, r_idx, t, prob)
            stay = r_idx[~churned]
            book.seats[stay] = need[renew][~churned]  # Re-Sizing auf tatsächlichen Bedarf

        rev = book.seats[idx] * self.config.price_per_seat
        return np.where(book.alive[idx], rev, 0.0)


class UsagePricing(PricingModel):
    """Preis je Verbrauchseinheit; Umsatz folgt unmittelbar der Nutzung, Kündigung jederzeit."""

    key = "usage"

    def step(self, book, idx, t):
        self._check_ins(book, idx, t, exclude=np.zeros(idx.size, dtype=bool))
        annual = self.annual_churn[book.segment[idx]] * self.effects.churn
        monthly = 1.0 - (1.0 - np.minimum(annual, 0.99)) ** (1 / 12)
        churned = self._churn(book, idx, t, monthly)
        rev = book.units(idx, t) * self.config.price_per_unit
        return np.where(churned, 0.0, rev)


class HybridPricing(PricingModel):
    """Rabattierte Grundgebühr für ein fest zugesagtes Inklusivvolumen plus Mehrverbrauch zum Listenpreis."""

    key = "hybrid"

    def _base_fee(self, included: np.ndarray) -> np.ndarray:
        return included * (1 - self.config.hybrid_commit_discount)

    def on_signing(self, book, idx, t):
        expected = book.expected_units(idx, t) * self.config.price_per_unit
        book.included[idx] = self.config.hybrid_commit_share * expected
        book.usage_avg[idx] = expected

    def step(self, book, idx, t):
        cfg = self.config
        usage_value = book.units(idx, t) * cfg.price_per_unit
        book.usage_avg[idx] = 0.75 * book.usage_avg[idx] + 0.25 * usage_value
        renew = self._renewals(book, idx, t)
        self._check_ins(book, idx, t, exclude=renew)

        if renew.any():
            r_idx = idx[renew]
            self.am_hours += self.am_hours_by_segment[book.segment[r_idx]].sum()
            # Ungenutztes Inklusivvolumen wirkt wie Shelfware im Seat-Modell
            committed = np.maximum(book.included[r_idx], 1e-9)
            util = np.minimum(1.0, book.usage_avg[r_idx] / committed)
            prob = (self.annual_churn[book.segment[r_idx]] * self.effects.churn
                    * (1 + cfg.churn_utilization_sensitivity * (1 - util)))
            churned = self._churn(book, r_idx, t, prob)
            stay = r_idx[~churned]
            book.included[stay] = cfg.hybrid_commit_share * book.usage_avg[stay]

        included = book.included[idx]
        rev = self._base_fee(included) + np.maximum(0.0, usage_value - included)
        return np.where(book.alive[idx], rev, 0.0)


PRICING_MODELS: dict[str, type[PricingModel]] = {
    cls.key: cls for cls in (SeatPricing, UsagePricing, HybridPricing)
}
