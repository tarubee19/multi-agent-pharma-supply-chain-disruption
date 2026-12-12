"""Minimal benchmark interfaces (spec §2)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class BaseForecaster(ABC):
    name: str
    horizons = (7, 14, 30, 60)

    @abstractmethod
    def fit(self, **kw):
        ...

    @abstractmethod
    def predict_proba(self, rows) -> dict:
        """rows: feature table (or sequence index) -> {horizon: probability array, same row order}."""


@dataclass
class Alert:
    """One alert raised on decision day `day`. Scores are ranking scores, NOT probabilities."""
    scenario_id: str
    day: int
    suppliers: dict                                    # node -> score
    edges: dict                                        # (source, buyer) -> score
    status: str = "warning"                            # warning | confirmed
    evidence: list = field(default_factory=list)       # [(evidence_id, observation_day)]


class BaseEventDetector(ABC):
    name: str

    def fit(self, **kw):
        return self

    @abstractmethod
    def detect_and_localize(self, scenario_id: str) -> list:
        """-> [Alert], each using only information available on its day."""


class BaseRecoveryPolicy(ABC):
    name: str

    @abstractmethod
    def act(self, obs_asof: dict):
        """obs_asof: observable state at the decision day -> lever schedule dict(shares (L, W), m (P, W)) or None."""
