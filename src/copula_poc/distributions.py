"""Marginal distributions used in the numerical examples of Section 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pareto:
    """Pareto(shape, scale): F(y) = 1 - (scale / y)^shape for y >= scale, else 0."""

    shape: float
    scale: float

    def cdf(self, y):
        y = np.asarray(y, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = 1.0 - (self.scale / y) ** self.shape
        return np.where(y >= self.scale, val, 0.0)

    def pdf(self, y):
        y = np.asarray(y, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = self.shape * self.scale**self.shape / y ** (self.shape + 1)
        return np.where(y >= self.scale, val, 0.0)

    def mean(self) -> float:
        return np.inf if self.shape <= 1 else self.shape * self.scale / (self.shape - 1)

    def __str__(self) -> str:  # used in figure annotations
        return f"Pareto(shape={self.shape:g}, scale={self.scale:g})"
