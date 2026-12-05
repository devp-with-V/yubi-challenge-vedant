"""Online alpha adjustment for monitored distribution shift."""

import numpy as np

from yubi_p2.conformal.split import SplitConformal


class AdaptiveConformal:
    """Rolling error-feedback wrapper; not a replacement for exchangeability."""

    def __init__(self, base: SplitConformal, target_coverage: float, learning_rate: float = 0.02) -> None:
        self.base, self.target, self.learning_rate = base, target_coverage, learning_rate
        self.alpha = 1.0 - target_coverage

    def predict(self, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.base.predict(point, 1.0 - self.alpha)

    def update(self, y_true: float, lower: float, upper: float) -> float:
        """Update miss-rate target and return next alpha clipped to valid bounds."""
        missed = float(not lower <= y_true <= upper)
        self.alpha = float(np.clip(self.alpha - self.learning_rate * (self.target - (1.0 - missed)), 0.001, 0.999))
        return self.alpha
