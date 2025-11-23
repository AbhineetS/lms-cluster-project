# src/mab.py
"""
Simple Multi-Arm Bandit utilities for local demo.

Defines ThompsonBinaryBandit: a minimal Thompson Sampling implementation
for Bernoulli rewards (0/1). Suitable for demo and local experiments.
"""

from __future__ import annotations
import numpy as np
from typing import Sequence, Optional


class ThompsonBinaryBandit:
    """
    Minimal Thompson Sampling for binary rewards.
    - n_arms: number of arms (int)
    - success and failure counts are internally kept (Beta(1,1) prior).
    """

    def __init__(self, n_arms: int = 3, seed: Optional[int] = None):
        self.n_arms = int(n_arms)
        self.random_state = np.random.RandomState(seed) if seed is not None else np.random
        self.success = np.zeros(self.n_arms, dtype=int)
        self.failure = np.zeros(self.n_arms, dtype=int)

    def reset(self):
        """Reset counts to zero (useful between experiments)."""
        self.success[:] = 0
        self.failure[:] = 0

    def select_arm(self) -> int:
        """
        Sample a value from Beta(success+1, failure+1) for each arm and return
        arm index with highest sample.
        """
        samples = [
            self.random_state.beta(self.success[i] + 1, self.failure[i] + 1)
            for i in range(self.n_arms)
        ]
        return int(int(np.argmax(samples)))

    def update(self, arm: int, reward: int):
        """
        Update success/failure counts.
        reward must be 0 or 1.
        """
        if reward not in (0, 1):
            raise ValueError("Reward must be 0 or 1.")
        arm = int(arm)
        if reward == 1:
            self.success[arm] += 1
        else:
            self.failure[arm] += 1

    def summary(self) -> dict:
        """Return a small summary of counts."""
        return {
            "n_arms": self.n_arms,
            "success": self.success.tolist(),
            "failure": self.failure.tolist(),
        }


# Export name for compatibility with "from src.mab import ThompsonBinaryBandit"
__all__ = ["ThompsonBinaryBandit"]