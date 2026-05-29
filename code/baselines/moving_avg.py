"""
移动平均行为信任评分器 (Moving-Average Trust)

最简单的非学习行为基线：对行为特征做指数加权移动平均，
冷启动时退回默认先验。

用途：对照验证 GNN 编码器在低噪声下（τ≈0.28）是否比最简单的
      非学习方案提供更多区分度。
"""
from collections import defaultdict
import numpy as np


class MovingAverageTrust:
    """基于指数加权移动平均的行为信任评分器"""

    def __init__(
        self,
        window_size: int = 20,
        alpha: float = 0.95,
        min_samples: int = 5,
        default_trust: float = 0.5,
    ):
        self.window = window_size
        self.alpha = alpha
        self.min_samples = min_samples
        self.default_trust = default_trust
        self.history: dict = defaultdict(list)

    def update(self, node: str, features: np.ndarray) -> None:
        self.history[node].append(features.copy())
        if len(self.history[node]) > self.window:
            self.history[node].pop(0)

    def batch_update(self, node_features: dict) -> None:
        for node, feats in node_features.items():
            self.update(node, feats)

    def compute_trust(self, node: str) -> float:
        hist = self.history.get(node, [])
        if len(hist) < self.min_samples:
            return self.default_trust

        hist_arr = np.array(hist)
        weights = np.array([self.alpha ** (len(hist) - 1 - i) for i in range(len(hist))])
        weights = weights / weights.sum()
        weighted_feats = (hist_arr.T * weights).sum(axis=1)

        fwd_rate, delay, jitter, loss_rate, throughput = (
            weighted_feats[0], weighted_feats[1], weighted_feats[2],
            weighted_feats[3], weighted_feats[4],
        )

        health = (
            0.35 * fwd_rate
            + 0.10 * (1.0 - delay)
            + 0.10 * (1.0 - jitter)
            + 0.25 * (1.0 - loss_rate)
            + 0.20 * throughput
        )
        health = np.clip(health, 0.0, 1.0)
        return float(health)
