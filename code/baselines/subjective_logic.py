"""
主观逻辑信任评分器 (Subjective Logic Trust)

复现 Macquarie 等 (2024, Computer Networks) 的信任评分核心:
  - 使用 (b, d, u) 三维信任意见评估节点行为
  - b=belief(正面转发事件), d=disbelief(负面事件), u=uncertainty=1-b-d
  - 信任期望 E = b + a·u, a=0.5 为先验基率

关键特性:
  - 纯统计方法, 不依赖拓扑结构
  - 无历史时 u→1.0, E→a=0.5 (完全不确定)
  - 非对称证据权重 (坏行为权重更高)
"""
from collections import defaultdict
import numpy as np


class SubjectiveLogicTrust:
    """基于主观逻辑的行为信任评分器"""

    def __init__(
        self,
        window_size: int = 20,
        base_rate: float = 0.5,
        W_pos: float = 1.0,
        W_neg: float = 2.0,
    ):
        self.window = window_size
        self.a = base_rate
        self.W_pos = W_pos
        self.W_neg = W_neg
        self.history: dict = defaultdict(list)
        self._trust_cache: dict = {}

    def update(self, node: str, features: np.ndarray) -> None:
        """
        累积行为观察

        features: (6,)  行为特征向量 [fwd_rate, delay, jitter, loss_rate, throughput, id_deviation]
        """
        self.history[node].append(features.copy())
        if len(self.history[node]) > self.window:
            self.history[node].pop(0)

    def batch_update(self, node_features: dict) -> None:
        """
        批量更新

        node_features: {node_name: np.ndarray(6,)}
        """
        for node, feats in node_features.items():
            self.update(node, feats)

    def compute_trust(self, node: str) -> dict:
        """
        计算 (b, d, u) 三元组

        返回: {"belief": b, "disbelief": d, "uncertainty": u, "trust": E}
        """
        hist = self.history.get(node, [])
        if len(hist) == 0:
            return {
                "belief": 0.0,
                "disbelief": 0.0,
                "uncertainty": 1.0,
                "trust": self.a,
            }

        hist_arr = np.array(hist)
        fwd_rate = hist_arr[:, 0]
        loss_rate = hist_arr[:, 3]

        pos_evidence = np.sum((fwd_rate > 0.8) & (loss_rate < 0.05)) * self.W_pos
        neg_evidence = np.sum((fwd_rate < 0.5) | (loss_rate > 0.1)) * self.W_neg

        total = 2.0 + pos_evidence + neg_evidence
        b = pos_evidence / total
        d = neg_evidence / total
        u = 2.0 / total

        result = {
            "belief": round(float(b), 4),
            "disbelief": round(float(d), 4),
            "uncertainty": round(float(u), 4),
            "trust": round(float(b + self.a * u), 4),
        }
        self._trust_cache[node] = result
        return result

    def compute_all(self, nodes: list) -> dict:
        """
        批量计算所有节点的信任分

        返回: {node_name: trust_score}
        """
        return {n: self.compute_trust(n)["trust"] for n in nodes}
