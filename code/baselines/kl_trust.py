"""
KL 散度信任评分器 (KL-Divergence Trust)

复现 TBPPO (2023) 的信任评分核心:
  - 使用 KL 散度衡量节点行为分布与参考分布的差异
  - 从健康训练窗口拟合多变量高斯参考分布
  - T_i = max(0, 1 - D_KL(P_i || P_ref) / tau)

关键特性:
  - 基于分布差异, 对行为模式变化敏感
  - Cold Start 下观测不足时退回默认值 0.5
  - 对 Slow Penetration 攻击者: 随着行为漂移, KL 散度缓慢变化
"""
from collections import defaultdict
import numpy as np


class KLDivergenceTrust:
    """基于 KL 散度的行为信任评分器"""

    def __init__(
        self,
        window_size: int = 20,
        tau: float = 2.0,
        min_samples: int = 5,
        default_trust: float = 0.5,
    ):
        self.window = window_size
        self.tau = tau
        self.min_samples = min_samples
        self.default_trust = default_trust

        self.history: dict = defaultdict(list)
        self.ref_mean: np.ndarray = None
        self.ref_cov: np.ndarray = None
        self._trust_cache: dict = {}

    def fit_reference(self, all_features: np.ndarray) -> None:
        """
        从训练数据拟合多变量高斯参考分布

        all_features: (N, 6)  全量训练样本的行为特征矩阵
        """
        self.ref_mean = all_features.mean(axis=0)
        self.ref_cov = np.cov(all_features, rowvar=False) + 1e-6 * np.eye(all_features.shape[1])

    def fit_reference_from_dict(self, node_features: dict) -> None:
        """
        从字典格式拟合参考分布

        node_features: {node_name: np.ndarray(6,)}
        """
        all_feats = np.array(list(node_features.values()))
        self.fit_reference(all_feats)

    def update(self, node: str, features: np.ndarray) -> None:
        """累积行为观察"""
        self.history[node].append(features.copy())
        if len(self.history[node]) > self.window:
            self.history[node].pop(0)

    def batch_update(self, node_features: dict) -> None:
        """批量更新"""
        for node, feats in node_features.items():
            self.update(node, feats)

    def compute_trust(self, node: str) -> float:
        """计算 KL 散度信任分"""
        hist = self.history.get(node, [])
        if len(hist) < self.min_samples or self.ref_mean is None:
            return self.default_trust

        hist_arr = np.array(hist)
        obs_mean = hist_arr.mean(axis=0)
        obs_cov = np.cov(hist_arr, rowvar=False) + 1e-6 * np.eye(hist_arr.shape[1])

        k = obs_mean.shape[0]
        try:
            cov_inv = np.linalg.inv(self.ref_cov)
            mean_diff = self.ref_mean - obs_mean
            kl = 0.5 * (
                np.trace(cov_inv @ obs_cov)
                + mean_diff.T @ cov_inv @ mean_diff
                - k
                + np.log(
                    np.linalg.det(self.ref_cov) / max(np.linalg.det(obs_cov), 1e-30)
                )
            )
        except np.linalg.LinAlgError:
            return self.default_trust

        kl = max(0.0, float(kl))
        trust = max(0.0, 1.0 - kl / self.tau)
        return round(float(min(trust, 1.0)), 4)

    def compute_all(self, nodes: list) -> dict:
        """批量计算所有节点的信任分"""
        result = {}
        for n in nodes:
            result[n] = self.compute_trust(n)
        return result
