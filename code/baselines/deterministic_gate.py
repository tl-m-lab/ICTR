"""
确定性门控 + 行为信任 Baseline (Deterministic-Gate + Behavioral)

这是审稿人要求的对照基线：直接用 L1/L2/L3 确定性规则做准入控制和吊销响应，
对剩余通过门控的节点使用纯 GCN 行为信任评分。

与 Joint 框架的区别：
  - Joint: T_J = λ·T_B + (1-λ)·T_I（连续融合）
  - DG+B:  先应用身份门控（L1: 无证→隔离, L2: 吊销→隔离），
           对通过门控的节点返回 T_B（纯行为信任）

这模拟了网络运维中"准入时验证证书 + 运行时监控行为"的常见做法。
"""
import numpy as np
from typing import Dict, Set


class DeterministicGateBehavioral:
    """确定性身份门控 + 行为信任"""

    def __init__(
        self,
        isolation_threshold: float = 0.3,
        identity_trust_ceiling: float = 0.8,
    ):
        self.theta = isolation_threshold
        self.T_global_I = identity_trust_ceiling
        self.gated_nodes: Set[str] = set()

    def apply_gates(
        self,
        node_t_b: Dict[str, float],
        credential_states: Dict[str, str],
        identity_trust: Dict[str, float],
    ) -> Dict[str, float]:
        """
        应用身份门控，返回每个节点的最终信任分。

        credential_states: {node: "valid" | "absent" | "revoked" | "expired"}
        identity_trust: {node: T_I} (用于判断是否通过门控，非融合)

        门控规则：
          L1: credential == "absent" → T = 0（隔离）
          L2: credential == "revoked" → T = 0（隔离）
          通过门控的节点: T = T_B（纯行为信任）
        """
        result = {}
        self.gated_nodes = set()

        for node in node_t_b:
            cred_state = credential_states.get(node, "unknown")
            t_b = node_t_b.get(node, 0.5)

            if cred_state in ("absent", "revoked", "expired", "unknown"):
                result[node] = 0.0
                self.gated_nodes.add(node)
            else:
                result[node] = float(np.clip(t_b, 0.0, 1.0))

        return result

    def apply_gates_with_ceiling(
        self,
        node_t_b: Dict[str, float],
        credential_states: Dict[str, str],
        identity_trust: Dict[str, float],
    ) -> Dict[str, float]:
        """
        带 L3 天花板的门控版本。

        通过门控的节点: T = min(T_B, T_global_I)
        这确保即使行为信任达到 1.0，身份天花板也限制最大信任。
        """
        result = {}
        self.gated_nodes = set()

        for node in node_t_b:
            cred_state = credential_states.get(node, "unknown")
            t_b = node_t_b.get(node, 0.5)

            if cred_state in ("absent", "revoked", "expired", "unknown"):
                result[node] = 0.0
                self.gated_nodes.add(node)
            else:
                result[node] = float(np.clip(min(t_b, self.T_global_I), 0.0, 1.0))

        return result

    def is_gated(self, node: str) -> bool:
        return node in self.gated_nodes
