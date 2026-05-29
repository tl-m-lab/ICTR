"""
确定性身份规则引擎 (Identity Rule Engine)

纯确定性计算，不经任何可学习参数。
将身份凭证状态转换为身份信任分 T_i^I ∈ [0, T_global^I]。
"""
import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class CredentialState:
    """节点的身份凭证状态"""
    cert_type: Optional[str]      # "X.509", "DID", None (无证书)
    ca_level: int                 # CA 信任等级 {0, 1, 2, 3}
    cert_chain_length: int        # 证书链长度
    valid_from: Optional[int]     # 有效起始时间（控制周期）
    valid_until: Optional[int]    # 有效截止时间（控制周期）
    last_auth_time: Optional[int] # 上次成功认证时间（控制周期）
    auth_failures: int            # 历史认证失败次数
    did_method: Optional[str]     # DID 方法标识
    status: str = "valid"         # "valid", "revoked", "expired"

    def is_active(self) -> bool:
        """凭证是否有效（非空 + 未吊销 + 未过期）"""
        return (self.cert_type is not None
                and self.status == "valid")


@dataclass
class CertificateEvent:
    """证书生命周期事件"""
    node: str
    event: str           # "revoke", "reissue", "expire"
    time: int            # 控制周期
    cert_type: Optional[str] = None
    ca_level: Optional[int] = None


@dataclass
class IdentityAttrs:
    """IRB 提取的 5 维身份属性"""
    k: float   # CA 信任等级 (归一化)
    phi: float # 凭证新鲜度
    r: float   # 剩余有效期
    f: float   # 认证失败次数 (归一化)
    psi: float # 证书链长度 (反比归一化)


@dataclass
class IsolationEntry:
    """隔离列表条目"""
    node: str
    isolation_start_time: int  # 隔离开始的绝对时间（控制周期索引）
    last_recovery_check: int = 0


class IRB:
    """
    Identity-Routing Bridge — 身份域到网络域的信令桥

    将证书管理基础设施的身份状态信号转换为数值属性，
    直接送入确定性身份信任公式计算 T_i^I。
    """

    def __init__(
        self,
        T_global_I: float = 0.8,
        gamma: float = 0.01,
        f_max: int = 5,
        chain_len_max: int = 5,
        theta_threshold: float = 0.3,
        T_recovery: int = 50,
        W_obs: int = 5,
    ):
        self.T_global_I = T_global_I
        self.gamma = gamma
        self.f_max = f_max
        self.chain_len_max = chain_len_max
        self.theta_threshold = theta_threshold
        self.T_recovery = T_recovery
        self.W_obs = W_obs

        self.nodes: Dict[str, CredentialState] = {}
        self.events: List[CertificateEvent] = []
        self.isolation_list: Dict[str, IsolationEntry] = {}
        self.current_time: int = 0
        self.processed_events: List[int] = []  # 已处理事件的时间索引

    # ========== 配置加载与校验 ==========

    def load_config(self, config: dict) -> None:
        """从 YAML 配置字典加载身份数据并执行一致性校验"""
        raw_nodes = config.get("nodes", {})
        raw_events = config.get("certificate_events", [])
        params = config.get("params", {})

        if params:
            self.T_global_I = params.get("T_global_I", self.T_global_I)
            self.gamma = params.get("gamma", self.gamma)
            self.f_max = params.get("f_max", self.f_max)
            self.chain_len_max = params.get("chain_len_max", self.chain_len_max)
            self.theta_threshold = params.get("theta_threshold", self.theta_threshold)
            self.T_recovery = params.get("T_recovery", self.T_recovery)
            self.W_obs = params.get("W_obs", self.W_obs)

        for node_name, raw in raw_nodes.items():
            cred = CredentialState(
                cert_type=raw.get("cert_type"),
                ca_level=raw.get("ca_level", 0),
                cert_chain_length=raw.get("cert_chain_length", 0),
                valid_from=raw.get("cert_valid_from"),
                valid_until=raw.get("cert_valid_until"),
                last_auth_time=raw.get("last_auth_time"),
                auth_failures=raw.get("auth_failures", 0),
                did_method=raw.get("did_method"),
            )
            self._validate_consistency(node_name, cred)
            self.nodes[node_name] = cred

        for evt in raw_events:
            self.events.append(CertificateEvent(
                node=evt["node"],
                event=evt["event"],
                time=evt["time"],
                cert_type=evt.get("cert_type"),
                ca_level=evt.get("ca_level"),
            ))
        self.events.sort(key=lambda e: e.time)

    def _validate_consistency(self, node_name: str, cred: CredentialState) -> None:
        """
        配置一致性校验

        冲突处理规则（硬性）：
        - cert_type 为 null 但 ca_level > 0 → ca_level 强制归零
        - cert_chain_length 为 0 但有证书 → 强制设为 1
        - last_auth_time > 当前 → 强制设为 0
        - valid_until ≤ valid_from → 抛出配置错误
        """
        if cred.cert_type is None:
            if cred.ca_level > 0:
                cred.ca_level = 0
            if cred.cert_chain_length > 0:
                cred.cert_chain_length = 0
            if cred.auth_failures is None:
                cred.auth_failures = 0
        else:
            if cred.cert_chain_length <= 0:
                cred.cert_chain_length = 1
            if cred.last_auth_time is not None and cred.last_auth_time > self.current_time:
                cred.last_auth_time = 0
            if (cred.valid_from is not None and cred.valid_until is not None
                    and cred.valid_until <= cred.valid_from):
                raise ValueError(
                    f"节点 {node_name} 配置错误: "
                    f"valid_until ({cred.valid_until}) ≤ valid_from ({cred.valid_from})"
                )

    # ========== 证书生命周期事件处理 ==========

    def advance_time(self, t: int) -> None:
        """推进时间到控制周期 t，处理期间所有证书事件 + 自动过期检测"""
        self.current_time = t
        for i, evt in enumerate(self.events):
            if i in self.processed_events:
                continue
            if evt.time > t:
                continue
            self._apply_event(evt)
            self.processed_events.append(i)

        for name, cred in self.nodes.items():
            if cred.status == "valid" and cred.valid_until is not None and t >= cred.valid_until:
                cred.status = "expired"

    def _apply_event(self, evt: CertificateEvent) -> None:
        """应用单个证书生命周期事件"""
        node = self.nodes.get(evt.node)
        if node is None:
            return

        if evt.event == "revoke":
            node.status = "revoked"
        elif evt.event == "reissue":
            node.cert_type = evt.cert_type or node.cert_type
            node.ca_level = evt.ca_level or node.ca_level
            node.status = "valid"
            node.last_auth_time = self.current_time
            node.auth_failures = 0
        elif evt.event == "expire":
            node.status = "expired"

    def process_events(self, events: List[dict]) -> None:
        """处理外部传入的事件列表（用于动态实验场景）"""
        for evt in events:
            self._apply_event(CertificateEvent(
                node=evt["node"],
                event=evt["event"],
                time=evt.get("time", self.current_time),
                cert_type=evt.get("cert_type"),
                ca_level=evt.get("ca_level"),
            ))

    # ========== 身份属性提取（Algorithm 2） ==========

    def extract_identity_attrs(self, node_name: str) -> IdentityAttrs:
        """
        提取节点的 5 维身份属性

        对应 Algorithm 2: ExtractIdentityAttrs
        输出直接送入确定性身份信任公式
        """
        cred = self.nodes.get(node_name)
        if cred is None:
            return IdentityAttrs(k=0.0, phi=0.0, r=0.0, f=1.0, psi=0.0)

        # 无证书 → 全部归零
        if cred.cert_type is None:
            return IdentityAttrs(k=0.0, phi=0.0, r=0.0, f=1.0, psi=0.0)

        # Attribute 1: CA 信任等级 k ∈ {0,1,2,3}
        k = float(cred.ca_level) / 3.0

        # Attribute 2: 凭证新鲜度 φ = exp(-γ · Δt_auth)
        if cred.last_auth_time is not None and self.current_time >= cred.last_auth_time:
            delta_t = self.current_time - cred.last_auth_time
        else:
            delta_t = 0
        phi = math.exp(-self.gamma * delta_t)

        # Attribute 3: 剩余有效期 r = max(0, (expiry - t) / (expiry - issue))
        if (cred.valid_from is not None and cred.valid_until is not None
                and cred.valid_until > cred.valid_from):
            total = cred.valid_until - cred.valid_from
            remaining = cred.valid_until - self.current_time
            r = max(0.0, remaining / total)
        else:
            r = 1.0  # 无明确有效期 → 默认满

        # Attribute 4: 认证失败次数 f（归一化）
        f_norm = min(float(cred.auth_failures) / self.f_max, 1.0)

        # Attribute 5: 证书链长度 ψ（反比归一化：短链 → 高信任）
        psi_norm = 1.0 - min(float(cred.cert_chain_length) / self.chain_len_max, 1.0)

        return IdentityAttrs(k=k, phi=phi, r=r, f=f_norm, psi=psi_norm)

    # ========== 确定性身份信任计算 ==========

    def compute_T_I(self, node_name: str) -> float:
        """
        计算确定性身份信任分 T_i^I

        公式: T_i^I = T_max(k) · φ · r · (1 - f/f_max) · ψ
        三层约束: L1 (无证=0), L2 (吊销=0), L3 (天花板 < 1.0)
        此计算不经任何可学习参数。
        """
        cred = self.nodes.get(node_name)
        if cred is None:
            return 0.0

        # L1 准入控制: 无有效证书 → 不在可信域内
        # L2 状态同步: 证书吊销 → 信任归零
        if not cred.is_active():
            return 0.0

        attrs = self.extract_identity_attrs(node_name)

        # T_max(k) = T_global^I · k / 1.0（k 已归一化到 [0,1]）
        T_max = self.T_global_I * attrs.k

        # T_base = T_max · φ · r · (1 - f) · ψ
        T_base = T_max * attrs.phi * attrs.r * (1.0 - attrs.f) * attrs.psi

        return max(0.0, min(T_base, self.T_global_I))

    def compute_all_T_I(self) -> Dict[str, float]:
        """计算所有节点的身份信任分"""
        return {name: self.compute_T_I(name) for name in self.nodes}

    # ========== 隔离与恢复机制 (v4) ==========

    def update_isolation(self, T_J_values: Dict[str, float]) -> Dict[str, str]:
        """
        基于联合信任分更新隔离列表

        返回: {node_name: "isolated" | "recovered" | "unchanged"}
        """
        changes = {}
        newly_isolated = []

        # Step 1: 检查哪些节点需要隔离
        for node_name, T_J in T_J_values.items():
            if T_J <= self.theta_threshold and node_name not in self.isolation_list:
                self.isolation_list[node_name] = IsolationEntry(
                    node=node_name, isolation_start_time=self.current_time
                )
                changes[node_name] = "isolated"
                newly_isolated.append(node_name)

        # Step 2: 检查哪些节点可以恢复
        for node_name, entry in list(self.isolation_list.items()):
            if node_name in newly_isolated:
                continue
            elapsed = self.current_time - entry.isolation_start_time
            if elapsed > 0 and elapsed % self.T_recovery < self.W_obs:
                # 在观察窗口内 — 节点可以参与路由以收集新鲜行为数据
                if T_J_values.get(node_name, 0.0) >= self.theta_threshold:
                    del self.isolation_list[node_name]
                    changes[node_name] = "recovered"

        return changes

    def in_recovery_window(self, node_name: str) -> bool:
        """节点是否处于恢复观察窗口内（可以参与路由）"""
        entry = self.isolation_list.get(node_name)
        if entry is None:
            return False
        elapsed = self.current_time - entry.isolation_start_time
        return elapsed > 0 and elapsed % self.T_recovery < self.W_obs

    def is_isolated(self, node_name: str) -> bool:
        """节点是否被隔离（且不在恢复窗口）"""
        if node_name not in self.isolation_list:
            return False
        return not self.in_recovery_window(node_name)

    def get_active_nodes(self) -> List[str]:
        """获取当前未隔离（或处于恢复窗口）的节点列表"""
        return [n for n in self.nodes if not self.is_isolated(n)]

    # ========== 合成身份数据生成 ==========

    @staticmethod
    def generate_synthetic_nodes(
        host_names: List[str],
        config: Optional[dict] = None,
    ) -> dict:
        """
        为实验生成合成身份数据

        当拓扑节点数 > 配置文件中定义的节点数时，
        使用此方法按分布参数批量生成剩余节点的身份配置。
        """
        import random
        random.seed(config.get("random_seed", 42) if config else 42)

        cert_types = ["X.509", "DID", None]
        cert_weights = [0.5, 0.3, 0.2]
        did_methods = ["did:key", "did:web", "did:ethr"]

        nodes = {}
        for name in host_names:
            cert_type = random.choices(cert_types, weights=cert_weights, k=1)[0]
            if cert_type is None:
                nodes[name] = {
                    "cert_type": None, "ca_level": 0, "cert_chain_length": 0,
                    "cert_valid_from": None, "cert_valid_until": None,
                    "last_auth_time": None, "auth_failures": None,
                    "did_method": None,
                }
            else:
                ca_level = random.choices([1, 2, 3], weights=[0.2, 0.3, 0.5], k=1)[0]
                chain_len = ca_level if ca_level > 1 else random.randint(1, 3)
                nodes[name] = {
                    "cert_type": cert_type,
                    "ca_level": ca_level,
                    "cert_chain_length": chain_len,
                    "cert_valid_from": 0,
                    "cert_valid_until": random.randint(500, 1500),
                    "last_auth_time": 0,
                    "auth_failures": max(0, int(random.gauss(1, 2))),
                    "did_method": (random.choice(did_methods)
                                   if cert_type == "DID" else None),
                }

        return nodes
