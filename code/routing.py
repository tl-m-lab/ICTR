"""
联合信任融合 + 路由决策模块

核心功能:
  1. 场景感知 λ 调度 — 常规行为主导 / 盲区身份兜底
  2. T_i^J = λ_i · T_i^B + (1-λ_i) · T_i^I 融合
  3. 路径信任聚合（乘积 / 最小值）
  4. 基于联合信任分的 K 最短路径路由决策
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import heapq
from collections import defaultdict


class JointTrustFusion:
    """联合信任融合器"""

    def __init__(
        self,
        lambda_normal: float = 0.7,
        lambda_blind: float = 0.3,
        path_aggregation: str = "product",
    ):
        self.lambda_normal = lambda_normal
        self.lambda_blind = lambda_blind
        self.path_aggregation = path_aggregation

    def select_lambda(self, cert_type: Optional[str], cred_status: str) -> float:
        """
        场景感知 λ 调度

        盲区场景（无证/吊销）→ λ_blind，身份权重升至 70%
        常规运行 → λ_normal，行为权重 70%
        """
        if cert_type is None or cred_status in ("revoked", "expired"):
            return self.lambda_blind
        return self.lambda_normal

    def compute_joint(
        self,
        T_B_values: Dict[str, float],
        T_I_values: Dict[str, float],
        credential_map: Dict[str, Tuple[Optional[str], str]],
    ) -> Dict[str, float]:
        """
        计算联合信任分 T_i^J = λ_i · T_i^B + (1-λ_i) · T_i^I

        参数:
          T_B_values: {node_name: T_i^B}
          T_I_values: {node_name: T_i^I}
          credential_map: {node_name: (cert_type, status)}

        返回: {node_name: T_i^J}
        """
        T_J = {}
        for node_name in T_B_values:
            T_B = T_B_values.get(node_name, 0.0)
            T_I = T_I_values.get(node_name, 0.0)
            cert_type, cred_status = credential_map.get(
                node_name, (None, "unknown")
            )
            lam = self.select_lambda(cert_type, cred_status)
            T_J[node_name] = lam * T_B + (1.0 - lam) * T_I

        return T_J

    def aggregate_path_trust(
        self, path: List[str], node_trust: Dict[str, float]
    ) -> float:
        """
        路径级信任聚合

        乘积: T(p) = Π T_v  — 对单点薄弱敏感，长路径自然惩罚
        最小值: T(p) = min T_v  — 最严格
        """
        if not path:
            return 0.0
        trust_values = [node_trust.get(v, 0.0) for v in path]
        if self.path_aggregation == "min":
            return min(trust_values)
        # 默认 product
        return np.prod(trust_values)


class TopologyGraph:
    """
    物理拓扑图 — 用于路径计算

    存储节点邻接关系和链路权重，支持 K 最短路径计算。
    """

    def __init__(self):
        self.adj: Dict[str, List[str]] = defaultdict(list)
        self.edges: Dict[Tuple[str, str], float] = {}  # (u,v) → weight

    def add_edge(self, u: str, v: str, weight: float = 1.0) -> None:
        self.adj[u].append(v)
        self.adj[v].append(u)
        self.edges[(u, v)] = weight
        self.edges[(v, u)] = weight

    def add_node(self, u: str) -> None:
        if u not in self.adj:
            self.adj[u] = []

    def get_neighbors(self, u: str) -> List[str]:
        return self.adj.get(u, [])

    def get_nodes(self) -> List[str]:
        return list(self.adj.keys())

    def get_adjacency_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """返回邻接矩阵和节点索引映射"""
        nodes = sorted(self.get_nodes())
        n = len(nodes)
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        adj = np.zeros((n, n))
        for (u, v), w in self.edges.items():
            i, j = node_to_idx[u], node_to_idx[v]
            adj[i, j] = w
        return adj, nodes

    def get_edge_list(self) -> List[Tuple[str, str, float]]:
        """返回去重边列表"""
        seen = set()
        edges = []
        for (u, v), w in self.edges.items():
            if (v, u) not in seen:
                edges.append((u, v, w))
                seen.add((u, v))
        return edges


class TrustRouter:
    """
    基于联合信任分的路由决策器

    计算 K 最短路径，按路径信任分排序，选择最佳路径。
    排除隔离中的节点。
    """

    def __init__(self, fusion: JointTrustFusion, K: int = 3):
        self.fusion = fusion
        self.K = K

    def compute_k_shortest_paths(
        self,
        graph: TopologyGraph,
        src: str,
        dst: str,
        excluded_nodes: Optional[set] = None,
    ) -> List[Tuple[List[str], float]]:
        """
        Yen's K 最短路径算法（简化版）

        参数:
          graph: 物理拓扑图
          src: 源节点
          dst: 目的节点
          excluded_nodes: 需要排除的节点集合

        返回: [(路径节点列表, 路径总权重), ...] 按总权重升序
        """
        if excluded_nodes is None:
            excluded_nodes = set()
        if src in excluded_nodes or dst in excluded_nodes:
            return []

        # Dijkstra 最短路径
        def dijkstra(g: TopologyGraph, s: str, t: str, exclude: set) -> Optional[List[str]]:
            if s in exclude or t in exclude:
                return None
            dist = {node: float('inf') for node in g.get_nodes()}
            prev = {node: None for node in g.get_nodes()}
            dist[s] = 0
            pq = [(0, s)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]:
                    continue
                if u == t:
                    break
                for v in g.get_neighbors(u):
                    if v in exclude:
                        continue
                    w = g.edges.get((u, v), 1.0)
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        prev[v] = u
                        heapq.heappush(pq, (nd, v))

            if dist[t] == float('inf'):
                return None
            path = []
            u = t
            while u is not None:
                path.append(u)
                u = prev[u]
            return path[::-1]

        paths = []
        removed_edges = []

        # 第一条最短路径
        first = dijkstra(graph, src, dst, excluded_nodes)
        if first is None:
            return []
        paths.append(first)

        # 后续 K-1 条路径
        for k in range(1, self.K):
            if k - 1 >= len(paths):
                break
            prev_path = paths[k - 1]
            for i in range(len(prev_path) - 1):
                spur_node = prev_path[i]
                root_path = prev_path[:i + 1]

                # 临时移除图中某些边
                temp_exclude_edges = []
                for p in paths:
                    if len(p) > i and p[:i + 1] == root_path:
                        u, v = p[i], p[i + 1]
                        temp_exclude_edges.append((u, v))

                for u, v in temp_exclude_edges:
                    if (u, v) in graph.edges:
                        removed_edges.append((u, v, graph.edges[(u, v)]))
                        del graph.edges[(u, v)]
                        if (v, u) in graph.edges:
                            del graph.edges[(v, u)]
                        graph.adj[u].remove(v)
                        graph.adj[v].remove(u)

                # 排除 root_path 中除 spur_node 外的节点
                spur_exclude = excluded_nodes | set(root_path[:-1])
                spur_path = dijkstra(graph, spur_node, dst, spur_exclude)

                # 恢复边
                for u, v, w in removed_edges:
                    graph.add_edge(u, v, w)
                removed_edges.clear()

                if spur_path is not None:
                    total_path = root_path[:-1] + spur_path
                    if total_path not in paths:
                        paths.append(total_path)
                        break

        return paths

    def select_best_path(
        self,
        graph: TopologyGraph,
        src: str,
        dst: str,
        joint_trust: Dict[str, float],
        excluded_nodes: Optional[set] = None,
    ) -> Optional[Tuple[List[str], float]]:
        """
        选择最佳路径

        1. 计算 K 最短路径（排除隔离节点）
        2. 按路径信任分排序
        3. 返回信任分最高的路径

        返回: (路径节点列表, 路径信任分) 或 None（无可用路径）
        """
        paths = self.compute_k_shortest_paths(graph, src, dst, excluded_nodes)
        if not paths:
            return None

        best_path = None
        best_trust = -1.0

        for path in paths:
            path_trust = self.fusion.aggregate_path_trust(path, joint_trust)
            if path_trust > best_trust:
                best_trust = path_trust
                best_path = path

        return (best_path, best_trust) if best_path else None

    def compute_all_paths_for_flows(
        self,
        graph: TopologyGraph,
        flows: List[Tuple[str, str]],
        joint_trust: Dict[str, float],
        excluded_nodes: Optional[set] = None,
    ) -> Dict[Tuple[str, str], Tuple[List[str], float]]:
        """
        为所有活跃流计算最佳路径

        返回: {(src, dst): (路径, 路径信任分)}
        """
        results = {}
        for src, dst in flows:
            result = self.select_best_path(
                graph, src, dst, joint_trust, excluded_nodes
            )
            if result is not None:
                results[(src, dst)] = result
        return results
