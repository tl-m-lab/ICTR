"""
数据采集与行为特征提取

从 Ryu 控制器 REST API 获取拓扑和流统计，
转换为 GNN 编码器所需的 6 维行为特征。
"""
import time
import requests
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


class RyuDataCollector:
    """从 Ryu 控制器 REST API 采集网络数据"""

    def __init__(self, base_url: str = "http://127.0.0.1:8080"):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        self.session.timeout = 5

        # 缓存
        self.last_topo: Optional[dict] = None
        self.last_stats: Optional[dict] = None
        self.prev_flow_stats: Dict[str, dict] = {}

    def fetch_topology(self) -> dict:
        """获取当前网络拓扑"""
        try:
            resp = self.session.get(f"{self.base_url}/trust/topology")
            resp.raise_for_status()
            self.last_topo = resp.json()
            return self.last_topo
        except requests.RequestException as e:
            if self.last_topo is not None:
                return self.last_topo
            raise ConnectionError(f"无法连接 Ryu REST API: {e}")

    def fetch_flow_stats(self) -> dict:
        """获取流统计（含速率）"""
        try:
            resp = self.session.get(f"{self.base_url}/trust/stats/flow")
            resp.raise_for_status()
            self.last_stats = resp.json()
            return self.last_stats
        except requests.RequestException as e:
            if self.last_stats is not None:
                return self.last_stats
            raise ConnectionError(f"无法连接 Ryu REST API: {e}")

    def post_routing_update(self, flows: list) -> bool:
        """向 Ryu 下发信任路由决策"""
        try:
            resp = self.session.post(
                f"{self.base_url}/trust/routing/update",
                json={"flows": flows},
            )
            resp.raise_for_status()
            result = resp.json()
            return result.get("status") == "ok"
        except requests.RequestException:
            return False

    def build_topology_graph(self) -> Tuple[np.ndarray, List[str], dict]:
        """
        从拓扑数据构建邻接矩阵和节点索引映射

        返回: (adj_matrix, node_names, node_info)
          adj_matrix: (N, N) 邻接矩阵
          node_names: 节点名列表（交换机 + 主机）
          node_info: {node_name: {type, dpid/ip, ...}}
        """
        topo = self.fetch_topology()
        switches = topo.get('switches', {})
        links = topo.get('links', [])  # 注意: key 是 'links' 不是 'switches'
        hosts = topo.get('hosts', {})

        # 收集所有节点
        node_names = []
        node_info = {}

        # 交换机节点
        for dpid_str, sw in switches.items():
            name = f"s{int(dpid_str)}"  # dpid 即交换机编号
            node_names.append(name)
            node_info[name] = {
                'type': 'switch',
                'dpid': int(dpid_str),
                'ports': sw.get('ports', []),
            }

        # 主机节点 — 按 IP 命名
        host_ip_to_name = {}
        for mac, h in hosts.items():
            ip = h.get('ip')
            if ip:
                # 从 IP 提取编号作为主机名 (如 10.0.0.1 → h1)
                try:
                    host_num = int(ip.split('.')[-1])
                    name = f"h{host_num}"
                except (ValueError, IndexError):
                    name = f"h_{ip.replace('.', '_')}"
                node_names.append(name)
                host_ip_to_name[ip] = name
                node_info[name] = {
                    'type': 'host',
                    'mac': mac,
                    'ip': ip,
                    'dpid': h['dpid'],
                    'port': h['port'],
                }

        # 构建邻接矩阵
        n = len(node_names)
        adj = np.zeros((n, n))
        name_to_idx = {name: i for i, name in enumerate(node_names)}

        # 链路: 交换机之间
        for link in links:
            src_dpid = link['src_dpid']
            dst_dpid = link['dst_dpid']
            src_name = f"s{src_dpid}"
            dst_name = f"s{dst_dpid}"
            if src_name in name_to_idx and dst_name in name_to_idx:
                i, j = name_to_idx[src_name], name_to_idx[dst_name]
                adj[i, j] = 1.0
                adj[j, i] = 1.0

        # 链路: 主机 ↔ 交换机
        for name, info in node_info.items():
            if info['type'] == 'host':
                sw_name = f"s{info['dpid']}"
                if sw_name in name_to_idx:
                    i, j = name_to_idx[name], name_to_idx[sw_name]
                    adj[i, j] = 1.0
                    adj[j, i] = 1.0

        return adj, node_names, node_info


class BehaviorFeatureExtractor:
    """
    行为特征提取器

    从流统计数据中提取 6 维行为特征:
      1. 平均转发率
      2. 平均端到端延迟
      3. 延迟抖动（标准差）
      4. 丢包率
      5. 吞吐量 (bps)
      6. 身份-行为偏差
    """

    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.history: Dict[str, List[dict]] = defaultdict(list)

    def extract_features(
        self, stats: dict, topo: dict, prev_stats: Optional[dict] = None
    ) -> Dict[str, np.ndarray]:
        """
        从统计数据中提取节点级行为特征

        参数:
          stats: 当前流统计
          topo: 拓扑数据
          prev_stats: 上一周期的统计（用于计算差分）

        返回: {node_name: np.array([6 维特征])}
        """
        flows = stats.get('flows', {})
        ports = stats.get('ports', {})
        hosts = topo.get('hosts', {})

        # 构建 IP → 主机名映射
        ip_to_host = {}
        for mac, h in hosts.items():
            ip = h.get('ip')
            if ip:
                try:
                    host_num = int(ip.split('.')[-1])
                    ip_to_host[ip] = f"h{host_num}"
                except (ValueError, IndexError):
                    pass

        # 按主机聚合流统计
        host_stats: Dict[str, dict] = defaultdict(lambda: {
            'tx_packets': 0, 'rx_packets': 0,
            'tx_bytes': 0, 'rx_bytes': 0,
            'tx_dropped': 0, 'rx_dropped': 0,
            'flow_count': 0,
        })

        prev_flows = prev_stats.get('flows', {}) if prev_stats else {}

        for flow_key, flow in flows.items():
            # 尝试将流关联到主机
            dpid = flow['dpid']
            in_port = flow['in_port']

            # 查找该端口挂载的主机
            for mac, h in hosts.items():
                if h['dpid'] == dpid and h['port'] == in_port:
                    ip = h.get('ip')
                    if ip and ip in ip_to_host:
                        host_name = ip_to_host[ip]
                        host_stats[host_name]['rx_packets'] += flow['packet_count']
                        host_stats[host_name]['rx_bytes'] += flow['byte_count']
                        host_stats[host_name]['flow_count'] += 1

                        # 计算丢包: 对比端口统计
                        port_key = f"{dpid}:{in_port}"
                        if port_key in ports:
                            host_stats[host_name]['rx_dropped'] += (
                                ports[port_key].get('rx_dropped', 0)
                            )

        # 从端口统计补充发送侧数据
        for port_key, port in ports.items():
            dpid = port['dpid']
            port_no = port['port_no']
            for mac, h in hosts.items():
                if h['dpid'] == dpid and h['port'] == port_no:
                    ip = h.get('ip')
                    if ip and ip in ip_to_host:
                        host_name = ip_to_host[ip]
                        host_stats[host_name]['tx_packets'] += port.get('tx_packets', 0)
                        host_stats[host_name]['tx_bytes'] += port.get('tx_bytes', 0)
                        host_stats[host_name]['tx_dropped'] += port.get('tx_dropped', 0)

        # 提取 6 维特征
        features = {}
        for host_name, aggr in host_stats.items():
            feat = self._to_feature_vector(aggr)
            features[host_name] = feat

            # 维护历史
            self.history[host_name].append(aggr)
            if len(self.history[host_name]) > self.window_size:
                self.history[host_name].pop(0)

        # 为拓扑中存在但无统计的主机生成默认特征
        for mac, h in hosts.items():
            ip = h.get('ip')
            if ip and ip in ip_to_host:
                host_name = ip_to_host[ip]
                if host_name not in features:
                    features[host_name] = np.array([0.5, 0.5, 0.5, 0.0, 0.0, 0.5])

        # 交换机节点 — 默认特征
        switches = topo.get('switches', {})
        for dpid_str in switches:
            sw_name = f"s{int(dpid_str)}"
            if sw_name not in features:
                features[sw_name] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0])

        return features

    def _to_feature_vector(self, aggr: dict) -> np.ndarray:
        """
        将聚合统计转换为 6 维特征向量

        各维度归一化到 [0,1]
        """
        tx_pkts = max(aggr['tx_packets'], 1)
        rx_pkts = max(aggr['rx_packets'], 1)

        # Feature 1: 转发率 = rx / tx (归一化)
        forward_rate = min(rx_pkts / tx_pkts, 2.0) / 2.0

        # Feature 2: 延迟 — 从控制器 RTT 估计（简化，默认 0.5 = 正常）
        # 真实实现中通过 Echo Request/Reply 测量
        latency_norm = 0.5

        # Feature 3: 延迟抖动 — 简化，默认 0.5
        jitter_norm = 0.5

        # Feature 4: 丢包率
        total_dropped = aggr.get('tx_dropped', 0) + aggr.get('rx_dropped', 0)
        total_packets = tx_pkts + rx_pkts
        loss_rate = min(total_dropped / max(total_packets, 1), 1.0)

        # Feature 5: 吞吐量 — log 归一化
        bytes_total = aggr.get('tx_bytes', 0) + aggr.get('rx_bytes', 0)
        throughput = np.log1p(bytes_total) / np.log1p(10_000_000)

        # Feature 6: 身份-行为偏差（占位，由上层提供）
        identity_bias = 0.5

        return np.array([
            forward_rate,
            latency_norm,
            jitter_norm,
            loss_rate,
            min(throughput, 1.0),
            identity_bias,
        ])
