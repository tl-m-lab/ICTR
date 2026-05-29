"""
主实验运行器 — 阶段 3 端到端原型

编排完整信任路由实验流程:
  1. 加载配置 (experiment.yaml + identity.yaml)
  2. 初始化各模块 (IRB, GNN, Trust Fusion, Topology, Router)
  3. 连接 Ryu 控制器 REST API
  4. 主循环: 采集 → 行为编码 → 身份计算 → 联合融合 → 路由 → 下发
  5. 记录实验日志与结果
"""
import sys
import os
import time
import json
import yaml
import numpy as np
import threading
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

# 添加项目路径
PROJ_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJ_ROOT / "experiments" / "code"))

from irb import IRB, CredentialState, IdentityAttrs
from models.gnn_encoder import GNNBehavioralEncoder, GNNTrustTrainer
from routing import JointTrustFusion, TopologyGraph, TrustRouter
from utils.data_collector import RyuDataCollector, BehaviorFeatureExtractor


class ExperimentRunner:
    """
    实验运行器 — 阶段 3 端到端原型

    支持两种模式:
      - sd网络模式: 连接真实 Ryu + Mininet
      - 模拟模式: 使用预生成的合成数据（无 Ryu 依赖）
    """

    def __init__(self, config_path: str, identity_config_path: str = None):
        self.config = self._load_yaml(config_path)

        # 如果身份配置文件未指定，使用默认路径
        if identity_config_path is None:
            identity_config_path = str(
                Path(config_path).parent / "identity.yaml"
            )
        self.identity_config = self._load_yaml(identity_config_path)

        # 提取参数
        exp_cfg = self.config.get("experiment", {})
        topo_cfg = self.config.get("topology", {})
        infer_cfg = self.config.get("inference", {})
        train_cfg = self.config.get("training", {})
        trust_cfg = self.config.get("trust", {})
        result_cfg = self.config.get("results", {})
        id_params = self.identity_config.get("params", {})

        self.experiment_name = exp_cfg.get("name", "unnamed")
        self.random_seed = exp_cfg.get("random_seed", 42)
        np.random.seed(self.random_seed)

        # 初始化模块
        self.irb = IRB(
            T_global_I=id_params.get("T_global_I", 0.8),
            gamma=id_params.get("gamma", 0.01),
            f_max=id_params.get("f_max", 5),
            chain_len_max=id_params.get("chain_len_max", 5),
            theta_threshold=id_params.get("theta_threshold", 0.3),
            T_recovery=id_params.get("T_recovery", 50),
            W_obs=id_params.get("W_obs", 5),
        )
        self.irb.load_config(self.identity_config)

        self.fusion = JointTrustFusion(
            lambda_normal=id_params.get("lambda_normal", 0.7),
            lambda_blind=id_params.get("lambda_blind", 0.3),
            path_aggregation=trust_cfg.get("path_aggregation", "product"),
        )

        self.topology = TopologyGraph()
        self.router = TrustRouter(self.fusion, K=infer_cfg.get("K_paths", 3))

        # GNN 编码器
        self.gnn_model = GNNBehavioralEncoder(
            in_dim=6,
            hidden_dim=infer_cfg.get("d_hidden", 64),
            num_layers=infer_cfg.get("L_gnn_layers", 2),
            dropout=infer_cfg.get("dropout", 0.3),
            gnn_type=trust_cfg.get("gnn_variant", "GCN"),
        )

        # 数据采集器
        ryu_cfg = self.config.get("ryu", {})
        self.collector = RyuDataCollector(
            base_url=f"http://{ryu_cfg.get('rest_api_host', '127.0.0.1')}:"
                     f"{ryu_cfg.get('rest_api_port', 8080)}"
        )
        self.feature_extractor = BehaviorFeatureExtractor()

        # 实验状态
        self.T_infer = infer_cfg.get("T_infer", 5)
        self.control_cycle = 0
        self.logs: List[dict] = []
        self.is_running = False

        # 输出目录
        self.output_dir = Path(result_cfg.get("output_dir", "experiments/results"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load_yaml(path: str) -> dict:
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    # ========== 拓扑构建 ==========

    def build_topology_from_ryu(self) -> bool:
        """从 Ryu REST API 获取拓扑并构建 TopologyGraph"""
        try:
            adj, node_names, node_info = self.collector.build_topology_graph()
        except ConnectionError as e:
            print(f"[实验] 无法连接 Ryu: {e}")
            return False

        self.topology = TopologyGraph()
        self.node_names = node_names
        self.node_info = node_info

        # 添加所有节点
        for name in node_names:
            self.topology.add_node(name)

        # 添加所有边
        n = len(node_names)
        for i in range(n):
            for j in range(i + 1, n):
                if adj[i, j] > 0:
                    self.topology.add_edge(node_names[i], node_names[j])

        print(f"[实验] 拓扑已构建: {len(node_names)} 节点, "
              f"{len(self.topology.edges) // 2} 链路")
        return True

    def build_synthetic_topology(
        self, switch_count: int = 1, hosts_per_switch: int = 5
    ) -> None:
        """构建合成拓扑（用于无 Ryu 环境测试）"""
        self.topology = TopologyGraph()
        self.node_names = []
        self.node_info = {}

        switches = [f"s{i + 1}" for i in range(switch_count)]
        self.node_names.extend(switches)
        for s in switches:
            self.node_info[s] = {'type': 'switch'}

        host_idx = 1
        for sw in switches:
            for _ in range(hosts_per_switch):
                h = f"h{host_idx}"
                self.node_names.append(h)
                self.node_info[h] = {'type': 'host'}
                self.topology.add_node(sw)
                self.topology.add_node(h)
                self.topology.add_edge(sw, h)
                host_idx += 1

        # 交换机间互连
        for i in range(switch_count - 1):
            self.topology.add_edge(switches[i], switches[i + 1])

        print(f"[实验] 合成拓扑已构建: {len(self.node_names)} 节点, "
              f"{switch_count} 交换机, {host_idx - 1} 主机")

    def generate_synthetic_identity(self) -> None:
        """为合成拓扑的每个主机生成合成身份数据"""
        host_names = [
            n for n in self.node_names
            if self.node_info[n].get('type') == 'host'
        ]
        generated = IRB.generate_synthetic_nodes(host_names)
        self.identity_config.setdefault("nodes", {}).update(generated)
        # 重新加载 IRB
        self.irb.load_config(self.identity_config)

    # ========== 行为特征提取 ==========

    def extract_behavioral_features(self) -> np.ndarray:
        """
        从 Ryu 获取统计并提取行为特征

        返回: (N, 6) 特征矩阵，按 self.node_names 顺序
        """
        try:
            stats = self.collector.fetch_flow_stats()
            topo = self.collector.fetch_topology()
        except ConnectionError:
            # 回退到默认特征
            return self._default_features()

        features = self.feature_extractor.extract_features(stats, topo)

        # 按 node_names 顺序组装
        feat_matrix = np.zeros((len(self.node_names), 6))
        for i, name in enumerate(self.node_names):
            if name in features:
                feat_matrix[i] = features[name]
            else:
                feat_matrix[i] = np.array([0.5, 0.5, 0.5, 0.0, 0.0, 0.5])

        return feat_matrix

    def _default_features(self) -> np.ndarray:
        """生成默认行为特征（无 Ryu 连接时）"""
        n = len(self.node_names)
        features = np.zeros((n, 6))
        for i, name in enumerate(self.node_names):
            if self.node_info.get(name, {}).get('type') == 'host':
                # 主机: 正常行为 + 小噪声
                base = np.array([0.8, 0.3, 0.4, 0.02, 0.3, 0.5])
                features[i] = base + np.random.normal(0, 0.05, 6)
                features[i] = np.clip(features[i], 0, 1)
            else:
                features[i] = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        return features

    # ========== 模拟训练数据生成 ==========

    def generate_training_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        生成合成训练数据（离线训练用）

        返回: (x_train, adj_train, y_train)
        """
        n = len(self.node_names)
        adj, _ = self.topology.get_adjacency_matrix()

        # 为每个主机生成"正常"行为特征
        x = np.zeros((n, 6))
        y = np.zeros(n)
        for i, name in enumerate(self.node_names):
            node_type = self.node_info.get(name, {}).get('type', 'host')
            if node_type == 'host':
                # 模拟正常行为
                x[i] = [0.85, 0.2, 0.3, 0.01, 0.4, 0.5]
                x[i] += np.random.normal(0, 0.05, 6)
                x[i] = np.clip(x[i], 0, 1)
                y[i] = 0.85 + np.random.normal(0, 0.05)
            else:
                x[i] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                y[i] = 1.0

        y = np.clip(y, 0, 1)
        return x, adj, y

    # ========== 主实验循环 ==========

    def run_cycle(self) -> dict:
        """
        执行一个控制周期的完整推理流程

        返回: 当前周期的状态快照
        """
        self.control_cycle += 1
        self.irb.advance_time(self.control_cycle)

        # Step 1: 获取行为特征
        x = self.extract_behavioral_features()

        # Step 2: GNN 行为编码 → T_B
        adj, _ = self.topology.get_adjacency_matrix()
        import torch
        x_t = torch.tensor(x, dtype=torch.float32)
        adj_t = torch.tensor(adj + np.eye(len(self.node_names)), dtype=torch.float32)
        self.gnn_model.eval()
        with torch.no_grad():
            T_B, _ = self.gnn_model(x_t, adj_t)
        T_B_values = {
            name: float(T_B[i])
            for i, name in enumerate(self.node_names)
        }

        # Step 3: 确定性身份计算 → T_I
        T_I_values = self.irb.compute_all_T_I()

        # Step 4: 联合信任融合 → T_J
        credential_map = {}
        for name, cred in self.irb.nodes.items():
            credential_map[name] = (cred.cert_type, cred.status)
        # 补充缺失的节点
        for name in self.node_names:
            if name not in credential_map:
                credential_map[name] = (None, "unknown")

        T_J_values = self.fusion.compute_joint(
            T_B_values, T_I_values, credential_map
        )

        # Step 5: 隔离检查与恢复
        isolation_changes = self.irb.update_isolation(T_J_values)
        excluded = {
            name for name in self.node_names
            if self.irb.is_isolated(name)
        }

        # Step 6: 路由决策
        active_hosts = [
            name for name in self.node_names
            if (self.node_info.get(name, {}).get('type') == 'host'
                and not self.irb.is_isolated(name))
        ]
        flows = []
        if len(active_hosts) >= 2:
            for i in range(len(active_hosts) - 1):
                src = active_hosts[i]
                dst = active_hosts[i + 1]
                result = self.router.select_best_path(
                    self.topology, src, dst, T_J_values, excluded
                )
                if result:
                    path, trust = result
                    src_ip = self.node_info.get(src, {}).get('ip', '0.0.0.0')
                    dst_ip = self.node_info.get(dst, {}).get('ip', '0.0.0.0')
                    flows.append({
                        'src': src, 'dst': dst,
                        'path': path, 'trust': trust,
                    })

        # Step 7: 下发路由决策（如果有 Ryu 连接）
        # 注: 在无 Ryu 环境跳过
        # self._push_routing(flows)

        # 记录日志
        snapshot = {
            'cycle': self.control_cycle,
            'T_B': T_B_values,
            'T_I': T_I_values,
            'T_J': T_J_values,
            'isolated': list(self.irb.isolation_list.keys()),
            'isolation_changes': isolation_changes,
            'active_flows': len(flows),
            'timestamp': datetime.now().isoformat(),
        }
        self.logs.append(snapshot)

        return snapshot

    def _push_routing(self, flows: list) -> None:
        """将路由决策下发到 Ryu"""
        if not flows:
            return
        ryu_flows = []
        for flow in flows:
            src_ip = self.node_info.get(flow['src'], {}).get('ip', '')
            dst_ip = self.node_info.get(flow['dst'], {}).get('ip', '')
            if src_ip and dst_ip:
                ryu_flows.append({
                    'src_ip': src_ip,
                    'dst_ip': dst_ip,
                    'path': [n for n in flow['path'] if n.startswith('s')],
                    'trust_score': flow['trust'],
                    'priority': int(10 + flow['trust'] * 10),
                })
        if ryu_flows:
            self.collector.post_routing_update(ryu_flows)

    def run(
        self,
        num_cycles: int = 100,
        use_ryu: bool = False,
        verbose: bool = True,
    ) -> dict:
        """
        运行完整实验

        参数:
          num_cycles: 控制周期数
          use_ryu: 是否连接真实 Ryu 控制器
          verbose: 是否打印进度

        返回: 实验摘要
        """
        self.is_running = True
        print(f"=" * 60)
        print(f"实验: {self.experiment_name}")
        print(f"周期数: {num_cycles}, T_infer: {self.T_infer}s")
        print(f"=" * 60)

        # 构建拓扑
        if use_ryu:
            if not self.build_topology_from_ryu():
                print("[实验] 回退到合成拓扑")
                topo_cfg = self.config.get("topology", {})
                self.build_synthetic_topology(
                    switch_count=topo_cfg.get("switch_count", 1),
                    hosts_per_switch=topo_cfg.get("hosts_per_switch", 5),
                )
        else:
            topo_cfg = self.config.get("topology", {})
            self.build_synthetic_topology(
                switch_count=topo_cfg.get("switch_count", 1),
                hosts_per_switch=topo_cfg.get("hosts_per_switch", 5),
            )
            self.generate_synthetic_identity()

        # 离线训练 GNN
        print("\n[实验] 生成训练数据并训练 GNN...")
        x_train, adj_train, y_train = self.generate_training_data()
        trainer = GNNTrustTrainer(self.gnn_model)
        history = trainer.train(x_train, adj_train, y_train, epochs=100, verbose=verbose)
        print(f"[实验] GNN 训练完成: {history['epochs_trained']} epochs, "
              f"最终 loss = {history['train_losses'][-1]:.6f}")

        # 主循环
        print(f"\n[实验] 开始主循环 ({num_cycles} 个控制周期)...")
        for cycle in range(num_cycles):
            snapshot = self.run_cycle()

            if verbose and (cycle + 1) % 10 == 0:
                n_isolated = len(snapshot['isolated'])
                avg_T_J = (np.mean(list(snapshot['T_J'].values()))
                           if snapshot['T_J'] else 0)
                print(f"  周期 {cycle + 1}/{num_cycles}: "
                      f"avg T_J = {avg_T_J:.4f}, "
                      f"隔离数 = {n_isolated}, "
                      f"活跃流 = {snapshot['active_flows']}")

            if use_ryu:
                time.sleep(self.T_infer)

        self.is_running = False

        # 生成摘要
        summary = self._generate_summary()
        self._save_results(summary)

        print(f"\n[实验] 完成! 结果保存至: {self.output_dir}")
        return summary

    def _generate_summary(self) -> dict:
        """生成实验摘要"""
        if not self.logs:
            return {}

        T_J_history = []
        T_B_history = []
        T_I_history = []
        isolation_counts = []

        for snap in self.logs:
            if snap['T_J']:
                T_J_history.append(np.mean(list(snap['T_J'].values())))
            if snap['T_B']:
                T_B_history.append(np.mean(list(snap['T_B'].values())))
            if snap['T_I']:
                T_I_history.append(np.mean(list(snap['T_I'].values())))
            isolation_counts.append(len(snap['isolated']))

        # 隔离事件统计
        total_isolations = sum(
            1 for snap in self.logs
            for change in snap.get('isolation_changes', {}).values()
            if change == 'isolated'
        )
        total_recoveries = sum(
            1 for snap in self.logs
            for change in snap.get('isolation_changes', {}).values()
            if change == 'recovered'
        )

        return {
            'experiment_name': self.experiment_name,
            'total_cycles': len(self.logs),
            'avg_T_J': float(np.mean(T_J_history)) if T_J_history else 0,
            'avg_T_B': float(np.mean(T_B_history)) if T_B_history else 0,
            'avg_T_I': float(np.mean(T_I_history)) if T_I_history else 0,
            'final_T_J': dict(list(self.logs[-1]['T_J'].items())[:10]) if self.logs else {},
            'total_isolations': total_isolations,
            'total_recoveries': total_recoveries,
            'final_isolation_count': isolation_counts[-1] if isolation_counts else 0,
            'isolation_counts': isolation_counts,
            'T_J_timeline': T_J_history,
            'T_B_timeline': T_B_history,
            'T_I_timeline': T_I_history,
        }

    def _save_results(self, summary: dict) -> None:
        """保存实验结果"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.output_dir / f"{self.experiment_name}_{timestamp}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # 保存摘要
        with open(run_dir / "summary.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        # 保存完整日志
        with open(run_dir / "full_log.json", 'w') as f:
            json.dump(self.logs, f, indent=2, default=str)

        # 保存配置快照
        with open(run_dir / "config_snapshot.yaml", 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)

        print(f"[实验] 结果已保存: {run_dir}")


def main():
    parser = argparse.ArgumentParser(description="信任路由实验运行器")
    parser.add_argument(
        "--config", default="experiments/code/configs/experiment.yaml",
        help="实验配置文件路径"
    )
    parser.add_argument(
        "--identity-config", default=None,
        help="身份配置文件路径"
    )
    parser.add_argument(
        "--cycles", type=int, default=100,
        help="控制周期数"
    )
    parser.add_argument(
        "--use-ryu", action="store_true",
        help="连接真实 Ryu 控制器"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="静默模式"
    )

    args = parser.parse_args()

    # 解析路径
    config_path = str(PROJ_ROOT / args.config) if not os.path.isabs(args.config) else args.config

    runner = ExperimentRunner(
        config_path=config_path,
        identity_config_path=args.identity_config,
    )
    runner.run(
        num_cycles=args.cycles,
        use_ryu=args.use_ryu,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
