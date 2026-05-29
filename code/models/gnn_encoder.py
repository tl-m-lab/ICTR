"""
GNN 行为信任编码器 (Behavioral Trust Encoder)

基于物理拓扑的图神经网络，对节点行为统计进行拓扑感知的质量评估。
将行为特征 x_i^B ∈ R^6 通过 GCN/GAT 消息传递后输出行为信任分 T_i^B ∈ [0,1]。

训练范式: 离线训练 + 在线推理
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import Optional, Tuple
import numpy as np


class GCNLayer(nn.Module):
    """图卷积层 — 对称归一化聚合"""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: (N, in_dim) 节点特征
        adj: (N, N) 邻接矩阵（含自环）
        """
        # 对称归一化: D^{-1/2} A D^{-1/2}
        deg = adj.sum(dim=1)  # (N,)
        deg_inv_sqrt = torch.pow(deg + 1e-8, -0.5)
        norm_adj = deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)

        x = self.dropout(x)
        x = self.W(x)
        x = norm_adj @ x
        return F.relu(x)


class GATLayer(nn.Module):
    """图注意力层 — 学习邻居权重"""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3, heads: int = 1):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.W = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.a = nn.Parameter(torch.zeros(2 * out_dim, 1))
        nn.init.xavier_uniform_(self.a)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: (N, in_dim)
        adj: (N, N) 邻接矩阵
        """
        N = x.size(0)
        x = self.dropout(x)
        Wh = self.W(x).view(N, self.heads, self.out_dim)  # (N, H, D)

        # 计算注意力系数
        Wh_i = Wh.unsqueeze(2)                     # (N, H, 1, D) — 源节点嵌入, broadcast 到所有目标
        Wh_j = Wh.unsqueeze(0).transpose(1, 2)     # (1, H, N, D) — 目标节点嵌入, broadcast 到所有源
        e = self.leaky_relu(
            torch.cat([Wh_i.expand(N, self.heads, N, self.out_dim),
                        Wh_j.expand(N, self.heads, N, self.out_dim)], dim=-1)
            @ self.a.view(1, 1, 2 * self.out_dim, 1)
        ).squeeze(-1)  # (N, H, N)

        # 只在邻域内做 softmax
        attn_mask = adj.unsqueeze(1)  # (N, 1, N)
        e = e.masked_fill(attn_mask == 0, float('-inf'))
        alpha = F.softmax(e, dim=-1)  # (N, H, N)

        # 加权聚合
        h = torch.einsum('nhm,mhd->nhd', alpha, Wh)  # (N, H, D)
        h = h.mean(dim=1)  # (N, D) — 多头平均

        return F.relu(h)


class TrustHead(nn.Module):
    """信任分输出头 — 两层 MLP + Sigmoid"""

    def __init__(self, in_dim: int, hidden_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, d_h)  GNN 最终层嵌入
        返回: (N,)  行为信任分 T_i^B ∈ [0,1]
        """
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return torch.sigmoid(x.squeeze(-1))


class GNNBehavioralEncoder(nn.Module):
    """
    GNN 行为信任编码器

    将物理拓扑上的节点行为特征通过 GCN/GAT 消息传递，
    输出拓扑感知的行为质量评估 T_i^B。

    架构: Input(6维行为特征) → GCN/GAT × L 层 → TrustHead → T_i^B
    """

    def __init__(
        self,
        in_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        gnn_type: str = "GCN",
        gat_heads: int = 4,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gnn_type = gnn_type

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            d_in = in_dim if i == 0 else hidden_dim
            if gnn_type == "GAT":
                self.layers.append(GATLayer(d_in, hidden_dim, dropout, heads=gat_heads))
            else:
                self.layers.append(GCNLayer(d_in, hidden_dim, dropout))

        self.trust_head = TrustHead(hidden_dim, hidden_dim // 2, dropout)

    def forward(
        self, x: torch.Tensor, adj: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (N, 6)  节点行为特征
        adj: (N, N) 邻接矩阵

        返回: (T_B, h_final)
          T_B: (N,)  行为信任分
          h_final: (N, hidden_dim)  最终层嵌入（可用于分析）
        """
        h = x
        for layer in self.layers:
            h = layer(h, adj)

        T_B = self.trust_head(h)
        return T_B, h

    def compute_trust(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """仅返回信任分（推理接口）"""
        T_B, _ = self.forward(x, adj)
        return T_B


class GNNTrustTrainer:
    """GNN 行为编码器的离线训练器"""

    def __init__(
        self,
        model: GNNBehavioralEncoder,
        lr: float = 0.001,
        weight_decay: float = 1e-4,
        patience: int = 20,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )
        self.patience = patience
        self.best_loss = float('inf')
        self.patience_counter = 0

    def _build_adj(self, adj_matrix: np.ndarray) -> torch.Tensor:
        """构建带自环的归一化邻接矩阵"""
        adj = torch.tensor(adj_matrix, dtype=torch.float32, device=self.device)
        # 添加自环
        adj = adj + torch.eye(adj.size(0), device=self.device)
        return adj

    def train_step(
        self, x: torch.Tensor, adj: torch.Tensor, y: torch.Tensor
    ) -> float:
        """单步训练"""
        self.model.train()
        self.optimizer.zero_grad()

        T_B, _ = self.model(x, adj)
        loss = F.mse_loss(T_B, y)

        loss.backward()
        self.optimizer.step()

        return loss.item()

    def validate(
        self, x: torch.Tensor, adj: torch.Tensor, y: torch.Tensor
    ) -> float:
        """验证集评估"""
        self.model.eval()
        with torch.no_grad():
            T_B, _ = self.model(x, adj)
            loss = F.mse_loss(T_B, y)
        return loss.item()

    def train(
        self,
        x_train: np.ndarray,
        adj_train: np.ndarray,
        y_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        adj_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 200,
        verbose: bool = True,
    ) -> dict:
        """
        完整训练流程

        参数:
          x_train: (N, 6)  训练行为特征
          adj_train: (N, N)  训练拓扑邻接矩阵
          y_train: (N,)  训练目标（滑动窗口行为聚合）
          x_val/adj_val/y_val: 验证集
          epochs: 最大训练轮数
          verbose: 是否打印日志

        返回: {"train_losses": [...], "val_losses": [...], "epochs_trained": N}
        """
        x_t = torch.tensor(x_train, dtype=torch.float32, device=self.device)
        adj_t = self._build_adj(adj_train)
        y_t = torch.tensor(y_train, dtype=torch.float32, device=self.device)

        has_val = (x_val is not None and adj_val is not None and y_val is not None)
        if has_val:
            x_v = torch.tensor(x_val, dtype=torch.float32, device=self.device)
            adj_v = self._build_adj(adj_val)
            y_v = torch.tensor(y_val, dtype=torch.float32, device=self.device)

        history = {"train_losses": [], "val_losses": []}

        for epoch in range(epochs):
            train_loss = self.train_step(x_t, adj_t, y_t)
            history["train_losses"].append(train_loss)

            if has_val:
                val_loss = self.validate(x_v, adj_v, y_v)
                history["val_losses"].append(val_loss)
                self.scheduler.step(val_loss)

                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1

                if self.patience_counter >= self.patience:
                    if verbose:
                        print(f"[训练] 早停 @ epoch {epoch + 1}, "
                              f"最佳 val_loss = {self.best_loss:.6f}")
                    break
            else:
                if train_loss < self.best_loss:
                    self.best_loss = train_loss
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1

                if self.patience_counter >= self.patience:
                    if verbose:
                        print(f"[训练] 早停 @ epoch {epoch + 1}, "
                              f"最佳 train_loss = {self.best_loss:.6f}")
                    break

            if verbose and (epoch + 1) % 20 == 0:
                print(f"[训练] Epoch {epoch + 1}/{epochs}, "
                      f"train_loss = {train_loss:.6f}"
                      + (f", val_loss = {val_loss:.6f}" if has_val else ""))

        history["epochs_trained"] = epoch + 1
        return history

    def save(self, path: str) -> None:
        """保存模型参数"""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "in_dim": self.model.in_dim,
            "hidden_dim": self.model.hidden_dim,
            "num_layers": self.model.num_layers,
            "gnn_type": self.model.gnn_type,
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "GNNTrustTrainer":
        """加载模型参数"""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = GNNBehavioralEncoder(
            in_dim=checkpoint["in_dim"],
            hidden_dim=checkpoint["hidden_dim"],
            num_layers=checkpoint["num_layers"],
            gnn_type=checkpoint["gnn_type"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        trainer = cls.__new__(cls)
        trainer.model = model.to(device)
        trainer.device = device
        return trainer
