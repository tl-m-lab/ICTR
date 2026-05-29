# ICTR: Identity-Constrained Trust Routing for SDN

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

Official implementation of **ICTR**: a dual-channel trust routing framework that fuses **GNN-based behavioral trust** with **deterministic identity credential constraints** to bridge behavioral blind spots in SDN secure routing.

> 📄 Paper: *"Identity-Constrained Trust Routing for Software-Defined Networks: Bridging Behavioral Blind Spots with Credential Signals"*

---

## Overview

Current trust-aware routing systems assess node trustworthiness purely from behavioral observations (delay, throughput, packet loss). However, behavioral trust is a **lagged signal** — it systematically fails in three blind spots:

| Blind Spot | Description | Behavioral Trust | Identity Signal |
|:---|:---|:---|:---|
| **Cold Start** | New nodes have no behavioral history | Cannot assess | Certificate presence ⇒ instant admission control |
| **Credential Lifecycle** | Revoked certificate, behavior unchanged | Unaware of revocation | Certificate state ⇒ instant trust collapse |
| **Slow Penetration** | Attackers accumulate trust then attack | Slow to detect drift | Credential traceability ⇒ bounded ceiling |

**ICTR** introduces a **dual-channel framework** where:
- A **GNN behavioral encoder** performs topology-aware message passing to assess behavior quality
- A **deterministic identity rule engine** produces instantaneous negative-constraint signals (L1 admission control, L2 state synchronization, L3 traceability ceiling)
- A **credential-state-gated λ scheduler** dynamically adjusts the fusion weight based on credential health

The two channels are **independent by construction** (signal independence principle P1), ensuring that identity constraints act as a safety floor without contaminating behavioral inference.

---

## Architecture

```
┌─────────────────────┐     ┌──────────────────────┐
│  OpenFlow Telemetry │     │  Certificate          │
│  (Flow/Port Stats)  │     │  Repository (X.509/DID)│
└────────┬────────────┘     └───────────┬──────────┘
         │                              │
         ▼                              ▼
┌─────────────────┐          ┌──────────────────────┐
│ GNN Behavioral   │          │ Deterministic Rule   │
│ Encoder (GCN)    │          │ Engine (IRB)         │
│ T_i^B ∈ [0,1]   │          │ T_i^I ∈ [0,1]        │
└────────┬────────┘          └──────────┬───────────┘
         │                              │
         └──────────┬───────────────────┘
                    ▼
         ┌──────────────────┐
         │  Joint Trust      │
         │  λ_i T_i^B +      │
         │  (1-λ_i) T_i^I    │
         └────────┬─────────┘
                  ▼
         ┌──────────────────┐
         │ K-Shortest Path   │
         │ Route Selection   │
         │ Flow Rule Install │
         └──────────────────┘
```

---

## Repository Structure

```
ICTR/
├── code/
│   ├── experiment_runner.py    # 主实验运行器
│   ├── irb.py                  # 确定性身份规则引擎
│   ├── routing.py              # 联合信任融合 + 路由决策
│   ├── test_metrics.py         # 统计检验验证
│   ├── models/
│   │   └── gnn_encoder.py      # GCN/GAT 行为信任编码器
│   ├── baselines/
│   │   ├── kl_trust.py         # KL 散度信任 (TBPPO 2023)
│   │   ├── subjective_logic.py # 主观逻辑信任 (Macquarie 2024)
│   │   ├── moving_avg.py       # 滑动平均信任
│   │   └── deterministic_gate.py
│   ├── configs/
│   │   ├── experiment.yaml     # 实验参数配置
│   │   └── identity.yaml       # 身份节点配置
│   ├── utils/
│   │   ├── data_collector.py   # Ryu REST 数据采集
│   │   └── metrics.py          # 统计显著性检验
│   └── sdn/                    # Ryu SDN 控制器模块
│       ├── trust_aware_switch.py
│       ├── basic_topo.py
│       ├── experiment_topo.py
│       └── l2_learning_switch.py
├── data/
│   ├── data_source.md          # 数据来源声明
│   └── pki_certs/
│       └── identity_real_pki.yaml
├── metadata/
│   └── data_manifest.json       # 数据契约
├── results/
│   ├── phase4/                  # 实验运行结果
│   └── phase4_fixed/            # 最终版本结果
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- Ryu SDN framework (optional, for real SDN deployment)

### Installation

```bash
git clone https://github.com/tl-m-lab/ICTR.git
cd ICTR
pip install -r requirements.txt
```

### Running Experiments (Simulation Mode)

The simulation mode uses synthetic data — no Ryu/Mininet required:

```bash
cd code
python experiment_runner.py --config configs/experiment.yaml
```

### Running with Real SDN (Ryu + Mininet)

```bash
# Terminal 1: Start Ryu controller
ryu-manager code/sdn/trust_aware_switch.py

# Terminal 2: Start Mininet topology
sudo python code/sdn/experiment_topo.py

# Terminal 3: Run experiment
python code/experiment_runner.py --config configs/experiment.yaml --live
```

### Running Tests

```bash
cd code
python test_metrics.py
```

---

## Experiments

The following experiments are implemented in `experiment_runner.py`:

| Exp | Name | Description |
|:---|:---|:---|
| 0 | Normal Operation | Baseline performance in standard scenarios |
| 1 | Cold Start | New node admission with no behavioral history |
| 2 | Credential Lifecycle | Certificate revocation/expiration impact |
| 3 | Layered Defense | L1+L2+L3 constraint ablation |
| 4 | Ablation Study | Component-wise contribution analysis |
| 5 | Extreme Scenarios | Edge cases and stress testing |
| 6 | Revocation Delay | Sensitivity to credential synchronization delay |
| 7 | Cross-Baseline | Comparison with KL-Trust, Subjective Logic, Moving Average |
| 8 | Behavior Discriminability | Sensitivity to behavioral signal quality |

Results are stored under `results/phase4_fixed/` with `summary.json` files containing all metrics.

---

## Data

Experiments use **synthetic data** generated with configurable behavioral noise parameters. The data generation logic is self-contained in `experiment_runner.py`.

See `data/data_source.md` for detailed documentation of data dimensions, generation parameters, and design rationale.

The CIC-IoT-2023 dataset referenced in the paper is not included in this repository due to size constraints (20+ GB). Download it from [UNB CIC IoT Dataset 2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) if needed for extended validation.

---

## Key Results

- **Zero false positives** under L1+L2 constraints across all tested scenarios
- **Instant trust collapse** upon credential revocation (single control cycle)
- **60%+ reduction** in malicious path selection during Cold Start vs. behavioral-only baselines
- **Defense-in-depth**: L3 traceability ceiling bounds Slow Penetration damage even when attacker holds valid credentials

Full results with statistical significance tests are available in `results/phase4_fixed/`.

---

## Citation

```bibtex
@article{ictr2025,
  title   = {Identity-Constrained Trust Routing for Software-Defined Networks:
             Bridging Behavioral Blind Spots with Credential Signals},
  author  = {},
  journal = {},
  year    = {2026},
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
