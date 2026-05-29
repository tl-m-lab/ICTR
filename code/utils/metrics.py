"""
实验评估指标

包含信任路由实验中所需的所有评估指标:
  - 排序一致性 (Kendall τ, Spearman ρ)
  - 信任分分布统计
  - 隔离相关指标（覆盖率、误隔离率）
  - 攻击窗口分析
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats as scipy_stats


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall τ 排序相关系数"""
    if len(a) < 2:
        return 0.0
    tau, _ = scipy_stats.kendalltau(a, b)
    return float(tau) if not np.isnan(tau) else 0.0


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman ρ 排序相关系数"""
    if len(a) < 2:
        return 0.0
    rho, _ = scipy_stats.spearmanr(a, b)
    return float(rho) if not np.isnan(rho) else 0.0


def ranking_consistency(
    joint_trust: Dict[str, float],
    behavior_trust: Dict[str, float],
) -> Tuple[float, float]:
    """
    计算 Joint 信任 vs Behavior 信任的排序一致性

    返回: (Kendall τ, Spearman ρ)
    """
    common_nodes = sorted(set(joint_trust.keys()) & set(behavior_trust.keys()))
    if len(common_nodes) < 2:
        return 0.0, 0.0

    j_vals = np.array([joint_trust[n] for n in common_nodes])
    b_vals = np.array([behavior_trust[n] for n in common_nodes])

    return kendall_tau(j_vals, b_vals), spearman_rho(j_vals, b_vals)


def calibration_shift(
    T_B_train: np.ndarray,
    T_B_inference: np.ndarray,
) -> dict:
    """
    绝对校准偏移 — 训练 vs 推理阶段 T_B 分布变化

    返回: {mean_shift, var_shift, ks_statistic}
    """
    mean_shift = float(np.mean(T_B_inference) - np.mean(T_B_train))
    var_shift = float(np.var(T_B_inference) - np.var(T_B_train))

    ks_stat, _ = scipy_stats.ks_2samp(T_B_train, T_B_inference)

    return {
        'mean_shift': mean_shift,
        'var_shift': var_shift,
        'ks_statistic': float(ks_stat),
    }


def compute_false_positive_rate(
    isolated_nodes: List[str],
    honest_nodes: List[str],
) -> float:
    """
    误隔离率: 诚实节点中被错误隔离的比例

    参数:
      isolated_nodes: 被隔离的节点列表
      honest_nodes: 所有诚实节点列表

    返回: 误隔离率 ∈ [0, 1]
    """
    if not honest_nodes:
        return 0.0
    fp_count = sum(1 for n in isolated_nodes if n in honest_nodes)
    return fp_count / len(honest_nodes)


def compute_miss_isolation_rate(
    isolated_nodes: List[str],
    malicious_nodes: List[str],
) -> float:
    """
    漏隔离率: 恶意节点中未被隔离的比例

    返回: 漏隔离率 ∈ [0, 1]
    """
    if not malicious_nodes:
        return 0.0
    missed = sum(1 for n in malicious_nodes if n not in isolated_nodes)
    return missed / len(malicious_nodes)


def compute_isolation_coverage(
    isolated_nodes: List[str],
    malicious_nodes: List[str],
) -> float:
    """
    隔离覆盖率: 恶意节点中被成功隔离的比例

    返回: 覆盖率 ∈ [0, 1]
    """
    if not malicious_nodes:
        return 0.0
    covered = sum(1 for n in malicious_nodes if n in isolated_nodes)
    return covered / len(malicious_nodes)


def attack_window_analysis(
    T_J_timeline: Dict[str, List[float]],
    attack_start_cycle: int,
    threshold: float = 0.3,
    malicious_nodes: Optional[List[str]] = None,
) -> dict:
    """
    攻击窗口分析: 从攻击开始到节点被隔离的延迟（控制周期数）

    返回: {node_name: isolation_latency}
    """
    if malicious_nodes is None:
        malicious_nodes = list(T_J_timeline.keys())

    latencies = {}
    for node in malicious_nodes:
        timeline = T_J_timeline.get(node, [])
        isolated_at = None
        for i in range(attack_start_cycle, len(timeline)):
            if timeline[i] < threshold:
                isolated_at = i
                break
        if isolated_at is not None:
            latencies[node] = isolated_at - attack_start_cycle
        else:
            latencies[node] = -1  # 未被隔离

    return latencies


def identity_trust_lift_analysis(
    T_B_values: Dict[str, float],
    T_J_values: Dict[str, float],
    threshold: float = 0.3,
    malicious_nodes: Optional[List[str]] = None,
) -> Tuple[float, List[Tuple[str, float, float, float]]]:
    """
    身份信任抬升分析

    计算恶意节点中被身份分量抬升至阈值以上的漏隔离率。

    返回: (漏隔离率, [(节点, T_B, T_J, 抬升量)])
    """
    if malicious_nodes is None:
        malicious_nodes = list(T_B_values.keys())

    lift_details = []
    missed = 0
    for node in malicious_nodes:
        T_B = T_B_values.get(node, 0.0)
        T_J = T_J_values.get(node, 0.0)
        lift = T_J - T_B
        lift_details.append((node, T_B, T_J, lift))
        if T_B < threshold and T_J >= threshold:
            missed += 1

    miss_rate = missed / len(malicious_nodes) if malicious_nodes else 0.0
    return miss_rate, lift_details


def trust_distribution_stats(values: np.ndarray) -> dict:
    """信任分分布统计"""
    return {
        'mean': float(np.mean(values)),
        'std': float(np.std(values)),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
        'median': float(np.median(values)),
        'q25': float(np.percentile(values, 25)),
        'q75': float(np.percentile(values, 75)),
        'below_threshold_0_3': float(np.mean(values < 0.3)),
        'below_threshold_0_5': float(np.mean(values < 0.5)),
    }


def statistical_significance_test(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    alternative: str = "two-sided",
) -> dict:
    """
    统计显著性检验 — 对比两组样本

    同时执行:
      - 独立样本 t-test (参数检验，假设正态分布)
      - Wilcoxon rank-sum test (非参数检验，不假设分布)
      - Cohen's d 效应量

    参数:
      samples_a: 方法 A 的多种子结果 (如 Joint 的覆盖率)
      samples_b: 方法 B 的多种子结果 (如 Behavior-only 的覆盖率)
      alternative: "two-sided" | "greater" | "less"

    返回: {
        t_statistic, t_pvalue,
        u_statistic, u_pvalue,
        cohens_d, effect_size_interpretation,
        mean_diff, mean_a, mean_b,
        std_a, std_b,
    }
    """
    if len(samples_a) < 2 or len(samples_b) < 2:
        return {
            "error": "每组至少需 2 个样本",
            "t_statistic": None, "t_pvalue": None,
            "u_statistic": None, "u_pvalue": None,
            "cohens_d": None, "effect_size_interpretation": None,
        }

    mean_a = float(np.mean(samples_a))
    mean_b = float(np.mean(samples_b))
    std_a = float(np.std(samples_a, ddof=1))
    std_b = float(np.std(samples_b, ddof=1))
    mean_diff = mean_a - mean_b

    # 独立样本 t-test
    t_stat, t_p = scipy_stats.ttest_ind(samples_a, samples_b, alternative=alternative)

    # Wilcoxon rank-sum test (Mann-Whitney U)
    u_stat, u_p = scipy_stats.mannwhitneyu(
        samples_a, samples_b, alternative=alternative
    )

    # Cohen's d (合并标准差)
    pooled_std = np.sqrt(
        ((len(samples_a) - 1) * std_a**2 + (len(samples_b) - 1) * std_b**2)
        / (len(samples_a) + len(samples_b) - 2)
    )
    cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0.0

    # 效应量解释 (Cohen, 1988)
    abs_d = abs(cohens_d)
    if abs_d < 0.2:
        effect_interp = "negligible"
    elif abs_d < 0.5:
        effect_interp = "small"
    elif abs_d < 0.8:
        effect_interp = "medium"
    else:
        effect_interp = "large"

    return {
        "t_statistic": float(t_stat),
        "t_pvalue": float(t_p),
        "u_statistic": float(u_stat),
        "u_pvalue": float(u_p),
        "cohens_d": float(cohens_d),
        "effect_size_interpretation": effect_interp,
        "mean_diff": float(mean_diff),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "std_a": std_a,
        "std_b": std_b,
        "n_a": len(samples_a),
        "n_b": len(samples_b),
    }


def paired_significance_test(
    before: np.ndarray,
    after: np.ndarray,
    alternative: str = "two-sided",
) -> dict:
    """
    配对样本显著性检验 — 用于同一实验前后对比

    如: 同一组种子下，添加 L2 约束前后的隔离延迟对比
    """
    if len(before) != len(after) or len(before) < 2:
        return {"error": "配对样本长度需一致且 ≥ 2"}

    diffs = after - before
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))

    # 配对 t-test
    t_stat, t_p = scipy_stats.ttest_rel(before, after, alternative=alternative)

    # Wilcoxon signed-rank test
    w_stat, w_p = scipy_stats.wilcoxon(before, after, alternative=alternative)

    # Cohen's d_z (配对版本)
    cohens_dz = mean_diff / std_diff if std_diff > 0 else 0.0

    abs_d = abs(cohens_dz)
    if abs_d < 0.2:
        effect_interp = "negligible"
    elif abs_d < 0.5:
        effect_interp = "small"
    elif abs_d < 0.8:
        effect_interp = "medium"
    else:
        effect_interp = "large"

    return {
        "t_statistic": float(t_stat),
        "t_pvalue": float(t_p),
        "w_statistic": float(w_stat),
        "w_pvalue": float(w_p),
        "cohens_dz": float(cohens_dz),
        "effect_size_interpretation": effect_interp,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "n": len(before),
    }
