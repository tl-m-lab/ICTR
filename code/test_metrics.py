"""
验证新增统计检验函数的正确性

测试内容:
  1. statistical_significance_test — 独立样本检验
  2. paired_significance_test — 配对样本检验
  3. 边界情况处理
"""
import sys
import numpy as np
from pathlib import Path

PROJ_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJ_ROOT / "experiments" / "code"))

from utils.metrics import statistical_significance_test, paired_significance_test


def test_statistical_significance():
    """测试独立样本统计检验"""
    print("=" * 60)
    print("测试 1: statistical_significance_test (独立样本)")
    print("=" * 60)

    # 模拟论文中的关键对比数据 (5 seeds)
    # Joint vs Behavior-only: Revocation ΔT^J
    joint_delta = np.array([0.35, 0.36, 0.36, 0.37, 0.36])  # Joint
    beh_delta = np.array([0.00, 0.00, -0.01, 0.00, 0.00])   # Behavior-only

    result = statistical_significance_test(joint_delta, beh_delta)

    print(f"\n对比: Joint Revocation ΔT vs Behavior-only ΔT")
    print(f"  Joint:     mean={result['mean_a']:.3f}, std={result['std_a']:.3f}, n={result['n_a']}")
    print(f"  Behavior:  mean={result['mean_b']:.3f}, std={result['std_b']:.3f}, n={result['n_b']}")
    print(f"  t-test:    t={result['t_statistic']:.2f}, p={result['t_pvalue']:.2e}")
    print(f"  Wilcoxon U: U={result['u_statistic']:.1f}, p={result['u_pvalue']:.2e}")
    print(f"  Cohen's d: d={result['cohens_d']:.2f} ({result['effect_size_interpretation']})")

    assert result['t_pvalue'] < 0.001, "p值应显著小于0.001"
    assert abs(result['cohens_d']) > 5.0, "效应量应很大"
    print("  ✅ 通过")

    # 测试 2: L1+L2 vs Behavior-only 隔离延迟
    print(f"\n对比: L1+L2 Latency vs Behavior-only Latency")
    l1l2_latency = np.array([8.7, 8.1, 9.2, 8.5, 9.0])
    beh_latency = np.array([22.9, 21.5, 24.1, 22.0, 23.8])

    result2 = statistical_significance_test(l1l2_latency, beh_latency)
    print(f"  L1+L2:     mean={result2['mean_a']:.1f}, std={result2['std_a']:.1f}")
    print(f"  Behavior:  mean={result2['mean_b']:.1f}, std={result2['std_b']:.1f}")
    print(f"  t-test:    t={result2['t_statistic']:.2f}, p={result2['t_pvalue']:.2e}")
    print(f"  Cohen's d: d={result2['cohens_d']:.2f} ({result2['effect_size_interpretation']})")

    assert result2['t_pvalue'] < 0.001, "延迟差异应极显著"
    assert result2['cohens_d'] < -5.0, "效应量应为大负值"
    print("  ✅ 通过")

    # 测试 3: 边界情况 — 样本量不足
    print(f"\n测试边界: 样本量不足")
    small_a = np.array([1.0])
    small_b = np.array([0.5])
    result3 = statistical_significance_test(small_a, small_b)
    assert "error" in result3, "应返回错误信息"
    print(f"  结果: {result3['error']}")
    print("  ✅ 通过")


def test_paired_significance():
    """测试配对样本统计检验"""
    print("\n" + "=" * 60)
    print("测试 2: paired_significance_test (配对样本)")
    print("=" * 60)

    # 模拟同一组种子下，添加L2前后的延迟变化
    before_l2 = np.array([22.9, 21.5, 24.1, 22.0, 23.8])  # Behavior-only
    after_l2 = np.array([8.7, 8.1, 9.2, 8.5, 9.0])        # L1+L2

    result = paired_significance_test(before_l2, after_l2)

    print(f"\n对比: 添加L2前后的隔离延迟 (同一组5 seeds)")
    print(f"  Before: mean={np.mean(before_l2):.1f}, std={np.std(before_l2, ddof=1):.1f}")
    print(f"  After:  mean={np.mean(after_l2):.1f}, std={np.std(after_l2, ddof=1):.1f}")
    print(f"  Mean diff: {result['mean_diff']:.1f} cycles")
    print(f"  Paired t-test: t={result['t_statistic']:.2f}, p={result['t_pvalue']:.2e}")
    print(f"  Wilcoxon signed-rank: W={result['w_statistic']:.1f}, p={result['w_pvalue']:.2e}")
    print(f"  Cohen's d_z: d={result['cohens_dz']:.2f} ({result['effect_size_interpretation']})")

    assert result['t_pvalue'] < 0.001, "配对差异应极显著"
    assert abs(result['cohens_dz']) > 5.0, "配对效应量应很大"
    print("  ✅ 通过")

    # 测试边界: 长度不匹配
    print(f"\n测试边界: 长度不匹配")
    result2 = paired_significance_test(
        np.array([1, 2, 3]),
        np.array([1, 2])
    )
    assert "error" in result2, "应返回错误信息"
    print(f"  结果: {result2['error']}")
    print("  ✅ 通过")


def test_effect_size_interpretation():
    """测试效应量解释的正确性 — 直接验证分类边界"""
    print("\n" + "=" * 60)
    print("测试 3: 效应量解释边界")
    print("=" * 60)

    # 直接构造两组数据使 Cohen's d 精确落在目标区间
    # 使用 std=1, n=100 的固定配置，通过控制 mean_diff 来控制 d
    np.random.seed(42)
    n = 100
    base = np.random.normal(0, 1, n)

    test_cases = [
        # (mean_diff, expected)
        (0.10, "negligible"),   # d ≈ 0.10  (< 0.2)
        (0.35, "small"),        # d ≈ 0.35  (0.2 ~ 0.5)
        (0.65, "medium"),       # d ≈ 0.65  (0.5 ~ 0.8)
        (1.00, "large"),        # d ≈ 1.00  (> 0.8)
    ]

    for diff, expected in test_cases:
        a = base + diff
        b = base.copy()

        result = statistical_significance_test(a, b)
        actual = result['effect_size_interpretation']
        d_val = abs(result['cohens_d'])
        print(f"  d≈{d_val:.2f} → {actual} (expected: {expected})")
        assert actual == expected, f"效应量解释错误: {actual} != {expected} (d={d_val:.2f})"

    print("  ✅ 全部通过")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("统计检验函数验证套件")
    print("=" * 60)

    test_statistical_significance()
    test_paired_significance()
    test_effect_size_interpretation()

    print("\n" + "=" * 60)
    print("✅ 所有测试通过")
    print("=" * 60)
