"""B 统计通路面单测（delta_rca 第一层；合成序列，零 Prometheus、零 GT）。

锁语义：复原分数的降序 = robust_scorer 名次 / 列→服务归约取最优列 /
列集不一致 fail-fast / 输出路径隔离守卫。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from baro.root_cause_analysis import robust_scorer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.stage1_nomination.statistical import (  # noqa: E402
    _guard_out, reduce_to_services, robust_scores)


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 40
    return pd.DataFrame({
        "time": np.arange(n),
        "a_cpu": rng.normal(size=n), "a_mem": rng.normal(size=n),
        "b_cpu": np.r_[rng.normal(size=10), rng.normal(size=30) + 20.0],   # 第 10 行起跳变
        "b_mem": rng.normal(size=n),
        "c_cpu": rng.normal(size=n), "c_mem": rng.normal(size=n),
    })


def test_robust_scores_follow_scorer_ranks():
    df = _frame()
    ranks = robust_scorer(df, inject_time=10)["ranks"]
    sc = robust_scores(df, 10)
    assert set(sc) == set(ranks)                              # 列集一致
    assert sorted(sc, key=lambda c: -sc[c]) == ranks          # 分数降序即名次
    assert ranks[0] == "b_cpu"                                # 跳变列置顶


def test_reduce_to_services_best_column():
    df = _frame()
    ranks = robust_scorer(df, inject_time=10)["ranks"]
    ranking, scores = reduce_to_services(ranks, robust_scores(df, 10))
    assert ranking[0] == "b"
    assert scores["b"] == max(robust_scores(df, 10)["b_cpu"], robust_scores(df, 10)["b_mem"])
    with pytest.raises(ValueError):
        reduce_to_services(["a_cpu"], {"a_cpu": 1.0, "b_cpu": 2.0})


def test_guard_out_isolation():
    assert _guard_out(ROOT / "delta_rca/outputs/x").parts[-2:] == ("outputs", "x")
    with pytest.raises(ValueError):
        _guard_out(ROOT / "outputs/x")                        # 现役 outputs/ 禁写
    with pytest.raises(ValueError):
        _guard_out(ROOT / "baselines/baro/x")
