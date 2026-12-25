"""取数分辨率由对比窗长度推出，代码里不写秒数（delta_rca；零 LLM / 零网络 / 零 GT）。

锁语义：
  1. 对比窗长度是系统事实，只在接入事实文件里声明一处（synthesis.comparison_window；本系统 5m）。
  2. 取数步长 = 对比窗 ÷ 每窗采样点数（20）；平滑跨度 = min(平滑点数（4）× 步长, 对比窗 ÷ 4)。
     这套数据上算出来是 15 秒和 60 秒，与此前写死的数相同；换了对比窗，两个数跟着变。
  3. 第二层取数与第三层盲扫用同一个步长、同一个平滑点数，都从对比窗声明推出；声明缺失或写法不对直接报错。
  4. 模型可见的盲扫图例随平滑跨度生成：60 秒跨度下与冻结指纹逐字相同。
  5. 运行时代码（policy / fetch / metric_sweep）不出现写死的采样秒数；policy 与盲扫代码不出现浮点字面量。
"""
from __future__ import annotations

import hashlib
import io
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca import policy as P                                                   # noqa: E402
from delta_rca.adapter import declared_comparison_window, load_adapter               # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, fetch_session_telemetry       # noqa: E402
from delta_rca.stage3_rerank import metric_sweep as M                               # noqa: E402
from delta_rca.stage3_rerank import routing as R                                    # noqa: E402

T0, T1 = "2026-11-10T16:16:00Z", "2026-11-10T16:20:00Z"          # 一段 4 分钟的对比窗
B0 = "2026-11-10T16:12:00Z"                                       # 等长基线窗


def _fp(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def test_step_and_smoothing_follow_the_comparison_window():
    assert (P.POINTS_PER_WINDOW, P.SMOOTHING_POINTS, P.SMOOTHING_WINDOW_SHARE) == (20, 4, 4)
    assert (P.query_step_s(300), P.smoothing_span_s(300), P.smoothing_stride(300)) == (15, 60, 4)    # 本系统：5 分钟对比窗
    assert (P.query_step_s(60), P.smoothing_span_s(60), P.smoothing_stride(60)) == (3, 12, 4)        # 1 分钟对比窗
    assert (P.query_step_s(1800), P.smoothing_span_s(1800), P.smoothing_stride(1800)) == (90, 360, 4)
    for window in (45, 61, 120, 301, 425, 3600):                   # 任何对比窗：平滑不超过窗的四分之一，至少跨 1 个点
        step, span = P.query_step_s(window), P.smoothing_span_s(window)
        assert step >= 1 and window // step >= P.POINTS_PER_WINDOW  # 向下取整：采样点只多不少
        assert span <= window // P.SMOOTHING_WINDOW_SHARE and P.smoothing_stride(window) >= 1
    with pytest.raises(ValueError, match="对比窗"):
        P.query_step_s(19)
    assert all(isinstance(x, int) for x in (P.POINTS_PER_WINDOW, P.SMOOTHING_POINTS, P.SMOOTHING_WINDOW_SHARE))


def test_prom_client_derives_its_step_from_the_declared_comparison_window():
    assert PromClient("http://prom.invalid", comparison_window="5m").step == "15s"
    assert PromClient("http://prom.invalid", comparison_window="1m").step == "3s"
    explicit = PromClient("http://prom.invalid", comparison_window="5m", step="60s")     # 显式给步长仍然优先
    assert explicit.step == "60s" and explicit.step_seconds == 60
    with pytest.raises(ValueError, match="步长"):
        _ = PromClient("http://prom.invalid", step="1m").step_seconds
    with pytest.raises(ValueError, match="时长"):
        _ = PromClient("http://prom.invalid", comparison_window="5 minutes")


def test_declared_comparison_window_is_read_from_the_facts_file_and_fails_fast(tmp_path):
    assert declared_comparison_window() == "5m"                    # 不给路径：读仓库里的接入事实文件
    assert PromClient("http://prom.invalid").step == f"{P.query_step_s(300)}s"
    bad = tmp_path / "plumbing.yaml"
    bad.write_text("schema: delta_rca.adapter@v2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="comparison_window"):
        _ = declared_comparison_window(bad)


def test_fetch_and_sweep_use_the_derived_step_and_stride():
    seen: dict = {}

    class FakeProm:
        def __init__(self):
            self.step = PromClient("http://prom.invalid", comparison_window="5m").step
            self.step_seconds = P.query_step_s(300)
            self.smoothing_stride = P.smoothing_stride(300)

        def query_range(self, expr, start, end):
            seen.setdefault("queried", []).append((start, end, self.step))
            return [{"metric": {"__name__": "raw_ops_total"},
                     "values": [[str(1_700_000_000 + 15 * i), str(30 * i)] for i in range(41)]}]

    real_rate = M.counter_rate_values
    M.counter_rate_values = lambda pairs, stride: (seen.__setitem__("stride", stride), real_rate(pairs, stride))[1]
    try:
        adp = load_adapter()
        fetch_session_telemetry({"start": T0, "end": T1}, ["svc-a"], FakeProm(), None, adapter=adp)
        assert seen["queried"] and all(x == (B0, T1, "15s") for x in seen["queried"])      # 第二层：查询区间与步长同旧

        seen.clear()
        M.sweep_service_metrics(FakeProm(), "svc-a", adp, b0=B0, t0=T0, t1=T1, exclude_names=set())
    finally:
        M.counter_rate_values = real_rate
    assert seen["stride"] == P.smoothing_stride(300) == 4            # 第三层盲扫：平滑 4 个点（60 秒）
    assert all(x[:2] == (B0, T1) for x in seen["queried"])
    assert M.smoothing_span() == 60


def test_sweep_legend_follows_the_smoothing_span_and_stays_frozen_at_sixty_seconds():
    assert R.SWEEP_LEGEND_FINGERPRINT == "b538ece3d470" and _fp(R.SWEEP_HEAD + R.sweep_legend(60)) == "b538ece3d470"
    assert R.MULTIMODAL_LEGEND_FINGERPRINT == "0cc357e746f2" and _fp(R.multimodal_legend(60)) == "0cc357e746f2"
    assert "smoothed 60s rate" in R.sweep_legend(60) and "smoothed 60s rate" in R.multimodal_legend(60)
    # 换了平滑跨度：图例里的秒数跟着变（也就成了新的模型可见文本）
    assert "smoothed 120s rate" in R.sweep_legend(120) and _fp(R.SWEEP_HEAD + R.sweep_legend(120)) != "b538ece3d470"
    assert "smoothed 120s rate" in R.multimodal_legend(120)


def _number_tokens(path: Path) -> list[str]:
    toks = tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline)
    return [t.string for t in toks if t.type == tokenize.NUMBER]


def test_runtime_code_carry_no_written_sampling_seconds_or_floats():
    policy_py, sweep_py, fetch_py = (ROOT / "delta_rca/policy.py", ROOT / "delta_rca/stage3_rerank/metric_sweep.py",
                                     ROOT / "delta_rca/stage2_distill/fetch.py")
    for py in (policy_py, sweep_py):
        floats = [t for t in _number_tokens(py) if "." in t or "e" in t.lower()]
        assert not floats, f"{py.name} 不允许浮点字面量：{floats}"
        assert not ({"15", "60"} & set(_number_tokens(py))), f"{py.name} 不允许写死采样秒数"
    for py in (policy_py, sweep_py, fetch_py):
        src = py.read_text(encoding="utf-8")
        for token in ('"15s"', "60s", "COUNTER_STRIDE", "QUERY_STEP_S"):
            assert token not in src, f"{py.name} 残留 {token}"
