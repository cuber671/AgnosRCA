"""盲扫不再按名字跳过时间类指标：按数值认「值就是时间」（delta_rca；零 LLM / 零网络 / 零 GT）。

锁语义：
  1. 按名字跳过的只留 Prometheus 协议的部分：带冒号的预聚合记录规则与 _bucket / _info / _created 后缀；
     手列的时间类后缀（_last_seen / _timestamp_seconds / _start_time_seconds / _time_seconds）删除。
  2. 「值就是时间」按数值认定：值 × 某个标准时间单位后与采样钟同量级，且每次变化后的新值都落在采样时刻的
     一个取数步长内——时钟每次采样变到当下；事件 / 启动时刻只在事件发生时变到当下；窗内不变的常量时刻同样认定。
  3. 行为不是逐字节不变（用户 2026-12-10 拍板接受）：全部可评估序列离线实测，v8 正式目录 1562 行盲扫栏 3 行
     不同、手写目录 1 行不同；残余来自「窗内刚跳变过、跳到的时刻离采样时刻超过一个步长」的时间戳（如垃圾回收时刻）。
  4. 盲扫汇总把时间类序列排除在外；普通计数器 / 量表不受影响；容差 = 取数步长，由客户端声明推出。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.stage3_rerank import metric_sweep as M                               # noqa: E402

T0, STEP = 1_700_000_000.0, 15.0


def _series(name: str, values, t0=T0, step=STEP):
    return {"metric": {"__name__": name},
            "values": [[repr(t0 + step * i), repr(v)] for i, v in enumerate(values)]}


def test_by_name_only_the_protocol_part_is_skipped():
    for name in ("http_requests_bucket", "go_memstats_info", "process_created", "level:metric:ops", ""):
        assert M.is_skipped_raw_metric(name), name
    for name in ("now_seconds", "last_gc_time_seconds", "process_start_time_seconds", "container_last_seen",
                 "ALERTS_FOR_STATE", "http_errors_total"):
        assert not M.is_skipped_raw_metric(name), name


def test_time_like_values_recognize_clocks_and_timestamps_by_value():
    clock = [(T0 + STEP * i, T0 + STEP * i + (i % 2)) for i in range(20)]                    # 时钟：每点都变到当下
    start_time = [(T0 + STEP * i, T0 - 86_400) for i in range(20)]                           # 窗内不变的启动时刻
    alerts_for_state = [(T0 + STEP * i, T0 - 3_600) for i in range(20)]                      # 窗内不变的告警触发时刻
    jump_at = T0 + STEP * 10
    event_time = [(T0 + STEP * i, T0 - 3_600 if i < 10 else jump_at) for i in range(20)]     # 事件时刻：变到当下
    counter = [(T0 + STEP * i, 5.0 * i + 1) for i in range(20)]                              # 普通计数器
    gauge = [(T0 + STEP * i, 1_000_000.0 + 0.5 * i) for i in range(20)]                      # 普通量表
    lagged_jump = [(T0 + STEP * i, T0 - 3_600 if i < 10 else T0 + STEP * 10 - 3_600) for i in range(20)]
    for pairs, expect, label in ((clock, True, "时钟"), (start_time, True, "启动时刻"),
                                 (alerts_for_state, True, "告警触发时刻"), (event_time, True, "事件时刻"),
                                 (counter, False, "计数器"), (gauge, False, "量表"),
                                 (lagged_jump, False, "跳到旧时刻的时间戳")):
        assert M.is_time_like_values(pairs, tol_s=15) is expect, label


def test_summarize_leaves_time_like_series_out_of_the_cell():
    raw = [
        _series("now_seconds", [T0 + STEP * i + (i % 2) for i in range(41)]),                # 时钟：每点都在变
        _series("ALERTS_FOR_STATE", [T0 - 3_600] * 41),                                      # 常量时刻
        _series("http_errors_total", [3.0] * 30 + [3.0 + 2.0 * (i - 29) for i in range(30, 41)]),   # 真变化
        _series("jvm_gc_bucket", [1.0] * 41),                                                # 协议后缀：按名字跳
    ]
    res = M.summarize_raw_series(raw, t0_epoch=T0 + STEP * 20, stride=4, step_s=15, exclude_names=frozenset())
    assert res["n_series_eval"] == 1
    assert [it["metric"] for it in res["items"]] == ["http_errors_total"]
    assert "http_errors_total" in res["cell"] and "now_seconds" not in res["cell"]


def test_sweep_service_metrics_takes_the_tolerance_from_the_client():
    seen: list = []
    real = M.is_time_like_values

    def spy(pairs, *, tol_s):
        seen.append(tol_s)
        return real(pairs, tol_s=tol_s)

    class FakeProm:
        step_seconds = 15
        smoothing_stride = 4

        def query_range(self, expr, start, end):
            return [_series("now_seconds", [T0 - 300 + STEP * i for i in range(41)], t0=T0 - 300),
                    _series("ops_total", [15.0 * i for i in range(20)] + [300.0 + 30.0 * (i - 20) for i in range(20, 41)],
                            t0=T0 - 300)]

    adapter = type("A", (), {"job_aliases": {}, "metrics": [], "pod_info_query": ""})()
    M.is_time_like_values = spy
    try:
        out = M.sweep_service_metrics(FakeProm(), "svc-a", adapter, b0="2023-11-14T22:08:20Z",
                                      t0="2023-11-14T22:13:20Z", t1="2023-11-14T22:23:35Z",
                                      exclude_names=set())
    finally:
        M.is_time_like_values = real
    assert seen and all(x == 15 for x in seen)                  # 容差 = 客户端的取数步长
    assert out["n_series_eval"] == 1 and "ops_total" in out["cell"]
