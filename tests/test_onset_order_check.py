"""信号级「谁先变」离线核对脚本单元测试（delta_rca/eval；全离线，零 LLM / ES / Prom；GT 用合成字典）。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.eval.onset_order_check import (                                     # noqa: E402
    STEP_S, alert_compare, case_max_fault, compare, matched_series, onset_tables, series_onset, service_onset,
)

FLAT = [1.0] * 21


def _svc(onset_s, why="ok", gapped=False):
    return {"onset_s": onset_s, "why": why, "gapped": gapped, "n": 1}


def test_series_onset_is_the_first_point_outside_the_baseline_range():
    assert series_onset(FLAT, [1.0, 1.0, 2.0, 3.0, 4.0]) == {"onset_s": 2 * STEP_S, "why": "ok", "n_fault": 5}
    assert series_onset(FLAT, [0.0, 0.0, 1.0], persist=2) == {"onset_s": 0, "why": "ok", "n_fault": 3}       # 向下离开范围也算
    # 从零出现：基线全是 0，第一个非零点就是起点
    assert series_onset([0.0] * 21, [0.0, 0.0, 0.5, 0.6])["onset_s"] == 2 * STEP_S
    # persist：只离开一个点又回来不算，要连着离开
    assert series_onset(FLAT, [1.0, 9.0, 1.0, 9.0, 9.0], persist=2)["onset_s"] == 3 * STEP_S
    assert series_onset(FLAT, [9.0, 1.0, 1.0], persist=2)["why"] == "never_left"
    # 没离开过范围 / 基线点数不足 / 缺点（非有限值）打断连续
    assert series_onset([1.0, 1.2] * 10 + [1.0], [1.1, 1.05, 1.15]) == {"onset_s": None, "why": "never_left", "n_fault": 3}
    assert series_onset([1.0], [2.0, 2.0])["why"] == "base_short"
    assert series_onset(FLAT, [2.0, math.nan, 2.0, 2.0], persist=2) == {"onset_s": 2 * STEP_S, "why": "ok", "n_fault": 3}


def _cand(svc, own=(), onset=None, alert=None):
    """（候选行, 该服务的缓存序列）：候选行里每条自身变化的 base / fault 与序列均值对得上。"""
    deltas = [{"signal": s, "base": 1.0, "fault": round(sum(onset) / len(onset), 4)} for s in own]
    cand = {"service": svc, "own_deltas": deltas, "stage1": {"bearing": alert is not None, "first_onset": alert}}
    return cand, {svc: {s: [{"base": [1.0] * 21, "fault": list(onset)}] for s in own}}


def test_service_onset_pairs_matched_series_and_flags_gaps():
    metrics = {"svc-a": {"cpu": [{"base": [1.0] * 21, "fault": [1.0, 1.0, 9.0, 9.0]}]},
               "svc-b": {"cpu": [{"base": [1.0] * 21, "fault": [1.0, 1.0, 1.0, 9.0]}]},
               "svc-c": {"cpu": [{"base": [2.0] * 21, "fault": [5.0, 5.0, 5.0, 5.0]}]}}
    assert case_max_fault(metrics) == 4
    da = {"signal": "cpu", "base": 1.0, "fault": 5.0}                                   # 与 svc-a 的序列对得上（故障窗均值 (1+1+9+9)/4）
    assert matched_series(metrics, "svc-a", da)["fault"][0] == 1.0
    assert matched_series(metrics, "svc-b", da) is None                                 # 同名信号但均值对不上
    assert matched_series(metrics, "svc-zzz", da) is None
    assert service_onset(metrics, "svc-a", [da], persist=2, max_fault=4) == _svc(2 * STEP_S)
    assert service_onset(metrics, "svc-a", [{"signal": "mem", "base": 0.0, "fault": 0.0}], persist=2, max_fault=4)["why"] == "no_series"
    short = service_onset({"svc-a": {"cpu": [{"base": [1.0] * 21, "fault": [9.0, 9.0]}]}}, "svc-a",
                           [{"signal": "cpu", "base": 1.0, "fault": 9.0}], persist=2, max_fault=4)
    assert short["onset_s"] == 0 and short["gapped"] is True                            # 缺点：起点只是时间的下界
    assert compare(_svc(0), _svc(STEP_S)) == "a_earlier" and compare(_svc(STEP_S), _svc(0)) == "a_later"
    assert compare(_svc(STEP_S), _svc(STEP_S)) == "same"
    assert compare(_svc(None), _svc(0)) == "a_none" and compare(_svc(0), _svc(None)) == "b_none"
    assert compare(_svc(None), _svc(None)) == "both_none"


def test_onset_tables_count_pairs_errors_and_controls_by_ledger_side(monkeypatch):
    import delta_rca.eval.onset_order_check as m
    monkeypatch.setattr(m, "inspected_as_of", lambda *a, **k: frozenset({"session-000002"}))
    ca, ma = _cand("svc-tc", own=["cpu"], onset=[1.0, 9.0, 9.0, 9.0], alert="2026-11-10T16:17:00Z")
    cb, mb = _cand("svc-x", own=["cpu"], onset=[1.0, 1.0, 1.0, 9.0], alert="2026-11-10T16:16:30Z")   # 比真因晚变、比真因早告警
    cc, mc = _cand("svc-y", own=["cpu"], onset=[9.0, 9.0, 9.0, 9.0])                                # 没告警、比真因早变
    cd, _ = _cand("svc-z")                                                                            # 自身没有变化：不进配对
    metrics = {**ma, **mb, **mc}

    def case(sid, ranking):
        return {"session_id": sid, "stage2": {"candidates": [ca, cb, cc, cd]}, "metrics": metrics, "ranking": ranking}

    gt = {"session-000001": "svc-tc", "session-000002": "svc-tc", "session-000003": "svc-none"}
    res = onset_tables([case("session-000001", ["svc-x", "svc-tc", "svc-y"]),                       # 排错：选中 svc-x
                        case("session-000002", ["svc-tc", "svc-y", "svc-x"]),                        # 排对（读过的案）：第 2 名 svc-y
                        case("session-000003", ["svc-x"])], gt, persist=1)
    pair = res["counts"]["pair"]
    assert (pair["没读过"]["a_earlier"], pair["没读过"]["a_later"], pair["没读过"]["same"]) == (1, 1, 0)
    assert (pair["读过"]["a_earlier"], pair["读过"]["a_later"]) == (1, 1)                             # 两案配对结果相同，只是栏不同
    assert res["counts"]["error"]["没读过"]["a_earlier"] == 1 and res["counts"]["error"]["没读过"]["_reliable"] == 1
    assert res["counts"]["alert_error"]["没读过"]["a_later"] == 1                                   # 信号上真因先变，告警上真因后报
    assert res["counts"]["right"]["读过"]["a_later"] == 1 and res["counts"]["right"]["读过"]["_cause_onset"] == 1
    assert res["counts"]["alert_right"]["读过"]["b_none"] == 1                                      # 对照里第 2 名没有告警
    assert alert_compare(ca, {"stage1": {"bearing": False}}) == "b_none"
