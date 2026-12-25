"""「只摆事实」表与配套提示词单测（delta_rca 第二层 + 第三层提示词；零阈值、纯合成数据、零 LLM/GT）。

锁语义：
1. 零阈值连续变化尺度：连续序列 = |delta| / max(|base|, base_std)，聚合标量 = |delta| / |base|，
   计数 = 泊松 z，依赖调用错误 = 条件二项 rate_z。完全没变的平线不列只报数；哪怕变化很小也保留在数据里。
3. 三类事实不混排：触 0 事件单列 [reached 0] 排在行首并写明故障窗最小值触 0；可比信号按显著性降序
   （指标 = 均值变化 ÷ 基线标准差，计数 = 泊松 z；没有分布的聚合标量排在后面按幅度降序）在 OWN_CHARS
   预算内尽量列，装不下从尾部起整体省略并写明「(+N less significant not listed)」；基线为 0（从零出现）
   单独归入 [from 0] 排在可比信号后面并受 FROM_ZERO_CHARS 预算约束，既不硬编假分数、也不被微小漂移挤掉。
   有基线离散度的指标事实都带 zN.N（均值变化 ÷ 基线标准差）；基线完全平稳（std=0）与聚合标量没有 z。
4. 只摆事实、唯一实现、旧产物 fail-fast、三处提示词纯 ASCII 且无判决词 / 无 'same' / 无门控。
6. 声明的状态事件（重启）：重启计数上升 / uptime 量表重置 = RESTARTED 事件（[restarted]，排 [reached 0] 之后、
   可比段之前），不与渐变比大小（幅度 None）；补盲排序里与触 0 同为事件型优先。
5. 调用传播方向：第 9 列「callee notes」对第 8 列里每个池内被调方，复述它自己那一行里的事实（被调方触 0 标 [reached 0]；
   有几条来自候选的调用边进来也变了、最大变化多少），同一被调方只写一次；与调用边各用各的预算（调用边一条不少）；
   只复述、不下判决；池外调用方匿名不计数，池外被调方没有行可引、不列。
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.stage2_distill import table as T                                       # noqa: E402
from delta_rca.stage2_distill.delta import CHANGED, FLAT, count_z, series_delta       # noqa: E402
from delta_rca.stage2_distill.run_stage2 import run_stage2_case                       # noqa: E402
from delta_rca.stage2_distill.table import TABLE_VIEW, render_table                   # noqa: E402
from delta_rca.stage3_rerank.probed_rerank import (                                   # noqa: E402
    build_final_prompt_with_probes, build_probe_or_rank_prompt, rerank_probed_llm,
)
from delta_rca.stage3_rerank.prompt import (                                      # noqa: E402
    PROMPT_HEAD, build_rerank_prompt, build_rerank_table, evidence_rules,
)
from delta_rca.stage3_rerank.rerank import rerank_llm                                 # noqa: E402
from delta_rca.stage3_rerank.run_stage3 import run_stage3_case                        # noqa: E402

MEMBERS = ["api-gateway", "auth-service", "finance-service", "mysql", "fisco-bcos", "nacos", "mysqld-exporter"]
ROLES = {
    "api-gateway": "business", "auth-service": "business", "finance-service": "business",
    "mysql": "platform", "fisco-bcos": "platform", "nacos": "platform", "mysqld-exporter": "infra",
}
CAND_FLAGS = {m: (m != "mysqld-exporter") for m in MEMBERS}
T1 = "2026-11-10T16:16:00Z"

VERDICT_WORDS = ("NEW", "SURGE", "ZERO_DIP", "SATURATION", "DROP", "CHRONIC", "QUIET", "NO_DATA", "FLAT",
                 "STRONG_DELTA", "MODERATE_DELTA", "VICTIM_ONLY", "pre-existing", "mild-rise",
                 "rate-insignificant", "no-baseline", "in_err", "out_err", "own_NEW", "UP", "DOWN")


def _no_verdict_words(text: str) -> list[str]:
    hits = [w for w in VERDICT_WORDS if re.search(rf"(?<![A-Za-z_]){re.escape(w)}(?![A-Za-z_])", text)]
    if "chronic" in text.lower():
        hits.append("chronic")
    return hits


def _s1_doc(pool_svcs=("api-gateway", "auth-service")):
    pool = [
        {"service": s, "paths": ["A"], "rank": {"A": i + 1, "B": None, "C": None},
         "b_score": None, "bearing": True, "first_onset": "2026-11-10T16:17:00Z",
         "alert_count": 3, "topo_tag": "victim-like"}
        for i, s in enumerate(pool_svcs)
    ]
    return {
        "session_id": "session-999998", "model": "fake", "k": len(pool),
        "pool": pool, "prior_order": list(pool_svcs),
        "gates": {"agree_top1": False, "n_paths_top1": 1},
        "topo": {"tags": {s: "isolated" for s in MEMBERS}},
    }


def _telemetry():
    """auth-service：错误率 0.02->0.038（+0.9x scale）；延迟 0.2->0.28s（+0.4x scale）；请求率 100->101（+0.01x scale，
    也保留在数据里排在后面）；cpu_throttling 0->0.001（从零出现，单独归入 [from 0]）；日志 10->10 平线不列、200->205（z0.35）。
    api-gateway：错误率 0.01->0.0533（+4.33x scale）；错误日志 0->2（z2）；告警日志 0->0 平线。"""
    return {
        "window": {"start": T1, "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": T1},
        "metrics": {
            "auth-service": {
                "http_error_rate": [{"base": [0.010, 0.030, 0.012, 0.028], "fault": [0.036, 0.042, 0.034, 0.040]}],
                "http_latency_p95": [{"base": [0.20, 0.22, 0.18, 0.20], "fault": [0.28, 0.30, 0.26, 0.28]}],
                "http_request_rate": [{"base": [100, 100, 100, 100], "fault": [101, 101, 101, 101]}],
                "cpu_throttling": [{"base": [0, 0, 0, 0], "fault": [0.001, 0.001, 0.001, 0.001]}],
            },
            "api-gateway": {
                "http_error_rate": [{"base": [0.01, 0.01, 0.01], "fault": [0.05, 0.06, 0.05]}],
            },
        },
        "edge_metrics": {}, "dep_traces": {}, "errors": [],
        "logs": {
            "auth-service": {"base_warn": 200, "fault_warn": 205, "base_err": 10, "fault_err": 10},
            "api-gateway": {"base_warn": 0, "fault_warn": 0, "base_err": 0, "fault_err": 2},
        },
        "client_edges": {
            "api-gateway->auth-service": {"base": 0, "fault": 2, "src": "client_span"},
            "api-gateway->finance-service": {"base": 50, "fault": 50, "src": "client_span"},   # 完全平线：不列
        },
    }


def _tel_rich():
    tel = _telemetry()
    tel["dep_traces"]["auth-service"] = {
        "base_total": 1000, "fault_total": 5000, "base_err": 20, "fault_err": 100,   # 等比上涨：rate_z=0 → FLAT
        "base_p95_ms": 120.0, "fault_p95_ms": 1800.0, "base_p99_ms": 200.0, "fault_p99_ms": 1900.0,
    }
    tel["edge_metrics"]["api-gateway->auth-service"] = [{
        "signal": "feign_latency_p95_edge",
        "base": [0.40, 0.42, 0.38, 0.40], "fault": [1.20, 1.30, 1.10, 1.25]}]
    return tel


def _run(tel, **kw):
    return run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS, **kw)


def _row(text: str, svc: str) -> list[str]:
    return next(l for l in text.splitlines() if l.startswith(svc + " | ")).split(" | ")


# ---- 1. 零阈值连续变化尺度 ----

def test_continuous_ruler_has_no_thresholds():
    assert series_delta([100, 100, 100], [140, 140, 140])["change"] == 0.4
    assert series_delta([0.01, 0.01, 0.01], [0.05, 0.06, 0.05])["change"] == pytest.approx(4.3333, abs=1e-4)
    r = series_delta([0, 0, 0], [0.001, 0.001, 0.001])
    assert r["status"] == CHANGED and r["from_zero"] and r["change"] is None and r["magnitude"] is None
    assert series_delta([10, 10, 10], [10, 10, 10])["status"] == FLAT
    assert count_z(0, 2) == 2.0 and count_z(7, 7) is None


def test_lists_and_magnitudes_keep_all_non_flat_changes_and_separate_from_zero():
    doc = _run(_telemetry())
    by = {c["service"]: c for c in doc["candidates"]}
    assert all("changed_quiet" not in c and "delta_class" not in c and "magnitudes" in c for c in doc["candidates"])
    assert "changed_edges" not in doc and "edge_magnitudes" in doc and "flat_total" in doc
    auth = by["auth-service"]
    # 可比变化按统一尺子降序：错误率（0.9）> 延迟（0.4）> 告警日志（0.025）> 请求速率（0.01）；从零出现的 cpu_throttling 排后
    assert [x["signal"] for x in auth["own_deltas"]] == [
        "http_error_rate", "http_latency_p95", "warn_logs", "http_request_rate", "cpu_throttling",
    ]
    m = auth["magnitudes"]
    assert m["http_error_rate"] == pytest.approx(0.9) and m["http_latency_p95"] == pytest.approx(0.4)
    assert m["warn_logs"] == pytest.approx(0.025)                 # 计数统一尺子：|205-200| / max(200, sqrt(201)) = 相对变化
    assert m["http_request_rate"] == pytest.approx(0.01) and m["cpu_throttling"] is None
    assert auth["n_observed"] == 6

    rich = _run(_tel_rich())
    mr = {c["service"]: c for c in rich["candidates"]}["auth-service"]
    assert mr["magnitudes"]["dep_trace_err"] == 0.0 and "dep_trace_err" not in {x["signal"] for x in mr["own_deltas"]}
    assert mr["magnitudes"]["dep_trace_p95"] == 14.0 and mr["magnitudes"]["dep_trace_p99"] == 8.5
    assert rich["edge_magnitudes"]["api-gateway->auth-service|latency_p95"] == pytest.approx(2.0312, abs=1e-4)
    assert doc["edge_magnitudes"]["api-gateway->auth-service|error"] is None   # 新出现的错误边：没有基线，不赋幅度


# ---- 2. 排序填充 + 省略明示 + from_zero 独立归类 ----

def test_table_sorts_comparable_then_from_zero_and_counts_flat_lines():
    doc = _run(_telemetry())
    text = build_rerank_table(doc)["text"]
    assert all(ord(ch) < 128 for ch in text)
    assert doc["table"]["text"] == render_table(doc)["text"]
    cols = _row(text, "auth-service")
    assert len(cols) == 9
    assert cols[4] == "obs 6, changed 5, flat 1"
    # 可比信号按显著性降序装填（z 大者先，与幅度无关），from_zero 单独归入 [from 0] 排在后面；
    # 有基线离散度的指标事实带 zN.N，基线完全平稳的请求率（std=0）没有 z
    assert cols[5] == (
        "http_latency_p95 0.2->0.28s (0.26..0.3; 1.4x; 0.4x scale; z4.908); "
        "http_error_rate 0.02->0.038ratio (0.034..0.042; 1.9x; 0.9x scale; z1.714); "
        "warn_logs 200->205docs (1.02x; z0.35); "
        "http_request_rate 100->101rps (1.01x; 0.01x scale); "
        "[from 0] cpu_throttling 0->0.001ratio"
    )
    assert cols[6] == "in: api-gateway-> err 0->2 (z2)" and cols[7] == "out: none" and cols[8] == "none"

    api = _row(text, "api-gateway")
    assert api[4] == "obs 3, changed 2, flat 1"
    # 日志从 0 出现（0->2）没有自身水平可比：归入 [from 0]，不与可比信号混排
    assert api[5] == "http_error_rate 0.01->0.0533ratio (0.05..0.06; 5.33x; 4.333x scale); [from 0] error_logs 0->2docs (z2)"
    assert api[7] == "out: ->auth-service err 0->2 (z2)"
    assert api[8] == "auth-service [calls in from 1 caller]"
    assert "finance-service" not in text and text.rstrip().endswith("flat signals across all candidates = 2.")


def test_table_budget_states_omissions_and_keeps_from_zero_separate(monkeypatch):
    doc = _run(_telemetry())
    monkeypatch.setattr(T, "OWN_CHARS", 150)
    own = _row(build_rerank_table(doc)["text"], "auth-service")[5]
    # 可比信号按显著性装填：OWN_CHARS=150 只装得下显著性最高的延迟一条（省略文案本身也占预算），
    # 余下 3 条明写省略；[from 0] 独立保留不被挤掉
    assert own == (
        "http_latency_p95 0.2->0.28s (0.26..0.3; 1.4x; 0.4x scale; z4.908); "
        "(+3 less significant not listed); [from 0] cpu_throttling 0->0.001ratio"
    )
    # 预算再小也不静默
    monkeypatch.setattr(T, "OWN_CHARS", 40)
    assert _row(build_rerank_table(doc)["text"], "auth-service")[5].startswith("(+4 less significant not listed); [from 0]")


def test_zero_dip_is_its_own_event_class_listed_first_and_survives_truncation(monkeypatch):
    """健康量表触 0（ZERO_DIP）是没有幅度可言的事件：单列 [reached 0] 排在行首并写明「故障窗最小值触 0」，
    绝不与泊松 z / 相对变化混排被埋掉（M3 实测：埋在行内第 5 位时 71 案只对 28 案）。"""
    tel = _telemetry()
    tel["metrics"]["auth-service"]["up_status"] = [{"base": [1, 1, 1, 1], "fault": [1, 1, 1, 1, 0]}]
    doc = _run(tel)
    auth = {c["service"]: c for c in doc["candidates"]}["auth-service"]
    assert auth["own_deltas"][0]["signal"] == "up_status" and auth["magnitudes"]["up_status"] == 1.0
    own = _row(build_rerank_table(doc)["text"], "auth-service")[5]
    assert own.startswith("[reached 0] up_status 1->0.8bool (fault-window 0..1bool; mean 0.8x); http_latency_p95")
    assert own.index("up_status") < own.index("http_error_rate") < own.index("[from 0] cpu_throttling")
    # 预算再紧张也只省可比信号，触 0 事件与从零出现都保留
    monkeypatch.setattr(T, "OWN_CHARS", 40)
    own = _row(build_rerank_table(doc)["text"], "auth-service")[5]
    assert own.startswith("[reached 0] up_status 1->0.8bool (fault-window 0..1bool; mean 0.8x); (+4 less significant not listed)")
    assert own.endswith("[from 0] cpu_throttling 0->0.001ratio")
    monkeypatch.setattr(T, "EVENT_CHARS", 30)
    own = _row(build_rerank_table(doc)["text"], "auth-service")[5]
    assert own.startswith("[reached 0] (+1 more reached-0 not listed)")      # 事件预算不足也不静默


def test_metric_facts_carry_baseline_std_z_and_packing_is_by_significance():
    """① 有基线离散度的指标事实带 zN.N（均值变化 ÷ 基线标准差，虚高倍数的照妖镜）；基线完全平稳（std=0）
    与聚合标量没有 z。② 可比段按显著性装填而不是按幅度：延迟 z4.908 排在错误率 z1.714 前面，尽管幅度只有
    它的一半不到；没有分布的聚合标量（dep_trace p95/p99）排在有显著性的事实后面，彼此按幅度降序。"""
    own = _row(build_rerank_table(_run(_telemetry()))["text"], "auth-service")[5]
    assert "z4.908" in own and "z1.714" in own
    assert "http_request_rate 100->101rps (1.01x; 0.01x scale)" in own          # std=0：无 z
    assert own.index("http_latency_p95") < own.index("http_error_rate") < own.index("warn_logs") < own.index("http_request_rate")
    rich = _row(build_rerank_table(_run(_tel_rich()))["text"], "auth-service")[5]
    assert rich.index("dep_trace_p95") > rich.index("warn_logs")                # 聚合标量排在有显著性的事实后面
    assert rich.index("dep_trace_p95") < rich.index("dep_trace_p99")            # 无 z 的事实彼此按幅度降序
    assert "dep_trace_p95 120->1800ms (15x; 14x scale)" in rich                 # 聚合标量不写 z


def test_declared_restarts_are_state_events_not_gradual_changes(monkeypatch):
    """变量三（批 delta-restart-event）：适配器把重启计数 / uptime 量表声明成状态事件——
    重启计数故障窗均值高于基线（零门槛）或 uptime 量表故障窗最小值低于基线见过的最小值（重置）即 RESTARTED，
    事件不与渐变比大小（幅度 None）；表里 [restarted] 排 [reached 0] 之后、可比段之前，预算再紧也不与可比段互挤；
    补盲排序里重启事件与触 0 同为事件型优先；被调方小注同样复述重启事实。"""
    from delta_rca.policy import RESTARTED
    assert series_delta([0.0] * 4, [0.0, 0.0, 1.0, 1.0], restart_rise=True)["status"] == RESTARTED
    r = series_delta([0.0] * 4, [0.0, 0.0, 1.0, 1.0], restart_rise=True)
    assert r["magnitude"] is None and not r["from_zero"]
    assert series_delta([0.5] * 4, [0.5] * 4, restart_rise=True)["status"] == FLAT                  # 没有新重启
    up = series_delta([47894.0] * 4, [48179.0, 48209.0, 12.95, 27.95], uptime_reset=True)
    assert up["status"] == RESTARTED and up["magnitude"] is None
    # 没重置：记平线（批 delta-stage0-v4）——uptime_reset 只声明重置这一件事，运行时间每窗都在涨，「涨了」不是事实
    # （此前记成可比渐变，手写表采集器那行因此每案多一条数值事实）
    no_reset = series_delta([10.0] * 4, [11.0, 12.0, 13.0, 14.0], uptime_reset=True)
    assert no_reset["status"] == FLAT and no_reset["base_mean"] == 10.0 and no_reset["fault_mean"] == 12.5
    assert series_delta([0.0] * 4, [1.0] * 4)["status"] == CHANGED                                  # 不声明就是普通从零出现

    tel = _telemetry()
    tel["metrics"]["auth-service"]["pod_restarts"] = [{"base": [0.0] * 4, "fault": [0.0, 0.0, 1.0, 1.0]}]
    tel["metrics"]["auth-service"]["up_status"] = [{"base": [1, 1, 1, 1], "fault": [1, 1, 1, 0]}]
    doc = _run(tel)
    by = {c["service"]: c for c in doc["candidates"]}
    auth = by["auth-service"]
    assert [x["signal"] for x in auth["own_deltas"]][:2] == ["up_status", "pod_restarts"]           # 事件排最前
    assert auth["magnitudes"]["pod_restarts"] is None and auth["magnitudes"]["up_status"] == 1.0
    text = build_rerank_table(doc)["text"]
    own = _row(text, "auth-service")[5]
    assert (own.index("[reached 0]") < own.index("[restarted] pod_restarts 0->0.5count")
            < own.index("http_latency_p95") < own.index("[from 0] cpu_throttling"))
    assert "[restarted] =" in text                                                                  # 表例说明重启事件的读法
    monkeypatch.setattr(T, "EVENT_CHARS", 30)
    own = _row(build_rerank_table(doc)["text"], "auth-service")[5]
    assert "[restarted] (+1 more restarted not listed)" in own                                      # 事件预算不足也不静默
    # 补盲：池外成员只有重启事件也有资格，且按事件型排最前
    tel2 = _telemetry()
    tel2["metrics"]["mysql"] = {"pod_restarts": [{"base": [0.0] * 4, "fault": [0.0, 0.0, 1.0, 1.0]}]}
    doc2 = _run(tel2)
    assert doc2["added_services"] and doc2["added_services"][0] == "mysql"
    # 被调方小注复述重启事实
    text2 = build_rerank_table(doc)["text"]
    assert "[restarted] pod_restarts" in _row(text2, "api-gateway")[8]


# ---- 3. 只摆事实 + 唯一实现 + 无旧开关 ----

def test_table_keeps_computed_numbers_and_has_no_verdict_words():
    doc = _run(_tel_rich())
    text = build_rerank_table(doc)["text"]
    assert _no_verdict_words(text) == []
    auth = _row(text, "auth-service")
    own = auth[5]
    assert "dep_trace_p95 120->1800ms (15x; 14x scale)" in own
    assert "dep_trace_p99 200->1900ms (9.5x; 8.5x scale)" in own
    assert auth[6] == "in: api-gateway-> p95 0.4->1.212s (3.03x; 2.031x scale); api-gateway-> err 0->2 (z2)"
    assert _row(text, "api-gateway")[7] == (
        "out: ->auth-service p95 0.4->1.212s (3.03x; 2.031x scale); ->auth-service err 0->2 (z2)"
    )
    assert _row(text, "api-gateway")[8] == "auth-service [calls in from 1 caller, max 2.031x scale]"
    assert "Judge from the numbers." in text and "[from 0]" in text


def test_callee_notes_column_restates_callee_facts_without_displacing_edges(monkeypatch):
    """调用传播方向（第 9 列「callee notes」）：对第 8 列里每个池内被调方，按出向边变化从大到小复述它自己那一行里的
    事实——健康量表触 0 时标 [reached 0]；有几条来自候选的调用边进来也变了、其中最大变化（边尺子）。只复述、不下判决；
    与调用边各用各的预算（调用边一条不少）；池外调用方匿名、不计数；池外被调方没有行可引、不列。"""
    tel = _tel_rich()
    tel["metrics"]["auth-service"]["up_status"] = [{"base": [1, 1, 1, 1], "fault": [1, 1, 1, 1, 0]}]
    s1 = _s1_doc(("api-gateway", "auth-service", "finance-service"))
    doc = run_stage2_case(s1, tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS)
    by = {c["service"]: c for c in doc["candidates"]}
    second = {"caller": "finance-service", "callee": "auth-service", "kind": "latency_p95", "unit": "s",
              "status": "CHANGED", "base": 0.1, "fault": 0.5, "ratio": 5.0, "change": 1.6}
    by["auth-service"]["edges_in_new"].append(dict(second))                      # 第二个池内调用方的边
    doc["edge_magnitudes"]["finance-service->auth-service|latency_p95"] = 1.6
    by["auth-service"]["edges_in_new"].append({**second, "caller": "outside-caller", "kind": "error",
                                               "base": 0, "fault": 9, "ratio": None, "z": 9.0})   # 池外调用方：不计数
    text = build_rerank_table(doc)["text"]
    assert all(ord(ch) < 128 for ch in text) and _no_verdict_words(text) == []
    api = _row(text, "api-gateway")
    assert len(api) == 9
    assert api[7] == "out: ->auth-service p95 0.4->1.212s (3.03x; 2.031x scale); ->auth-service err 0->2 (z2)"   # 调用边不受小注影响
    assert api[8] == "auth-service [[reached 0] up_status; calls in from 2 callers, max 2.031x scale]"
    assert _row(text, "auth-service")[8] == "none"                # 没有池内出向被调方
    assert "ext-> err 0->9 (z9)" in _row(text, "auth-service")[6]
    assert "facts about that callee" in text                     # 表例说明第 9 列的读法
    # 被调方没有触 0：只写调用边计数与最大变化
    doc2 = _run(_tel_rich())
    api2 = _row(build_rerank_table(doc2)["text"], "api-gateway")
    assert api2[8] == "auth-service [calls in from 1 caller, max 2.031x scale]"
    # 小注独立预算：装不下从尾部整体省略并写明条数，调用边一格不受影响
    monkeypatch.setattr(T, "NOTE_CHARS", 40)
    api3 = _row(build_rerank_table(doc2)["text"], "api-gateway")
    assert api3[8] == "(+1 more not listed)" and api3[7] == api2[7]
    # 调用边预算收紧也只省调用边，不动小注
    monkeypatch.setattr(T, "NOTE_CHARS", 240)
    monkeypatch.setattr(T, "EDGE_CHARS", 60)
    api4 = _row(build_rerank_table(doc2)["text"], "api-gateway")
    assert api4[7] == "out: (+2 smaller not listed)" and api4[8] == api2[8]


def test_table_is_the_only_implementation_and_old_output_fails_fast():
    src = {p.name: p.read_text(encoding="utf-8") for p in [
        ROOT / "delta_rca/stage2_distill/table.py", ROOT / "delta_rca/stage2_distill/run_stage2.py",
        ROOT / "delta_rca/stage2_distill/distill.py", ROOT / "delta_rca/stage3_rerank/prompt.py",
        ROOT / "delta_rca/stage3_rerank/rerank.py", ROOT / "delta_rca/stage3_rerank/probed_rerank.py",
        ROOT / "delta_rca/stage3_rerank/run_stage3.py"]}
    joined = "\n".join(src.values())
    for gone in ("SIGNAL_VIEWS", "DEFAULT_SIGNAL_VIEW", "render_contrastive_table", "CHRONIC_LEGEND", "CHANGED_LEGEND",
                 "_fmt_sig", "_fmt_chronic", "table_signals", "table-signals", "clean_view", "legacy_view", "legacy-view",
                 "changed_signals", "changed-signals", "table_facts", "chronic_noise", "same_cell",
                 "changed_quiet", "changed_edges"):
        assert gone not in joined, f"旧表格开关 / 旧切分代码残留：{gone}"
    assert TABLE_VIEW == "facts"
    doc = _run(_telemetry())
    stale = json.loads(json.dumps(doc))
    stale["config"].pop("guardrails")
    with pytest.raises(ValueError, match="重新生成"):
        render_table(stale)
    with pytest.raises(ValueError, match="重新生成"):
        build_rerank_table(stale)
    with pytest.raises(ValueError):
        build_rerank_table(doc, order="bogus")


# ---- 4. 提示词与表配套 ----

def _fake_llm(seen: list[str]):
    def llm(p):
        seen.append(p)
        return json.dumps({"ranking": ["api-gateway", "auth-service"]}), {"input_tokens": 10, "output_tokens": 1}
    return llm


def test_evidence_rules_are_property_based_without_case_hedges():
    """现役判读原则 = 按信号属性分层（状态跃变 / 渐变偏离 / 传播方向）+ 单一印证底线 + 输出约束；
    不带针对错案的防御口令（早告警例外句、幅度硬阶梯），状态事件按属性覆盖（含 [restarted]）。"""
    rules = evidence_rules(5)
    assert "1. State-transition vs gradual deviation" in rules
    assert "[restarted]: a declared restart or reset" in rules
    assert "state events are never compared by size against gradual changes" in rules
    assert "2. Propagation direction" in rules
    assert "3. Corroboration" in rules and "alert timing" in rules
    assert "4. Calibrated top-5 list" in rules
    assert "baseline scale" in rules and "[reached 0]" in rules and "[from 0]" in rules and "only counted" in rules
    for gone in ("Earlier alert onset", "does NOT override", "do not outrank",
                 "rank candidates by how directly", "3. Calibrated"):
        assert gone not in rules, gone


def test_model_facing_prompts_carry_no_verdict_words():
    doc = _run(_tel_rich())
    text = build_rerank_table(doc)["text"]
    prompts = [build_rerank_prompt(text, k=5, variant=v) for v in ("listwise", "listwise_reason", "listwise_causal")]
    prompts.append(build_probe_or_rank_prompt(text, k=5))
    prompts += [build_final_prompt_with_probes(text, "SLICE", k=5, variant=v)
                for v in ("listwise", "listwise_reason", "listwise_causal")]
    for p in prompts:
        assert all(ord(ch) < 128 for ch in p)
        assert _no_verdict_words(p) == [], _no_verdict_words(p)
        assert "'same'" not in p and "detected by the gate" not in p
    rules = build_rerank_prompt(text, k=5)
    assert "baseline scale" in rules and "[reached 0]" in rules and "[from 0]" in rules and "only counted" in rules
    with pytest.raises(ValueError):
        build_rerank_prompt("X", variant="bogus")


def test_all_model_facing_prompts_share_the_same_evidence_rules():
    """口径一致锁：一次过堂、补查第 1 步、补查终判三种提示词共用同一份判读原则（字节级相同），
    补查提示词不再带独有的例外条款或领域例句（M3 实测口径不一致时直判案少对 8 案）。"""
    prompts = [
        build_rerank_prompt("TABLE", 5), build_rerank_prompt("TABLE", 5, "listwise_reason"),
        build_probe_or_rank_prompt("TABLE", 5),
        build_final_prompt_with_probes("TABLE", "SLICE", 5),
        build_final_prompt_with_probes("TABLE", "SLICE", 5, "listwise_reason"),
        build_rerank_prompt("TABLE", 5, "listwise_causal"),
        build_final_prompt_with_probes("TABLE", "SLICE", 5, "listwise_causal"),
    ]
    for p in prompts:
        assert p.startswith(PROMPT_HEAD) and evidence_rules(5) in p
    for p in prompts[2:]:
        for gone in ("EXCEPT", "DNS", "duplicate-key", "CPU/memory", "adjudicating", "slow-quer"):
            assert gone not in p, gone
    # 因果梳理变体在一次过堂与补查终判里是同一份回复格式：推理字段全部排在 ranking 之前
    for p in (prompts[5], prompts[6]):
        order = [p.index(f'"{key}"') for key in ("contenders", "ruled_out", "source", "ranking")]
        assert order == sorted(order)
    # 补查模式只多出机制说明：可选探针 + 工具清单；终判多出「怎么用切片」一句
    assert "Optional targeted probing" in prompts[2] and "per-template counts" in prompts[2]
    assert "# Targeted probe evidence" in prompts[3] and "was not probed is not weaker" in prompts[3]


def test_stage3_records_the_table_view_and_hands_the_facts_table_to_the_model():
    doc = _run(_tel_rich())
    seen: list[str] = []
    r = rerank_llm(doc, _fake_llm(seen), k=2)
    assert r["status"] == "OK" and r["table_view"] == "facts" and "clean_view" not in r and "table_signals" not in r
    assert T.TABLE_HEADER in seen[-1] and _no_verdict_words(seen[-1]) == []
    rp = rerank_probed_llm(doc, _fake_llm(seen), None, k=2)
    assert rp["status"] == "OK" and rp["table_view"] == "facts" and _no_verdict_words(seen[-1]) == []
    d = run_stage3_case(doc, mode="llm", model="fake", llm_fn=_fake_llm(seen), k=2)
    assert d["table_view"] == "facts" and "clean_view" not in d and "table_signals" not in d
