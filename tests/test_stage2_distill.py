"""第二层组件单元测试（delta_rca；纯合成数据，零 Prom/ES/LLM/GT）。

锁语义：
- 零阈值连续变化量：不设 z=3 / 10% / changed_sigma 门槛；连续序列 change = (fm - bm) / max(|bm|, bsd)，
  计数 = 泊松 z，依赖调用错误 = 条件二项 rate_z，聚合标量 = (f - b) / |b|。
- 完全没变（delta == 0 且未触 0）或样本不足（< min_points=2）记 FLAT；只要变了就保留原始数值与变化幅度。
- 从零出现（基线水平与标准差均为 0）没有自身尺度可比，记 from_zero=True、change=None、magnitude=None，
  单独归类并排在可比信号后面。
- 健康量表触 0（ZERO_DIP，布尔语义开关）保留真实均值 change，排序幅度取满尺度 |bm|/scale。
- 补盲通用规则（批 delta-stage2-generic）：有一条事实变了就有资格——自身表内信号，或来自第一层候选池成员的调用边；
  没有门槛、不按信号层级区别对待。事件型变化（触 0 / 自身从零出现）排在渐变型前面，同一类按最强可比变化从大到小，补到 k_max；
  严守 candidate!=False；config 记 promotion_rule，不再有 promotion_bar。
- 按需补查信号（适配器 on_demand=true，连续型运行时量）只取数入缓存：不进候选行、不计数、不参与补盲排序；
- 同一行多条健康量表触 0（抓取存活 / 进程重启 / Pod 就绪是同一事件的几种写法）按掉得最狠的在前排序，事件段预算装得下。
- 调用边级指标逐信号求值（批 delta-stage0-gap-diagnosis）：一条边上挂几条信号就各算几次，各用各的判读规则；
  种类名与表内标签取自目录声明（延迟类且声明了分位数 → latency_pNN / pNN，其余 → 物理类型:信号名），源码不写死。
- 有变化的可比事实不许被存成 0->0（取值小于 1e-4 的小量改按有效数字存）；一侧为 0 的照旧。
- 契约校验（fail-fast，无分档 delta_class，EN ASCII）。
"""
import ast
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.adapter import PROFILE_RULES, MetricSpec, default_adapter                 # noqa: E402
from delta_rca.stage2_distill.contract import SCHEMA, validate_distilled              # noqa: E402
from delta_rca.stage2_distill.delta import (                                          # noqa: E402
    ALL_STATUSES, CHANGED, FLAT, MOVED_STATUSES, NO_DATA, RESTARTED, ZERO_DIP,
    agg_delta, count_delta, rate_delta, series_delta,
)
from delta_rca.stage2_distill import table as T                                          # noqa: E402
from delta_rca.stage2_distill.distill import _metric_facts, edge_metric_kinds                  # noqa: E402
from delta_rca.stage2_distill.run_stage2 import run_stage2_case                       # noqa: E402
from delta_rca.stage2_distill.signals import pod_to_member                            # noqa: E402

MEMBERS = ["api-gateway", "auth-service", "finance-service", "mysql", "fisco-bcos", "nacos", "mysqld-exporter"]
ROLES = {
    "api-gateway": "business", "auth-service": "business", "finance-service": "business",
    "mysql": "platform", "fisco-bcos": "platform", "nacos": "platform", "mysqld-exporter": "infra",
}
CAND_FLAGS = {m: (m != "mysqld-exporter") for m in MEMBERS}


def _s1_doc(pool_svcs=("api-gateway", "auth-service")):
    pool = [
        {"service": s, "paths": ["A"], "rank": {"A": i + 1, "B": None, "C": None},
         "b_score": None, "bearing": True, "first_onset": "2026-11-10T16:17:00Z",
         "alert_count": 3, "topo_tag": "victim-like"}
        for i, s in enumerate(pool_svcs)
    ]
    return {
        "session_id": "session-999999", "model": "fake", "k": len(pool),
        "pool": pool, "prior_order": list(pool_svcs),
        "gates": {"agree_top1": False, "n_paths_top1": 1},
        "topo": {"tags": {s: "isolated" for s in MEMBERS}},
    }


def _base_telemetry():
    return {
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "metrics": {}, "edge_metrics": {}, "logs": {}, "client_edges": {}, "dep_traces": {}, "errors": [],
    }


# ---- 1. 零阈值连续变化度量 ----

def test_series_delta_continuous_scale_and_from_zero():
    r = series_delta([1.0, 1.0], [])
    assert r["status"] == NO_DATA and r["fault_mean"] is None
    assert series_delta([], [1.0, 2.0])["status"] == FLAT                     # 无基线
    assert series_delta([1.0], [5.0, 5.0])["status"] == FLAT                  # 样本不足 min_points=2
    assert series_delta([1.0, 1.0], [5.0])["status"] == FLAT
    # 从零出现：基线水平与标准差均为 0 → 单独归类（from_zero=True，无自身尺度，change/magnitude 为 None）
    r = series_delta([0, 0, 0, 0], [0, 2, 3, 4])
    assert r["status"] == CHANGED and r["from_zero"] and r["change"] is None and r["magnitude"] is None and r["ratio"] is None
    # 稳定基线：change = (fm - bm) / |bm|（即相对变化率，无 10% 死线）
    r = series_delta([0.01, 0.01, 0.01], [0.05, 0.06, 0.07])
    assert r["status"] == CHANGED and r["ratio"] == 6.0 and r["change"] == 5.0 and r["magnitude"] == 5.0
    # 微小变化也保留在数据里（不再硬砍），数值自然很小排在后面
    r_small = series_delta([100, 100, 100], [101, 101, 101])
    assert r_small["status"] == CHANGED and r_small["change"] == pytest.approx(0.01) and r_small["magnitude"] == pytest.approx(0.01)
    # 完全没变的平线才记 FLAT
    assert series_delta([100, 100, 100], [100, 100, 100])["status"] == FLAT
    # 剧烈抖动基线（std > |mean|）：按 base_std 归一，自动抑制假放大
    r_noisy = series_delta([0.0, 0.0, 10.0, 0.0], [5.0, 5.0, 5.0, 5.0])
    assert r_noisy["status"] == CHANGED and r_noisy["magnitude"] == pytest.approx(2.5 / 5.0, abs=1e-4)
    # 下降方向保留负号，幅度取绝对值
    r_down = series_delta([10, 10, 10], [4, 4, 4])
    assert r_down["status"] == CHANGED and r_down["change"] == -0.6 and r_down["magnitude"] == 0.6
    assert MOVED_STATUSES == frozenset({ZERO_DIP, CHANGED, RESTARTED})
    assert ALL_STATUSES == frozenset({ZERO_DIP, CHANGED, FLAT, NO_DATA, RESTARTED})


def test_series_delta_health_zero_is_a_semantic_switch():
    zd = dict(zero_dip=True, clean_base=True)
    r = series_delta([1, 1, 1], [1, 0, 1], **zd)
    # 保留真实均值变化（-0.3333），排序幅度取触 0 满尺度 1.0
    assert r["status"] == ZERO_DIP and r["change"] == pytest.approx(-0.3333, abs=1e-4) and r["magnitude"] == 1.0
    # 即使故障窗仅 1 点触 0，仍保留并按触 0 满尺度 1.0 排序
    r_brief = series_delta([1] * 10, [1] * 9 + [0], **zd)
    assert r_brief["status"] == ZERO_DIP and r_brief["change"] == -0.1 and r_brief["magnitude"] == 1.0
    # 基线本就不干净：不按触 0 判，走一般规则（均值未变 → FLAT）
    assert series_delta([1, 0, 1], [1, 0, 1], **zd)["status"] == FLAT
    # 普通信号（无 zero_dip 开关）：触 0 只是普通连续变化
    r_plain = series_delta([1, 1, 1], [1, 0, 1])
    assert r_plain["status"] == CHANGED and r_plain["change"] == pytest.approx(-0.3333, abs=1e-4)


def test_count_rate_and_agg_delta_are_threshold_free():
    # 计数：零门槛，只要 f != b 就算变化并给连续泊松 z；f == b 才 FLAT
    assert count_delta(0, 2)["status"] == CHANGED and count_delta(0, 2)["z"] == 2.0
    assert count_delta(0, 1)["status"] == CHANGED and count_delta(0, 1)["z"] == 1.0
    assert count_delta(7, 7)["status"] == FLAT and count_delta(7, 7)["magnitude"] == 0.0
    assert count_delta(100, 60)["z"] < 0 and count_delta(100, 60)["magnitude"] > 0
    # 依赖调用错误：按调用量暴露归一的条件二项 z；错误随流量完全等比上涨时 rate_z=0 → FLAT
    r_prop = rate_delta(20, 100, 1000, 5000)
    assert r_prop["status"] == FLAT and r_prop["rate_z"] == 0.0 and r_prop["magnitude"] == 0.0
    r_real = rate_delta(0, 14, 36000, 36000)
    assert r_real["status"] == CHANGED and r_real["rate_z"] == 3.74 and r_real["traffic_ratio"] == 1.0
    # 无暴露对照时退回计数口径
    assert rate_delta(0, 2, 0, 500)["status"] == CHANGED and rate_delta(0, 2, 0, 500)["z"] == 2.0
    assert rate_delta(0, 0, 100, 100)["status"] == FLAT
    # 聚合标量：change = (f - b) / |b|，零门槛
    assert agg_delta(100.0, 400.0)["change"] == 3.0 and agg_delta(100.0, 400.0)["status"] == CHANGED
    assert agg_delta(2000.0, 2100.0)["change"] == 0.05 and agg_delta(2000.0, 2100.0)["status"] == CHANGED
    assert agg_delta(100.0, 100.0)["status"] == FLAT
    assert agg_delta(None, 900.0)["status"] == FLAT
    assert agg_delta(50.0, None)["status"] == NO_DATA


def test_pod_to_member():
    assert pod_to_member("api-gateway-6576dd6559-7xzt8", MEMBERS) == "api-gateway"
    assert pod_to_member("nacos-0", MEMBERS) == "nacos"
    assert pod_to_member("mysqld-exporter-59d7db86-d6-mnnsg", MEMBERS) == "mysqld-exporter"
    assert pod_to_member("unknown-pod-1", MEMBERS) is None


# ---- 2. 相对门槛补盲（零固定数字）----

def test_promotion_is_generic_any_change_categorical_first_then_strength():
    """补盲通用规则：有一条事实变了就有资格（没有门槛、变化再小也进、不看信号层级）；事件型变化（触 0）排在渐变型前面，
    同一类按最强可比变化从大到小；补到 k_max；candidate=false 绝不入池。"""
    tel = _base_telemetry()
    # nacos：健康量表触 0 → 事件型，排最前
    tel["metrics"]["nacos"] = {"nacos_registry_dip": [{"base": [16, 16, 16], "fault": [16, 0, 16]}]}
    # finance-service：来自候选池调用方的新错误边 0->20 → 有资格；没有基线、没有幅度，排最后
    tel["client_edges"]["api-gateway->finance-service"] = {"base": 0, "fault": 20, "src": "client_span"}
    # mysql：线程 10 -> 11（最强变化 0.1）
    tel["metrics"]["mysql"] = {"mysql_threads_running": [{"base": [10, 10, 10], "fault": [11, 11, 11]}]}
    # fisco-bcos：只有 0.2% 的小变化 → 没有门槛，照样进；幅度比 mysql 小，排在它后面
    tel["metrics"]["fisco-bcos"] = {"chain_tx_p95": [{"base": [0.5, 0.5, 0.5], "fault": [0.501, 0.501, 0.501]}]}
    tel["dep_traces"]["fisco-bcos"] = {"base_total": 500, "fault_total": 500, "base_err": 10, "fault_err": 10,
                                       "base_p95_ms": 500.0, "fault_p95_ms": 500.0, "base_p99_ms": 550.0, "fault_p99_ms": 550.0}
    # mysqld-exporter（candidate=false）：即使暴涨也绝不能补入池
    tel["metrics"]["mysqld-exporter"] = {"cpu_ratio": [{"base": [0.1, 0.1, 0.1], "fault": [0.95, 0.96, 0.95]}]}
    # api-gateway（池内）：错误日志 80 -> 70；warn_logs 平线
    tel["logs"]["api-gateway"] = {"base_warn": 200, "fault_warn": 200, "base_err": 80, "fault_err": 70}

    # 1. 排序填充：事件型（nacos）> 渐变型按最强变化（mysql 0.1 > fisco-bcos 0.002 > finance-service 没有幅度）
    doc = run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS, k_max=11)
    assert doc["schema"] == SCHEMA
    assert doc["added_services"] == ["nacos", "mysql", "fisco-bcos", "finance-service"]
    assert "mysqld-exporter" not in doc["pool_services"]
    assert doc["config"]["promotion_rule"] == "categorical_then_strength" and "promotion_bar" not in doc["config"]
    assert all("delta_class" not in c and "changed_quiet" not in c for c in doc["candidates"])

    # 2. k_max=4（只剩 2 个空位）：补前两个
    doc_cap = run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS, k_max=4)
    assert doc_cap["added_services"] == ["nacos", "mysql"] and doc_cap["k"] == 4

    # 3. 池内没有任何变化时结果相同（没有门槛可涨落）
    tel_quiet = _base_telemetry()
    tel_quiet.update({k: v for k, v in tel.items() if k != "logs"})
    doc_quiet = run_stage2_case(_s1_doc(), tel_quiet, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS)
    assert doc_quiet["added_services"] == ["nacos", "mysql", "fisco-bcos", "finance-service"]

    # 4. 检查表格：api-gateway 观测 2 条（error_logs 变、warn_logs 平线）
    api = {c["service"]: c for c in doc["candidates"]}["api-gateway"]
    assert api["n_observed"] == 2 and [x["signal"] for x in api["own_deltas"]] == ["error_logs"]
    assert api["magnitudes"]["error_logs"] == pytest.approx(0.125)      # 计数统一尺子：10 / max(80, sqrt(81))
    # 健康量表触 0 是独立事件类：行内排最前，并写明故障窗最小值触 0（不写误导性的均值变化量）
    nacos = {c["service"]: c for c in doc["candidates"]}["nacos"]
    assert nacos["own_deltas"][0]["status"] == ZERO_DIP and nacos["own_deltas"][0]["signal"] == "nacos_registry_dip"
    row_nacos = next(l for l in doc["table"]["text"].splitlines() if l.startswith("nacos |")).split(" | ")[5]
    assert row_nacos == "[reached 0] nacos_registry_dip 16->10.67cnt (fault-window 0..16cnt; mean 0.67x)"
    assert all(ord(ch) < 128 for ch in doc["table"]["text"])
    row = next(l for l in doc["table"]["text"].splitlines() if l.startswith("api-gateway |")).split(" | ")
    assert len(row) == 9 and row[4] == "obs 2, changed 1, flat 1"       # 第 9 列 = callee notes
    assert "error_logs 80->70docs (0.88x; z-1.11)" in row[5]
    assert "->finance-service err 0->20 (z20)" in row[7]
    assert row[8].startswith("finance-service [calls in from ")        # 被调方小注：复述 finance-service 行里的事实
    assert doc["flat_total"] == sum(c["n_observed"] - len(c["own_deltas"]) for c in doc["candidates"])


def test_promotion_rule_has_no_threshold_no_tier_and_no_second_path():
    """通用规则的静态锁：补盲代码里不许再出现门槛（中位数、门槛值）、按信号层级区别对待，或第二条补盲路径。"""
    src = (ROOT / "delta_rca/stage2_distill/distill.py").read_text(encoding="utf-8")
    for gone in ("statistics.median", "promotion_bar", "PRIMARY_TIER", 'get("tier")', "x[\"tier\"]"):
        assert gone not in src, gone
    assert "categorical_then_strength" in src and src.count("budget = max(0, k_max - len(s1_pool))") == 1


def test_from_zero_signals_of_any_tier_are_categorical_changes():
    """从零出现不看层级：上下文层信号（如 CPU 限流 0 -> 微小值）从零出现同样算事件型变化——有资格，并且排在渐变型变化前面。
    层级只是适配器目录里的事实标注，补盲规则不读它。"""
    def _run(tel):
        return run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS)["added_services"]

    def _tel():
        tel = _base_telemetry()
        tel["logs"]["api-gateway"] = {"base_warn": 100, "fault_warn": 300, "base_err": 0, "fault_err": 0}
        tel["metrics"]["mysql"] = {"mysql_threads_running": [{"base": [10, 10, 10], "fault": [11, 11, 11]}]}   # 渐变型 0.1
        return tel

    # 上下文层从零出现：有资格，且排在渐变型（mysql）前面
    tel = _tel()
    tel["metrics"]["finance-service"] = {"cpu_throttling": [{"base": [0, 0, 0], "fault": [0.0006, 0.0006, 0.0006]}]}
    assert _run(tel) == ["finance-service", "mysql"]
    # 主层从零出现（重启计数 0 -> 1，适配器 tag=restart）：同样
    tel["metrics"]["finance-service"] = {"pod_restarts": [{"base": [0, 0, 0], "fault": [0, 1, 0]}]}
    assert _run(tel) == ["finance-service", "mysql"]
    # 日志从零出现（错误日志 0 -> 40）：同样
    tel3 = _tel()
    tel3["logs"]["finance-service"] = {"base_warn": 0, "fault_warn": 0, "base_err": 0, "fault_err": 40}
    assert _run(tel3) == ["finance-service", "mysql"]
    # 依赖调用新出现错误（基线错误率 0）：有资格，表里归入 [from 0] 并保留错误率事实
    tel2 = _base_telemetry()
    tel2["logs"]["api-gateway"] = {"base_warn": 100, "fault_warn": 300, "base_err": 0, "fault_err": 0}
    tel2["dep_traces"]["mysql"] = {"base_total": 36000, "fault_total": 36000, "base_err": 0, "fault_err": 14}
    doc2 = run_stage2_case(_s1_doc(), tel2, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS)
    assert "mysql" in doc2["added_services"]
    row = next(l for l in doc2["table"]["text"].splitlines() if l.startswith("mysql |")).split(" | ")[5]
    assert row == "[from 0] dep_trace_err 0->14spans (z3.74) rate 0%->0.0389% traffic 1x"


def test_dep_trace_error_exposure_normalization():
    # 错误随流量完全等比上涨（8/1000 -> 16/2000）→ rate_z = 0 → FLAT，不列也不触发补盲
    tel = _base_telemetry()
    tel["dep_traces"]["mysql"] = {"base_total": 1000, "fault_total": 2000, "base_err": 8, "fault_err": 16}
    doc = run_stage2_case(_s1_doc(("api-gateway", "mysql")), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS)
    mysql = {c["service"]: c for c in doc["candidates"]}["mysql"]
    assert mysql["own_deltas"] == []
    row = next(l for l in doc["table"]["text"].splitlines() if l.startswith("mysql |")).split(" | ")
    assert row[4] == "obs 1, changed 0, flat 1" and row[5] == "none"

    # 真实错误率上涨（0/36000 -> 14/36000）→ rate_z=3.74，列出计数 + 错误率 + 调用量倍率
    tel2 = _base_telemetry()
    tel2["dep_traces"]["mysql"] = {"base_total": 36000, "fault_total": 36000, "base_err": 0, "fault_err": 14}
    doc2 = run_stage2_case(_s1_doc(), tel2, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS)
    assert "mysql" in doc2["added_services"]
    row2 = next(l for l in doc2["table"]["text"].splitlines() if l.startswith("mysql |"))
    assert "dep_trace_err 0->14spans (z3.74) rate 0%->0.0389% traffic 1x" in row2


def test_from_zero_signals_are_grouped_separately_after_comparable_signals():
    """基线为 0 的信号（从零出现）没有自身水平可比：magnitude=None，单独归入 [from 0] 排在可比信号后面。"""
    tel = _base_telemetry()
    tel["metrics"]["finance-service"] = {
        "circuit_breaker_open": [{"base": [0, 0, 0], "fault": [3, 3, 3]}],
        "cpu_ratio": [{"base": [0.5, 0.5, 0.5], "fault": [0.51, 0.51, 0.51]}],
    }
    doc = run_stage2_case(_s1_doc(("api-gateway", "finance-service")), tel, members=MEMBERS, roles=ROLES,
                          candidate_flags=CAND_FLAGS)
    fin = {c["service"]: c for c in doc["candidates"]}["finance-service"]
    assert [x["signal"] for x in fin["own_deltas"]] == ["cpu_ratio", "circuit_breaker_open"]
    assert fin["magnitudes"]["circuit_breaker_open"] is None
    assert fin["magnitudes"]["cpu_ratio"] == pytest.approx(0.02)
    row = next(l for l in doc["table"]["text"].splitlines() if l.startswith("finance-service |")).split(" | ")
    assert row[5] == "cpu_ratio 0.5->0.51ratio (1.02x; 0.02x scale); [from 0] circuit_breaker_open 0->3bool"


def test_edge_metric_without_adapter_rule_fails_fast():
    tel = _base_telemetry()
    tel["edge_metrics"]["api-gateway->auth-service"] = [
        {"signal": "not_in_catalog", "base": [1.0, 1.0], "fault": [9.0, 9.0]}]
    with pytest.raises(ValueError, match="not_in_catalog"):
        run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS)


# ---- 4 之二. 调用边级指标逐信号求值（批 delta-stage0-gap-diagnosis） ----

def _edge_spec(signal, profile, unit, expr="x"):
    return MetricSpec(signal=signal, expr=expr, owner_mode="edge:service->host", tier="primary", unit=unit,
                      profile=profile, rule=dict(PROFILE_RULES[profile]), group="calls", desc="d")


def _edge_adapter(*specs):
    return replace(default_adapter(), metrics=tuple(specs), metric_groups={})


def test_edge_metrics_are_evaluated_per_signal_and_never_mixed():
    """一条调用边上挂多条边级指标信号时逐条信号各算一次，各用各的判读规则、各挂各的种类名与单位。此前取数把同一条边
    的所有边信号序列放进同一串，蒸馏拿「第一条信号的规则」把整串一起算、统一标成延迟：合成目录给了调用量 / 5xx 比例 /
    延迟三条信号时，表里的「延迟」边其实多数是调用量。"""
    adp = _edge_adapter(_edge_spec("peer_call_rate", "rate_count", "rate"),
                        _edge_spec("peer_http_error_ratio", "ratio_err", "ratio"),
                        _edge_spec("peer_call_latency", "latency", "s"))
    tel = _base_telemetry()
    tel["edge_metrics"]["api-gateway->auth-service"] = [
        {"signal": "peer_call_rate", "base": [1.0, 1.0, 1.0, 1.0], "fault": [5.0, 5.0, 5.0, 5.0]},
        {"signal": "peer_http_error_ratio", "base": [0.0, 0.0, 0.0, 0.0], "fault": [0.5, 0.5, 0.5, 0.5]},
        {"signal": "peer_call_latency", "base": [0.01, 0.01, 0.01, 0.01], "fault": [0.02, 0.02, 0.02, 0.02]},
    ]
    doc = run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS, adapter=adp)
    out = {e["kind"]: e for e in next(c for c in doc["candidates"] if c["service"] == "api-gateway")["edges_out_new"]}
    assert set(out) == {"rate_count:peer_call_rate", "ratio_err:peer_http_error_ratio", "latency:peer_call_latency"}
    rate, ratio, lat = out["rate_count:peer_call_rate"], out["ratio_err:peer_http_error_ratio"], out["latency:peer_call_latency"]
    assert (rate["base"], rate["fault"], rate["unit"]) == (1.0, 5.0, "rate") and rate["magnitude"] == pytest.approx(4.0)
    assert (ratio["base"], ratio["fault"], ratio["unit"]) == (0.0, 0.5, "ratio") and ratio["from_zero"] is True
    assert (lat["base"], lat["fault"], lat["unit"]) == (0.01, 0.02, "s") and lat["magnitude"] == pytest.approx(1.0)
    assert set(doc["edge_magnitudes"]) == {f"api-gateway->auth-service|{k}" for k in out}
    assert doc["edge_magnitudes"]["api-gateway->auth-service|ratio_err:peer_http_error_ratio"] is None
    row = next(l for l in doc["table"]["text"].splitlines() if l.startswith("api-gateway |")).split(" | ")
    assert row[7].startswith("out: ->auth-service ") and "p95" not in row[7]
    assert "peer_call_rate 1->5rate (5x; 4x scale)" in row[7]
    assert "peer_call_latency 0.01->0.02s (2x; 1x scale)" in row[7]
    assert "peer_http_error_ratio 0->0.5ratio (from 0)" in row[7]


def test_edge_kind_and_label_come_from_the_catalog_declaration():
    """边种类名与表内标签全部由目录声明推出、不写死任何信号名：延迟类且表达式声明了分位数 → latency_pNN / pNN
    （只有一条 95 分位延迟边信号的目录得到与归档产物相同的种类名 latency_p95）；其余 → 物理类型:信号名 / 信号名；
    两条信号推出同一个种类名时都退回「物理类型:信号名」，边与幅度表的键不会撞。"""
    p95 = _edge_spec("http_p95", "latency", "s", "histogram_quantile(0.95, sum by (le) (rate(x_bucket[2m])))")
    p99 = _edge_spec("feign_p99", "latency", "s", "histogram_quantile(0.99, sum by (le) (rate(y_bucket[2m])))")
    mean = _edge_spec("dep_mean", "latency", "s", "sum by (application) (z)")
    rate = _edge_spec("peer_call_rate", "rate_count", "rate")
    kinds = edge_metric_kinds({s.signal: s for s in (p95, p99, mean, rate)})
    assert kinds == {"http_p95": ("latency_p95", "p95"), "feign_p99": ("latency_p99", "p99"),
                     "dep_mean": ("latency:dep_mean", "dep_mean"),
                     "peer_call_rate": ("rate_count:peer_call_rate", "peer_call_rate")}
    twin = _edge_spec("feign_p95", "latency", "s", p95.expr)
    assert edge_metric_kinds({s.signal: s for s in (p95, twin)}) == {
        "http_p95": ("latency:http_p95", "http_p95"), "feign_p95": ("latency:feign_p95", "feign_p95")}
    # 非边信号的条目不参与
    own = replace(p95, owner_mode="application")
    assert edge_metric_kinds({own.signal: own}) == {}
    # 手写目录只有一条延迟边信号且声明了 95 分位：种类名与归档产物一致，表里照旧写 p95
    assert set(edge_metric_kinds(default_adapter().spec_by_name).values()) == {("latency_p95", "p95")}
    assert T._edge_body({"kind": "latency_p95", "unit": "s", "base": 0.0045, "fault": 0.02, "ratio": 4.4, "change": 3.4}) == \
        "p95 0.0045->0.02s (4.4x; 3.4x scale)"


def test_edge_fact_renders_its_declared_label_and_unit():
    e = {"caller": "api-gateway", "callee": "auth-service", "kind": "rate_count:peer_call_rate", "unit": "rate",
         "base": 1.0, "fault": 5.0, "ratio": 5.0, "change": 4.0}
    assert T._edge_body(e) == "peer_call_rate 1->5rate (5x; 4x scale)"
    assert T._edge_body({**e, "kind": "ratio_err:peer_http_error_ratio", "unit": "ratio", "base": 0.0, "fault": 0.5,
                         "ratio": None, "from_zero": True}) == "peer_http_error_ratio 0->0.5ratio (from 0)"
    assert T._edge_body({**e, "kind": "error", "unit": "spans", "z": 3.2}) == "err 1->5 (5x; z3.2)"   # 归档产物照旧


def test_stage2_code_hardcodes_no_edge_kind_or_label():
    """调用边的种类名与标签只能来自目录声明：第二层源码里不许出现写死的延迟种类名 / 分位数标签。"""
    for py in sorted((ROOT / "delta_rca/stage2_distill").glob("*.py")):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value.strip() not in {"p95", "latency_p95"}, f"{py.name} 写死了调用边种类名 {node.value!r}"


def test_role_switches_disable_promotions_for_ablation():
    tel = _base_telemetry()
    tel["metrics"]["nacos"] = {"nacos_registry_dip": [{"base": [16, 16, 16], "fault": [16, 0, 16]}]}
    tel["client_edges"]["api-gateway->finance-service"] = {"base": 0, "fault": 20, "src": "client_span"}

    no_plat = run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS,
                              platform_probe=False, signal_probe=True)
    assert "nacos" not in no_plat["added_services"] and "finance-service" in no_plat["added_services"]

    no_sig = run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS,
                             platform_probe=True, signal_probe=False)
    assert "nacos" in no_sig["added_services"] and "finance-service" not in no_sig["added_services"]


def test_contract_fail_fast():
    doc = run_stage2_case(_s1_doc(), _base_telemetry(), members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS)
    bad = dict(doc, table={"text": "含中文", "chars": 3, "est_tokens": 1})
    with pytest.raises(ValueError):
        validate_distilled(bad, MEMBERS, CAND_FLAGS)
    bad2 = dict(doc, k=99)
    with pytest.raises(ValueError):
        validate_distilled(bad2, MEMBERS, CAND_FLAGS)


# ---- 5. 按需补查信号 / 触 0 事件排序（批 delta-runtime-catalog） ----

def _adapter_with(**by_signal):
    """在默认适配器上改个别信号的属性（测试用；其余条目不动）。"""
    base = default_adapter()
    return replace(base, metrics=tuple(replace(m, **by_signal[m.signal]) if m.signal in by_signal else m
                                       for m in base.metrics))


def test_on_demand_signals_stay_out_of_the_table_and_pool():
    """按需补查信号（适配器 on_demand=true）只取数入缓存：不进候选行、不计数、不参与补盲排序；
    同一份遥测不带 on_demand 时照常进表、照常可以凭它入池。"""
    tel = _base_telemetry()
    tel["metrics"]["api-gateway"] = {"cpu_ratio": [{"base": [0.1, 0.1, 0.1], "fault": [0.9, 0.9, 0.9]}]}
    tel["metrics"]["mysql"] = {"mysql_threads_running": [{"base": [10, 10, 10], "fault": [100, 100, 100]}]}
    tel["logs"]["api-gateway"] = {"base_warn": 200, "fault_warn": 200, "base_err": 80, "fault_err": 70}
    doc = run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS)
    api = {c["service"]: c for c in doc["candidates"]}["api-gateway"]
    assert [x["signal"] for x in api["own_deltas"]] == ["cpu_ratio", "error_logs"] and api["n_observed"] == 3
    assert "mysql" in doc["added_services"] and "cpu_ratio 0.1->0.9ratio" in doc["table"]["text"]

    ond = _adapter_with(cpu_ratio={"on_demand": True}, mysql_threads_running={"on_demand": True})
    doc = run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS, adapter=ond)
    api = {c["service"]: c for c in doc["candidates"]}["api-gateway"]
    assert [x["signal"] for x in api["own_deltas"]] == ["error_logs"] and api["n_observed"] == 2
    assert "cpu_ratio" not in api["magnitudes"] and "cpu_ratio" not in doc["table"]["text"]
    assert "mysql" not in doc["added_services"] and doc["config"]["promotion_rule"] == "categorical_then_strength"


def test_zero_dips_in_one_row_are_ordered_most_severe_first(monkeypatch):
    """同一行几条健康量表同时触 0（抓取存活、进程重启、Pod 就绪是同一事件的几种写法）：掉得最狠的
    （故障窗均值倍率最小）写最前，倍率相同按信号名；事件段预算装得下三种写法，不静默省略。"""
    tel = _base_telemetry()
    tel["metrics"]["api-gateway"] = {
        "pod_ready": [{"base": [1, 1, 1, 1], "fault": [1, 1, 1, 1, 1, 0, 0]}],         # 倍率 0.71
        "process_stable": [{"base": [1, 1, 1, 1], "fault": [1, 1, 1, 1, 0, 0, 0]}],     # 倍率 0.57
        "up_status": [{"base": [1, 1, 1, 1], "fault": [1, 1, 1, 0, 0, 0, 0]}],          # 倍率 0.43
    }
    doc = run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS)
    api = {c["service"]: c for c in doc["candidates"]}["api-gateway"]
    assert [x["status"] for x in api["own_deltas"]] == [ZERO_DIP] * 3
    assert [x["signal"] for x in api["own_deltas"]] == ["up_status", "process_stable", "pod_ready"]
    row = next(l for l in doc["table"]["text"].splitlines() if l.startswith("api-gateway |")).split(" | ")[5]
    assert row == ("[reached 0] up_status 1->0.4286bool (fault-window 0..1bool; mean 0.43x); "
                   "process_stable 1->0.5714bool (fault-window 0..1bool; mean 0.57x); "
                   "pod_ready 1->0.7143bool (fault-window 0..1bool; mean 0.71x)")
    # 预算不够时也只省最轻的那种写法，并写明省了几条
    monkeypatch.setattr(T, "EVENT_CHARS", 120)
    row = next(l for l in T.render_table(doc)["text"].splitlines() if l.startswith("api-gateway |")).split(" | ")[5]
    assert row.startswith("[reached 0] up_status 1->0.4286bool (fault-window 0..1bool; mean 0.43x); (+2 more reached-0 not listed)")


# ---- 遥测缓存与目录绑定（批 delta-cache-fingerprint） ----

def test_changed_fact_is_never_stored_as_zero_to_zero():
    """有变化的可比事实不许按小数位存成 0->0（批 delta-stage0-gap-diagnosis）：取值小于 1e-4 的小量（如以秒计的单次命令
    耗时 6e-6 s）此前两窗均值都被存成 0，表里写「0->0s (2.7x; 0x scale)」却算有变化。这样的事实改按有效数字存；
    只有一侧被存成 0 的（0->0.3）、真正的 0 与从零出现都不动——手写表的模型可见文本逐字节不变。"""
    r = series_delta([6e-06, 6.2e-06, 6.1e-06], [1.2e-05, 1.1e-05, 1.15e-05])
    assert r["status"] == CHANGED and r["from_zero"] is False
    assert r["base_mean"] == pytest.approx(6.1e-06, rel=1e-3) and r["fault_mean"] == pytest.approx(1.15e-05, rel=1e-3)
    assert r["base_std"] == pytest.approx(1e-07, rel=1e-2) and r["delta"] == pytest.approx(5.4e-06, rel=1e-3)
    assert r["change"] == pytest.approx(0.885, rel=1e-2) and r["magnitude"] == pytest.approx(0.885, rel=1e-2)
    text = T._fmt_fact({"signal": "command_latency", "unit": "s", "modality": "metric", **_metric_facts(r)})
    assert text.startswith("command_latency 6.1e-06->1.15e-05s (1.1e-05..1.2e-05; 1.89x; 0.8852x scale; z54")
    for base, fault in (([1e-06, 1e-06, 1e-06], [2e-06, 2e-06, 2e-06]), ([3e-05, 3e-05], [3.1e-05, 3.1e-05]),
                        ([1e-07, 1e-07, 1e-07], [1e-09, 1e-09, 1e-09])):
        got = series_delta(base, fault)
        assert got["status"] == CHANGED and got["base_mean"] != got["fault_mean"], (base, fault)
    one_side = series_delta([1e-05, 1e-05, 1e-05], [0.3, 0.3, 0.3])
    assert one_side["status"] == CHANGED and one_side["base_mean"] == 0.0 and one_side["fault_mean"] == 0.3   # 一侧为 0：照旧
    assert series_delta([0, 0], [0, 0])["status"] == FLAT                                                   # 真正的 0
    fz = series_delta([0, 0, 0], [1e-06, 2e-06, 1e-06])
    assert fz["from_zero"] is True and fz["base_mean"] == 0.0                                               # 从零出现单独归类，不动
    big = series_delta([0.012345, 0.012346], [0.012347, 0.012348])
    assert big["base_mean"] == 0.0123 and big["fault_mean"] == 0.0123                                       # 不是 0->0 的照旧按小数位存
    # 聚合标量（每窗一个值）同理
    a = agg_delta(0.02, 0.03)
    assert a["status"] == CHANGED and (a["base_ms"], a["fault_ms"]) == (0.02, 0.03)
    assert agg_delta(0.02, 0.02)["status"] == FLAT and agg_delta(0.0, 0.4)["base_ms"] == 0.0
    assert agg_delta(0.02, 0.4)["base_ms"] == 0.0


def test_uptime_reset_signal_reports_only_the_reset():
    """声明为 uptime_reset 的信号只声明「重置」这一件事（批 delta-stage0-v4）：没有重置就记平线——运行时间在每个窗口都在涨，
    把「涨了」当成事实会让每个候选行都被列为有变化（v2r 表里 1122 行如此）。出现重置（故障窗最小值低于基线见过的最小值）
    仍记 [restarted]；数值照存只是不算事实；样本不足的口径不变；没声明 uptime_reset 的普通序列照旧比较。"""
    flat = series_delta([100, 160, 220], [280, 340, 400], uptime_reset=True)
    assert flat["status"] == FLAT and flat["change"] == 0.0 and flat["magnitude"] == 0.0
    assert flat["base_mean"] == 160 and flat["fault_mean"] == 340            # 数值照存，只是不算事实
    reset = series_delta([100, 160, 220], [10, 70, 130], uptime_reset=True)
    assert reset["status"] == RESTARTED and reset["magnitude"] is None
    assert series_delta([0, 0, 0], [5, 6, 7], uptime_reset=True)["status"] == FLAT      # 从 0 开始计时也不是「从零出现」事实
    assert series_delta([100, 160], [340], uptime_reset=True)["status"] == FLAT          # 样本不足照旧
    assert series_delta([100, 160, 220], [280, 340, 400])["status"] == CHANGED            # 普通序列照旧
    # 进表：没有重置时这一行不列它；有重置时列 [restarted]
    adp = replace(default_adapter(), metrics=(*default_adapter().metrics, MetricSpec(
        signal="proc_uptime", expr="x", owner_mode="application", tier="primary", unit="s", profile="uptime_reset",
        rule={"uptime_reset": True}, group="g", desc="d")))
    tel = _base_telemetry()
    tel["metrics"]["api-gateway"] = {"proc_uptime": [{"base": [100, 160, 220], "fault": [280, 340, 400]}]}
    api = next(c for c in run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS,
                                          adapter=adp)["candidates"] if c["service"] == "api-gateway")
    assert api["own_deltas"] == [] and api["n_observed"] == 1 and api["magnitudes"] == {"proc_uptime": 0.0}
    tel["metrics"]["api-gateway"]["proc_uptime"] = [{"base": [5000, 5060, 5120], "fault": [20, 80, 140]}]
    doc = run_stage2_case(_s1_doc(), tel, members=MEMBERS, roles=ROLES, candidate_flags=CAND_FLAGS, adapter=adp)
    api = next(c for c in doc["candidates"] if c["service"] == "api-gateway")
    assert [x["status"] for x in api["own_deltas"]] == [RESTARTED] and "[restarted] proc_uptime" in doc["table"]["text"]


def test_telemetry_cache_is_bound_to_the_catalog():
    """遥测快照带目录指纹：取数时盖上现行目录的指纹；指纹随目录内容变（多声明一条信号、改一条 PromQL 都不一样）；
    读缓存前核对——指纹不符、或旧快照根本没有指纹 → fail-fast，不静默沿用缺信号的旧快照
    （主线曾沿用 12-03 的旧缓存，目录里后加的 8 条状态量从未进过表）。另锁「声明了却一次都没取到」的信号可被数出来。"""
    from delta_rca.stage2_distill.fetch import (
        check_cache_fingerprint, fetch_session_telemetry, signals_seen,
    )
    adp = default_adapter()
    fp = adp.telemetry_fingerprint
    assert len(fp) == 12 and fp == replace(adp).telemetry_fingerprint          # 同一份目录：指纹稳定
    bigger = replace(adp, metrics=(*adp.metrics, replace(adp.metrics[0], signal="extra_signal")))
    assert bigger.telemetry_fingerprint != fp                                   # 多声明一条信号：指纹变
    rewritten = replace(adp, metrics=(replace(adp.metrics[0], expr=adp.metrics[0].expr + " offset 1m"),
                                      *adp.metrics[1:]))
    assert rewritten.telemetry_fingerprint != fp                                # 改一条取数语句：指纹变

    class _EmptyProm:
        def query_range(self, expr, start, end):
            return []
    tel = fetch_session_telemetry({"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
                                  MEMBERS, _EmptyProm(), None, adapter=adp)
    assert tel["catalog_fingerprint"] == fp                                     # 取数时盖章
    check_cache_fingerprint(tel, adp, "x.json")                                 # 相符：放行
    with pytest.raises(ValueError, match="遥测缓存"):                           # 旧快照没有指纹
        check_cache_fingerprint({k: v for k, v in tel.items() if k != "catalog_fingerprint"}, adp, "x.json")
    with pytest.raises(ValueError, match="现行目录"):                           # 指纹不符
        check_cache_fingerprint({**tel, "catalog_fingerprint": "000000000000"}, adp, "x.json")
    with pytest.raises(ValueError, match="重取"):                               # 目录改了：旧快照作废
        check_cache_fingerprint(tel, bigger, "x.json")
    assert signals_seen(tel) == set()
    seen = signals_seen({"metrics": {"a": {"s1": [], "s2": []}, "b": {"s3": []}},
                         "edge_metrics": {"a->b": [{"signal": "s4", "base": [], "fault": []}]}})
    assert seen == {"s1", "s2", "s3", "s4"}
