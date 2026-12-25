"""第一层适配器化解耦单测（delta_rca；合成数据，零 LLM / 零 GT / 零归档）。

锁语义：
1. 默认告警映射 = 此前写死的读法：AlertSchema() 的缺省字段名逐项等于旧代码里的字面量；服务名的
   每一种出现位置（labels.service / entities[].service / entities[].name / entities[].entity /
   entities[] 字符串元素）、service- 前缀归一、清单外剔除、压缩文本行都按旧语义读出。
2. 换告警格式只改 YAML：标准 Alertmanager 风格（labels.alertname / startsAt / endsAt /
   labels.severity / annotations）经适配器 YAML 的 alerts 段映射后，与同内容的 gen3 格式孪生告警
   产出完全相同的时间表、C 路标签与候选池文档。
3. fail-fast：告警缺触发时刻 → 报错；YAML alerts 段有未知字段 / 服务名字段为空 / 级别表非整数 /
   字段名为空 → 加载即报错；字段路径的中间节点类型不对 → 报错，不静默跳过。
4. 第一层算法代码只经适配器取清单与告警映射：驱动模块不再自带清单路径，第一层代码不再自己读 YAML。
   （字符串字面量零系统名的静态扫描扩到 stage1_nomination/ 见 test_adapter_and_generalization.py）
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.adapter import AlertSchema, field_value, field_values, load_adapter   # noqa: E402
from delta_rca.stage1_nomination.compress import SECTIONS, compress_alerts           # noqa: E402
from delta_rca.stage1_nomination.run_stage1 import run_stage1_case                   # noqa: E402
from delta_rca.stage1_nomination.topological import (                                # noqa: E402
    alert_services, bearing_profile, build_context, topological_nominate)

MEMBERS = ["edge", "api", "auth", "db", "cache"]
EDGES = [("edge", "api"), ("api", "auth"), ("auth", "db"), ("api", "cache")]
ROLES = {"edge": "business", "api": "business", "auth": "business", "db": "infra", "cache": "infra"}
T1, T2, T3 = "2026-01-01T00:01:00Z", "2026-01-01T00:02:00Z", "2026-01-01T00:03:00Z"

# ---- 两种告警格式里的同一批告警（语义内容相同，只是字段名不同）----
SEMANTIC = [  # (服务, 触发, 恢复, 规则, 级别, 观测值)
    ("edge", T2, None, "HTTPClientTransportFailure", "critical", 0.05),
    ("api", T3, "2026-01-01T00:03:30Z", "HTTPErrorRateHigh", "warning", 0.06),
    ("api", T1, "2026-01-01T00:01:15Z", "HTTPErrorRateHigh", "warning", 0.05),
]


def _gen3_alerts() -> list[dict]:
    return [{"alert_id": f"ALT-{svc}-{fired}", "fired_at": fired, "resolved_at": resolved, "rule_id": rule,
             "severity": sev, "status": "FIRING", "layer": "http",
             "entities": [{"type": "service", "name": f"service-{svc}"}], "labels": {"service": svc},
             "signal": {"signal_name": "http_error_ratio", "observed_value": obs, "threshold": 0.04,
                        "operator": ">", "unit": "ratio"}}
            for svc, fired, resolved, rule, sev, obs in SEMANTIC]


def _alertmanager_alerts() -> list[dict]:
    return [{"startsAt": fired, "endsAt": resolved, "status": "firing",
             "generatorURL": "http://prom:9090/graph",
             "labels": {"alertname": rule, "service": svc, "severity": sev},
             "annotations": {"summary": "ignored free text", "layer": "http", "signal_name": "http_error_ratio",
                             "observed": obs, "threshold": 0.04, "operator": ">", "unit": "ratio"}}
            for svc, fired, resolved, rule, sev, obs in SEMANTIC]


ADAPTER_HEAD = """\
schema: delta_rca.adapter@v2
system_name: synthetic
inventory_path: configs/inventories/none.yaml
prometheus:
  pod_info_query: 'kube_pod_info{namespace="x"}'
elasticsearch:
  logs_index: "logs-*"
  traces_index: "traces-*"
"""
ALERTMANAGER_ALERTS = """\
alerts:
  bundle_suffix: ".am-bundle.json"
  alerts_field: "alerts"
  window_start_field: "window.start"
  service_fields: ["labels.service"]
  name_prefix: ""
  rule_field: "labels.alertname"
  fired_at_field: "startsAt"
  resolved_at_field: "endsAt"
  severity_field: "labels.severity"
  severity_rank: {critical: 3, warning: 2, info: 1}
  observed_value_field: "annotations.observed"
  operator_field: "annotations.operator"
  threshold_field: "annotations.threshold"
  unit_field: "annotations.unit"
  layer_field: "annotations.layer"
  signal_name_field: "annotations.signal_name"
"""


def _adapter(tmp_path: Path, tail: str):
    p = tmp_path / "adapter.yaml"
    p.write_text(ADAPTER_HEAD + tail, encoding="utf-8")
    return load_adapter(p)


# ---- 1. 默认映射 = 旧读法 ----

def test_default_alert_schema_is_the_former_hardcoded_reading():
    s = AlertSchema()
    assert s.service_fields == ("labels.service", "entities[].service", "entities[].name",
                                "entities[].entity", "entities[]")
    assert (s.name_prefix, s.rule_field, s.fired_at_field, s.resolved_at_field, s.severity_field) == (
        "service-", "rule_id", "fired_at", "resolved_at", "severity")
    assert s.severity_rank == {"critical": 3, "warning": 2, "info": 1}
    assert (s.observed_value_field, s.operator_field, s.threshold_field, s.unit_field) == (
        "signal.observed_value", "signal.operator", "signal.threshold", "signal.unit")
    assert (s.layer_field, s.signal_name_field) == ("layer", "signal.signal_name")
    assert (s.bundle_suffix, s.alerts_field, s.window_start_field) == (
        ".alert-bundle.json", "alerts", "observation_window.start")
    # 正式适配器 YAML 里显式写出的 alerts 段与缺省值一致（单一口径）
    assert load_adapter().alerts == AlertSchema()


def test_service_name_positions_prefix_and_inventory_filter():
    variants = [
        {"fired_at": T1, "labels": {"service": "service-api"}},                      # labels.service（带前缀）
        {"fired_at": T1, "entities": [{"service": "api"}]},                          # entities[].service
        {"fired_at": T1, "entities": [{"type": "service", "name": "service-api"}]},  # entities[].name（带前缀）
        {"fired_at": T1, "entities": [{"entity": "service-api"}]},                   # entities[].entity
        {"fired_at": T1, "entities": ["service-api"]},                               # entities[] 字符串元素
    ]
    for a in variants:
        assert alert_services(a, MEMBERS) == {"api"}
        assert bearing_profile([a], MEMBERS) == {"api": {"first": T1, "count": 1}}
    # 清单外剔除、前缀只去一层、非字符串值忽略、什么都没有 → 空集
    assert alert_services({"fired_at": T1, "labels": {"service": "ghost"}}, MEMBERS) == set()
    assert alert_services({"fired_at": T1, "labels": {"service": "service-service-api"}}, MEMBERS) == set()
    assert alert_services({"fired_at": T1, "labels": {"service": 7}}, MEMBERS) == set()
    assert alert_services({"fired_at": T1}, MEMBERS) == set()
    assert bearing_profile([{"fired_at": T1}], MEMBERS) == {}


def test_default_schema_compress_rows_match_former_reading():
    alerts = _gen3_alerts() + [{"fired_at": T1, "entities": [{"type": "node", "name": "node-1"}]}]  # 清单外一条
    ctx = build_context(alerts, MEMBERS, EDGES)
    out = compress_alerts(alerts, ctx, ROLES, window_start=T1)
    rows = [l for l in out["text"].splitlines() if " | " in l]
    assert rows[0] == "api | HTTPErrorRateHigh x2 | 00:01:00..00:03:30 | warning | 0.05>0.04 ratio"
    assert rows[1] == "edge | HTTPClientTransportFailure x1 | 00:02:00..00:02:00 | critical | 0.05>0.04 ratio"
    assert "outside the service inventory: 1" in out["text"] and "Window start 00:01:00 UTC" in out["text"]
    assert out["n_rows"] == 2 and out["n_bearing"] == 2 and out["n_alerts"] == 4
    rich = compress_alerts(alerts, ctx, ROLES, window_start=T1, rich=True)["text"]
    assert "HTTPErrorRateHigh[http/http_error_ratio] x2" in rich
    assert "HTTPClientTransportFailure[http/http_error_ratio] x1" in rich
    # 显式传入默认映射与不传一致
    assert compress_alerts(alerts, ctx, ROLES, window_start=T1, schema=AlertSchema()) == out


# ---- 2. 换告警格式只改 YAML ----

def test_field_path_helper():
    doc = {"a": {"b": [1, 2]}, "e": [{"n": "x"}, {"n": "y"}, {"m": "z"}], "s": ["p", "q"], "n": None}
    assert field_value(doc, "a.b") == [1, 2]
    assert field_values(doc, "e[].n") == ["x", "y"]
    assert field_values(doc, "e[]") == [{"n": "x"}, {"n": "y"}, {"m": "z"}]
    assert field_values(doc, "s[]") == ["p", "q"]
    assert field_value(doc, "missing.deep") is None and field_values(doc, "missing[]") == []
    assert field_value(doc, "n.x") is None                                    # 空节点 = 没有这个字段


def test_alertmanager_format_via_yaml_matches_gen3_twin(tmp_path):
    schema = _adapter(tmp_path, ALERTMANAGER_ALERTS).alerts
    assert schema.fired_at_field == "startsAt" and schema.name_prefix == ""
    g, am = _gen3_alerts(), _alertmanager_alerts()
    # C 路标签与候选池合并：只差字段名，结果相同
    assert topological_nominate(am, MEMBERS, EDGES, schema=schema) == topological_nominate(g, MEMBERS, EDGES)
    ctx_g, ctx_am = build_context(g, MEMBERS, EDGES), build_context(am, MEMBERS, EDGES, schema=schema)
    assert ctx_am["profile"] == ctx_g["profile"] and ctx_am["topo"] == ctx_g["topo"]
    # 时间表：默认视图 / 附加小节 / 行内补层级 + 名序，三种视图都逐字节相同
    for kw in ({}, {"sections": SECTIONS}, {"rich": True, "sections": SECTIONS, "row_order": "alpha"}):
        out_am = compress_alerts(am, ctx_am, ROLES, window_start=T1, schema=schema, **kw)
        out_g = compress_alerts(g, ctx_g, ROLES, window_start=T1, **kw)
        assert out_am == out_g, kw
    text = compress_alerts(am, ctx_am, ROLES, window_start=T1, schema=schema)["text"]
    assert "api | HTTPErrorRateHigh x2 | 00:01:00..00:03:30 | warning | 0.05>0.04 ratio" in text


def test_alertmanager_format_end_to_end_same_pool_document(tmp_path):
    schema = _adapter(tmp_path, ALERTMANAGER_ALERTS).alerts
    sd_g = tmp_path / "gen3" / "session-000001"
    sd_am = tmp_path / "am" / "session-000001"
    sd_g.mkdir(parents=True)
    sd_am.mkdir(parents=True)
    (sd_g / "session-000001.alert-bundle.json").write_text(json.dumps(
        {"observation_window": {"start": T1, "end": T3}, "alerts": _gen3_alerts()}), encoding="utf-8")
    (sd_am / "session-000001.am-bundle.json").write_text(json.dumps(
        {"window": {"start": T1, "end": T3}, "alerts": _alertmanager_alerts()}), encoding="utf-8")
    stat_rec = {"status": "OK", "ranking": ["cache", "api", "auth", "db", "edge"], "scores": {"cache": 3.2}}
    fake = lambda p: ('{"candidates": ["api", "edge"]}', {"input_tokens": 100})     # noqa: E731
    common = dict(llm_fn=fake, stat_rec=stat_rec, members=MEMBERS, edges=EDGES, roles=ROLES, model="fake")
    assert run_stage1_case(sd_am, schema=schema, **common) == run_stage1_case(sd_g, **common)
    with pytest.raises(FileNotFoundError):
        run_stage1_case(sd_am, **common)                    # 不给映射就找不到告警包（不静默兜底）


# ---- 3. fail-fast ----

def test_alert_schema_fail_fast(tmp_path):
    with pytest.raises(ValueError, match="fired_at"):
        bearing_profile([{"alert_id": "X"}], MEMBERS)                 # 缺触发时刻
    with pytest.raises(ValueError, match="startsAt"):
        bearing_profile([{"startsAt": None}], MEMBERS, schema=AlertSchema(fired_at_field="startsAt"))
    # YAML alerts 段：未知字段 / 服务名字段为空 / 级别表非整数 / 字段名为空
    with pytest.raises(ValueError, match="bogus_field"):
        _adapter(tmp_path, "alerts:\n  bogus_field: x\n")
    with pytest.raises(ValueError, match="service_fields"):
        _adapter(tmp_path, "alerts:\n  service_fields: []\n")
    with pytest.raises(ValueError, match="severity_rank"):
        _adapter(tmp_path, "alerts:\n  severity_rank: {critical: high}\n")
    with pytest.raises(ValueError, match="rule_field"):
        _adapter(tmp_path, "alerts:\n  rule_field: \"\"\n")
    with pytest.raises(ValueError, match="service_fields"):
        AlertSchema(service_fields=())
    with pytest.raises(ValueError, match="fired_at_field"):
        AlertSchema(fired_at_field="fired..at")                      # 空路径段
    # 路径中间节点类型不对：报错而不是静默跳过
    with pytest.raises(ValueError, match="labels.service"):
        alert_services({"fired_at": T1, "labels": ["api"]}, MEMBERS)
    with pytest.raises(ValueError, match="entities"):
        alert_services({"fired_at": T1, "entities": {"name": "api"}}, MEMBERS)
    quiet = build_context([], MEMBERS, EDGES)
    with pytest.raises(ValueError, match="signal.observed_value"):
        compress_alerts([{"fired_at": T1, "labels": {"service": "api"}, "signal": "oops"}],
                        quiet, ROLES, window_start=T1)


# ---- 4. 清单与告警映射单源在适配器 ----

def test_stage1_code_takes_inventory_and_alert_mapping_from_adapter_only():
    src = (ROOT / "delta_rca/stage1_nomination/run_stage1.py").read_text(encoding="utf-8")
    assert "INVENTORY" not in src and "def load_inventory" not in src
    assert "load_adapter" in src and ".load_inventory()" in src and "adp.alerts" in src
    for py in sorted((ROOT / "delta_rca/stage1_nomination").glob("*.py")):
        text = py.read_text(encoding="utf-8")
        assert "safe_load" not in text, f"{py.name} 不应自己读 YAML"
        for legacy in ("\"fired_at\"", "\"rule_id\"", "\"observed_value\"", "\"entities\"", "\"alert-bundle.json\""):
            assert legacy not in text, f"{py.name} 仍写死告警字段名 {legacy}"
