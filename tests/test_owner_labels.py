"""归属标签名的外置与归属解析单源（delta_rca/adapter.py）。

锁住的东西：
  1. 不声明时各归属方式的标签名与过去逐项相同：手写目录的指纹不变，第二层取数与第 0 步体检的归属结果不变；
  2. 接入事实文件可以声明另一套标签名（prometheus.owner_labels）：换名字后第二层取数、体检、合约都按声明的标签解析，
     目录指纹随之改变；声明不合法直接报错；
  3. 调用边的两个标签名取自归属方式自己的写法（edge:<调用方标签>-><被调方标签>），不写死；
  4. 归属方式写错了在加载目录时就报错，不静默取不到数。
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import (                                                          # noqa: E402
    DEFAULT_OWNER_LABELS, PROFILE_RULES, MetricSpec, SystemAdapter, default_adapter, edge_labels, load_adapter, resolve_owner,
    validate_owner_mode,
)
from delta_rca.stage0_catalog import contract                                           # noqa: E402
from delta_rca.stage0_catalog.contract import CatalogContractError                       # noqa: E402
from delta_rca.stage0_catalog.verify import verify_signals                              # noqa: E402
from delta_rca.stage2_distill.fetch import fetch_session_telemetry                       # noqa: E402

MEMBERS = ["api-gateway", "auth-service", "finance-service"]
CUSTOM = {"application": "service_name", "job": "scrape_job", "pod": "workload"}


def _spec(signal, expr, mode, profile="rate_count"):
    return MetricSpec(signal=signal, expr=expr, owner_mode=mode, tier="primary", unit="count", profile=profile,
                      rule=dict(PROFILE_RULES[profile]), group="g", desc="d")


class _Prom:
    """按表达式返回序列（取数时不带时间过滤）。"""

    def __init__(self, table):
        self.table = table

    def query_range(self, expr, start, end):
        return self.table.get(expr, [])


def test_default_owner_labels_keep_the_hand_catalog_identity():
    assert DEFAULT_OWNER_LABELS == {"application": "application", "job": "job", "pod": "pod"}
    adp = default_adapter()
    assert adp.owner_labels == DEFAULT_OWNER_LABELS
    assert adp.telemetry_fingerprint == "ea6ac0f11d42"                 # 这次外置没有改变手写目录的任何取数行为
    assert replace(adp, owner_labels=dict(DEFAULT_OWNER_LABELS)).telemetry_fingerprint == adp.telemetry_fingerprint


def test_owner_labels_can_be_declared_in_the_plumbing(tmp_path):
    base = {
        "schema": "delta_rca.adapter@v2", "system_name": "toy",
        "inventory_path": str(tmp_path / "inv.yaml"),
        "prometheus": {"default_endpoint": "http://prom:9090", "pod_info_query": "kube_pod_info", "job_aliases": {"exp": "db"}},
        "elasticsearch": {"logs_index": "logs-*", "traces_index": "traces-*"},
        "metrics": [{"signal": "ready", "expr": "max by (service_name) (m_ready)", "owner_mode": "application",
                     "profile": "bool_up", "group": "availability", "desc": "ready"}],
        "metric_groups": {"availability": "Is the owner up?"},
    }
    (tmp_path / "inv.yaml").write_text(json.dumps({"members": [{"name": "db", "role": "business"}]}), encoding="utf-8")

    def write(prom):
        (tmp_path / "adp.yaml").write_text(json.dumps({**base, "prometheus": prom}), encoding="utf-8")
        return load_adapter(tmp_path / "adp.yaml")

    default_prom = {k: v for k, v in base["prometheus"].items()}
    plain = write(default_prom)
    assert plain.owner_labels == DEFAULT_OWNER_LABELS and plain.job_aliases == {"exp": "db"}
    custom = write({**default_prom, "owner_labels": CUSTOM})
    assert custom.owner_labels == CUSTOM
    assert custom.telemetry_fingerprint != plain.telemetry_fingerprint    # 标签名变了，取数行为就变了：指纹必须跟着变
    partial = write({**default_prom, "owner_labels": {"application": "service_name"}})
    assert partial.owner_labels == {**DEFAULT_OWNER_LABELS, "application": "service_name"}   # 没声明的沿用常见写法
    for bad, hint in (({"application": ""}, "owner_labels"), ({"application": 5}, "owner_labels"),
                      ({"no_such_mode": "x"}, "owner_labels"), ({"job": "a", "scrape_job": "b"}, "owner_labels"),
                      (["application"], "owner_labels")):
        with pytest.raises(ValueError, match=hint):
            write({**default_prom, "owner_labels": bad})


def test_resolve_owner_follows_the_declared_labels():
    lbl = {"application": "api-gateway", "job": "exp", "pod": "auth-service-7d9f-abcde", "service": "api-gateway", "host": "x"}
    r = lambda mode, **kw: resolve_owner(mode, lbl, MEMBERS, job_aliases={"exp": "finance-service"}, **kw)   # noqa: E731
    assert (r("application"), r("job"), r("pod"), r("fixed:finance-service")) == (
        "api-gateway", "finance-service", "auth-service", "finance-service")
    assert r("application", owner_labels={"application": "service"}) == "api-gateway"          # 换了标签名：按声明的取
    assert r("application", owner_labels={"application": "job"}) is None             # application 方式不走 job 别名
    assert resolve_owner("job", lbl, MEMBERS, job_aliases={}, owner_labels={"job": "application"}) == "api-gateway"
    assert resolve_owner("application", {"application": "stranger"}, MEMBERS, job_aliases={}) is None  # 不在清单里：不属于任何候选
    for mode in ("app", "", "fixed:", "edge:a", "edge:a-b", "edge:->b"):
        with pytest.raises(ValueError, match="归属方式"):
            validate_owner_mode(mode)
    for mode in ("application", "job", "pod", "fixed:db-x", "edge:service->host", "edge:from_svc->to_svc"):
        validate_owner_mode(mode)
    assert edge_labels("edge:service->host") == ("service", "host") and edge_labels("edge:from_svc->to_svc") == ("from_svc", "to_svc")


def test_fetch_resolves_owners_by_the_declared_labels():
    own = _spec("ready", "max by (service_name) (m_ready)", "application", "bool_up")
    edge = _spec("peer_calls", "sum by (from_svc, to_svc) (m_calls_total)", "edge:from_svc->to_svc")
    pod = _spec("pod_ready", "max by (workload) (m_pod_ready)", "pod", "bool_up")
    window = {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"}
    t0 = datetime.fromisoformat(window["start"].replace("Z", "+00:00")).timestamp()
    points = [[int(t0 - 180 + 60 * i), "1"] for i in range(7)]                            # 基线 3 点 + 故障窗 4 点
    prom = _Prom({"max by (service_name) (m_ready)": [{"metric": {"service_name": "api-gateway"}, "values": points}],
                  "sum by (from_svc, to_svc) (m_calls_total)": [{"metric": {"from_svc": "api-gateway", "to_svc": "auth-service"},
                                                                 "values": points}],
                  "max by (workload) (m_pod_ready)": [{"metric": {"workload": "finance-service-7d9f-abcde"}, "values": points}]})
    custom = replace(default_adapter(), metrics=(own, edge, pod), metric_groups={}, owner_labels=CUSTOM)
    tel = fetch_session_telemetry(window, MEMBERS, prom, None, adapter=custom)
    assert set(tel["metrics"]) == {"api-gateway", "finance-service"} and set(tel["metrics"]["api-gateway"]) == {"ready"}
    assert list(tel["edge_metrics"]) == ["api-gateway->auth-service"]
    assert tel["catalog_fingerprint"] == custom.telemetry_fingerprint
    plain = replace(custom, owner_labels=dict(DEFAULT_OWNER_LABELS))
    tel = fetch_session_telemetry(window, MEMBERS, prom, None, adapter=plain)
    assert tel["metrics"] == {} and list(tel["edge_metrics"]) == ["api-gateway->auth-service"]
    # 默认标签名下自身信号解析不到候选；调用边的标签名写在归属方式里，不受影响


def test_contract_and_verify_follow_the_declared_edge_mode_and_labels():
    assert contract.check_owner_mode("edge:from_svc->to_svc", ("application", "edge:from_svc->to_svc"), MEMBERS) == "edge:from_svc->to_svc"
    with pytest.raises(CatalogContractError, match="owner_mode"):
        contract.check_owner_mode("edge:service->host", ("application", "edge:from_svc->to_svc"), MEMBERS)   # 不在本族允许范围内
    with pytest.raises(CatalogContractError, match="owner_mode"):
        contract.check_owner_mode("edge:from-to", ("application", "edge:from-to"), MEMBERS)                   # 写法不合法
    per_peer = [{"metric": {"from_svc": "api-gateway", "to_svc": peer}, "values": [[1, "1"]]} for peer in MEMBERS[1:]]
    own = [{"metric": {"service_name": "api-gateway"}, "values": [[1, "1"]]}]
    sigs = [{"signal": "peer_calls", "expr": "edge_expr", "owner_mode": "edge:from_svc->to_svc", "profile": "ratio_err"},
            {"signal": "ready", "expr": "own_expr", "owner_mode": "application", "profile": "bool_up"}]
    prom = _Prom({"edge_expr": per_peer, "own_expr": own})
    r = verify_signals(prom, sigs, MEMBERS, start="s", end="e", job_aliases={}, owner_labels=CUSTOM)
    assert [s["signal"] for s in r["kept"]] == ["peer_calls", "ready"]    # 调用边按声明的两个标签解析到调用方；多条序列不拦调用边
    assert [s["owners"] for s in r["kept"]] == [["api-gateway"], ["api-gateway"]]
    r = verify_signals(prom, sigs, MEMBERS, start="s", end="e", job_aliases={})
    assert [s["signal"] for s in r["kept"]] == ["peer_calls"] and [d["signal"] for d in r["dropped"]] == ["ready"]
    # 调用边的标签名写在归属方式里，与声明的归属标签无关；application 的标签名在默认写法下解析不到候选


def test_unknown_owner_mode_fails_when_the_catalog_is_loaded(tmp_path):
    doc = {
        "schema": "delta_rca.adapter@v2", "system_name": "toy", "inventory_path": str(tmp_path / "inv.yaml"),
        "prometheus": {"default_endpoint": "http://prom:9090", "pod_info_query": "kube_pod_info"},
        "elasticsearch": {"logs_index": "logs-*", "traces_index": "traces-*"},
        "metrics": [{"signal": "ready", "expr": "max by (application) (m_ready)", "owner_mode": "app",
                     "profile": "bool_up", "group": "availability", "desc": "ready"}],
        "metric_groups": {"availability": "Is the owner up?"},
    }
    (tmp_path / "inv.yaml").write_text(json.dumps({"members": [{"name": "db", "role": "business"}]}), encoding="utf-8")
    (tmp_path / "adp.yaml").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="归属方式"):
        load_adapter(tmp_path / "adp.yaml")


def test_system_adapter_exposes_its_owner_resolution():
    adp: SystemAdapter = replace(default_adapter(), job_aliases={"exp": "finance-service"}, owner_labels=CUSTOM)
    assert adp.owner_of("job", {"scrape_job": "exp"}, MEMBERS) == "finance-service"
    assert adp.owner_of("pod", {"workload": "auth-service-7d9f-abcde"}, MEMBERS) == "auth-service"
    assert adp.owner_of("fixed:finance-service", {}, MEMBERS) == "finance-service"
