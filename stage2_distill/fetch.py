"""第二层双窗只读取数器（delta_rca；全量由外部 SystemAdapter 驱动，零系统硬编码）。

特点：
- 只读查询 Prometheus 与 Elasticsearch（只读复用 active_rca 的连接器）；不修改共享数据面；
- 全部环境事实（PromQL 目录、pod_info 查询、job 别名、ES 索引名、平台依赖跨度选择器）均来自
  SystemAdapter，换系统零改代码；
- 基线窗 = 紧邻故障窗前等长窗口 [t0 - (t1 - t0), t0)；
- 取数分辨率由接入事实里声明的对比窗推出（policy.query_step_s / smoothing_span_s），代码里不写秒数；
  步长按声明的对比窗取，不随各案实际窗长变；
- ES 全部走聚合（size=0），消除 raw docs 截断偏置；严格用 TraceStatus==2（OTel ERROR）。
"""
from __future__ import annotations

import json
import math
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

from delta_rca.adapter import (
    DepTraceSpec, SystemAdapter, declared_comparison_window, default_adapter, edge_labels, pod_to_member)
from delta_rca import policy
from delta_rca.stage0_catalog.verify import window_seconds


ROOT = Path(__file__).resolve().parents[2]


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _iso_z(dt: datetime) -> str:
    return dt.isoformat().replace("+00:00", "Z")


def baseline_window(window: dict) -> dict:
    """等长前窗基线：[t0 - (t1 - t0), t0)。"""
    t0, t1 = _parse_iso(window["start"]), _parse_iso(window["end"])
    b0 = t0 - (t1 - t0)
    return {"start": _iso_z(b0), "end": window["start"], "t0_epoch": t0.timestamp()}


class PromClient:
    def __init__(self, endpoint: str = "http://localhost:19090", step: str | None = None, timeout: int = 15, *,
                 comparison_window: str | None = None):
        self.endpoint = endpoint.rstrip("/")
        # 对比窗声明（如 5m）：取数步长与计数器平滑跨度都由它推出；不传就用接入事实文件里声明的那一个
        self.comparison_window_s = window_seconds(comparison_window or declared_comparison_window())
        self.step = step or f"{policy.query_step_s(self.comparison_window_s)}s"
        self.timeout = timeout

    @property
    def smoothing_stride(self) -> int:
        """计数器速率在本分辨率下跨几个采样点平滑（与取数步长同一个来源：对比窗声明）。"""
        return policy.smoothing_stride(self.comparison_window_s)

    @property
    def step_seconds(self) -> int:
        """步长换算成整秒。只认「整数 + s」这一种写法。"""
        m = re.fullmatch(r"(\d+)s", self.step)
        if not m:
            raise ValueError(f"步长只接受「整数 + s」的写法：{self.step!r}")
        return int(m.group(1))

    def query_range(self, expr: str, start: str, end: str) -> list[dict]:
        q = urllib.parse.urlencode({"query": expr, "start": start, "end": end, "step": self.step})
        req = urllib.request.Request(f"{self.endpoint}/api/v1/query_range?{q}")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("status") != "success":
            raise RuntimeError(f"Prometheus query failed: {data.get('error')}")
        return data["data"]["result"]


def build_es_client():
    """只读复用 active_rca 的 ES 连接器（含 k8s secret 读取与自动 port-forward）。"""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from active_rca.query.catalog import load_catalog
    from active_rca.query.providers import make_provider, read_es_password_from_k8s

    cat = load_catalog(ROOT / "configs/query_catalog/gen3.yaml")
    return make_provider(cat, "elasticsearch", es_password=read_es_password_from_k8s())


def _split_values(pairs: list, t0_epoch: float) -> tuple[list[float], list[float]]:
    base, fault = [], []
    for ts, val in pairs:
        try:
            fv = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv):
            continue
        (base if float(ts) < t0_epoch else fault).append(fv)
    return base, fault


def _resolve_peer_host(raw: str, ip_map: dict[str, str], members: list[str]) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    if s in ip_map:
        return ip_map[s]
    # 去端口 / 命名空间后缀（e.g. svc-a.ns.svc.cluster.local:8080）
    host = s.split(":")[0].split(".")[0].lower()
    for m in members:
        if m.lower() == host:
            return m
    return None


def _build_ip_map(
    prom: PromClient,
    start: str,
    end: str,
    members: list[str],
    pod_info_query: str | None = None,
) -> dict[str, str]:
    q = pod_info_query or default_adapter().pod_info_query
    try:
        series = prom.query_range(q, start, end)
    except Exception:
        return {}
    out: dict[str, str] = {}
    for s in series:
        lbl = s.get("metric") or {}
        ip, pod = lbl.get("pod_ip"), lbl.get("pod")
        if not ip or not pod:
            continue
        svc = pod_to_member(pod, members)
        if svc:
            out[ip] = svc
    return out


def _es_search(es, index: str, body: dict) -> tuple[dict | None, str | None]:
    code, payload, err = es._request("POST", f"/{index}/_search", body)
    if code != 200 or not isinstance(payload, dict):
        return None, f"ES {index} status={code} err={err}"
    return payload, None


def _win_agg(b0: str, t0: str, t1: str, sub_aggs: dict) -> dict:
    return {
        "win": {
            "date_range": {
                "field": "@timestamp",
                "ranges": [
                    {"key": "base", "from": b0, "to": t0},
                    {"key": "fault", "from": t0, "to": t1},
                ],
            },
            "aggs": sub_aggs,
        }
    }


def _buckets_by_key(payload: dict) -> dict[str, dict]:
    return {b["key"]: b for b in payload.get("aggregations", {}).get("win", {}).get("buckets", [])}


def _dep_trace_filter(spec: DepTraceSpec, schema=None) -> list[dict]:
    sch = schema or default_adapter().telemetry_schema
    if spec.match_type == "span_prefix":
        return [{"wildcard": {sch.span_name_field: spec.value + "*"}}]
    if spec.match_type == "db_system":
        return [
            {"term": {sch.db_system_field: spec.value}},
            {"term": {sch.span_kind_field: sch.client_kind_value}},
        ]
    raise ValueError(f"Unsupported dep_trace match_type: {spec.match_type!r}")


def fetch_session_telemetry(
    window: dict,
    members: list[str],
    prom: PromClient,
    es=None,
    *,
    adapter: SystemAdapter | None = None,
) -> dict:
    """拉取单案全量双窗遥测快照（纯数据，不做候选池裁决，GT 盲）。"""
    adp = adapter or default_adapter()
    bw = baseline_window(window)
    b0, t0, t1, t0_ep = bw["start"], window["start"], window["end"], bw["t0_epoch"]
    mset = set(members)
    errors: list[str] = []

    # 1. pod_ip -> service 映射（供 ES 出站错误边解析对端）
    ip_map = _build_ip_map(prom, b0, t1, members, adp.pod_info_query)

    # 2. 批量 PromQL 双窗指标
    metrics: dict[str, dict[str, list[dict]]] = {}
    edge_metrics: dict[str, list[dict]] = {}

    for spec in adp.metrics:
        try:
            series = prom.query_range(spec.expr, b0, t1)
        except Exception as ex:
            errors.append(f"prom:{spec.signal}:{repr(ex)[:120]}")
            continue
        for s in series:
            lbl = s.get("metric") or {}
            bv, fv = _split_values(s.get("values") or [], t0_ep)
            if not bv and not fv:
                continue
            mode = spec.owner_mode
            if mode.startswith("edge:"):
                caller_label, peer_label = edge_labels(mode)
                caller = lbl.get(caller_label)
                callee = _resolve_peer_host(lbl.get(peer_label) or "", ip_map, members)
                if caller in mset and callee in mset and caller != callee:
                    key = f"{caller}->{callee}"
                    edge_metrics.setdefault(key, []).append({"signal": spec.signal, "base": bv, "fault": fv})
            else:
                svc = adp.owner_of(mode, lbl, members)                  # 归属解析单源：标签名与别名都来自适配器
                if svc:
                    metrics.setdefault(svc, {}).setdefault(spec.signal, []).append({"base": bv, "fault": fv})

    # 3. ES 双窗聚合（零截断）
    logs: dict[str, dict] = {}
    client_edges: dict[str, dict] = {}
    dep_traces: dict[str, dict] = {}

    if es is not None:
        sch = adp.telemetry_schema
        div_ms = sch.duration_divisor_to_ms
        # 3a. 错误日志（>=WARN 与 >=ERROR）
        p, err = _es_search(es, adp.logs_index, {
            "size": 0,
            "query": {"bool": {"filter": [
                {"range": {"SeverityNumber": {"gte": 13}}},
                {"range": {"@timestamp": {"gte": b0, "lte": t1}}},
            ]}},
            "aggs": _win_agg(b0, t0, t1, {
                "by_svc": {
                    "terms": {"field": sch.service_field, "size": 30},
                    "aggs": {"err": {"filter": {"range": {"SeverityNumber": {"gte": 17}}}}},
                }
            }),
        })
        if err:
            errors.append(err)
        elif p:
            bks = _buckets_by_key(p)
            for wkey in ("base", "fault"):
                for sb in bks.get(wkey, {}).get("by_svc", {}).get("buckets", []):
                    svc = sb["key"]
                    if svc not in mset:
                        continue
                    rec = logs.setdefault(svc, {"base_warn": 0, "fault_warn": 0, "base_err": 0, "fault_err": 0})
                    rec[f"{wkey}_warn"] = int(sb["doc_count"])
                    rec[f"{wkey}_err"] = int(sb["err"]["doc_count"])

        # 3b. 出站错误边（客户端跨度，错码由适配器 schema 定义）
        peer_field = sch.peer_address_fields[0]
        p, err = _es_search(es, adp.traces_index, {
            "size": 0,
            "query": {"bool": {"filter": [
                {"term": {sch.span_kind_field: sch.client_kind_value}},
                {"term": {"TraceStatus": sch.error_trace_status}},
                {"range": {"@timestamp": {"gte": b0, "lte": t1}}},
            ]}},
            "aggs": _win_agg(b0, t0, t1, {
                "by_caller": {
                    "terms": {"field": sch.service_field, "size": 30},
                    "aggs": {"by_peer": {"terms": {"field": peer_field, "size": 30}}},
                }
            }),
        })
        if err:
            errors.append(err)
        elif p:
            bks = _buckets_by_key(p)
            for wkey in ("base", "fault"):
                for cb in bks.get(wkey, {}).get("by_caller", {}).get("buckets", []):
                    caller = cb["key"]
                    if caller not in mset:
                        continue
                    for pb in cb["by_peer"]["buckets"]:
                        callee = _resolve_peer_host(pb["key"], ip_map, members)
                        if not callee or callee == caller:
                            continue
                        ek = f"{caller}->{callee}"
                        rec = client_edges.setdefault(ek, {"base": 0, "fault": 0, "src": "client_span"})
                        rec[wkey] += int(pb["doc_count"])

        # 3c. 目标服务属性错误边（字段名由适配器 schema 定义）
        if sch.target_service_field:
            p, err = _es_search(es, adp.traces_index, {
                "size": 0,
                "query": {"bool": {"filter": [
                    {"exists": {"field": sch.target_service_field}},
                    {"term": {"TraceStatus": sch.error_trace_status}},
                    {"range": {"@timestamp": {"gte": b0, "lte": t1}}},
                ]}},
                "aggs": _win_agg(b0, t0, t1, {
                    "by_caller": {
                        "terms": {"field": sch.service_field, "size": 30},
                        "aggs": {"by_target": {"terms": {"field": sch.target_service_field, "size": 30}}},
                    }
                }),
            })
            if err:
                errors.append(err)
            elif p:
                bks = _buckets_by_key(p)
                target_edges: dict[str, dict] = {}
                for wkey in ("base", "fault"):
                    for cb in bks.get(wkey, {}).get("by_caller", {}).get("buckets", []):
                        caller = cb["key"]
                        if caller not in mset:
                            continue
                        for tb in cb["by_target"]["buckets"]:
                            callee = _resolve_peer_host(tb["key"], ip_map, members)
                            if not callee or callee == caller:
                                continue
                            ek = f"{caller}->{callee}"
                            rec = target_edges.setdefault(ek, {"base": 0, "fault": 0, "src": "target_span"})
                            rec[wkey] += int(tb["doc_count"])
                for ek, tr in target_edges.items():
                    if ek not in client_edges or tr["fault"] > client_edges[ek]["fault"]:
                        client_edges[ek] = tr

        # 3d. 平台依赖面 trace（由外部 adapter.dep_traces 与 schema 驱动）
        for dep_spec in adp.dep_traces:
            if dep_spec.service not in mset:
                continue
            p, err = _es_search(es, adp.traces_index, {
                "size": 0,
                "query": {"bool": {"filter": _dep_trace_filter(dep_spec, sch) + [
                    {"range": {"@timestamp": {"gte": b0, "lte": t1}}},
                ]}},
                "aggs": _win_agg(b0, t0, t1, {
                    "errs": {"filter": {"term": {"TraceStatus": sch.error_trace_status}}},
                    "pct": {"percentiles": {"field": "Duration", "percents": [95, 99]}},
                    "max_d": {"max": {"field": "Duration"}},
                }),
            })
            if err:
                errors.append(err)
                continue
            if p:
                bks = _buckets_by_key(p)
                rec: dict = {}
                for wkey in ("base", "fault"):
                    bk = bks.get(wkey, {})
                    pct = (bk.get("pct") or {}).get("values") or {}
                    rec[f"{wkey}_total"] = int(bk.get("doc_count", 0))
                    rec[f"{wkey}_err"] = int((bk.get("errs") or {}).get("doc_count", 0))
                    rec[f"{wkey}_p95_ms"] = (pct.get("95.0") / div_ms) if pct.get("95.0") is not None else None
                    rec[f"{wkey}_p99_ms"] = (pct.get("99.0") / div_ms) if pct.get("99.0") is not None else None
                    md = (bk.get("max_d") or {}).get("value")
                    rec[f"{wkey}_max_ms"] = (md / div_ms) if md is not None else None
                dep_traces[dep_spec.service] = rec

    return {
        "window": {"start": t0, "end": t1},
        "baseline_window": {"start": b0, "end": t0},
        "catalog_fingerprint": adp.telemetry_fingerprint,      # 这份快照是按哪一份目录取的（读缓存前核对）
        "ip_map_size": len(ip_map),
        "metrics": metrics,
        "edge_metrics": edge_metrics,
        "logs": logs,
        "client_edges": client_edges,
        "dep_traces": dep_traces,
        "errors": errors,
    }


def check_cache_fingerprint(telemetry: dict, adapter: SystemAdapter, source: object = "") -> None:
    """遥测快照必须是按现行目录取的：指纹不符、或旧快照根本没有指纹 → 报错，不静默沿用。
    目录改了（多声明或改写一条信号）之后，旧缓存不会自己补上新信号；沿用它等于悄悄少看了信号。"""
    got, want = telemetry.get("catalog_fingerprint"), adapter.telemetry_fingerprint
    if got != want:
        raise ValueError(
            f"遥测缓存与现行目录不符：{source} 的快照指纹是 {got!r}，现行目录是 {want!r}。"
            "目录改了，旧快照不会补上新信号——请换一个缓存目录全量重取（只读，142 案约 2 分钟），旧缓存留作历史运行复现")


def signals_seen(telemetry: dict) -> set[str]:
    """这份遥测快照里实际取到过的目录信号名（自身指标 + 调用边指标；日志 / 调用链的聚合计数不是目录信号，不计）。"""
    seen = {sig for by_sig in (telemetry.get("metrics") or {}).values() for sig in (by_sig or {})}
    for items in (telemetry.get("edge_metrics") or {}).values():
        seen.update(str(it.get("signal")) for it in (items or []) if it.get("signal"))
    return seen
