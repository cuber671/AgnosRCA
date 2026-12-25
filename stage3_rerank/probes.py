"""第三层探针的取数层（delta_rca；GT 盲、零系统/采集栈硬编码、严格限池内）。

补查只补第二层表格里没有的事实：指标事实已经在「只摆事实」表里（每候选一行），所以不提供指标探针
（批 delta-probe-no-metrics；实测依据见 README：指标补查列出的信号表格对应行里全都有，多出来的只有服务级
错误 span 原始计数）。
模型点查某个服务的日志 / 调用链时，本模块负责池内校验与原始取数，压缩成小抄的流水线在
stage3_rerank/digest.py（去冗余 → 算双窗统计 → 按变化幅度排序 → 截断并写明省略数，不下判决）。
全部环境映射（ES 索引、字段名、耗时换算单位、错误状态码、PromQL、平台依赖跨度描述、组件别名声明）
均从外部 SystemAdapter 读取。对外只有一个入口 execute_probe(ctx, tool, args)，两个工具：
  1. probe_new_logs(ctx, service)       — Logs   ：日志模板的双窗计数（平台件无自身日志时看调用方）
  2. probe_edge_detail(ctx, src, dst)   — Traces ：src -> dst 调用边双窗统计

本模块不含任何判读门槛（批 delta-probe-noswitch 删去了自带私设门槛的旧探针实现，旧归档数字见提交 7c5eacb）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from delta_rca.adapter import SystemAdapter, TelemetrySchema, default_adapter
from delta_rca.policy import DEFAULT_GUARDRAILS
from delta_rca.stage2_distill.fetch import (
    _build_ip_map, _dep_trace_filter, _es_search, _parse_iso,
)

# ---------- 通用常量 ----------
MAX_SLICE_CHARS = DEFAULT_GUARDRAILS.max_slice_chars   # 小抄切片字符硬上限（工程预算护栏，单源 policy.py）

# 完全通用的日志模板归一化正则（零业务领域词：仅按通用格式剥离 UUID/时间戳/IP/哈希/动态键值/编号）
_RE_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_RE_ISO_TS = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b")
_RE_HEX0X = re.compile(r"\b0x[0-9a-fA-F]{4,}\b")
_RE_LONGHEX = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_RE_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
# 通用后缀型动态键值（如 *Id=/*No=/*Hash=/*Ms=/*Ip=/*Addr=/*Port=/*Pid=/*Num=/*Time=/*Ts=）
_RE_GENERIC_KV = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_.]*(?:id|no|hash|ms|ip|addr|address|port|pid|num|number|time|ts|token|key))=([^\s,;\]]+)",
    re.IGNORECASE,
)
# 通用编号形态（大写前缀+连字符/数字如 AB-12345 / REF99001）与 4 位以上长数字
_RE_ALPHA_ID = re.compile(r"\b[A-Z]{2,6}[-_]?(?:[0-9A-F]{4,}|\d{4,})\b")
_RE_LONG_NUM = re.compile(r"\b\d{4,}\b")
_RE_WS = re.compile(r"\s+")


@dataclass
class ProbeContext:
    """单案探针执行上下文（只读，GT 盲，由外部 SystemAdapter 驱动）。"""
    session_id: str
    window: dict                     # {"start": iso, "end": iso}
    baseline_window: dict            # {"start": iso, "end": iso}
    pool_services: list[str]
    members: list[str]
    roles: dict[str, str]            # svc -> "business" | "platform" | "infra"
    dependencies: list[tuple[str, str]]
    prom: Any = None                 # 只用于 IP → 服务归属映射（调用边按对端地址过滤）；探针不拉指标序列
    es: Any = None
    stage2_doc: dict | None = None
    adapter: SystemAdapter = field(default_factory=default_adapter)
    _ip_map: dict[str, str] | None = field(default=None, repr=False)

    @property
    def t0_epoch(self) -> float:
        return _parse_iso(self.window["start"]).timestamp()

    @property
    def b0(self) -> str:
        return self.baseline_window["start"]

    @property
    def t0(self) -> str:
        return self.window["start"]

    @property
    def t1(self) -> str:
        return self.window["end"]

    @property
    def schema(self) -> TelemetrySchema:
        return self.adapter.telemetry_schema

    def ip_map(self) -> dict[str, str]:
        if self._ip_map is None:
            self._ip_map = (
                _build_ip_map(self.prom, self.b0, self.t1, self.members, self.adapter.pod_info_query)
                if self.prom is not None else {}
            )
        return self._ip_map


# ---------- 公共校验与格式化 ----------

def _require_in_pool(service: str, pool: list[str]) -> str:
    if service not in pool:
        raise ValueError(f"Service {service!r} is outside candidate pool {pool}")
    return service


def _rel_sec(ts_iso: str | None, t0_epoch: float) -> float | None:
    if not ts_iso:
        return None
    try:
        return round(_parse_iso(ts_iso).timestamp() - t0_epoch, 1)
    except Exception:
        return None


def _fmt_offset(sec: float | None) -> str:
    if sec is None:
        return "none"
    sign = "+" if sec >= 0 else ""
    return f"{sign}{sec:.1f}s"


def _fmt_num(v: float | None, unit: str = "") -> str:
    if v is None:
        return "na"
    if unit == "ratio":
        return f"{v * 100:.0f}%"
    if unit == "ms":
        return f"{v:.0f}ms" if v >= 10 else f"{v:.1f}ms"
    if abs(v) >= 100:
        return f"{v:.0f}{unit}"
    if abs(v) >= 10:
        return f"{v:.1f}{unit}"
    return f"{v:.2f}{unit}"


def normalize_log_template(
    body: str,
    attrs: dict[str, Any] | None = None,
    schema: TelemetrySchema | None = None,
    ) -> str:
    """通用日志模板归一化（零业务词硬编码；附加属性列表由外部 TelemetrySchema 驱动）。

    保留原始正文（含中文）与完整长度；截断与关键码回收由 digest 按预算处理，这里不做任何判读。"""
    sch = schema or default_adapter().telemetry_schema
    raw = str(body or "")
    s = _RE_UUID.sub("<UUID>", raw)
    s = _RE_ISO_TS.sub("<TS>", s)
    s = _RE_GENERIC_KV.sub(r"\1=<*>", s)
    s = _RE_HEX0X.sub("<HEX>", s)
    s = _RE_LONGHEX.sub("<HEX>", s)
    s = _RE_IP.sub("<IP>", s)
    s = _RE_ALPHA_ID.sub("<ID>", s)
    s = _RE_LONG_NUM.sub("<NUM>", s)
    s = _RE_WS.sub(" ", s).strip()
    if attrs:
        tags = []
        for k in sch.log_error_attrs:
            v = attrs.get(k) or attrs.get(f"Attributes.{k}")
            if v and str(v) not in s:
                tags.append(f"{k}={v}")
        st_key = sch.log_http_status_attr
        st = attrs.get(st_key) or attrs.get(f"Attributes.{st_key}")
        if st and str(st) not in ("200", "0") and f"status={st}" not in s:
            tags.append(f"http={st}")
        if tags:
            s = (" ".join(tags) + " | " + s) if s else " ".join(tags)
    return s


def _extract_doc_attrs(src: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    nested = src.get("Attributes")
    if isinstance(nested, dict):
        out.update(nested)
    for k, v in src.items():
        if k.startswith("Attributes.") and v is not None:
            out[k[len("Attributes."):]] = v
    return out


# ---------- 取数助手（供 digest.py 的压缩流水线使用） ----------

def _fetch_service_log_templates(
    ctx: ProbeContext,
    service: str,
    start: str,
    end: str,
    *,
    limit: int,
    min_severity: int = 13,
) -> list[dict[str, Any]]:
    """拉取 [start, end] 内该服务 >= min_severity 的日志行并归一成模板。limit 必须由调用方按预算显式给出
    （取样上限不是静默截断：取到多少条由调用方如实折算并标注）。"""
    if ctx.es is None:
        return []
    sch = ctx.schema
    src_fields = ["@timestamp", "SeverityNumber", "SeverityText", "Body"]
    for k in sch.log_error_attrs:
        src_fields.append(f"Attributes.{k}")
    if sch.log_http_status_attr:
        src_fields.append(f"Attributes.{sch.log_http_status_attr}")
    if sch.log_target_attr:
        src_fields.append(f"Attributes.{sch.log_target_attr}")
    body = {
        "size": limit,
        "sort": [{"@timestamp": "asc"}],
        "_source": list(dict.fromkeys(src_fields)),
        "query": {"bool": {"filter": [
            {"term": {sch.service_field: service}},
            {"range": {"SeverityNumber": {"gte": min_severity}}},
            {"range": {"@timestamp": {"gte": start, "lte": end}}},
        ]}},
    }
    p, err = _es_search(ctx.es, ctx.adapter.logs_index, body)
    if err or not p:
        return []
    rows = []
    for h in (p.get("hits") or {}).get("hits") or []:
        src = h.get("_source") or {}
        attrs = _extract_doc_attrs(src)
        tpl = normalize_log_template(src.get("Body") or "", attrs, sch)
        if not tpl:
            continue
        rows.append({
            "ts": src.get("@timestamp"),
            "sev": int(src.get("SeverityNumber") or 0),
            "tpl": tpl,
            "target": attrs.get(sch.log_target_attr) if sch.log_target_attr else None,
        })
    return rows


def _platform_stems(ctx: ProbeContext, service: str) -> tuple[str, ...]:
    """这个组件在别的服务的日志里可能被叫成什么：它的服务名、服务名按分隔符拆出的词、
    适配器别名声明（platform_log_stems）里列的词（代码零服务名硬编码）。"""
    parts = [p.lower() for p in re.split(r"[-_.:]+", service) if len(p) >= 3]
    stems = set(parts)
    stems.add(service.lower())
    stems.update(ctx.adapter.platform_log_stems.get(service, ()))
    return tuple(sorted(stems))


def _edge_query_filter(ctx: ProbeContext, src: str, dst: str) -> dict[str, Any]:
    """构造 src -> dst 的 ES Trace 过滤条件（字段名与平台跨度全由外部适配器驱动）。"""
    sch = ctx.schema
    client_peer_should: list[dict[str, Any]] = []
    if sch.peer_address_fields:
        client_peer_should.append({"wildcard": {sch.peer_address_fields[0]: f"{dst}*"}})
    for ip, owner in ctx.ip_map().items():
        if owner == dst:
            for pf in sch.peer_address_fields:
                client_peer_should.append({"term": {pf: ip}})

    should: list[dict[str, Any]] = []
    if sch.target_service_field:
        should.append({"term": {sch.target_service_field: dst}})
    if client_peer_should:
        should.append({
            "bool": {
                "filter": [{"term": {sch.span_kind_field: sch.client_kind_value}}],
                "should": client_peer_should,
                "minimum_should_match": 1,
            }
        })

    dep_spec = ctx.adapter.dep_trace_by_service.get(dst)
    if dep_spec is not None:
        should.append({"bool": {"filter": _dep_trace_filter(dep_spec, sch)}})

    return {
        "bool": {
            "filter": [
                {"term": {sch.service_field: src}},
                {"range": {"@timestamp": {"gte": ctx.b0, "lte": ctx.t1}}},
            ],
            "should": should,
            "minimum_should_match": 1,
        }
    }


# ---------- 统一调度入口 ----------

PROBE_TOOLS = ("probe_new_logs", "probe_edge_detail")   # 只补表里没有的事实：指标事实已在第二层表里
PROBE_VIEW = "digest"       # 入档标识（区分旧归档运行），不是开关：探针实现只有小抄一种


def execute_probe(ctx: ProbeContext, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """统一安全分发器：校验工具名，交给 stage3_rerank.digest 的纯压缩小抄（去冗余 → 算双窗统计 →
    按变化幅度排序 → 截断并写明省略数；不下判决）。只接受 PROBE_TOOLS 里的两个工具。"""
    if tool not in PROBE_TOOLS:
        raise ValueError(f"Unknown probe tool: {tool!r} (allowed: {PROBE_TOOLS})")
    from .digest import render_digest            # 延迟导入：digest 复用本模块的取数助手
    return render_digest(ctx, tool, args)
