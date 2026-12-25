"""通用外部系统适配器加载器（delta_rca；彻底解耦算法与具体目标系统/采集栈）。

算法代码（stage1_nomination / stage2_distill / stage3_rerank）只消费 SystemAdapter 对象，不写死任何
系统清单路径、告警字段名、namespace、ES 索引名、服务名、采集管线自定义字段名或耗时换算单位。
换系统、换告警格式或换采集栈时只需替换外部 YAML。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, fields
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ADAPTER_PATH = ROOT / "delta_rca/configs/gen3_adapter.yaml"
DEFAULT_PLUMBING_PATH = ROOT / "delta_rca/configs/gen3_plumbing.yaml"     # 接入事实文件：对比窗长度等管线事实声明在这里
ADAPTER_SCHEMA = "delta_rca.adapter@v2"      # v2：指标目录自带类别表与逐条说明（v1 目录不再受理）

# ---------- 物理指标原型（只有布尔型语义开关，没有数字门槛） ----------
# 判读只问「变化是否显著超出信号自身噪声」（公式单源在 stage2_distill.delta，口径单源在 delta_rca.policy）；
# 原型只声明该物理类型特有的通用语义。此前原型里的相对倍率 / k_sigma / 饱和线 / 塌缩线与按单位的噪声底座
# （延迟 50ms、占比 1.5pp 等）已随批 delta-sigma-only 删除。
PROFILE_RULES: dict[str, dict[str, Any]] = {
    "bool_up": {                       # 常态为正的健康量表：故障窗触 0 即 ZERO_DIP；clean_base 要求基线全活
        "zero_dip": True, "clean_base": True,
    },
    "restart_count": {                 # 声明的重启计数：故障窗均值高于基线（零门槛）即 RESTARTED 事件
        "restart_rise": True,
    },
    "uptime_reset": {                  # 声明的 uptime 量表：故障窗最小值低于基线见过的最小值（重置）即 RESTARTED 事件
        "uptime_reset": True,
    },
    "bool_flag": {},                   # 常态为 0 的布尔标记
    "ratio_err": {},                   # [0,1] 无量纲错误率 / 丢包率
    "ratio_res": {},                   # [0,1] 无量纲资源占比
    "latency": {},                     # 耗时类
    "rate_count": {},                  # 速率 / 计数类
    "gauge_drop": {},                  # 只关注相对下降的常态非零量表
}
RULE_OVERRIDE_KEYS = ("clean_base",)   # 目录里允许按信号覆盖的语义开关（出现其它键即报错，不静默忽略）

# ---------- 归属方式：一条序列属于哪个候选 ----------
# application / job / pod   归属取序列上某个标签的取值（job 经别名对应到候选；pod 名取它所属的服务）；
# fixed:<候选>              整条序列属于该候选；
# edge:<调用方标签>-><被调方标签>   序列属于一条调用边，两个标签名就写在归属方式里。
# 前三种方式的标签名可以在接入事实文件的 prometheus.owner_labels 里声明（换一套标签命名也能用），不声明就用常见写法。
OWNER_APPLICATION, OWNER_JOB, OWNER_POD = "application", "job", "pod"
OWNER_EDGE = "edge:service->host"                   # 常见写法的调用边归属方式（标签名以各目录自己声明的为准）
OWNER_LABEL_KEYS = (OWNER_APPLICATION, OWNER_JOB, OWNER_POD)
DEFAULT_OWNER_LABELS = {"application": "application", "job": "job", "pod": "pod"}
_LABEL_NAME = r"[a-zA-Z_][a-zA-Z0-9_]*"
_EDGE_MODE_RE = re.compile(rf"^edge:(?P<caller>{_LABEL_NAME})->(?P<peer>{_LABEL_NAME})$")


# ---------- 采集栈字段映射（外置在 YAML）----------
@dataclass(frozen=True)
class TelemetrySchema:
    """采集管线字段名与单位映射（外置在 YAML，避免核心代码绑定特定 OTel 导出器）。"""
    duration_divisor_to_ms: float = 1000.0
    error_trace_status: int = 2
    service_field: str = "Resource.service.name.keyword"
    span_name_field: str = "Name.keyword"
    span_kind_field: str = "Kind.keyword"
    client_kind_value: str = "SPAN_KIND_CLIENT"
    peer_address_fields: tuple[str, ...] = (
        "Attributes.server.address.keyword",
        "Attributes.network.peer.address.keyword",
    )
    target_service_field: str = "Attributes.targetService.keyword"
    db_system_field: str = "Attributes.db.system.keyword"
    trace_error_fields: dict[str, str] = field(default_factory=lambda: {
        "http_status": "Attributes.http.response.status_code",
        "error_type": "Attributes.error.type.keyword",
        "exception_type": "Attributes.exception.type.keyword",
    })
    log_error_attrs: tuple[str, ...] = ("exception_type", "error_type", "error_code")
    log_http_status_attr: str = "http_status"
    log_target_attr: str = "targetService"


@dataclass(frozen=True)
class AlertSchema:
    """告警包字段映射（外置在 YAML 的 alerts 段；缺省值 = gen3 告警包格式）。

    第一层只认语义位（服务名、触发时刻、规则名……），不认具体字段名。路径用点分写法，段尾 [] 表示
    列表逐元素下钻：entities[].name 取每个元素的 name；单独的 entities[] 取列表里的字符串元素。
    """
    bundle_suffix: str = ".alert-bundle.json"
    alerts_field: str = "alerts"
    window_start_field: str = "observation_window.start"
    service_fields: tuple[str, ...] = ("labels.service", "entities[].service", "entities[].name",
                                       "entities[].entity", "entities[]")
    name_prefix: str = "service-"      # 服务名前缀归一（只去一层；空串 = 不处理）
    rule_field: str = "rule_id"
    fired_at_field: str = "fired_at"
    resolved_at_field: str = "resolved_at"
    severity_field: str = "severity"
    severity_rank: dict[str, int] = field(default_factory=lambda: {"critical": 3, "warning": 2, "info": 1})
    observed_value_field: str = "signal.observed_value"
    operator_field: str = "signal.operator"
    threshold_field: str = "signal.threshold"
    unit_field: str = "signal.unit"
    layer_field: str = "layer"
    signal_name_field: str = "signal.signal_name"

    def __post_init__(self) -> None:
        if not self.service_fields:
            raise ValueError("alerts.service_fields 不能为空：至少声明一个服务名所在字段")
        for p in self.service_fields:
            _check_field_path(p, "service_fields")
        for name in ("bundle_suffix", "alerts_field", "rule_field", "severity_field"):
            if not getattr(self, name):
                raise ValueError(f"alerts.{name} 不能为空")
        for name in ("window_start_field", "fired_at_field", "resolved_at_field", "observed_value_field",
                    "operator_field", "threshold_field", "unit_field", "layer_field", "signal_name_field"):
            _check_field_path(getattr(self, name), name)
        if not self.severity_rank:
            raise ValueError("alerts.severity_rank 不能为空")
        for sev, rank in self.severity_rank.items():
            if isinstance(rank, bool) or not isinstance(rank, int):
                raise ValueError(f"alerts.severity_rank 的取值必须是整数：{sev!r}={rank!r}")


_POD_RS_RE = re.compile(r"-[0-9a-f]{8,10}-[a-z0-9]{5}$")     # 常见的 Deployment pod 后缀（如 svc-a-6576dd6559-7xzt8 → svc-a）
_POD_STS_RE = re.compile(r"-\d+$")                         # 常见的 StatefulSet pod 后缀（如 svc-a-0 → svc-a）


def pod_to_member(pod: str, members: list[str]) -> str | None:
    """pod 名 → 它所属的清单成员（精确匹配 → 去掉 Deployment / StatefulSet 后缀 → 最长前缀）；对不上返回 None。"""
    if not pod:
        return None
    mset = set(members)
    if pod in mset:
        return pod
    cand = _POD_RS_RE.sub("", pod)
    if cand in mset:
        return cand
    cand2 = _POD_STS_RE.sub("", cand)
    if cand2 in mset:
        return cand2
    best = None                                                     # 最长前缀匹配（要求边界 '-'，避免误撞）
    for m in members:
        if pod.startswith(m + "-") and (best is None or len(m) > len(best)):
            best = m
    return best


def edge_labels(mode: str) -> tuple[str, str]:
    """调用边归属方式 edge:<调用方标签>-><被调方标签> → (调用方标签, 被调方标签)；不是合法的边方式直接报错。"""
    m = _EDGE_MODE_RE.match(str(mode))
    if not m:
        raise ValueError(f"归属方式 {mode!r} 不是合法的调用边写法（应为 edge:<调用方标签>-><被调方标签>）")
    return m.group("caller"), m.group("peer")


def validate_owner_mode(mode: Any) -> str:
    """归属方式必须是已知写法之一：application / job / pod / fixed:<非空候选> / edge:<标签>-><标签>；否则报错，原样返回。"""
    if mode in (OWNER_APPLICATION, OWNER_JOB, OWNER_POD):
        return mode
    if isinstance(mode, str) and mode.startswith("fixed:") and mode.split(":", 1)[1].strip():
        return mode
    if isinstance(mode, str) and _EDGE_MODE_RE.match(mode):
        return mode
    raise ValueError(f"归属方式 {mode!r} 不合法（可选 {OWNER_APPLICATION} / {OWNER_JOB} / {OWNER_POD} / fixed:<候选> / "
                     f"edge:<调用方标签>-><被调方标签>）")


def resolve_owner(mode: str, lbl: dict, members, *, job_aliases: dict[str, str],
                  owner_labels: dict[str, str] = DEFAULT_OWNER_LABELS) -> str | None:
    """序列按归属方式属于哪个清单成员（固定归属不看序列，直接是该候选）；解析不到清单成员返回 None。
    调用边不属于单个候选：两端用 edge_labels 取标签名后各自解析。"""
    validate_owner_mode(mode)
    mset = set(members)
    if mode.startswith("fixed:"):
        got = mode.split(":", 1)[1]
    elif mode.startswith("edge:"):
        got = lbl.get(edge_labels(mode)[0])
    else:
        label = owner_labels[mode]
        if mode == OWNER_JOB:
            job = lbl.get(label) or ""
            got = job_aliases.get(job, job)
        elif mode == OWNER_POD:
            got = pod_to_member(lbl.get(label) or "", list(members))
        else:
            got = lbl.get(label)
    return got if got in mset else None


def _build_owner_labels(raw: Any) -> dict[str, str]:
    """接入事实文件 prometheus.owner_labels（可省略）：只能写 OWNER_LABEL_KEYS 里的键，取值是非空字符串。"""
    if raw is None:
        return dict(DEFAULT_OWNER_LABELS)
    if not isinstance(raw, dict):
        raise ValueError(f"prometheus.owner_labels 必须是「归属方式: 标签名」映射：{raw!r}")
    unknown = sorted(set(raw) - set(OWNER_LABEL_KEYS))
    if unknown:
        raise ValueError(f"prometheus.owner_labels 有未知字段：{unknown}（可选 {list(OWNER_LABEL_KEYS)}）")
    labels = dict(DEFAULT_OWNER_LABELS)
    for key, value in raw.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"prometheus.owner_labels.{key} 必须是非空字符串（标签名）：{value!r}")
        labels[key] = value.strip()
    return labels


def _check_field_path(path: str, name: str) -> None:
    if not isinstance(path, str) or not path or any(seg == "" or seg == "[]" for seg in path.split(".")):
        raise ValueError(f"alerts.{name} 不是合法字段路径：{path!r}（点分，段尾 [] 表示列表下钻）")


def _walk(node: Any, segs: tuple[str, ...], path: str):
    """字段路径下钻生成器；中间节点为空（None）视为没有这个字段，类型不对直接报错。

    列表段（entities[].name / entities[]）：先取列表，再逐元素下钻；元素不是字典而后面还有键要取时，
    该元素只是没有这个字段（列表里混放字符串与字典是合法的）。"""
    if not segs:
        yield node
        return
    if node is None:
        return
    seg = segs[0]
    if seg.endswith("[]"):                       # 路径段已校验：[] 不会单独成段
        key = seg[:-2]
        if not isinstance(node, dict):
            raise ValueError(f"字段路径 {path!r}：{key} 应为字典，实际 {type(node).__name__}")
        if key not in node:
            return
        node = node[key]
        if node is None:
            return
        if not isinstance(node, list):
            raise ValueError(f"字段路径 {path!r}：{key} 应为列表，实际 {type(node).__name__}")
        for el in node:
            if not segs[1:] or isinstance(el, dict):
                yield from _walk(el, segs[1:], path)
        return
    if not isinstance(node, dict):
        raise ValueError(f"字段路径 {path!r}：{seg} 应为字典，实际 {type(node).__name__}")
    if seg in node:
        yield from _walk(node[seg], segs[1:], path)


def field_values(obj: Any, path: str) -> list[Any]:
    """按点分路径取一个字段的全部取值（列表段会展开）；没有这个字段返回 []。"""
    return list(_walk(obj, tuple(path.split(".")), path))


def field_value(obj: Any, path: str) -> Any | None:
    """按点分路径取第一个取值；没有返回 None。"""
    vals = field_values(obj, path)
    return vals[0] if vals else None


@dataclass(frozen=True)
class MetricSpec:
    signal: str
    expr: str
    owner_mode: str              # "application" | "job" | "pod" | "fixed:<svc>" | "edge:service->host"
    tier: str = "primary"        # "primary" | "context"
    unit: str = ""
    profile: str = "rate_count"
    rule: dict[str, Any] = field(default_factory=dict)
    tag: str = ""                # 语义标签（如 "restart"）：算法层只认标签，不认指标名
    group: str = ""              # 所属类别（metric_groups 的键）
    desc: str = ""               # 一句话说明这条信号量的是什么（给模型看的，纯 ASCII）
    on_demand: bool = False      # 按需补查信号：只取数入缓存供模型点名补查，不进第二层常驻表（不列、不计数、不参与补盲排序）

    @property
    def is_edge(self) -> bool:
        """调用边级信号：归属方式形如 edge:<调用方标签>-><被调方标签>，序列属于一条调用边而不是一个候选。"""
        return self.owner_mode.startswith("edge:")


@dataclass(frozen=True)
class DepTraceSpec:
    service: str
    match_type: str              # "span_prefix" | "db_system"
    value: str


@dataclass(frozen=True)
class SystemAdapter:
    system_name: str
    inventory_path: Path
    prom_endpoint: str
    pod_info_query: str
    job_aliases: dict[str, str]
    logs_index: str
    traces_index: str
    telemetry_schema: TelemetrySchema
    dep_traces: tuple[DepTraceSpec, ...]
    platform_log_stems: dict[str, tuple[str, ...]]    # 组件别名声明（键名是历史名字）：别的服务的日志用哪些词称呼这个成员
    metrics: tuple[MetricSpec, ...]
    alerts: AlertSchema = field(default_factory=AlertSchema)
    metric_groups: dict[str, str] = field(default_factory=dict)   # 类别名 -> 该类回答的问题（纯 ASCII）
    owner_labels: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_OWNER_LABELS))   # 归属方式 → 标签名

    @property
    def spec_by_name(self) -> dict[str, MetricSpec]:
        return {m.signal: m for m in self.metrics}

    def owner_of(self, mode: str, lbl: dict, members) -> str | None:
        """这条序列按归属方式属于哪个清单成员（解析不到返回 None）；调用边的两端用 edge_labels 取标签名后各自解析。"""
        return resolve_owner(mode, lbl, members, job_aliases=self.job_aliases, owner_labels=self.owner_labels)

    def metrics_by_group(self) -> dict[str, list[MetricSpec]]:
        """按类别列出信号（保持目录里的先后顺序）；第三层据此向模型交代「还能补查什么」。"""
        out: dict[str, list[MetricSpec]] = {g: [] for g in self.metric_groups}
        for m in self.metrics:
            out[m.group].append(m)
        return out

    @property
    def dep_trace_by_service(self) -> dict[str, DepTraceSpec]:
        return {d.service: d for d in self.dep_traces}

    @property
    def telemetry_fingerprint(self) -> str:
        """目录内容指纹（sha256 前 12 位）：凡决定「取哪些遥测、怎么取」的内容都算在内——信号目录、采集栈字段映射、
        平台依赖跨度、索引名、pod 信息查询、job 别名。遥测快照取数时盖上它；目录改了指纹就变，旧快照不许再被沿用。"""
        payload = {
            "metrics": [asdict(m) for m in self.metrics],
            "telemetry_schema": asdict(self.telemetry_schema),
            "dep_traces": [asdict(d) for d in self.dep_traces],
            "logs_index": self.logs_index, "traces_index": self.traces_index,
            "pod_info_query": self.pod_info_query, "job_aliases": self.job_aliases,
        }
        if self.owner_labels != DEFAULT_OWNER_LABELS:             # 标签名也决定怎么取数：不是常见写法时计入指纹
            payload["owner_labels"] = self.owner_labels
        text = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]

    def load_inventory(self) -> tuple[list[str], dict[str, str], dict[str, bool], list[tuple[str, str]]]:
        inv = yaml.safe_load(self.inventory_path.read_text(encoding="utf-8"))
        members = [m["name"] for m in inv["members"]]
        roles = {m["name"]: m.get("role", "business") for m in inv["members"]}
        cand_flags = {m["name"]: bool(m.get("candidate", True)) for m in inv["members"]}
        deps = [(d["caller"], d["callee"]) for d in inv.get("dependencies", [])]
        return members, roles, cand_flags, deps


def _build_metric_rule(entry: dict[str, Any]) -> dict[str, Any]:
    """按物理原型取语义开关（如健康量表归零）；目录里只允许覆盖 RULE_OVERRIDE_KEYS 里的键。"""
    profile = entry["profile"]
    if profile not in PROFILE_RULES:
        raise ValueError(f"Unknown metric profile: {profile!r}")
    unknown = sorted(set(entry) - {"signal", "expr", "owner_mode", "tier", "unit", "profile", "tag", "group", "desc",
                                   "on_demand", *RULE_OVERRIDE_KEYS})
    if unknown:
        raise ValueError(f"指标 {entry.get('signal')!r} 的目录项有未知字段：{unknown}（判读口径只在 delta_rca.policy 声明）")
    rule = dict(PROFILE_RULES[profile])
    if "clean_base" in entry:
        rule["clean_base"] = bool(entry["clean_base"])
    return rule


def _on_demand(entry: dict[str, Any]) -> bool:
    """on_demand 只接受布尔值（YAML 的 true / false）；其它写法报错，不猜。"""
    v = entry.get("on_demand", False)
    if not isinstance(v, bool):
        raise ValueError(f"指标 {entry.get('signal')!r} 的 on_demand 必须是布尔值（true / false）：{v!r}")
    return v


def _build_metric_groups(raw_groups: Any, metrics: tuple[MetricSpec, ...]) -> dict[str, str]:
    """类别表：每个类别回答一个关于候选服务的问题；每条信号必须属于其中一个类别、带一句话说明。
    说明是给模型看的（第三层据此交代「还能补查什么」），所以必须是纯 ASCII；缺了、悬空了都报错。
    一条指标都没有的适配器（只映射告警格式）没有类别表。"""
    if raw_groups is None and not metrics:
        return {}
    if not isinstance(raw_groups, dict) or not raw_groups:
        raise ValueError("适配器缺 metric_groups 段（或为空）：每条信号都要声明它属于哪个类别")
    groups: dict[str, str] = {}
    for g, question in raw_groups.items():
        if not isinstance(g, str) or not g.strip() or not g.isascii():
            raise ValueError(f"metric_groups 的类别名非法（须非空且为 ASCII）：{g!r}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"metric_groups.{g} 缺类别说明（该类回答什么问题）")
        if not question.isascii():
            raise ValueError(f"metric_groups.{g} 的类别说明必须是纯 ASCII（英文载体）")
        groups[g] = " ".join(question.split())
    for m in metrics:
        if not m.group:
            raise ValueError(f"指标 {m.signal!r} 缺 group（metric_groups 里的类别名；可选 {sorted(groups)}）")
        if m.group not in groups:
            raise ValueError(f"指标 {m.signal!r} 的类别 {m.group!r} 不在 metric_groups 里（可选 {sorted(groups)}）")
        if not m.desc:
            raise ValueError(f"指标 {m.signal!r} 缺 desc（一句话说明这条信号量的是什么）")
        if not m.desc.isascii():
            raise ValueError(f"指标 {m.signal!r} 的 desc 必须是纯 ASCII（英文载体）")
    orphans = sorted(set(groups) - {m.group for m in metrics})
    if orphans:
        raise ValueError(f"metric_groups 里有类别没有任何信号：{orphans}")
    return groups


def _build_schema(raw: dict[str, Any] | None) -> TelemetrySchema:
    if not raw:
        return TelemetrySchema()
    base = TelemetrySchema()
    return TelemetrySchema(
        duration_divisor_to_ms=float(raw.get("duration_divisor_to_ms", base.duration_divisor_to_ms)),
        error_trace_status=int(raw.get("error_trace_status", base.error_trace_status)),
        service_field=str(raw.get("service_field", base.service_field)),
        span_name_field=str(raw.get("span_name_field", base.span_name_field)),
        span_kind_field=str(raw.get("span_kind_field", base.span_kind_field)),
        client_kind_value=str(raw.get("client_kind_value", base.client_kind_value)),
        peer_address_fields=tuple(raw.get("peer_address_fields") or base.peer_address_fields),
        target_service_field=str(raw.get("target_service_field", base.target_service_field)),
        db_system_field=str(raw.get("db_system_field", base.db_system_field)),
        trace_error_fields=dict(raw.get("trace_error_fields") or base.trace_error_fields),
        log_error_attrs=tuple(raw.get("log_error_attrs") or base.log_error_attrs),
        log_http_status_attr=str(raw.get("log_http_status_attr", base.log_http_status_attr)),
        log_target_attr=str(raw.get("log_target_attr", base.log_target_attr)),
    )


def _build_alert_schema(raw: dict[str, Any] | None) -> AlertSchema:
    """告警字段映射：YAML 没写 alerts 段 → 缺省（gen3 格式）；写了未知字段即报错，不静默忽略。"""
    base = AlertSchema()
    if not raw:
        return base
    known = {f.name for f in fields(AlertSchema)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"alerts 段有未知字段：{unknown}（可选 {sorted(known)}）")
    kw = dict(raw)
    if "service_fields" in kw:
        if not isinstance(kw["service_fields"], (list, tuple)):
            raise ValueError("alerts.service_fields 必须是字段路径列表")
        kw["service_fields"] = tuple(str(x) for x in kw["service_fields"])
    if "severity_rank" in kw:
        if not isinstance(kw["severity_rank"], dict):
            raise ValueError("alerts.severity_rank 必须是「级别名: 整数」映射")
        kw["severity_rank"] = {str(k): v for k, v in kw["severity_rank"].items()}
    return AlertSchema(**kw)


def load_adapter(path: str | Path | None = None) -> SystemAdapter:
    p = Path(path) if path is not None else DEFAULT_ADAPTER_PATH
    if not p.is_absolute():
        p = ROOT / p
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    got = raw.get("schema")
    if got != ADAPTER_SCHEMA:
        hint = "（v1 指标目录不带类别 / 说明：补上 metric_groups 与每条信号的 group、desc 后改为 v2）" if got == "delta_rca.adapter@v1" else ""
        raise ValueError(f"Invalid adapter schema in {p}: {got!r}（本加载器只受理 {ADAPTER_SCHEMA!r}）{hint}")

    inv_p = Path(raw["inventory_path"])
    if not inv_p.is_absolute():
        inv_p = ROOT / inv_p

    prom = raw["prometheus"]
    es = raw["elasticsearch"]
    deps = tuple(
        DepTraceSpec(service=d["service"], match_type=d["match_type"], value=d["value"])
        for d in (es.get("dep_traces") or [])
    )
    stems = {                                         # 组件别名声明：别的服务的日志用哪些词称呼这个成员（原样读入、转小写）
        k: tuple(str(x).lower() for x in (v or []))
        for k, v in (es.get("platform_log_stems") or {}).items()
    }
    metrics = tuple(
        MetricSpec(
            signal=m["signal"],
            expr=m["expr"],
            owner_mode=validate_owner_mode(m["owner_mode"]),
            tier=m.get("tier", "primary"),
            unit=m.get("unit", ""),
            profile=m["profile"],
            rule=_build_metric_rule(m),
            tag=str(m.get("tag", "") or ""),
            group=str(m.get("group", "") or ""),
            desc=" ".join(str(m.get("desc", "") or "").split()),
            on_demand=_on_demand(m),
        )
        for m in (raw.get("metrics") or [])
    )
    return SystemAdapter(
        system_name=str(raw["system_name"]),
        inventory_path=inv_p,
        prom_endpoint=str(prom.get("default_endpoint", "http://localhost:19090")),
        pod_info_query=str(prom["pod_info_query"]),
        job_aliases=dict(prom.get("job_aliases") or {}),
        logs_index=str(es["logs_index"]),
        traces_index=str(es["traces_index"]),
        telemetry_schema=_build_schema(es.get("schema")),
        dep_traces=deps,
        platform_log_stems=stems,
        metrics=metrics,
        alerts=_build_alert_schema(raw.get("alerts")),
        metric_groups=_build_metric_groups(raw.get("metric_groups"), metrics),
        owner_labels=_build_owner_labels(prom.get("owner_labels")),
    )


@lru_cache(maxsize=4)
def default_adapter() -> SystemAdapter:
    return load_adapter(DEFAULT_ADAPTER_PATH)


@lru_cache(maxsize=4)
def declared_comparison_window(path: str | Path | None = None) -> str:
    """接入事实里声明的对比窗长度（synthesis.comparison_window，PromQL 时长，如 5m）：第二层的基线窗与故障窗各有多长。
    取数分辨率由它推出（policy.query_step_s / smoothing_span_s）。缺声明直接报错，不退回任何写死的秒数。"""
    p = Path(path) if path is not None else DEFAULT_PLUMBING_PATH
    if not p.is_absolute():
        p = ROOT / p
    window = (yaml.safe_load(p.read_text(encoding="utf-8")).get("synthesis") or {}).get("comparison_window")
    if not window:
        raise ValueError(f"接入事实文件缺 synthesis.comparison_window（第二层基线窗与故障窗各有多长，如 5m）：{p}")
    return str(window)
