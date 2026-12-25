"""结构分流与补栏取数（delta_rca 第三层：run_stage3 --mode llm --route-policy <策略>；现行主方法为 model_select）。

核心设计（零阈值、零打分、零系统硬编码、GT 盲）：
1. 结构判据只看第二层事实表里有没有系统声明的状态事件（ZERO_DIP / RESTARTED，对应表里的 [reached 0] /
   [restarted]；[from 0] 只是基线为 0 的数值变化，不算状态跃变）。有任一候选带状态事件 → state_event，
   否则 → no_state_event。不看 GT、不打嫌疑分、不调任何门槛。
2. 各策略共用完全相同的 9 列核心事实表、判读原则与回复格式，只在第 10 列起追加客观事实（原 9 列逐字节不动）。
   附加栏共四个家族：alert rules（系统监控配置自己声明的告警规则名与触发次数，按适配器 AlertSchema 从告警包
   转述，零 ES 查询）、unseen moved metrics 盲扫、rising error logs 日志摘要、call errors by kind 调用边错误
   分组（后三者分别见 metric_sweep.py、log_summary.py、content_table.py）。
3. ROUTE_POLICIES 共 9 种策略（run_stage3 的 --route-policy 不给 = DEFAULT_ROUTE_POLICY = model_select，
   2026-12-12 用户裁定把现行主方法固定为默认；显式给空串才是只有核心 9 列，供复现早期归档运行）：
   - model_select            : 现行主方法（2026-12-11 起）——补栏的决定权交给模型，两段式：先把 9 列裸核表连四个
                               家族的菜单给模型、由它点名要哪些（可为空），再按点名装栏、走正式判读；两路都把
                               四个家族一次采齐备用，任一家族没采到即报错
   （以下 8 种为按结构分流的代码定向策略：历史实验线与单栏消融，保留作复现。旧主方法 structured_multimodal
   ——state_event → alert_rules，no_state_event → 三栏——已于 2026-12-11 被模型自选取代、2026-12-12 移出本表，留档于
   delta_rca/archive/legacy_route_policy.py）
   - structured             : 首版两栏（state_event → alert_rules，no_state_event → call_errors）
   - structured_sweep       : 单栏消融（no_state_event 只加盲扫）
   - structured_log         : 单栏消融（no_state_event 只加日志摘要）
   - no_state_multimodal_only: 单分支消融（state_event 保持核心 9 列）
   - state_alert_only       : 单分支消融（no_state_event 保持核心 9 列）
   - no_state_call_only     : 单分支消融（state_event 保持核心 9 列）
   - all_alert_rules        : 均匀对照（两路都加 alert_rules）
   - all_call_errors        : 均匀对照（两路都加 call_errors）
   取舍依据与实测见 README「按『表里有没有状态事件』结构分流」「分支 2 多模态接入 routing.py」两节。
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from delta_rca.adapter import AlertSchema, field_value
from delta_rca.policy import RESTARTED, ZERO_DIP
from delta_rca.stage1_nomination.topological import alert_services
from delta_rca.stage2_distill.table import _pack_ranked, _require_facts, render_table
from delta_rca.stage3_rerank.content_table import CALL_HEAD, _append_columns, render_call_error_table
from delta_rca.stage3_rerank.metric_sweep import DEFAULT_SWEEP_DEDUP, smoothing_span

STATE_EVENT_STATUSES = frozenset({ZERO_DIP, RESTARTED})

ROUTE_STATE_EVENT = "state_event"
ROUTE_NO_STATE_EVENT = "no_state_event"
ROUTES = (ROUTE_STATE_EVENT, ROUTE_NO_STATE_EVENT)

ENRICH_NONE = "none"
ENRICH_ALERT_RULES = "alert_rules"
ENRICH_CALL_ERRORS = "call_errors"
ENRICH_METRIC_SWEEP = "metric_sweep"
ENRICH_LOG_SUMMARY = "log_summary"
ENRICH_MULTIMODAL = "multimodal"
ENRICH_MODEL_SELECT = "model_select"       # 补栏决定权交给模型（两段式；现役主方法，2026-12-11 采纳）
ENRICHMENTS = (
    ENRICH_NONE, ENRICH_ALERT_RULES, ENRICH_CALL_ERRORS,
    ENRICH_METRIC_SWEEP, ENRICH_LOG_SUMMARY, ENRICH_MULTIMODAL,
)

ROUTE_POLICIES: dict[str, dict[str, str]] = {
    "structured": {
        ROUTE_STATE_EVENT: ENRICH_ALERT_RULES,
        ROUTE_NO_STATE_EVENT: ENRICH_CALL_ERRORS,
    },
    "state_alert_only": {
        ROUTE_STATE_EVENT: ENRICH_ALERT_RULES,
        ROUTE_NO_STATE_EVENT: ENRICH_NONE,
    },
    "no_state_call_only": {
        ROUTE_STATE_EVENT: ENRICH_NONE,
        ROUTE_NO_STATE_EVENT: ENRICH_CALL_ERRORS,
    },
    "all_alert_rules": {
        ROUTE_STATE_EVENT: ENRICH_ALERT_RULES,
        ROUTE_NO_STATE_EVENT: ENRICH_ALERT_RULES,
    },
    "all_call_errors": {
        ROUTE_STATE_EVENT: ENRICH_CALL_ERRORS,
        ROUTE_NO_STATE_EVENT: ENRICH_CALL_ERRORS,
    },
    "structured_sweep": {
        ROUTE_STATE_EVENT: ENRICH_ALERT_RULES,
        ROUTE_NO_STATE_EVENT: ENRICH_METRIC_SWEEP,
    },
    "structured_log": {
        ROUTE_STATE_EVENT: ENRICH_ALERT_RULES,
        ROUTE_NO_STATE_EVENT: ENRICH_LOG_SUMMARY,
    },
    "model_select": {
        ROUTE_STATE_EVENT: ENRICH_MODEL_SELECT,
        ROUTE_NO_STATE_EVENT: ENRICH_MODEL_SELECT,
    },
    "no_state_multimodal_only": {
        ROUTE_STATE_EVENT: ENRICH_NONE,
        ROUTE_NO_STATE_EVENT: ENRICH_MULTIMODAL,
    },
}

DEFAULT_ROUTE_POLICY = "model_select"   # run_stage3 不给 --route-policy 时用的策略 = 现行主方法（2026-12-12 固定为默认）

RULE_CAP = 240                     # 告警规则栏每行字符预算（工程护栏）
RULE_HEAD = "alert rules"
_RULE_LEGEND = (
    f" Column 10 ({RULE_HEAD}) lists, per candidate, the monitoring alert rules that fired on that candidate "
    "during the incident window (with counts, earliest first), relayed as declared by the monitoring system; "
    "candidates with no alert show none, and omissions are counted in the cell."
)
RULE_LEGEND_FINGERPRINT = hashlib.sha256((RULE_HEAD + _RULE_LEGEND).encode("utf-8")).hexdigest()[:12]

SWEEP_HEAD = "unseen moved metrics"


def sweep_legend(span_s: int) -> str:
    """盲扫栏图例。计数器速率的平滑秒数不是写死的：由接入事实里声明的对比窗推出（metric_sweep.smoothing_span）。"""
    return (
        f" Column 10 ({SWEEP_HEAD}) lists, per candidate, raw metrics not already covered by column 6 that moved "
        f"between the baseline and fault windows (counters measured as smoothed {span_s}s rate), ordered by relative "
        "deviation from baseline variation (z) within a display budget; omissions are counted in the cell."
    )


SWEEP_LEGEND_FINGERPRINT = "b538ece3d470"   # 平滑跨度 60 秒时的盲扫图例指纹（模型可见文本，改一个字即触发单测失败）

LOG_SUMMARY_HEAD = "rising error logs"
_LOG_SUMMARY_LEGEND = (
    f" Column 10 ({LOG_SUMMARY_HEAD}) lists, per candidate, rising ERROR log tags (exception or status) and "
    "compact error message skeletons (from 0 new items first, then largest increase); only when a candidate "
    "has no rising ERROR does it fall back to rising WARN (marked WARN:). Components without own logs show "
    "upstream caller lines mentioning them (marked in callers:). Omissions are counted in the cell."
)
LOG_SUMMARY_LEGEND_FINGERPRINT = hashlib.sha256((LOG_SUMMARY_HEAD + _LOG_SUMMARY_LEGEND).encode("utf-8")).hexdigest()[:12]

def multimodal_legend(span_s: int) -> str:
    """三模态合栏图例：盲扫部分的平滑秒数同 sweep_legend，取本案对比窗推出的平滑跨度。"""
    return (
        f" Column 10 ({SWEEP_HEAD}) lists, per candidate, raw metrics not already covered by column 6 that moved "
        f"between the baseline and fault windows (counters measured as smoothed {span_s}s rate), ordered by relative "
        "deviation from baseline variation (z) within a display budget; "
        f"column 11 ({LOG_SUMMARY_HEAD}) lists rising ERROR log tags and compact error message skeletons "
        "(from 0 new items first, then largest increase; falling back to rising WARN marked WARN: only when a "
        "candidate has no rising ERROR; components without own logs show upstream caller lines marked in callers:); "
        f"column 12 ({CALL_HEAD}) lists changed calls on which errors increased (in or out), grouped by status "
        "code, exception type or span name. All three columns state observed facts only; omissions are counted "
        "in each cell."
    )


MULTIMODAL_LEGEND_FINGERPRINT = "0cc357e746f2"   # 平滑跨度 60 秒时的三模态图例指纹（模型可见文本，改一个字即触发单测失败）


def state_event_services(stage2_doc: dict) -> list[str]:
    """表内带系统声明状态事件（[reached 0] / [restarted]）的候选，按表内行序返回。旧版产物直接 fail-fast。"""
    _require_facts(stage2_doc)
    return [
        c["service"]
        for c in stage2_doc["candidates"]
        if any(s.get("status") in STATE_EVENT_STATUSES for s in c["own_deltas"])
    ]


def classify_structure(stage2_doc: dict) -> dict:
    """结构分流判据：表里有任一候选带系统声明状态事件 → state_event，否则 → no_state_event。
    n_from_zero_rows 仅作结构记账，不参与分流。"""
    ev = state_event_services(stage2_doc)
    fz = [
        c["service"]
        for c in stage2_doc["candidates"]
        if any(s.get("from_zero") for s in c["own_deltas"])
    ]
    return {
        "route": ROUTE_STATE_EVENT if ev else ROUTE_NO_STATE_EVENT,
        "has_state_event": bool(ev),
        "state_event_services": ev,
        "n_state_event_rows": len(ev),
        "n_from_zero_rows": len(fz),
    }


def enrichment_for(route: str, policy: str) -> str:
    """给定结构路由与路由策略，返回本案第 10 列要追加的事实类型；未知取值一律 fail-fast。"""
    if policy not in ROUTE_POLICIES:
        raise ValueError(f"未知路由策略：{policy!r}（可选 {tuple(ROUTE_POLICIES)}）")
    if route not in ROUTES:
        raise ValueError(f"未知结构路由：{route!r}（可选 {ROUTES}）")
    return ROUTE_POLICIES[policy][route]


_ES_ENRICHMENTS = frozenset({ENRICH_CALL_ERRORS, ENRICH_LOG_SUMMARY, ENRICH_MULTIMODAL, ENRICH_MODEL_SELECT})
_PROM_ENRICHMENTS = frozenset({ENRICH_CALL_ERRORS, ENRICH_METRIC_SWEEP, ENRICH_MULTIMODAL, ENRICH_MODEL_SELECT})


def policy_needs_alerts(policy: str) -> bool:
    if policy not in ROUTE_POLICIES:
        raise ValueError(f"未知路由策略：{policy!r}（可选 {tuple(ROUTE_POLICIES)}）")
    return (ENRICH_ALERT_RULES in ROUTE_POLICIES[policy].values()
            or ENRICH_MODEL_SELECT in ROUTE_POLICIES[policy].values())


def policy_needs_es(policy: str) -> bool:
    if policy not in ROUTE_POLICIES:
        raise ValueError(f"未知路由策略：{policy!r}（可选 {tuple(ROUTE_POLICIES)}）")
    return bool(set(ROUTE_POLICIES[policy].values()) & _ES_ENRICHMENTS)


def policy_needs_prom(policy: str) -> bool:
    if policy not in ROUTE_POLICIES:
        raise ValueError(f"未知路由策略：{policy!r}（可选 {tuple(ROUTE_POLICIES)}）")
    return bool(set(ROUTE_POLICIES[policy].values()) & _PROM_ENRICHMENTS)


def load_session_alerts(sessions_dir: Path, session_id: str, schema: AlertSchema | None = None) -> list[dict]:
    """按适配器 AlertSchema 读单案告警列表；缺文件或字段类型不对直接报错。"""
    schema = schema or AlertSchema()
    path = Path(sessions_dir) / session_id / f"{session_id}{schema.bundle_suffix}"
    if not path.exists():
        raise FileNotFoundError(f"告警包不存在：{path}")
    bundle = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict) or schema.alerts_field not in bundle:
        raise ValueError(f"告警包缺 {schema.alerts_field!r} 字段：{path}")
    alerts = bundle[schema.alerts_field]
    if not isinstance(alerts, list):
        raise ValueError(f"告警包 {schema.alerts_field!r} 不是列表：{path}")
    return alerts


def _clean_rule_name(raw) -> str:
    text = " ".join(str(raw or "").replace("|", "/").split())
    if not text:
        return "UNKNOWN"
    if not text.isascii():
        text = text.encode("ascii", "replace").decode("ascii")
    return text


def alert_rule_cells(
    alerts: list[dict],
    stage2_doc: dict,
    members,
    schema: AlertSchema | None = None,
    *,
    cap: int = RULE_CAP,
) -> dict[str, str]:
    """逐候选汇总告警包里触发的规则名与次数（按首发时刻升序、次数降序、名序），在预算内填成单行单元格。
    候选归属与第一层同一套 AlertSchema + alert_services；无告警候选为 none；超出从尾部整体省略并写明条数。"""
    schema = schema or AlertSchema()
    counts: dict[str, Counter] = {}
    first_at: dict[tuple[str, str], str] = {}
    for a in alerts:
        rule = _clean_rule_name(field_value(a, schema.rule_field))
        fired = str(field_value(a, schema.fired_at_field) or "")
        for svc in alert_services(a, members, schema):
            counts.setdefault(svc, Counter())[rule] += 1
            k = (svc, rule)
            first_at[k] = min(first_at[k], fired) if k in first_at else fired

    out: dict[str, str] = {}
    for c in stage2_doc["candidates"]:
        svc = c["service"]
        rc = counts.get(svc)
        if not rc:
            out[svc] = "none"
            continue
        ordered = sorted(rc.items(), key=lambda kv: (first_at[(svc, kv[0])], -kv[1], kv[0]))
        items = [(0, f"{rule}(x{n})") for rule, n in ordered]
        out[svc] = _pack_ranked(items, cap, "(+{n} more rules not listed)")
    return out


def render_alert_rule_table(stage2_doc: dict, rule_cells: dict[str, str]) -> dict:
    """原 9 列「只摆事实」表 + 第 10 列告警规则名（原 9 列逐字节不动）。"""
    out = _append_columns(stage2_doc, [RULE_HEAD], _RULE_LEGEND, {svc: [cell] for svc, cell in rule_cells.items()})
    return {**out, "rows_with_rules": out["filled"][0]}


def render_routed_table(
    stage2_doc: dict,
    enrichment: str,
    *,
    rule_cells: dict[str, str] | None = None,
    call_cells: dict[str, str] | None = None,
    sweep_cells: dict[str, str] | None = None,
    log_cells: dict[str, str] | None = None,
) -> dict:
    """统一分支表渲染入口（所有分支共用原 9 列且逐字节不动，按 enrichment 追加对应客观事实列）。"""
    if enrichment not in ENRICHMENTS:
        raise ValueError(f"未知分支扩展 enrichment：{enrichment!r}（可选 {ENRICHMENTS}）")
    if enrichment == ENRICH_NONE:
        return render_table(stage2_doc)
    if enrichment == ENRICH_ALERT_RULES:
        if rule_cells is None:
            raise ValueError("enrichment=alert_rules 必须提供 rule_cells")
        return render_alert_rule_table(stage2_doc, rule_cells)
    if enrichment == ENRICH_CALL_ERRORS:
        if call_cells is None:
            raise ValueError("enrichment=call_errors 必须提供 call_cells")
        return render_call_error_table(stage2_doc, call_cells)
    if enrichment == ENRICH_METRIC_SWEEP:
        if sweep_cells is None:
            raise ValueError("enrichment=metric_sweep 必须提供 sweep_cells")
        out = _append_columns(stage2_doc, [SWEEP_HEAD], sweep_legend(smoothing_span()),
                              {svc: [cell] for svc, cell in sweep_cells.items()})
        return {**out, "rows_with_sweep": out["filled"][0]}
    if enrichment == ENRICH_LOG_SUMMARY:
        if log_cells is None:
            raise ValueError("enrichment=log_summary 必须提供 log_cells")
        out = _append_columns(stage2_doc, [LOG_SUMMARY_HEAD], _LOG_SUMMARY_LEGEND,
                              {svc: [cell] for svc, cell in log_cells.items()})
        return {**out, "rows_with_logs": out["filled"][0]}
    # ENRICH_MULTIMODAL：第 10 列盲扫指标 | 第 11 列高密度日志（含 0-ERROR 回退 WARN）| 第 12 列调用边错误分组
    for name, val in (("sweep_cells", sweep_cells), ("log_cells", log_cells), ("call_cells", call_cells)):
        if val is None:
            raise ValueError(f"enrichment=multimodal 必须提供 {name}")
    cells_by_svc = {
        c["service"]: [
            sweep_cells.get(c["service"], "none"),
            log_cells.get(c["service"], "none"),
            call_cells.get(c["service"], "none"),
        ]
        for c in stage2_doc["candidates"]
    }
    out = _append_columns(stage2_doc, [SWEEP_HEAD, LOG_SUMMARY_HEAD, CALL_HEAD],
                          multimodal_legend(smoothing_span()), cells_by_svc)
    return {**out, "rows_with_sweep": out["filled"][0], "rows_with_logs": out["filled"][1],
            "rows_with_calls": out["filled"][2]}


def collect_branch_cells(
    enrichment: str,
    stage2_doc: dict,
    *,
    sessions_dir: Path | None = None,
    adapter=None,
    members=None,
    probe_ctx=None,
    excl_raw: set[str] | frozenset[str] | None = None,
    sweep_dedup: str = DEFAULT_SWEEP_DEDUP,
) -> dict | None:
    """按本案分支扩展类型只读采集所需列（state_event 路零 ES/Prom 查询，no_state_event 路只取所需模态）。
    sweep_dedup：盲扫去重口径——catalog（默认）= 目录常驻信号全局排除（已归档实测所用口径）；
    row = 再放回本行第 6 列被截断的信号（堵死两头落空，未经 LLM 实测）。"""
    if enrichment == ENRICH_MODEL_SELECT:
        # 模型自选策略：四栏全采（两段式判读的第一段由模型在菜单上点名装哪些），两半合并、缺栏即 fail-fast
        base = collect_branch_cells(ENRICH_ALERT_RULES, stage2_doc, sessions_dir=sessions_dir,
                                    adapter=adapter, members=members)
        mm = collect_branch_cells(ENRICH_MULTIMODAL, stage2_doc, sessions_dir=sessions_dir,
                                  adapter=adapter, members=members, probe_ctx=probe_ctx,
                                  excl_raw=excl_raw, sweep_dedup=sweep_dedup)
        merged = {**mm, **base, "enrichment": ENRICH_MODEL_SELECT}
        missing = [key for key in ("rule_cells", "sweep_cells", "log_cells", "call_cells")
                   if key not in merged or merged[key] is None]
        if missing:
            raise ValueError(f"模型自选策略取数不全：缺 {missing}")
        return merged
    if enrichment == ENRICH_NONE:
        return None
    if enrichment == ENRICH_ALERT_RULES:
        alerts = load_session_alerts(sessions_dir, stage2_doc["session_id"], adapter.alerts)
        return {"enrichment": enrichment, "rule_cells": alert_rule_cells(alerts, stage2_doc, members, adapter.alerts)}
    out: dict = {"enrichment": enrichment}
    if enrichment in (ENRICH_METRIC_SWEEP, ENRICH_MULTIMODAL):
        from delta_rca.stage3_rerank.metric_sweep import (
            SWEEP_DEDUP_MODES, covered_in_table_raw_metrics, covered_raw_metrics_for_candidate, sweep_service_metrics,
        )
        if sweep_dedup not in SWEEP_DEDUP_MODES:
            raise ValueError(f"未知盲扫去重口径：{sweep_dedup!r}（可选 {SWEEP_DEDUP_MODES}）")

        def _excl(c: dict) -> set[str]:
            if sweep_dedup == "catalog":
                return set(excl_raw) if excl_raw is not None else covered_in_table_raw_metrics(adapter)
            return covered_raw_metrics_for_candidate(adapter, c)

        out["sweep_cells"] = {
            c["service"]: sweep_service_metrics(
                probe_ctx.prom, c["service"], adapter,
                b0=probe_ctx.b0, t0=probe_ctx.t0, t1=probe_ctx.t1, exclude_names=_excl(c),
            )["cell"]
            for c in stage2_doc["candidates"]
        }
    if enrichment in (ENRICH_LOG_SUMMARY, ENRICH_MULTIMODAL):
        from delta_rca.stage3_rerank.log_summary import SEVERITY_TIERS, log_summary_cells_for
        raw_logs = log_summary_cells_for(probe_ctx, stage2_doc, tiers=SEVERITY_TIERS)
        out["log_cells"] = {svc: v["cell"] for svc, v in raw_logs.items()}
    if enrichment in (ENRICH_CALL_ERRORS, ENRICH_MULTIMODAL):
        from delta_rca.stage3_rerank.content_table import call_cells_for
        out["call_cells"] = call_cells_for(probe_ctx, stage2_doc)
    return out
