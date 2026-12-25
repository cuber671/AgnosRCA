"""A 路输入压缩器（delta_rca 第一层）：告警包 → 告警时间表。确定性、GT 盲。

每行一个（服务 × 规则），按首发时间升序（告警包本身不是时序的，首发序是模型的判读线索）：
    服务 | 规则 ×次数 | 首发..末发 | 级别 | 观测值 运算符 阈值 单位

压缩只聚合、不改任何观测：触发次数、首末时间、最高级别、首发那条的
观测值/阈值全部保留；清单外实体的告警计数不静默丢。载体为 EN。

两个附加小节（relations=带警服务 1 跳静态调用关系、silent_platform=无告警
的平台/基础设施成员）默认关，只作消融；取舍依据见 README 的「第一层选型记录」。

告警字段名不在本模块：服务名、触发时刻、规则、级别、观测值/阈值所在字段由适配器告警映射
声明（delta_rca.adapter.AlertSchema），本模块只按映射取值；不给映射即用缺省（gen3 告警包格式）。
"""
from __future__ import annotations

from delta_rca.adapter import AlertSchema, field_value

from .topological import alert_services

PLATFORM_ROLES = ("platform", "infra")


def _num(v) -> str:
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def _clock(iso) -> str:
    """'2026-11-10T16:17:53Z' → '16:17:53'（窗内时刻；日期只在窗口行出现）。"""
    return iso[11:19] if isinstance(iso, str) and len(iso) >= 19 else str(iso)


def _observation(a: dict, schema: AlertSchema) -> str:
    return (f"{_num(field_value(a, schema.observed_value_field))}{field_value(a, schema.operator_field) or 'vs'}"
            f"{_num(field_value(a, schema.threshold_field))} {field_value(a, schema.unit_field) or ''}").strip()


def _rule_tag(a: dict, rule: str, rich: bool, schema: AlertSchema) -> str:
    """rich=False → 规则名；rich=True → 规则名[层级/信号名]（带上原包里的层级与信号名）。"""
    if not rich:
        return rule
    layer = field_value(a, schema.layer_field) or "-"
    name = field_value(a, schema.signal_name_field) or "-"
    return f"{rule}[{layer}/{name}]"


SECTIONS = ("relations", "silent_platform")
DEFAULT_SECTIONS: tuple = ()          # 默认只留时间表（依据见模块头）
ROW_ORDERS = ("onset", "alpha")


def compress_alerts(alerts: list[dict], ctx: dict, roles: dict[str, str],
                    window_start=None, rich: bool = False, sections=DEFAULT_SECTIONS,
                    row_order: str = "onset", schema: AlertSchema | None = None) -> dict:
    """告警列表 + build_context 结果 → {text, chars, n_rows, n_bearing, n_alerts}。

    行内观测值取该（服务 × 规则）里**最早**那条（告警先按触发时刻稳定排序）。
    sections：附加小节（relations=调用关系；silent_platform=无告警平台成员）；
    row_order：onset=服务按首发序 / alpha=服务按名序（位置锚定消融；首发时刻仍在时间列里）。
    """
    schema = schema or AlertSchema()
    if set(sections) - set(SECTIONS):
        raise ValueError(f"未知小节：{set(sections) - set(SECTIONS)}（可选 {SECTIONS}）")
    if row_order not in ROW_ORDERS:
        raise ValueError(f"未知行序：{row_order!r}（可选 {ROW_ORDERS}）")
    prof, callees, callers = ctx["profile"], ctx["callees"], ctx["callers"]
    groups: dict[tuple[str, str], dict] = {}
    outside = 0
    for a in sorted(alerts, key=lambda x: field_value(x, schema.fired_at_field) or ""):
        fired = field_value(a, schema.fired_at_field) or ""
        rule = field_value(a, schema.rule_field) or "UNKNOWN"
        svc_set = alert_services(a, ctx["members"], schema)
        if not svc_set:
            outside += 1
        for s in svc_set:
            g = groups.get((s, rule))
            if g is None:
                g = groups[(s, rule)] = {"n": 0, "first": fired, "last": fired,
                                         "sev": "", "sev_rank": 0, "obs": None,
                                         "tag": _rule_tag(a, rule, rich, schema)}
            g["n"] += 1
            g["first"] = min(g["first"], fired)
            g["last"] = max(g["last"], field_value(a, schema.resolved_at_field) or fired)
            sev = field_value(a, schema.severity_field) or ""
            r = schema.severity_rank.get(sev, 0)
            if r > g["sev_rank"]:
                g["sev_rank"], g["sev"] = r, sev
            if g["obs"] is None:                      # 最早一条的观测
                g["obs"] = _observation(a, schema)

    rows = []
    for s in (sorted(prof) if row_order == "alpha" else prof):
        for (svc, rule), g in sorted((kv for kv in groups.items() if kv[0][0] == s),
                                     key=lambda kv: (-kv[1]["n"], kv[0][1])):
            rows.append(f"{svc} | {g['tag']} x{g['n']} | {_clock(g['first'])}..{_clock(g['last'])}"
                        f" | {g['sev']} | {g['obs']}")

    rel = [f"{s} -> calls: [{', '.join(sorted(callees.get(s, ())))}]; "
           f"called by: [{', '.join(sorted(callers.get(s, ())))}]" for s in prof]
    silent_platform = [m for m in ctx["members"]
                       if m not in prof and roles.get(m) in PLATFORM_ROLES]

    order_note = ("sorted by first firing" if row_order == "onset"
                  else "sorted by service name")
    lines = [
        f"Window start {_clock(window_start) if window_start else '?'} UTC. "
        f"{len(alerts)} alerts on {len(prof)} services.",
        f"# Alert timeline (one line per service x rule, {order_note}; time = first..last)",
        *rows,
    ]
    if "relations" in sections:
        lines += ["# Static call relations of the alerting services", *rel]
    if "silent_platform" in sections:
        lines += ["# Platform / infra members that raised NO alert (possible silent causes)",
                  ", ".join(silent_platform) if silent_platform else "(none)"]
    if outside:
        lines.append(f"# Alerts on entities outside the service inventory: {outside}")
    text = "\n".join(lines)
    return {"text": text, "chars": len(text), "n_rows": len(rows),
            "n_bearing": len(prof), "n_alerts": len(alerts), "rich": rich,
            "sections": list(sections), "row_order": row_order}
