"""C 拓扑通路（delta_rca 第一层）：带警集首发时序 × 静态调用边 → 方向标签。

0 调用、确定性、GT 盲。只贴标签不剔除——首发时序在第一层只当软先验，不用来排除候选。

告警字段名不在本模块：服务名、触发时刻所在字段由适配器告警映射声明（delta_rca.adapter.AlertSchema），
本模块只按映射取值；不给映射即用缺省（gen3 告警包格式）。

默认**不注入池**（run_stage1 的 --c-inject 默认关），只向第二/三层输出标签与源头序；
取舍依据见 README 的「第一层选型记录」。
"""
from __future__ import annotations

from collections import Counter, defaultdict

from delta_rca.adapter import AlertSchema, field_value, field_values

SILENT_CALLEE = "silent-callee"      # X 依赖它、它自己无告警（早期受害者的静默依赖）
SILENT_CALLER = "silent-caller"      # 调用 X 的服务无告警
ORIGIN_LIKE, VICTIM_LIKE, MIXED, ISOLATED = "origin-like", "victim-like", "mixed", "isolated"


def alert_services(alert: dict, members, schema: AlertSchema | None = None) -> set[str]:
    """单条告警 → 清单内服务名集合：服务名可能出现在映射声明的每个字段里（全部取并），
    名字前缀归一（只去一层）；清单外实体不计。"""
    schema = schema or AlertSchema()
    names = set()
    for path in schema.service_fields:
        names.update(v.removeprefix(schema.name_prefix)
                     for v in field_values(alert, path) if isinstance(v, str))
    return names & set(members)


def bearing_profile(alerts: list[dict], members, schema: AlertSchema | None = None) -> dict[str, dict]:
    """带警集：服务 → {first 首发时间, count 告警数}，按 (首发, -数, 名) 稳定排序。
    触发时刻是必填字段：缺失或不是字符串直接报错（不静默跳过该条告警）。"""
    schema = schema or AlertSchema()
    first: dict[str, str] = {}
    cnt: Counter = Counter()
    for i, a in enumerate(alerts):
        fired = field_value(a, schema.fired_at_field)
        if not isinstance(fired, str):
            raise ValueError(f"第 {i} 条告警缺触发时刻字段 {schema.fired_at_field}："
                             f"规则 {field_value(a, schema.rule_field)!r}")
        for s in alert_services(a, members, schema):
            first[s] = min(first.get(s, fired), fired)
            cnt[s] += 1
    return {s: {"first": first[s], "count": cnt[s]}
            for s in sorted(first, key=lambda s: (first[s], -cnt[s], s))}


def build_context(alerts: list[dict], members, edges, schema: AlertSchema | None = None) -> dict:
    """一次算齐第一层共用的结构事实：带警集、调用边邻接、C 路标签。GT 盲。"""
    prof = bearing_profile(alerts, members, schema)
    callees: dict[str, set] = defaultdict(set)
    callers: dict[str, set] = defaultdict(set)
    for c, e in edges:
        callees[c].add(e)
        callers[e].add(c)
    onset = {s: p["first"] for s, p in prof.items()}

    silent: dict[str, dict] = {}
    for x, p in prof.items():
        for y in callees.get(x, ()):
            if y in prof:
                continue
            d = silent.setdefault(y, {"first": p["first"], "n": 0, "tags": set()})
            d["first"] = min(d["first"], p["first"])
            d["n"] += 1
            d["tags"].add(SILENT_CALLEE)
        for y in callers.get(x, ()):
            if y in prof:
                continue
            d = silent.setdefault(y, {"first": p["first"], "n": 0, "tags": set()})
            d["first"] = min(d["first"], p["first"])
            d["n"] += 1
            d["tags"].add(SILENT_CALLER)
    silent_list = [(y, "+".join(sorted(d["tags"]))) for y, d in sorted(
        silent.items(), key=lambda kv: (kv[1]["first"], -kv[1]["n"], kv[0]))]

    score: dict[str, int] = {}
    tags: dict[str, str] = {}
    for x, p in prof.items():
        nbrs = callees.get(x, set()) | callers.get(x, set())
        later = sum(onset[y] > p["first"] for y in nbrs if y in onset)
        earlier = sum(onset[y] < p["first"] for y in nbrs if y in onset)
        score[x] = later - earlier
        earlier_in = sum(onset[y] < p["first"] for y in callers.get(x, ()) if y in onset)
        later_out = sum(onset[y] > p["first"] for y in callees.get(x, ()) if y in onset)
        if earlier_in and later_out:
            tags[x] = MIXED
        elif earlier_in:
            tags[x] = VICTIM_LIKE
        elif later_out:
            tags[x] = ORIGIN_LIKE
        else:
            tags[x] = ISOLATED
    bearing_order = sorted(prof, key=lambda s: (-score[s], prof[s]["first"], s))
    return {"members": list(members), "profile": prof,
            "callees": callees, "callers": callers,
            "topo": {"silent": silent_list, "bearing_order": bearing_order, "tags": tags}}


def topological_nominate(alerts: list[dict], members, edges, schema: AlertSchema | None = None) -> dict:
    """C 通路输出：{silent: [(服务, 标签)], bearing_order: [...], tags: {服务: 标签}}。

    - silent（C1 静默回溯）：带警服务的无告警邻居，按其带警邻居里最早的首发升序、
      带警邻居数降序、名序
    - bearing_order（C2 扇出源头）：带警服务按（晚于自己首发的带警邻居数 − 早于
      自己的）降序，再按首发
    - tags（C3 扇入受害）：victim-like / origin-like / mixed / isolated
    """
    return build_context(alerts, members, edges, schema)["topo"]
