"""第二层核心蒸馏与补盲引擎（delta_rca；统一连续变化尺子、零固定门槛、零系统硬编码、零 LLM、GT 盲）。

职责边界（严格只当「取证员与洗菜工」，绝不提前输出根因假设或二元异常判决）：
1. 补盲扩池（通用规则，批 delta-stage2-generic：没有门槛、不按信号层级区别对待；严守 candidate!=False，
   总量不超过工程上限 k_max）：
   - 资格（满足其一）：自身任一表内信号变了；或来自第一层池成员的调用边变了（错误边只看升高）。
   - 排序填充：事件型变化（触 0，或自身有信号从零出现）> 渐变型变化（按最强可比变化从大到小）；
     平局按服务名；补到 k_max。
2. 每个候选的客观体检档：own_deltas（全部发生了变化的信号：触 0 最前、可比变化按幅度降序、从零出现排后）、
   magnitudes（每条信号的变化幅度，从零出现为 None）、edges_in_new / edges_out_new、n_observed 与全池 flat_total；
   另带 on_demand_facts——适配器标 on_demand 的信号（连续型运行时量）的全部事实，用同一把尺子算，但不进表、
   不参与补盲，只随候选入档，留给第三层按模型点名补查。

统一变化尺子（零参数、无量纲，单源 stage2_distill.delta）：每条信号的变化幅度 = 变化 ÷ max(自身水平, 自身离散度)。
连续序列 = 均值差 ÷ max(|基线均值|, 基线标准差)；计数 = 计数差 ÷ max(基线计数, 泊松 σ)；依赖调用错误 =
每次调用出错概率之差 ÷ max(基线错误率, 二项 σ)；聚合标量 = 差 ÷ |基线|。基线为 0 的信号没有自身水平可比，
不赋幅度（从零出现）。泊松 z、错误率、调用量倍率作为事实照常入档，但不参与排序与门槛（它们与相对变化不是一个尺度）。
"""
from __future__ import annotations

import re
from dataclasses import asdict

from delta_rca.adapter import MetricSpec, SystemAdapter, default_adapter
from delta_rca.policy import DEFAULT_GUARDRAILS, Guardrails
from delta_rca.stage2_distill.delta import (
    MOVED_STATUSES, NO_DATA, RESTARTED, ZERO_DIP,
    agg_delta, count_delta, rate_delta, series_delta,
)

K_MAX = DEFAULT_GUARDRAILS.k_max
PROMOTION_RULE = "categorical_then_strength"   # 补盲规则名（随产物入档）：事件型变化排前，同一类按最强可比变化
PLATFORM_ROLES = frozenset({"platform", "infra"})


def _scan_metric_series(series_list: list[dict], rule: dict, min_points: int) -> dict:
    """多 pod 同信号序列逐条算双窗变化，返回变化最大的一条（触 0 > 可比尺度变化 > 从零出现 > 没变 > 缺数）。"""
    best, best_key = None, None
    for item in series_list:
        res = series_delta(item.get("base"), item.get("fault"), **rule, min_points=min_points)
        moved = res["status"] in MOVED_STATUSES
        is_zd = res["status"] == ZERO_DIP
        has_fin = moved and not res["from_zero"] and res["magnitude"] is not None
        mag = res["magnitude"] if has_fin else 0.0
        fallback = abs(res["delta"]) if res["delta"] is not None else abs(res["fault_mean"] or 0.0)
        key = (int(is_zd), int(has_fin), mag, int(moved), fallback)
        if best_key is None or key > best_key:
            best, best_key = res, key
    assert best is not None
    return best


def _metric_facts(res: dict) -> dict:
    """连续序列的客观事实面（状态 + 基线/故障均值 + 基线标准差 + 故障窗极值 + 倍率 + 连续变化量）。"""
    out = {
        "status": res["status"], "base": res["base_mean"], "fault": res["fault_mean"],
        "base_std": res["base_std"], "fault_max": res["fault_max"], "fault_min": res["fault_min"],
        "ratio": res["ratio"], "delta": res["delta"], "change": res["change"], "magnitude": res["magnitude"],
    }
    if res.get("from_zero"):
        out["from_zero"] = True
    return out


def _signal_sort_key(rec: dict) -> tuple:
    """单候选内已变化信号的确定性排序（三类事实不混排）：触 0 事件最前（同一事件的几种写法同时触 0 时，
    掉得最狠的——故障窗均值倍率最小——在前）→ 可比尺度信号按变化幅度降序 → 从零出现单独排后（按故障值降序）。"""
    if rec.get("status") == ZERO_DIP:                    # 状态事件排最前（不与渐变比大小）；同一事件几种写法
        return (0, float(rec["ratio"]) if rec.get("ratio") is not None else 0.0, 0.0, rec["signal"])
    if rec.get("status") == RESTARTED:                   # 同时触 0 时掉得最狠（倍率最小）在前；重启事件次之（与渲染一致）
        return (0, 2, 0, rec["signal"])
    if rec.get("from_zero"):
        return (2, 0.0, -abs(float(rec.get("fault") or 0.0)), rec["signal"])
    return (1, -float(rec.get("magnitude") or 0.0), 0.0, rec["signal"])


def _eval_member_signals(
    svc: str,
    telemetry: dict,
    spec_by_name: dict[str, MetricSpec],
    *,
    guardrails: Guardrails,
) -> tuple[list[dict], int, dict[str, float | None], list[dict]]:
    """评估单成员全部已观测双窗信号 → (moved, n_observed, magnitudes, on_demand)。

    moved = 全部发生了变化的信号（完全没变或样本不足的不入清单，只计入 n_observed 算出 flat）。
    magnitudes = 每条已观测信号的统一变化幅度（从零出现为 None，表示没有自身水平可比）。
    on_demand = 适配器标 on_demand 的信号的全部事实（含没变的平线），用同一把尺子算，但不进表、不计数、
    不参与补盲排序——随候选入档，留给第三层按模型点名补查。"""
    moved: list[dict] = []
    mags: dict[str, float | None] = {}
    n_obs = 0
    on_demand: list[dict] = []

    def keep(rec: dict, name: str) -> None:
        mags[name] = None if (rec.get("from_zero") or rec["status"] == RESTARTED) else rec.get("magnitude")
        if rec["status"] in MOVED_STATUSES:
            moved.append(rec)

    # 1. Prometheus 指标（逐步序列：均值变化 ÷ max(|基线均值|, 基线标准差)）；按需补查信号已在遥测缓存里，
    #    但不进常驻表：连续型运行时量每一窗都在起伏，进表只会按幅度与真正的变化抢字符预算（适配器 on_demand）
    svc_metrics = (telemetry.get("metrics") or {}).get(svc) or {}
    for sig_name in sorted(svc_metrics):
        spec = spec_by_name.get(sig_name)
        if spec is None:
            continue
        res = _scan_metric_series(svc_metrics[sig_name], spec.rule, guardrails.min_points)
        if res["status"] == NO_DATA:
            continue
        if spec.on_demand:
            on_demand.append({"signal": sig_name, "modality": "metric", "tier": spec.tier, "unit": spec.unit,
                              **_metric_facts(res)})
            continue
        n_obs += 1
        keep({"signal": sig_name, "modality": "metric", "tier": spec.tier, "unit": spec.unit,
              **_metric_facts(res)}, sig_name)

    # 2. ES 日志（计数差 ÷ max(基线计数, 泊松 σ)；泊松 z 作事实入档）
    log_rec = (telemetry.get("logs") or {}).get(svc)
    if log_rec:
        for name, bk, fk in (("error_logs", "base_err", "fault_err"), ("warn_logs", "base_warn", "fault_warn")):
            n_obs += 1
            b, f = int(log_rec.get(bk, 0)), int(log_rec.get(fk, 0))
            d = count_delta(b, f)
            keep({"signal": name, "modality": "log", "tier": "context", "unit": "docs", **d}, name)

    # 3. ES 平台依赖面 trace：错误 = 每次调用出错概率之差 ÷ max(基线错误率, 二项 σ)；延迟 = 双窗聚合标量
    dep = (telemetry.get("dep_traces") or {}).get(svc)
    if dep:
        bt, ft = int(dep.get("base_total", 0)), int(dep.get("fault_total", 0))
        be, fe = int(dep.get("base_err", 0)), int(dep.get("fault_err", 0))
        n_obs += 1
        err_d = rate_delta(be, fe, bt, ft)
        keep({"signal": "dep_trace_err", "modality": "trace", "tier": "primary", "unit": "spans", **err_d},
             "dep_trace_err")
        for name, bk, fk in (("dep_trace_p95", "base_p95_ms", "fault_p95_ms"),
                             ("dep_trace_p99", "base_p99_ms", "fault_p99_ms")):
            a = agg_delta(dep.get(bk), dep.get(fk))
            if a["status"] == NO_DATA:
                continue
            n_obs += 1
            keep({"signal": name, "modality": "trace", "tier": "primary", "unit": "ms", **a}, name)

    moved.sort(key=_signal_sort_key)
    on_demand.sort(key=_signal_sort_key)
    return moved, n_obs, mags, on_demand


def _edge_key(e: dict) -> str:
    return f"{e['caller']}->{e['callee']}|{e['kind']}"


_QUANTILE_CALL = re.compile(r"\bhistogram_quantile\s*\(\s*([0-9]*\.?[0-9]+)\s*,")
_PERCENT = 100


def edge_metric_kinds(spec_by_name: dict[str, MetricSpec]) -> dict[str, tuple[str, str]]:
    """调用边级指标信号的（边种类名, 表内标签），全部由目录声明推出、不写死任何信号名或分位数：
    延迟类且表达式声明了分位数（histogram_quantile(q, ...)）→ latency_pNN / pNN；其余 → 物理类型:信号名 / 信号名。
    两条信号推出同一个种类名时（如两条 p95 延迟）都退回「物理类型:信号名」，保证边与幅度表的键不撞。"""
    base: dict[str, tuple[str, str]] = {}
    for sig, spec in sorted(spec_by_name.items()):
        if not spec.is_edge:
            continue
        q = _QUANTILE_CALL.search(spec.expr)
        if spec.profile == "latency" and q:
            pct = float(q.group(1)) * _PERCENT
            label = f"p{int(pct)}" if pct.is_integer() else f"p{pct:g}"
            base[sig] = (f"latency_{label}", label)
        else:
            base[sig] = (f"{spec.profile}:{sig}", sig)
    if len({kind for kind, _ in base.values()}) == len(base):
        return base
    return {sig: (f"{spec_by_name[sig].profile}:{sig}", sig) for sig in base}


def _eval_edges(
    telemetry: dict,
    spec_by_name: dict[str, MetricSpec],
    *,
    guardrails: Guardrails,
) -> tuple[list[dict], dict[str, float | None]]:
    """评估全集群调用边双窗连续变化（出站错误边 + 调用边级指标边）→ (moved_edges, edge_magnitudes)。
    调用边级指标逐信号求值：取数把同一条边上的各条边信号序列放在同一串里，这里按信号分组、各用各的判读规则算一次，
    种类名与单位取自目录声明（批 delta-stage0-gap-diagnosis）。"""
    moved_edges: list[dict] = []
    edge_mags: dict[str, float | None] = {}

    # 1. ES 出站错误边（计数差 ÷ max(基线计数, 泊松 σ)；新出现的错误边没有基线 → from_zero）
    for ek, rec in sorted((telemetry.get("client_edges") or {}).items()):
        if "->" not in ek:
            continue
        caller, callee = ek.split("->", 1)
        b, f = int(rec.get("base", 0)), int(rec.get("fault", 0))
        cd = count_delta(b, f)
        item = {"caller": caller, "callee": callee, "kind": "error", "unit": "spans",
                "src": rec.get("src", "span"), **cd}
        edge_mags[f"{ek}|error"] = cd["magnitude"]
        if cd["status"] in MOVED_STATUSES:
            moved_edges.append(item)

    # 2. Prom 边级指标：一条边上挂了几条信号就各算几次（目录里没有的信号报错，不静默套兜底规则）
    kinds = edge_metric_kinds(spec_by_name)
    for ek, slist in sorted((telemetry.get("edge_metrics") or {}).items()):
        if "->" not in ek or not slist:
            continue
        caller, callee = ek.split("->", 1)
        by_sig: dict[object, list[dict]] = {}
        for item in slist:
            by_sig.setdefault(item.get("signal"), []).append(item)
        for sig, items in sorted(by_sig.items(), key=lambda kv: str(kv[0])):
            spec = spec_by_name.get(sig) if sig else None
            if spec is None or sig not in kinds:
                raise ValueError(
                    f"边指标信号 {sig!r} 不在适配器指标目录里（无判读规则，拒绝静默兜底）：{ek}")
            res = _scan_metric_series(items, spec.rule, guardrails.min_points)
            kind = kinds[sig][0]
            edge = {"caller": caller, "callee": callee, "kind": kind, "unit": spec.unit,
                    **_metric_facts(res)}
            edge_mags[f"{ek}|{kind}"] = None if res.get("from_zero") else res["magnitude"]
            if res["status"] in MOVED_STATUSES:
                moved_edges.append(edge)

    def _ekey(e: dict) -> tuple:
        if e.get("from_zero"):
            return (1, 0.0, e["caller"], e["callee"], e["kind"])
        return (0, -float(e.get("magnitude") or 0.0), e["caller"], e["callee"], e["kind"])

    moved_edges.sort(key=_ekey)
    return moved_edges, edge_mags


def _promo_facts(own_moved: list[dict], in_from_pool: list[dict]) -> dict:
    """补盲资格与排序所用的事实面（统一尺子；没有门槛、不看信号层级）：
    categorical = 事件型变化（触 0，或自身有信号从零出现）；best = 可比变化的最大幅度；n = 变化了的事实数（> 0 即有资格）。"""
    categorical = any(x["status"] in (ZERO_DIP, RESTARTED) or x.get("from_zero") for x in own_moved)
    mags = [float(x["magnitude"]) for x in own_moved if x.get("magnitude") is not None]
    mags += [float(e["magnitude"]) for e in in_from_pool if e.get("magnitude") is not None]
    return {"categorical": categorical, "best": max(mags, default=0.0), "n": len(own_moved) + len(in_from_pool)}


def _triggers(own_moved: list[dict], in_edges: list[dict], m: str) -> list[str]:
    """补盲触发摘要（入档可溯源；列出变化最大的前几项）。"""
    out = [f"{x['signal']}:{x['status']}" for x in own_moved[:3]]
    out += [f"in:{e['caller']}->{m}({e['kind']})" for e in in_edges[:2]]
    return out


def distill_case(
    stage1_doc: dict,
    telemetry: dict,
    members: list[str],
    roles: dict[str, str],
    candidate_flags: dict[str, bool],
    *,
    platform_probe: bool = True,
    signal_probe: bool = True,
    k_max: int = K_MAX,
    adapter: SystemAdapter | None = None,
    guardrails: Guardrails | None = None,
) -> dict:
    """单案第二层蒸馏：第一层候选池 + 双窗遥测 → 相对门槛排序补盲后候选池 + 连续变化体检档。GT 盲。"""
    adp = adapter or default_adapter()
    spec_by_name = adp.spec_by_name
    gr = guardrails or Guardrails(k_max=k_max)
    if gr.k_max != k_max:
        gr = Guardrails(min_points=gr.min_points, k_max=k_max, own_chars=gr.own_chars,
                        event_chars=gr.event_chars, from_zero_chars=gr.from_zero_chars,
                        edge_chars=gr.edge_chars, note_chars=gr.note_chars, max_slice_chars=gr.max_slice_chars,
                        max_probes=gr.max_probes, top_k=gr.top_k)

    s1_pool = list(stage1_doc.get("pool") or [])
    s1_by_svc = {r["service"]: r for r in s1_pool}
    s1_set = set(s1_by_svc)
    topo_tags = ((stage1_doc.get("topo") or {}).get("tags")) or {}

    # 1. 全成员双窗连续变化 + 全边双窗连续变化
    eval_own: dict[str, tuple[list[dict], int, dict[str, float | None], list[dict]]] = {}
    for m in members:
        eval_own[m] = _eval_member_signals(m, telemetry, spec_by_name, guardrails=gr)

    moved_edges, edge_mags = _eval_edges(telemetry, spec_by_name, guardrails=gr)

    def in_edges_from(svc: str, pool_set: set[str]) -> list[dict]:
        """池内成员指向 svc 的、发生了变化的调用边（错误边只看升高）。"""
        return [e for e in moved_edges if e["callee"] == svc and e["caller"] in pool_set
                and (e["kind"] != "error" or (e.get("fault") or 0) > (e.get("base") or 0))]

    # 2. 补盲（通用规则：有一条事实变了就有资格；事件型变化排前，同一类按最强可比变化）→ 排序填充至 k_max
    facts = {m: _promo_facts(eval_own[m][0], in_edges_from(m, s1_set)) for m in members}

    promotions: list[tuple[tuple, str, str, list[str]]] = []
    for m in members:
        if m in s1_set or not candidate_flags.get(m, True):
            continue
        role = roles.get(m, "business")
        is_plat = role in PLATFORM_ROLES
        if (is_plat and not platform_probe) or (not is_plat and not signal_probe):
            continue
        fm = facts[m]
        if not fm["n"]:                                    # 没有任何变化了的事实：不补
            continue
        reason = "platform_probe" if is_plat else "signal_probe"
        promotions.append(((fm["categorical"], fm["best"]), m, reason,
                           _triggers(eval_own[m][0], in_edges_from(m, s1_set), m)))

    # 事件型变化 > 渐变型变化；同一类按最强可比变化从大到小
    promotions.sort(key=lambda x: (not x[0][0], -x[0][1], x[1]))
    budget = max(0, k_max - len(s1_pool))
    chosen_promos = promotions[:budget]
    promo_map = {svc: (reason, trigs) for _, svc, reason, trigs in chosen_promos}

    final_svcs = [r["service"] for r in s1_pool] + [svc for _, svc, _, _ in chosen_promos]
    final_set = set(final_svcs)

    # 3. 为最终候选池每个成员组装客观体检档
    candidates: list[dict] = []
    flat_total = 0
    for svc in final_svcs:
        own_moved, n_obs, mags, on_demand = eval_own[svc]
        flat_total += max(0, n_obs - len(own_moved))
        in_new = [e for e in moved_edges if e["callee"] == svc]
        out_new = [e for e in moved_edges if e["caller"] == svc]

        s1_rec = s1_by_svc.get(svc)
        if s1_rec is not None:
            s1_meta = {
                "in_stage1": True, "paths": list(s1_rec["paths"]), "rank": dict(s1_rec["rank"]),
                "b_score": s1_rec["b_score"], "bearing": bool(s1_rec["bearing"]),
                "first_onset": s1_rec["first_onset"], "alert_count": int(s1_rec["alert_count"]),
                "topo_tag": s1_rec["topo_tag"],
            }
            added_reason, added_triggers = None, []
        else:
            added_reason, added_triggers = promo_map[svc]
            s1_meta = {
                "in_stage1": False, "paths": [], "rank": {"A": None, "B": None, "C": None},
                "b_score": None, "bearing": False, "first_onset": None, "alert_count": 0,
                "topo_tag": topo_tags.get(svc, "isolated"),
            }

        candidates.append({
            "service": svc,
            "role": roles.get(svc, "business"),
            "stage1": s1_meta,
            "stage2_added": s1_rec is None,
            "added_reason": added_reason,
            "added_triggers": added_triggers,
            "n_observed": n_obs,
            "own_deltas": own_moved,
            "magnitudes": mags,
            "edges_in_new": in_new,
            "edges_out_new": out_new,
            "on_demand_facts": on_demand,
        })

    return {
        "session_id": stage1_doc["session_id"],
        "window": telemetry["window"],
        "baseline_window": telemetry["baseline_window"],
        "stage1_k": len(s1_pool),
        "k": len(final_svcs),
        "stage1_gates": dict(stage1_doc.get("gates") or {}),
        "stage1_prior_order": list(stage1_doc.get("prior_order") or []),
        "pool_services": final_svcs,
        "added_services": [svc for _, svc, _, _ in chosen_promos],
        "candidates": candidates,
        "active_edges": [e for e in moved_edges if e["caller"] in final_set or e["callee"] in final_set],
        "edge_magnitudes": edge_mags,
        "flat_total": flat_total,
        "telemetry_errors": list(telemetry.get("errors") or []),
        "config": {
            "platform_probe": platform_probe,
            "signal_probe": signal_probe,
            "k_max": k_max,
            "promotion_rule": PROMOTION_RULE,   # 补盲规则名（通用规则没有门槛可记）
            "system_name": adp.system_name,
            "guardrails": asdict(gr),
        },
    }
