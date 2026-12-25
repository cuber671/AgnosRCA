"""指标补漏：故障现场全量原始指标盲扫 + 缓存内部指标释放（delta_rca 第三层现行主方法：无状态事件分支第 10 列，经 routing.py 接入；取舍依据见 README「分支 2（无状态事件）三模态补齐」）。

2026-12-10 用户拍板：本模块的「按数值认时间」跳过规则为正式版本；旧的手列时间后缀清单废弃（原文在 git 历史）。

无固定异常阈值、零系统硬编码、GT 盲：
1. 现场盲扫（sweep_candidate_metrics）：
   - 归属选择器全由 SystemAdapter（job_aliases / fixed:<svc> / pod_info_query 的 namespace）派生；
   - 按名字跳过的只有 Prometheus 协议的部分（带冒号的记录规则、*_bucket / *_info / *_created 后缀）与核心表已覆盖
     的原始指标；「值就是时间」的序列（时钟 / 事件时刻 / 启动时刻）按数值识别后跳过（is_time_like_values），不再按名字；
   - 累积计数器（*_total / *_count / *_sum）在基线窗与故障窗内**各自独立**算平滑速率：跨 policy.SMOOTHING_POINTS 个采样点
     （平滑点数与取数步长都由接入事实里声明的对比窗推出），抑制相邻点抓取抖动与跨窗渗漏；遇到计数器复位丢弃负差分；
   - 用与核心表完全相同的无阈值双窗尺子（series_delta + _std_z 相对偏离度）排序，同一原始指标多标签只保留
     异动最强的一条序列，在整数工程展示预算（METRIC_SWEEP_TOP_K / METRIC_SWEEP_CAP）内截断；
2. 内部指标释放（on_demand_metric_cells）：
   - 零额外查询，直接释放第二层产物里已算好的 on_demand_facts（只留发生变化的信号，按同一把无阈值尺子排序）。
"""
from __future__ import annotations

import math
import re
from typing import Any

from delta_rca.adapter import SystemAdapter, declared_comparison_window
from delta_rca.policy import DEFAULT_GUARDRAILS, smoothing_span_s
from delta_rca.stage0_catalog.verify import window_seconds
from delta_rca.stage2_distill.delta import MOVED_STATUSES, series_delta
from delta_rca.stage2_distill.fetch import PromClient, _parse_iso
from delta_rca.stage2_distill.table import _fmt_fact, _fnum, _own_cell, _pack_ranked, _std_z

METRIC_SWEEP_TOP_K = 4             # 每候选盲扫最多保留几条目录外原始指标（整数工程展示预算，非异常阈值）
METRIC_SWEEP_CAP = 320             # 单行字符预算（整数工程展示预算）
SWEEP_DEDUP_MODES = ("catalog", "row")   # 盲扫去重口径：catalog = 目录常驻信号全局排除；row = 再放回本行第 6 列被截断的信号
DEFAULT_SWEEP_DEDUP = "catalog"          # 默认口径 = 已归档实测所用的全局排除；按行去重须显式开启（未经 LLM 实测）

_COUNTER_SUFFIXES = ("_total", "_count", "_sum")
_PROTOCOL_SUFFIXES = ("_bucket", "_info", "_created")     # Prometheus 协议后缀（直方图 / 信息 / 创建时间），按名字跳过
_TIME_UNITS = (1, 1000, 1_000_000, 1_000_000_000)        # 秒 / 毫秒 / 微秒 / 纳秒：值 × 单位后与采样钟对刻度
_FAMILY_SUFFIXES = ("_bucket", "_sum", "_count", "_max")
_NS_RE = re.compile(r'namespace\s*=\s*"([^"]+)"')
_JOB_RE = re.compile(r'job\s*=\s*"([^"]+)"')
_IDENT_RE = re.compile(r"\b[a-zA-Z_:][a-zA-Z0-9_:]*\b")
_PROMQL_WORDS = frozenset({
    "sum", "avg", "min", "max", "count", "topk", "bottomk", "rate", "irate", "increase", "delta", "idelta",
    "changes", "resets", "clamp_min", "clamp_max", "abs", "ceil", "floor", "round", "scalar", "vector", "absent",
    "histogram_quantile", "label_replace", "label_join", "avg_over_time", "min_over_time", "max_over_time",
    "sum_over_time", "count_over_time", "stddev_over_time", "by", "without", "on", "ignoring", "group_left",
    "group_right", "and", "or", "unless", "bool", "offset", "inf", "nan",
})


def is_counter_name(name: str) -> bool:
    """按 OpenMetrics / Prometheus 标准后缀判断是否为累积计数器。"""
    return name.endswith(_COUNTER_SUFFIXES)


def metric_family_stem(name: str) -> str:
    """剥离 Prometheus Histogram / Summary / Timer 标准后缀（_bucket / _sum / _count / _max）得到同族词干。"""
    for suf in _FAMILY_SUFFIXES:
        if name.endswith(suf) and len(name) > len(suf):
            return name[:-len(suf)]
    return name


def is_skipped_raw_metric(name: str) -> bool:
    """按名字跳过的只有协议部分：带冒号的预聚合记录规则（level:metric:ops）与协议后缀。
    时间类指标不再按名字跳过，由 is_time_like_values 按数值认定。"""
    return (not name) or (":" in name) or name.endswith(_PROTOCOL_SUFFIXES)


def is_time_like_values(pairs: list[tuple[float, float]], *, tol_s: int) -> bool:
    """按数值认「值就是时间」的序列：值 × 某个标准时间单位后与采样钟同量级，且每次变化后的新值都落在
    采样时刻的 tol_s（一个取数步长）内——时钟每次采样变到当下；事件 / 启动时刻只在事件发生时变到当下，
    窗内不变的常量时刻同样认定。普通计数器 / 量表不含时刻，不会被认定。"""
    for unit in _TIME_UNITS:
        if not all(p[0] // 2 <= p[1] * unit <= 2 * p[0] for p in pairs):
            continue
        if all(abs(p[1] * unit - p[0]) <= tol_s
               for prev, p in zip(pairs, pairs[1:]) if p[1] != prev[1]):
            return True
    return False


def counter_rate_values(pairs: list[tuple[float, float]], stride: int) -> list[float]:
    """在单窗内按 stride 步长算非负平滑速率（dv / dt）；步数不足时退回相邻差分；遇到重启复位（dv < 0）跳过。
    stride：平滑跨几个采样点（policy.smoothing_stride，由对比窗声明推出）。"""
    n = len(pairs)
    if n < 2:
        return []
    step = stride if n > stride else 1
    out: list[float] = []
    for i in range(step, n):
        dt = pairs[i][0] - pairs[i - step][0]
        dv = pairs[i][1] - pairs[i - step][1]
        if dt > 0 and dv >= 0:
            out.append(dv / dt)
    return out


def visible_own_signals(cand: dict) -> set[str]:
    """该候选在第 6 列（_own_cell）里实际印出来的信号名集合（未受 400/240/140 字符预算截断的信号）。"""
    own_text = _own_cell(cand)
    out: set[str] = set()
    for s in cand.get("own_deltas") or ():
        sig = s.get("signal") or ""
        if sig and re.search(rf"(?:^|[; \]]){re.escape(sig)} ", own_text):
            out.add(sig)
    return out


def truncated_own_signals(cand: dict) -> set[str]:
    """该候选在第 6 列里已经变化、但被行预算截断未露面的信号名集合。"""
    moved = {s["signal"] for s in (cand.get("own_deltas") or ()) if s.get("signal")}
    return moved - visible_own_signals(cand)


def _raw_stems_of_specs(specs) -> set[str]:
    out: set[str] = set()
    for m in specs:
        stripped = re.sub(r'"[^"]*"', " ", m.expr)
        for tok in _IDENT_RE.findall(stripped):
            if tok in _PROMQL_WORDS or "_" not in tok:
                continue
            out.add(tok)
            out.add(metric_family_stem(tok))
    return out


def covered_in_table_raw_metrics(adapter: SystemAdapter) -> set[str]:
    """从适配器里所有常驻表信号（on_demand=False）的 PromQL 提取已覆盖的原始指标名与同族词干。"""
    return _raw_stems_of_specs(m for m in adapter.metrics if not m.on_demand)


def covered_raw_metrics_for_candidate(adapter: SystemAdapter, cand: dict) -> set[str]:
    """按行去重（堵死两头落空）：仅排除本候选第 6 列真印出来的信号与平线，第 6 列截断没露面的信号放回第 10 列盲扫。"""
    trunc = truncated_own_signals(cand)
    return _raw_stems_of_specs(m for m in adapter.metrics if (not m.on_demand) and (m.signal not in trunc))


_PROM_RE_META = re.compile(r"([.+*?()\[\]{}^$|\\])")


def _prom_re_escape(text: str) -> str:
    """将服务名 / job 名转义成可安全放进 PromQL 双引号正则里的字面量（不转义连字符 `-`，双反斜杠传给 RE2）。"""
    return _PROM_RE_META.sub(r"\\\\\1", text)


def selectors_for_service(service: str, adapter: SystemAdapter) -> list[str]:
    """纯由外部适配器推导该候选服务的 Prometheus 原始指标选择器（零服务名 / 命名空间硬编码）。"""
    skip = '__name__!~".*_(bucket|info|created)"'
    esc = _prom_re_escape(service)
    jobs = {service}
    for j, alias in adapter.job_aliases.items():
        if alias == service:
            jobs.add(j)
    fixed_tag = f"fixed:{service}"
    for m in adapter.metrics:
        if m.owner_mode == fixed_tag:
            for jm in _JOB_RE.findall(m.expr):
                jobs.add(jm)
    job_re = "|".join(_prom_re_escape(j) for j in sorted(jobs))
    ns_m = _NS_RE.search(adapter.pod_info_query or "")
    ns_clause = f'namespace="{ns_m.group(1)}", ' if ns_m else ""
    return [
        f'{{application="{service}", {skip}}}',
        f'{{job=~"{job_re}", {skip}}}',
        f'{{{ns_clause}pod=~"{esc}(?:-.*)?", {skip}}}',
    ]


def _parse_pairs(raw_values: list) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for ts, val in raw_values:
        try:
            t, v = float(ts), float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(t) and math.isfinite(v):
            out.append((t, v))
    out.sort(key=lambda x: x[0])
    return out


def _rank_key(fact: dict) -> tuple:
    """与核心表 _own_cell 同口径排序：有基线离散度的按 _std_z 降序 → 无离散度但可比的按 magnitude 降序 → from 0 排后。"""
    if fact.get("from_zero"):
        return (2, 0, -abs(float(fact.get("fault") or 0)), fact["metric"])
    z = _std_z(fact)
    mag = abs(float(fact.get("magnitude") or 0))
    return (0 if z is not None else 1, -(z or 0), -mag, fact["metric"])


def _fmt_sweep_item(it: dict) -> str:
    name = it["metric"]
    b, f = _fnum(it.get("base")), _fnum(it.get("fault"))
    if it.get("from_zero"):
        return f"[from 0] {name} {b}->{f}"
    parts = []
    if it.get("ratio"):
        parts.append(f"{_fnum(it['ratio'])}x")
    z = _std_z(it)
    if z is not None:
        parts.append(f"z{_fnum(z)}")
    elif it.get("change") is not None:
        parts.append(f"{_fnum(abs(float(it['change'])))}x scale")
    return f"{name} {b}->{f} ({'; '.join(parts)})" if parts else f"{name} {b}->{f}"


def summarize_raw_series(
    raw_series: list[dict],
    *,
    t0_epoch: float,
    stride: int,
    step_s: int,
    exclude_names: set[str] | frozenset[str] = frozenset(),
    top_k: int = METRIC_SWEEP_TOP_K,
    cap: int = METRIC_SWEEP_CAP,
    min_points: int = DEFAULT_GUARDRAILS.min_points,
) -> dict:
    """将盲扫拉回的原始序列去重、按同一无阈值尺子排序，在 Top-K 与字符预算内压成单行。
    stride：计数器速率的平滑点数；step_s：取数步长（秒）——「值就是时间」的容差，两者都由对比窗声明推出。"""
    best_by_name: dict[str, dict] = {}
    n_series_eval = 0
    for s in raw_series:
        name = (s.get("metric") or {}).get("__name__") or ""
        if is_skipped_raw_metric(name) or name in exclude_names or metric_family_stem(name) in exclude_names:
            continue
        pairs = _parse_pairs(s.get("values") or [])
        if is_time_like_values(pairs, tol_s=step_s):
            continue
        base_p = [p for p in pairs if p[0] < t0_epoch]
        fault_p = [p for p in pairs if p[0] >= t0_epoch]
        if is_counter_name(name):
            base_v = counter_rate_values(base_p, stride)
            fault_v = counter_rate_values(fault_p, stride)
        else:
            base_v = [v for _, v in base_p]
            fault_v = [v for _, v in fault_p]
        res = series_delta(base_v, fault_v, min_points=min_points)
        n_series_eval += 1
        if res["status"] not in MOVED_STATUSES:
            continue
        fact = {
            "metric": name, "modality": "metric", "status": res["status"],
            "base": res["base_mean"], "fault": res["fault_mean"], "base_std": res["base_std"],
            "ratio": res["ratio"], "change": res["change"], "magnitude": res["magnitude"],
            "from_zero": bool(res.get("from_zero")),
            "z": _std_z({"base": res["base_mean"], "fault": res["fault_mean"], "base_std": res["base_std"]}),
        }
        prev = best_by_name.get(name)
        if prev is None or _rank_key(fact) < _rank_key(prev):
            best_by_name[name] = fact

    ranked = sorted(best_by_name.values(), key=_rank_key)
    top = ranked[:top_k]
    if not top:
        return {"cell": "none", "items": [], "n_moved_metrics": 0, "n_series_eval": n_series_eval}
    cell = _pack_ranked([(0, _fmt_sweep_item(it)) for it in top], cap, "(+{n} more not listed)")
    return {"cell": cell or "none", "items": top, "n_moved_metrics": len(ranked), "n_series_eval": n_series_eval}


def sweep_service_metrics(
    prom: PromClient,
    service: str,
    adapter: SystemAdapter,
    *,
    b0: str,
    t0: str,
    t1: str,
    exclude_names: set[str] | frozenset[str] | None = None,
    top_k: int = METRIC_SWEEP_TOP_K,
    cap: int = METRIC_SWEEP_CAP,
) -> dict:
    """对单个候选执行只读原始指标盲扫（自动按适配器派生选择器，去重已进表指标）。
    计数器速率的平滑点数与取数步长同源：都由对比窗声明推出（PromClient.smoothing_stride / step_seconds）。"""
    t0_epoch = _parse_iso(t0).timestamp()
    excl = exclude_names if exclude_names is not None else covered_in_table_raw_metrics(adapter)
    raw: list[dict] = []
    seen_sig: set[tuple] = set()
    for sel in selectors_for_service(service, adapter):
        try:
            series = prom.query_range(sel, b0, t1)
        except Exception:
            continue
        for s in series:
            sig = tuple(sorted((s.get("metric") or {}).items()))
            if sig not in seen_sig:
                seen_sig.add(sig)
                raw.append(s)
    return summarize_raw_series(raw, t0_epoch=t0_epoch, stride=prom.smoothing_stride, step_s=prom.step_seconds,
                                exclude_names=excl, top_k=top_k, cap=cap)


def smoothing_span() -> int:
    """计数器速率的平滑跨度（整秒），由接入事实里声明的对比窗推出。图例里的秒数从这里来。"""
    return smoothing_span_s(window_seconds(declared_comparison_window()))


def on_demand_metric_cells(stage2_doc: dict, *, top_k: int = METRIC_SWEEP_TOP_K, cap: int = METRIC_SWEEP_CAP) -> dict[str, dict]:
    """零查询释放第二层产物里已算好的 on_demand_facts（只留变化的信号，按与核心表同一把无阈值显著性尺子排序）。"""
    out: dict[str, dict] = {}
    for c in stage2_doc["candidates"]:
        moved = [f for f in (c.get("on_demand_facts") or []) if f.get("status") in MOVED_STATUSES]
        fin = [f for f in moved if not f.get("from_zero")]
        fz = [f for f in moved if f.get("from_zero")]
        fin.sort(key=lambda x: (_std_z(x) is None, -(_std_z(x) or 0), -abs(float(x.get("magnitude") or 0)), x["signal"]))
        fz.sort(key=lambda x: (-abs(float(x.get("fault") or 0)), x["signal"]))
        ranked = (fin + fz)[:top_k]
        if not ranked:
            out[c["service"]] = {"cell": "none", "items": [], "n_moved_metrics": 0}
            continue
        items = [(0, ("[from 0] " + _fmt_fact(x)) if x.get("from_zero") else _fmt_fact(x)) for x in ranked]
        cell = _pack_ranked(items, cap, "(+{n} more not listed)")
        out[c["service"]] = {"cell": cell or "none", "items": ranked, "n_moved_metrics": len(moved)}
    return out
