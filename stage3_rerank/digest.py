"""探针「纯压缩」小抄（delta_rca 第三层探针的唯一实现；零阈值、无开关；只补第二层表格里没有的事实）。

目的只有一个：把冗长的原始观测压成模型读得下的小抄，不替模型判断、不设任何异常门槛。指标事实已在第二层
「只摆事实」表里（每候选一行），探针不再重复（批 delta-probe-no-metrics）；两类数据走同一条流水线——
去冗余 → 算双窗连续统计 → 按变化幅度排序 → 预算内截断并写明省略数——小抄里不出现任何判决词：

  日志 Log     动态字段打码聚成模板；两窗计数、增量、抽样暴露归一泊松 z、首次出现时刻；时间分层抽样并标明「取到 / 总共」；
               所有计数有变化的模板按 ERROR > 新发 > 折算增量降序入预算，完全未变模板只计数
  调用链 Trace 按调用边聚合，再按 span 名与错误字段细分；span 数、错误数与错误率、首错时刻、耗时 p50/p95/p99/max，
               并写明错误是哪一方观测到的

留下的只有工程预算护栏与标准常量：每切片字符上限、条数上限、抽样分段、OTel 的 ERROR 级别编号。
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from delta_rca.stage2_distill.delta import sampled_count_z
from delta_rca.stage2_distill.fetch import (
    _buckets_by_key, _es_search, _iso_z, _parse_iso,
)

from .probes import (
    MAX_SLICE_CHARS, ProbeContext, _edge_query_filter, _fetch_service_log_templates, _fmt_num, _fmt_offset,
    _platform_stems, _rel_sec, _require_in_pool,
)

ERR_SEVERITY = 17               # OTel SeverityNumber 的 ERROR 档起点（标准常量）
LOG_SEGMENTS = 4                # 日志每个窗口等分几段时间分层抽样（预算）
LOG_ROWS_PER_SEGMENT = 100      # 每段最多取多少行（预算）
CALLER_CAP = 4                  # 平台件无自身日志时，最多看几个调用方的日志（预算）
CALLER_ROWS = 250               # 每个调用方每窗最多取多少行（预算）
TEMPLATE_CHARS = 92             # 每条模板正文最多保留多少字符（预算）
GROUP_VALUE_CHARS = 34          # 错误分组取值（异常类名 / 状态码）最多保留多少字符（预算）
TOP_EDGE_GROUPS = 5             # 调用边错误分组最多列几组（预算）

# 从被截掉的模板尾部回收的关键码：HTTP 状态、带包名的异常 / 错误类名、errno
_KEY_CODE = re.compile(r"(HTTP-?[1-5]\d{2}|(?<![\w.])(?:[A-Za-z_]\w*\.)+[A-Z]\w*(?:Exception|Error)\b|errno\s*=\s*\d+)")
_FIELD_SHORT = {"span": "span", "http_status": "http", "error_type": "type", "exception_type": "except"}


# ---------- 预算填充 ----------

@dataclass(frozen=True)
class Item:
    """小抄正文的一条：prio 小者先装；kind / mag 供省略行如实记账。"""
    prio: int
    text: str
    kind: str = ""
    mag: float | None = None


def pack(header: str, body: list[Item], trailer: Callable[[int], str], cap: int = MAX_SLICE_CHARS) -> str:
    """预算填充：表头与省略行必留；正文按给定顺序装，装不下就从这个位置起整体截断。

    只从尾部切、不跳条：保证「没列的都不比列出的重要」。省略行由 trailer(列出条数) 生成，
    如实写出省略了什么。表头加省略行仍超限时硬截并标记 [cut]（不应发生），绝不静默。"""
    text = header
    for shown in range(len(body), -1, -1):
        lines = [header] + [it.text for it in body[:shown]]
        tail = trailer(shown)
        if tail:
            lines.append(tail)
        text = "\n".join(lines)
        if len(text) <= cap:
            break
    if len(text) > cap:
        text = text[: cap - 6].rstrip() + " [cut]"
    return text


def cut(text: str, limit: int) -> str:
    """按词边界截断，以 ... 结尾。"""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "..."


def recover_codes(full: str, shown: str) -> str:
    """从被截掉的部分回收关键码（最多 3 个），例如异常类名、HTTP 状态、errno。"""
    tail = full[len(shown):] if len(full) > len(shown) else ""
    codes: list[str] = []
    for m in _KEY_CODE.finditer(tail):
        if m.group(0) not in codes:
            codes.append(m.group(0))
    return f" key codes: {', '.join(codes[:3])}" if codes else ""


def _scale(matched: int | None, retrieved: int) -> int | float:
    """抽样不足一窗总量时的折算系数（全量取到则为 1）。"""
    if matched and retrieved and matched > retrieved:
        return matched / retrieved
    return 1


# ---------- 日志 Log ----------

def _template_items(
    base_rows: list[dict], fault_rows: list[dict], bscale=1, fscale=1,
) -> tuple[Counter, Counter, list, dict, dict]:
    """模板级双窗计数（零阈值）→ (基线计数, 故障计数, 全部变化了的模板 [(模板, b, f, z)], 首次出现时刻, 最高级别)。"""
    bc, fc = Counter(r["tpl"] for r in base_rows), Counter(r["tpl"] for r in fault_rows)
    first, fsev = {}, {}
    for r in base_rows + fault_rows:
        t = r["tpl"]
        fsev[t] = max(fsev.get(t, 0), int(r.get("sev") or 0))
    for r in fault_rows:
        first.setdefault(r["tpl"], r.get("ts"))
    items = []
    for t in sorted(set(bc) | set(fc)):
        b, f = bc.get(t, 0), fc.get(t, 0)
        jz = sampled_count_z(b, f, bscale, fscale)
        if jz is not None:                                 # 零门槛：只要折算后计数变了就进排序池
            items.append((t, b, f, jz))
    items.sort(key=lambda x: (fsev[x[0]] < ERR_SEVERITY, x[1] != 0, -(x[2] * fscale - x[1] * bscale), x[0]))
    return bc, fc, items, first, fsev


def render_logs(
    service: str,
    base_rows: list[dict],
    fault_rows: list[dict],
    b_matched: int | None,
    f_matched: int | None,
    t0_epoch: float,
    *,
    proxy: str | None = None,
    cap: int = MAX_SLICE_CHARS,
) -> str:
    """日志小抄：模板计数概览（必留，含取到 / 总共）+ 全部变化了的模板按优先级入预算。只含日志事实
    （指标事实已在第二层表格该行里，不在这里重复）。"""
    bscale, fscale = (_scale(b_matched, len(base_rows)), _scale(f_matched, len(fault_rows))) if proxy is None else (1, 1)
    bc, fc, items, first, fsev = _template_items(base_rows, fault_rows, bscale, fscale)
    scaled = bscale != 1 or fscale != 1
    mark = "~" if scaled else ""
    head = f"[logs:{service}]"
    if proxy:
        head += f" (no own logs; lines in callers {proxy} mentioning it)"
        cov = f"; rows {len(base_rows)} -> {len(fault_rows)} from callers"
    elif scaled:
        cov = f"; PARTIAL sampled {len(base_rows)}/{b_matched} -> {len(fault_rows)}/{f_matched}"
    else:
        cov = f"; rows {len(base_rows)} -> {len(fault_rows)}"
    header = f"{head} templates {len(bc)} -> {len(fc)}{cov}"

    body = []
    for i, (t, b, f, jz) in enumerate(items):
        shown = cut(t, TEMPLATE_CHARS)
        line = (f"  - {'ERR' if fsev.get(t, 0) >= ERR_SEVERITY else 'WARN'} {'from 0 ' if b == 0 else ''}"
                f"({mark}{b * bscale:.0f}->{mark}{f * fscale:.0f}, z{jz:.3g}) "
                f"first {_fmt_offset(_rel_sec(first.get(t), t0_epoch))}: {shown}{recover_codes(t, shown)}")
        body.append(Item(i, line, "template", f * fscale - b * bscale))

    def trailer(shown: int) -> str:
        tpl = [it for it in body[shown:] if it.kind == "template"]
        n_tpl = len(set(bc) | set(fc))
        parts = ["no template changed"] if not items else [f"{n_tpl - len(items)} templates unchanged"]
        if tpl:
            parts.append(f"+{len(tpl)} more changed templates (max increase {tpl[0].mag:.0f})")
        return "(" + "; ".join(parts) + ")"

    return pack(header, body, trailer, cap)


def _log_window(ctx: ProbeContext, service: str, start: str, end: str) -> tuple[list[dict], int]:
    """时间分层抽样：窗口等分 LOG_SEGMENTS 段，每段最多取 LOG_ROWS_PER_SEGMENT 行 → (行, 总数)。"""
    s, e = _parse_iso(start), _parse_iso(end)
    seg = (e - s) / LOG_SEGMENTS
    rows, matched = [], 0
    for i in range(LOG_SEGMENTS):
        a = s + seg * i
        b = e if i == LOG_SEGMENTS - 1 else s + seg * (i + 1)
        a_iso, b_iso = _iso_z(a), _iso_z(b)
        got = _fetch_service_log_templates(ctx, service, a_iso, b_iso, limit=LOG_ROWS_PER_SEGMENT)
        if i < LOG_SEGMENTS - 1:
            got = [r for r in got if _parse_iso(r["ts"]) < b]
        rows += got
        matched += _count_logs(ctx, service, a_iso, b_iso)
    return rows, matched


def _count_logs(ctx: ProbeContext, service: str, start: str, end: str, min_severity: int = 13) -> int:
    sch = ctx.schema
    body = {"size": 0, "track_total_hits": True, "query": {"bool": {"filter": [
        {"term": {sch.service_field: service}}, {"range": {"SeverityNumber": {"gte": min_severity}}},
        {"range": {"@timestamp": {"gte": start, "lte": end}}}]}}}
    p, err = _es_search(ctx.es, ctx.adapter.logs_index, body)
    if err or not p:
        raise ValueError(f"日志总数查询失败：{err}")
    return int((((p.get("hits") or {}).get("total") or {}).get("value")) or 0)


def _logs_digest(ctx: ProbeContext, service: str, *, cap: int = MAX_SLICE_CHARS,
                 with_rows: bool = False) -> dict:
    """单服务日志小抄。cap = 小抄字符上限（默认沿用探针预算）；with_rows=True 时把取到的行一并返回，
    供调用方在内存里按别的预算重新渲染（批 delta-content-table；两者都不传时行为不变）。"""
    rows_kw: dict[str, Any] = {}
    proxy = None
    if ctx.es is not None:
        b_rows, b_matched = _log_window(ctx, service, ctx.b0, ctx.t0)
        f_rows, f_matched = _log_window(ctx, service, ctx.t0, ctx.t1)
        if not b_rows and not f_rows and ctx.roles.get(service, "business") in ("platform", "infra"):
            callers = [c for c, d in ctx.dependencies if d == service and c in ctx.pool_services]
            if not callers:
                callers = [s for s in ctx.pool_services if s != service and ctx.roles.get(s) == "business"]
            callers = callers[:CALLER_CAP]
            stems = _platform_stems(ctx, service)
            b_rows, f_rows = [], []
            for c in callers:
                for rows, a, b in ((b_rows, ctx.b0, ctx.t0), (f_rows, ctx.t0, ctx.t1)):
                    rows += [r for r in _fetch_service_log_templates(ctx, c, a, b, limit=CALLER_ROWS)
                             if any(k in r["tpl"].lower() or k in str(r.get("target") or "").lower() for k in stems)]
            proxy, b_matched, f_matched = ", ".join(callers), None, None
        rows_kw = dict(base_rows=b_rows, fault_rows=f_rows, b_matched=b_matched, f_matched=f_matched)
    br, fr = rows_kw.get("base_rows", []), rows_kw.get("fault_rows", [])
    bscale, fscale = (_scale(rows_kw.get("b_matched"), len(br)), _scale(rows_kw.get("f_matched"), len(fr))) if proxy is None else (1, 1)
    bc, fc, items, _, _ = _template_items(br, fr, bscale, fscale)
    summary = render_logs(service, t0_epoch=ctx.t0_epoch, proxy=proxy, cap=cap, **rows_kw)
    out = {"tool": "probe_new_logs", "service": service, "view": "digest",
           "mode": "caller_proxy" if proxy else ("unavailable" if ctx.es is None else "own"),
           "items": [{"template": t, "base": b, "fault": f, "z": jz} for t, b, f, jz in items],
           "templates": [len(bc), len(fc)], "summary": summary, "callers": proxy}
    if with_rows:
        out["rows"] = rows_kw
    return out


# ---------- 调用链 Trace ----------

def _edge_stats(ctx: ProbeContext, src: str, dst: str) -> dict | None:
    if ctx.es is None:
        return None
    sch = ctx.schema
    fields = {"span": sch.span_name_field, **dict(sch.trace_error_fields)}
    err_sub: dict[str, Any] = {"first_ts": {"min": {"field": "@timestamp"}}}
    for k, fld in fields.items():
        err_sub[f"by_{k}"] = {"terms": {"field": fld, "size": 20}}
    body = {
        "size": 0, "track_total_hits": True,
        "query": _edge_query_filter(ctx, src, dst),
        "aggs": {"win": {
            "date_range": {"field": "@timestamp", "ranges": [
                {"key": "base", "from": ctx.b0, "to": ctx.t0}, {"key": "fault", "from": ctx.t0, "to": ctx.t1}]},
            "aggs": {
                "pct": {"percentiles": {"field": "Duration", "percents": [50, 95, 99]}},
                "max_d": {"max": {"field": "Duration"}},
                "errs": {"filter": {"term": {"TraceStatus": sch.error_trace_status}}, "aggs": err_sub},
            },
        }},
    }
    p, err = _es_search(ctx.es, ctx.adapter.traces_index, body)
    if err or not p:
        return None
    bk = _buckets_by_key(p)
    st = {}
    for w in ("base", "fault"):
        b = bk.get(w, {})
        eb = b.get("errs") or {}
        pct = (b.get("pct") or {}).get("values") or {}
        st[w] = {
            "total": int(b.get("doc_count", 0)), "err": int(eb.get("doc_count", 0)),
            "p50": pct.get("50.0"), "p95": pct.get("95.0"), "p99": pct.get("99.0"),
            "max": (b.get("max_d") or {}).get("value"),
            "first": (eb.get("first_ts") or {}).get("value_as_string"),
            "by": {k: {x["key"]: int(x["doc_count"]) for x in (eb.get(f"by_{k}") or {}).get("buckets", [])}
                   for k in fields},
        }
    return st


def render_edge(src: str, dst: str, st: dict, t0_epoch: float, *, duration_divisor_to_ms: float,
                cap: int = MAX_SLICE_CHARS) -> str:
    """调用边小抄：观测视角 + 双窗 span / 错误 / 耗时（必留）+ 错误按字段分组的两窗计数。"""
    b, f = st["base"], st["fault"]
    if not b["total"] and not f["total"]:
        return f"[edge:{src}->{dst}] no direct spans (observed by {src}, caller side)"
    rate = lambda w: (w["err"] / w["total"] * 100) if w["total"] else 0     # noqa: E731
    ms = lambda v: (v / duration_divisor_to_ms) if v is not None else None  # noqa: E731
    q = lambda w, key: _fmt_num(ms(w[key]), "ms")                            # noqa: E731
    header = (f"[edge:{src}->{dst}] observed by {src} (caller side) | spans {b['total']}->{f['total']} | "
              f"err {b['err']}({rate(b):.1f}%)->{f['err']}({rate(f):.1f}%)")
    if f["err"]:
        header += f" first {_fmt_offset(_rel_sec(f.get('first'), t0_epoch))}"
    lat = (f"  lat p50 {q(b, 'p50')}->{q(f, 'p50')}, p95 {q(b, 'p95')}->{q(f, 'p95')}, "
           f"p99 {q(b, 'p99')}->{q(f, 'p99')}, max {q(b, 'max')}->{q(f, 'max')}")
    seen, groups = set(), []
    for field, by in f["by"].items():
        bby = b["by"].get(field, {})
        for key in set(bby) | set(by):
            x, y = bby.get(key, 0), by.get(key, 0)
            v = str(key)
            if x == y or v in seen:
                continue
            seen.add(v)
            groups.append((y - x, f"{_FIELD_SHORT.get(field, field)}={cut(v, GROUP_VALUE_CHARS)}({x}->{y})"))
    groups.sort(key=lambda g: (-g[0], g[1]))
    body = [Item(0, lat, "lat")]
    if groups:
        err_line = None
        for m in range(min(TOP_EDGE_GROUPS, len(groups)), 0, -1):
            extra = f"; +{len(groups) - m} more" if len(groups) > m else ""
            cand = "  err by: " + ", ".join(g for _, g in groups[:m]) + extra
            if len(header) + 1 + len(lat) + 1 + len(cand) <= cap:
                err_line = cand
                break
        if err_line is not None:
            body.append(Item(1, err_line, "groups"))

    def trailer(shown: int) -> str:
        if groups and shown < 2:
            return f"({len(groups)} error groups not shown)"
        return ""

    return pack(header, body, trailer, cap)


# ---------- 统一入口 ----------

def render_digest(ctx: ProbeContext, tool: str, args: dict[str, Any]) -> dict:
    """两探针入口（日志 / 调用边）：取数 + 纯压缩小抄，零阈值、不判读；池内校验严格（池外服务名即报错）。
    指标探针已删除（指标事实已在第二层表里）：点到即报错，不静默兜底。"""
    if tool == "probe_new_logs":
        service = _require_in_pool(str(args.get("service") or ""), ctx.pool_services)
        if ctx.es is None:
            return {"tool": tool, "service": service, "view": "digest", "mode": "unavailable", "items": [],
                    "summary": f"[logs:{service}] logs unavailable (no log store)"}
        return _logs_digest(ctx, service)
    if tool == "probe_edge_detail":
        src = _require_in_pool(str(args.get("src") or ""), ctx.pool_services)
        dst = _require_in_pool(str(args.get("dst") or ""), ctx.pool_services)
        if src == dst:
            raise ValueError("probe_edge_detail requires distinct src and dst")
        st = _edge_stats(ctx, src, dst)
        if st is None:
            return {"tool": tool, "src": src, "dst": dst, "view": "digest", "mode": "unavailable", "items": [],
                    "summary": f"[edge:{src}->{dst}] traces unavailable (no trace store or query failed)"}
        summary = render_edge(src, dst, st, ctx.t0_epoch, duration_divisor_to_ms=ctx.schema.duration_divisor_to_ms)
        return {"tool": tool, "src": src, "dst": dst, "view": "digest", "mode": "edge", "stats": st, "summary": summary}
    raise ValueError(f"Unknown probe tool: {tool!r}")
