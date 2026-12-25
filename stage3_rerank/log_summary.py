"""日志结构化高密度摘要（delta_rca 第三层现行主方法：无状态事件分支第 11 列，经 routing.py 接入；取舍依据见 README「分支 2（无状态事件）三模态补齐」）。

只做客观提取与高密度压缩，不下判定、不设业务阈值、零系统硬编码：
1. 日志按严重度分层（ERROR 及以上、WARN），每行只取「有上升条目的最高一层」：有 ERROR 上升就只列 ERROR，
   没有才列 WARN 并加 `WARN: ` 前缀（日常的 WARN 刷屏挤不掉 ERROR）；
2. 拆成两段高密度事实：
   - 错误标签段：按 TelemetrySchema 声明的错误属性（异常类 / 错误码 / HTTP 状态）提炼短名与双窗计数；
   - 核心报错骨架段：去掉动态字段、长表头与时间戳，压成短句 + 双窗计数；
3. 排序：from 0（基线为 0 新发）最前，其次按增幅降序，受整数工程展示预算（LOG_SUMMARY_CAP）约束，
   超出从尾部整体省略并写明条数；单行、零竖线；
4. 无自身日志的平台 / 基础设施组件，扫描上游调用方里点名提到它的上升条目，行首明确标 `in callers:`
   （客观归属，不下因果判定）。
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from delta_rca.adapter import TelemetrySchema
from delta_rca.stage2_distill.fetch import _es_search, _iso_z, _parse_iso
from delta_rca.stage3_rerank.digest import (
    CALLER_CAP, CALLER_ROWS, ERR_SEVERITY, LOG_ROWS_PER_SEGMENT, LOG_SEGMENTS, _KEY_CODE, _count_logs, _scale, cut,
)
from delta_rca.stage3_rerank.probes import (
    ProbeContext, _extract_doc_attrs, _platform_stems, normalize_log_template,
)

WARN_SEVERITY = 13                 # OTel SeverityNumber 的 WARN 档起点（标准常量）
SEVERITY_TIERS = (ERR_SEVERITY, WARN_SEVERITY)   # 严重度层的起点，从高到低：ERROR 及以上、WARN
LOG_SUMMARY_CAP = 280              # 单行总字符预算（整数工程展示护栏）
TAG_BUDGET = 120                   # 错误标签段预算（整数工程展示护栏）
SKELETON_CHARS = 52                # 单条核心报错骨架最大字符数（整数工程展示护栏）
TAG_CHARS = 36                     # 单个错误标签最大字符数（整数工程展示护栏）
MAX_TAGS = 4                       # 最多列几个错误标签（整数工程展示护栏）
MAX_MSGS = 4                       # 最多列几条核心报错骨架（整数工程展示护栏）
PLATFORM_ROLES = ("platform", "infra")

_DOT_CLASS_RE = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$")


def _shorten_tag_value(raw: str) -> str:
    """长包名异常类压成短名（如 a.b.SomeException → SomeException）；IP / 含空格文本原样保留，竖线与换行消毒。"""
    text = " ".join(str(raw or "").replace("|", "/").split())
    if not text:
        return ""
    if _DOT_CLASS_RE.match(text):
        tail = text.rsplit(".", 1)[-1]
        if tail and tail[0].isalpha():
            text = tail
    return text[:TAG_CHARS]


def extract_tags_from_attrs(attrs: dict[str, Any] | None, schema: TelemetrySchema) -> list[str]:
    """按适配器 TelemetrySchema 声明的错误属性与 HTTP 状态提取短标签（去重、保序）。"""
    if not attrs:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for k in schema.log_error_attrs:
        v = attrs.get(k) or attrs.get(f"Attributes.{k}")
        if not v:
            continue
        short = _shorten_tag_value(str(v))
        if short and short not in seen:
            seen.add(short)
            out.append(short)
    st_key = schema.log_http_status_attr
    if st_key:
        st = attrs.get(st_key) or attrs.get(f"Attributes.{st_key}")
        if st is not None:
            st_s = str(st).strip()
            if st_s and st_s not in ("200", "0"):
                tag = f"http={st_s}"[:TAG_CHARS]
                if tag not in seen:
                    seen.add(tag)
                    out.append(tag)
    return out


def _fallback_tags_from_body(body_tpl: str) -> list[str]:
    """若结构化属性里没带错误码 / 异常名，从正文里提取关键异常类或 HTTP 错误码。"""
    out: list[str] = []
    seen: set[str] = set()
    for m in _KEY_CODE.finditer(body_tpl):
        short = _shorten_tag_value(m.group(0))
        if short and short not in seen:
            seen.add(short)
            out.append(short)
    return out


def _clean_skeleton(text: str) -> str:
    clean = " ".join(str(text or "").replace("|", "/").split())
    return cut(clean, SKELETON_CHARS) if clean else ""


def _fmt_cnt(val: int | float, scaled: bool) -> str:
    n = int(round(val))
    return f"~{n}" if scaled else str(n)


def _pack_items(items: list[str], cap: int, total: int, prefix: str = "") -> tuple[str, int]:
    """在字符预算内从头部尽量装，装不下从尾部整体省略并写明剩余条数；返回 (文本, 实际列出条数)。"""
    for shown in range(len(items), -1, -1):
        parts = items[:shown]
        hidden = total - shown
        if hidden > 0:
            parts.append(f"(+{hidden} more)")
        body = "; ".join(parts)
        text = f"{prefix}{body}" if body else ""
        if len(text) <= cap:
            return text, shown
    return "", 0


def summarize_error_logs(
    base_rows: list[dict],
    fault_rows: list[dict],
    *,
    b_matched: int | None = None,
    f_matched: int | None = None,
    proxy: bool = False,
    warn_tier: bool = False,
    cap: int = LOG_SUMMARY_CAP,
) -> dict:
    """将双窗日志行压成高密度单行摘要（只留故障窗上升项；from 0 新发排最前，其次按增量降序）。
    warn_tier=True 表示展示的是 WARN 层（不是 ERROR 层），加 `WARN: ` 前缀以示层级。"""
    bscale = _scale(b_matched, len(base_rows)) if not proxy else 1
    fscale = _scale(f_matched, len(fault_rows)) if not proxy else 1
    scaled = (bscale != 1) or (fscale != 1)

    b_tags, f_tags = Counter(), Counter()
    b_msgs, f_msgs = Counter(), Counter()
    for r in base_rows:
        for t in (r.get("tags") or ()):
            b_tags[t] += 1
        sk = _clean_skeleton(r.get("body_tpl") or "")
        if sk:
            b_msgs[sk] += 1
    for r in fault_rows:
        for t in (r.get("tags") or ()):
            f_tags[t] += 1
        sk = _clean_skeleton(r.get("body_tpl") or "")
        if sk:
            f_msgs[sk] += 1

    rising_tags = []
    for tag in sorted(set(b_tags) | set(f_tags)):
        bs, fs = b_tags.get(tag, 0) * bscale, f_tags.get(tag, 0) * fscale
        if fs > bs:
            rising_tags.append((tag, bs, fs))
    rising_tags.sort(key=lambda x: (x[1] != 0, -(x[2] - x[1]), x[0]))

    rising_msgs = []
    for sk in sorted(set(b_msgs) | set(f_msgs)):
        bs, fs = b_msgs.get(sk, 0) * bscale, f_msgs.get(sk, 0) * fscale
        if fs > bs:
            rising_msgs.append((sk, bs, fs))
    rising_msgs.sort(key=lambda x: (x[1] != 0, -(x[2] - x[1]), x[0]))

    n_new_msgs = sum(1 for _, bs, _ in rising_msgs if bs == 0)
    if not rising_tags and not rising_msgs:
        return {
            "cell": "none", "n_tags_rising": 0, "n_tags_shown": 0,
            "n_msgs_rising": 0, "n_msgs_shown": 0,
            "n_new_msgs_rising": 0, "n_new_msgs_shown": 0,
            "proxy": proxy, "warn_tier": False, "sampled": scaled,
        }

    prefix = ("in callers: " if proxy else "") + ("WARN: " if warn_tier else "")
    tag_strs = [f"{t}({_fmt_cnt(bs, scaled)}->{_fmt_cnt(fs, scaled)})" for t, bs, fs in rising_tags[:MAX_TAGS]]
    msg_strs = [
        (f"from 0 {sk}({_fmt_cnt(bs, scaled)}->{_fmt_cnt(fs, scaled)})" if bs == 0
         else f"{sk}({_fmt_cnt(bs, scaled)}->{_fmt_cnt(fs, scaled)})")
        for sk, bs, fs in rising_msgs[:MAX_MSGS]
    ]

    # 先装结构化错误标签（最多占 TAG_BUDGET），剩余预算装核心报错骨架；全部受总上限 cap 约束
    combined = tag_strs + msg_strs
    total_items = len(rising_tags) + len(rising_msgs)
    tag_part_cap = min(cap, TAG_BUDGET + len(prefix))
    if tag_strs and msg_strs:
        # 优先保住至少标签段（至多占 tag_part_cap），再按顺序把骨架接在后面装满 cap
        chosen_tags: list[str] = []
        for t in tag_strs:
            trial = prefix + "; ".join(chosen_tags + [t])
            if len(trial) <= tag_part_cap or not chosen_tags:
                chosen_tags.append(t)
        items = chosen_tags + msg_strs
    else:
        items = combined

    cell, n_shown = _pack_items(items, cap, total_items, prefix=prefix)
    n_tag_candidates = len(chosen_tags) if (tag_strs and msg_strs) else len(tag_strs)
    tags_shown = min(n_shown, n_tag_candidates)
    msgs_shown = max(0, n_shown - tags_shown)
    new_msgs_shown = sum(1 for _, bs, _ in rising_msgs[:msgs_shown] if bs == 0)

    return {
        "cell": cell or "none",
        "n_tags_rising": len(rising_tags), "n_tags_shown": tags_shown,
        "n_msgs_rising": len(rising_msgs), "n_msgs_shown": msgs_shown,
        "n_new_msgs_rising": n_new_msgs, "n_new_msgs_shown": new_msgs_shown,
        "proxy": proxy, "warn_tier": bool(warn_tier and cell), "sampled": scaled,
    }


def _fetch_structured_logs(
    ctx: ProbeContext,
    service: str,
    start: str,
    end: str,
    *,
    limit: int,
    min_severity: int = ERR_SEVERITY,
) -> list[dict[str, Any]]:
    """只读查 ES 拉取 >= min_severity 的日志，正文模板与结构化错误属性分开返回（避免标签重复塞进正文）。"""
    if ctx.es is None:
        return []
    sch = ctx.schema
    src_fields = ["@timestamp", "SeverityNumber", "Body"]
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
        body_tpl = normalize_log_template(src.get("Body") or "", attrs=None, schema=sch)
        tags = extract_tags_from_attrs(attrs, sch) or _fallback_tags_from_body(body_tpl)
        if not body_tpl and not tags:
            continue
        rows.append({
            "ts": src.get("@timestamp"),
            "sev": int(src.get("SeverityNumber") or 0),
            "body_tpl": body_tpl,
            "tags": tags,
            "target": attrs.get(sch.log_target_attr) if sch.log_target_attr else None,
        })
    return rows


def _fetch_window(ctx: ProbeContext, service: str, start: str, end: str, *, min_severity: int = ERR_SEVERITY) -> tuple[list[dict], int]:
    """时间分层抽样：窗口等分 LOG_SEGMENTS 段，返回 (行, 总命中数)。"""
    s, e = _parse_iso(start), _parse_iso(end)
    seg = (e - s) / LOG_SEGMENTS
    rows, matched = [], 0
    for i in range(LOG_SEGMENTS):
        a = s + seg * i
        b = e if i == LOG_SEGMENTS - 1 else s + seg * (i + 1)
        a_iso, b_iso = _iso_z(a), _iso_z(b)
        got = _fetch_structured_logs(ctx, service, a_iso, b_iso, limit=LOG_ROWS_PER_SEGMENT, min_severity=min_severity)
        if i < LOG_SEGMENTS - 1:
            got = [r for r in got if _parse_iso(r["ts"]) < b]
        rows += got
        matched += _count_logs(ctx, service, a_iso, b_iso, min_severity=min_severity)
    return rows, matched


def log_summary_for_service(
    ctx: ProbeContext,
    service: str,
    *,
    tiers: tuple[int, ...] = SEVERITY_TIERS,
    cap: int = LOG_SUMMARY_CAP,
) -> dict:
    """单服务的高密度错误日志摘要。严重度层按 tiers 从高到低逐层看，只展示「有上升条目的最高一层」：
    有 ERROR（及以上）上升就只列 ERROR；没有才列 WARN，并加 `WARN: ` 前缀标明层级。
    无日志源写 unavailable；平台件无自身日志时客观扫描上游调用方并标 in callers:。"""
    tiers = tuple(int(t) for t in tiers)
    if not tiers or any(a <= b for a, b in zip(tiers, tiers[1:])):
        raise ValueError(f"严重度层必须从高到低、各不相同：{tiers!r}")
    if ctx.es is None:
        return {
            "cell": "unavailable", "n_tags_rising": 0, "n_tags_shown": 0,
            "n_msgs_rising": 0, "n_msgs_shown": 0,
            "n_new_msgs_rising": 0, "n_new_msgs_shown": 0,
            "proxy": False, "warn_tier": False, "sampled": False,
        }

    def _run_level(sev: int, is_warn_tier: bool) -> dict:
        b_rows, b_matched = _fetch_window(ctx, service, ctx.b0, ctx.t0, min_severity=sev)
        f_rows, f_matched = _fetch_window(ctx, service, ctx.t0, ctx.t1, min_severity=sev)
        proxy = False
        if not b_rows and not f_rows and ctx.roles.get(service, "business") in PLATFORM_ROLES:
            callers = [c for c, d in ctx.dependencies if d == service and c in ctx.pool_services]
            if not callers:
                callers = [s for s in ctx.pool_services if s != service and ctx.roles.get(s) == "business"]
            callers = callers[:CALLER_CAP]
            stems = _platform_stems(ctx, service)
            b_rows, f_rows = [], []
            for c in callers:
                for dst_rows, a, b in ((b_rows, ctx.b0, ctx.t0), (f_rows, ctx.t0, ctx.t1)):
                    fetched = _fetch_structured_logs(ctx, c, a, b, limit=CALLER_ROWS, min_severity=sev)
                    for r in fetched:
                        hay = (r["body_tpl"] + " " + " ".join(r["tags"]) + " " + str(r.get("target") or "")).lower()
                        if any(st in hay for st in stems):
                            dst_rows.append(r)
            b_matched, f_matched, proxy = None, None, True
        return summarize_error_logs(b_rows, f_rows, b_matched=b_matched, f_matched=f_matched,
                                    proxy=proxy, warn_tier=is_warn_tier, cap=cap)

    res = {"cell": "none"}
    for i, sev in enumerate(tiers):                   # 逐层从高到低：这一层有上升条目就只展示它
        res = _run_level(sev, sev < ERR_SEVERITY)
        if res["cell"] != "none" or i == len(tiers) - 1:
            break
    return res


def log_summary_cells_for(
    ctx: ProbeContext,
    stage2_doc: dict,
    *,
    tiers: tuple[int, ...] = SEVERITY_TIERS,
    cap: int = LOG_SUMMARY_CAP,
) -> dict[str, dict]:
    """逐候选算结构化高密度错误日志摘要（不挑行、不看 GT）。"""
    return {
        c["service"]: log_summary_for_service(ctx, c["service"], tiers=tiers, cap=cap)
        for c in stage2_doc["candidates"]
    }
