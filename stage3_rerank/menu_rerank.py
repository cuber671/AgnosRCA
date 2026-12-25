"""第三层「模型看菜单点名补查」（delta_rca；GT 盲、零系统硬编码、无门控）。

两步，至多 2 次 LLM 调用：
  1. 点单：模型读「只摆事实」表 + 补查菜单，写一句表还没说清什么（open），并点名最多 N 个要看内部状态的候选；
     一个不点也可以。
  2. 终榜：原表 + 点到的运行时状态事实 + 与一次过堂字节级相同的判读原则 → 终榜。一个都没点时，第 2 步的提示词
     就是一次过堂的提示词（逐字节相同）。

菜单只列适配器目录里标 on_demand 的信号（表里没有的事实）：按类别说明会看到什么（该类回答什么问题、每条信号量
的是什么），再列出本案哪些候选有这类数据——全部取自适配器与第二层产物，代码里不写任何类别名、信号名或服务名。
点名的粒度是候选而不是类别：6 案付费冒烟里模型按「候选 × 类别」点名时只挑符合自己猜想的类别（怀疑 CPU 就只点
process / worker_pools），漏掉了真正有证据的类别，还点到该服务不上报的类别；点一个候选就看它的全部按需事实，
没有挑类别的余地。补查块就是把该候选的按需事实当成一份 own_deltas，交给第 6 列同一个渲染函数：同一记法、同一把
尺子（变化 ÷ max(自身水平, 自身离散度)）、同一套字符预算（触 0 / 可比 / 从零各一段，装不下从尾部整体省略并写明省略数），
没变的只报条数；列出的事实各附一句适配器里的说明。

第 2 步不看第 1 步写下的文字（榜不受已生成文本的影响），也不要求模型逐个候选写反对理由。
任一步调用 / 解析失败都如实入档（S3_CALL_FAILED / S3_PARSE_FAILED），代码不替模型补榜。
"""
from __future__ import annotations

import json
import re
from typing import Any

from delta_rca.adapter import MetricSpec, SystemAdapter, default_adapter
from delta_rca.policy import DEFAULT_GUARDRAILS, ZERO_DIP
from delta_rca.stage1_nomination.semantic import normalize_name
from delta_rca.stage2_distill import table as T
from delta_rca.stage2_distill.delta import MOVED_STATUSES
from delta_rca.stage2_distill.table import TABLE_VIEW

from .prompt import (
    DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, PROMPT_HEAD, build_rerank_prompt, build_rerank_table,
    evidence_rules, reply_tail,
)
from .rerank import (
    S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED, _usage, extract_json_objects_reverse, parse_ranking,
)

MENU_MODE = "menu_llm"
MAX_REQUESTS = DEFAULT_GUARDRAILS.max_requests     # 每案最多允许点名的补查条数（候选 × 类别）
OPEN_CHARS = 600                                   # 「表还没说清什么」的入档上限（工程预算，字符）

MENU_HEAD = (
    "# Runtime-state facts on request: not in the table. Request a candidate to see what is happening inside its own "
    "service: the categories below for that candidate, as dual-window numbers in the notation of column 6.\n"
)
SUPPLEMENT_HEAD = (
    "# Requested runtime-state facts (dual-window: base->fault, same notation and scale as column 6; no labels)\n"
)
MENU_CANDIDATES_LINE = "Candidates that have them (the others have no such data):"


def _require_on_demand(cands: list[dict]) -> None:
    """点名补查只认带按需事实的第二层产物；旧版产物直接报错并指路，不调模型。"""
    for c in cands:
        if not isinstance(c, dict) or not isinstance(c.get("service"), str) or "on_demand_facts" not in c:
            raise ValueError("第二层产物不带按需补查事实（on_demand_facts）：请用现行代码重新生成第二层产物后再跑点名补查")


def menu_groups(adapter: SystemAdapter) -> dict[str, list[MetricSpec]]:
    """菜单类别 → 该类里标 on_demand 的信号（保持目录顺序）。"""
    out: dict[str, list[MetricSpec]] = {}
    for m in adapter.metrics:
        if m.on_demand:
            out.setdefault(m.group, []).append(m)
    return out


def build_menu(stage2_doc: dict, adapter: SystemAdapter) -> dict:
    """补查菜单：类别说明（回答的问题、各条信号）+ 本案哪些候选有这类数据、各有哪些类别；
    没有候选上报的类别不列。"""
    cands = stage2_doc["candidates"]
    _require_on_demand(cands)
    groups = menu_groups(adapter)
    if not groups:
        raise ValueError("适配器目录里没有标 on_demand 的信号：没有可补查的事实")
    questions = adapter.metric_groups
    per_cand: dict[str, list[str]] = {}
    for c in cands:
        seen = {f.get("signal") for f in c["on_demand_facts"]}
        cats = [g for g, specs in groups.items() if any(s.signal in seen for s in specs)]
        if cats:
            per_cand[c["service"]] = cats
    listed = [g for g in groups if any(g in cats for cats in per_cand.values())]
    lines: list[str] = []
    for g in listed:
        lines.append(f"- {g}: {questions[g]}")
        lines += [f"    {s.signal} [{s.unit or '-'}]: {s.desc}" for s in groups[g]]
    if per_cand:
        lines.append(MENU_CANDIDATES_LINE)
        lines += [f"    {svc}: {', '.join(cats)}" for svc, cats in per_cand.items()]
    text = "\n".join(lines)
    return {"text": text, "chars": len(text), "groups": {g: [s.signal for s in groups[g]] for g in listed},
            "candidates": list(per_cand), "reporters": per_cand}


def _shown_at(name: str, cell: str) -> int:
    """信号名作为独立的名字在块文本里第一次出现的位置；没出现返回 -1。"""
    m = re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", cell)
    return -1 if m is None else m.start()


def render_request_block(cand: dict, adapter: SystemAdapter) -> dict:
    """一条补查块：某候选的全部按需事实，交给第 6 列的渲染函数（T._own_cell）出一段——
    触 0 最前 → 可比变化按显著性装填 → 从零出现排后，三段各用第 6 列同一套字符预算；没变的只报条数。"""
    names = {m.signal for m in adapter.metrics if m.on_demand}
    if not names:
        raise ValueError("适配器目录里没有标 on_demand 的信号：没有可补查的事实")
    facts = [f for f in cand["on_demand_facts"] if f.get("signal") in names]
    base = {"text": "", "shown": 0, "flat": 0, "data": True, "moved": 0, "signals": []}
    if not facts:
        return {**base, "data": False, "text": "no data for this candidate"}
    moved = [f for f in facts if f["status"] in MOVED_STATUSES]          # 第二层入档时已按 _signal_sort_key 排好
    n_flat = len(facts) - len(moved)
    noun = "signal" if n_flat == 1 else "signals"
    if not moved:
        return {**base, "flat": n_flat, "text": f"{n_flat} {noun} with zero change"}
    cell = T._own_cell({"own_deltas": moved, "magnitudes": {
        f["signal"]: (None if f.get("from_zero") else f.get("magnitude")) for f in moved}})
    at = [(name, _shown_at(name, cell)) for name in dict.fromkeys(f["signal"] for f in moved)]
    shown = [name for name, pos in sorted((x for x in at if x[1] >= 0), key=lambda x: x[1])]   # 按块里出现的先后
    return {"text": cell + (f"; {n_flat} {noun} with zero change not listed" if n_flat else ""),
            "shown": len(shown), "flat": n_flat, "data": True, "moved": len(moved), "signals": shown}


def request_section(service: str, block: dict) -> str:
    """一条补查块在终榜提示词里的样子：候选名 + 事实（没有数据时如实写明）。"""
    return f"## {service}\n    {block['text']}"


def request_legend(blocks: list[dict], adapter: SystemAdapter) -> str:
    """补查段末尾的一句说明：列出的事实里出现过的信号各一句适配器里的说明（同一信号只写一次）。"""
    spec = adapter.spec_by_name
    names: list[str] = []
    for b in blocks:
        names += [n for n in b["signals"] if n not in names]
    return "where: " + "; ".join(f"{n} = {spec[n].desc}" for n in names) if names else ""


def build_menu_prompt(table_text: str, menu_text: str, *, k: int = 5, max_requests: int = MAX_REQUESTS) -> str:
    """第 1 步提示词 = 任务说明 + 表 + 与一次过堂同一份判读原则 + 「先想还差什么」的机制说明 + 菜单 + 回复格式。"""
    if max_requests < 1:
        raise ValueError(f"max_requests 至少为 1：{max_requests!r}")
    ask = (
        "\nBefore ranking, decide what else to look at. The table shows each candidate's own behavior, resources and "
        "calls; the categories below show what is happening inside the service's own process, and are not in the "
        "table. When the table leaves the strongest contenders hard to tell apart, request the candidates whose "
        "inside state you need, and request all of them rather than only one or two; request nothing if the table "
        f"already settles rank 1. You may request at most {max_requests} candidates.\n\n"
    )
    reply = (
        "Reply with strict JSON only (plain text inside strings; no line breaks and no quotation marks inside strings):\n"
        '{"open": "<one sentence: what the table leaves undecided among the strongest contenders, or nothing>",\n'
        ' "requests": [{"service": "<candidate>"}, ...]}\n'
        "Rules for the JSON: service is a name from column 1 of the table that is listed under the candidates line "
        f"below; at most {max_requests} requests; requests may be an empty list."
    )
    return PROMPT_HEAD + "\n\n" + table_text + evidence_rules(k) + ask + MENU_HEAD + menu_text + "\n\n" + reply


def build_menu_final_prompt(
    table_text: str, supplement_text: str, *, k: int = 5, variant: str = DEFAULT_PROMPT_VARIANT,
) -> str:
    """第 2 步终榜提示词：原表 + 补查块 + 与一次过堂同一份判读原则 + 一句「怎么读补查块」的机制说明。
    一条都没点到时就是一次过堂的提示词（逐字节相同）。"""
    if not supplement_text:
        return build_rerank_prompt(table_text, k=k, variant=variant)
    note = (
        "Requested facts: each block gives one candidate's numbers for the categories it reports, on the same scale "
        "as column 6 (Nx scale). Read them with the same four rules. A candidate with no requested facts is not "
        "weaker for that.\n"
    )
    return (
        PROMPT_HEAD + "\n\n" + table_text + "\n\n" + SUPPLEMENT_HEAD + supplement_text
        + evidence_rules(k) + note + reply_tail(k, variant)
    )


def _brief(item: Any) -> Any:
    return {str(key)[:40]: str(val)[:80] for key, val in item.items()} if isinstance(item, dict) else str(item)[:80]


def parse_requests(
    text: str,
    pool_services: list[str],
    requestable: list[str],
    *,
    max_requests: int = MAX_REQUESTS,
) -> tuple[str, list[dict], list[dict]]:
    """逆向多候选解析 {"open": "...", "requests": [{"service": "..."}, ...]}：优先取最后一个带 requests 列表的 JSON。

    服务须在池内、且有可补查的事实；重复的与超出上限的丢弃。返回 (open, requests, dropped)，dropped 逐条留痕
    （reason = pool / unreported / duplicate / cap / shape）。"""
    objs = extract_json_objects_reverse(text)
    if not objs:
        raise ValueError(f"回复里没有合法 JSON 对象：{text[:120]!r}")
    have = set(requestable)
    last_err: Exception | None = None
    for obj in objs:
        if "requests" not in obj:
            last_err = ValueError("缺 requests 列表")
            continue
        raw = obj["requests"]
        if not isinstance(raw, list):
            last_err = ValueError(f"requests 不是列表：{raw!r}")
            continue
        out: list[dict] = []
        dropped: list[dict] = []
        seen: set[str] = set()
        for item in raw:
            if not isinstance(item, dict):
                dropped.append({"item": _brief(item), "reason": "shape"})
                continue
            svc = normalize_name(item.get("service"), pool_services)
            if svc is None:
                dropped.append({"item": _brief(item), "reason": "pool"})
                continue
            if svc not in have:
                dropped.append({"item": _brief(item), "reason": "unreported"})
                continue
            if svc in seen:
                dropped.append({"item": _brief(item), "reason": "duplicate"})
                continue
            if len(out) >= max_requests:
                dropped.append({"item": _brief(item), "reason": "cap"})
                continue
            seen.add(svc)
            out.append({"service": svc})
        why = obj.get("open")
        return (why.strip()[:OPEN_CHARS] if isinstance(why, str) else ""), out, dropped
    raise ValueError(f"无满足契约的点单 JSON（{last_err}）：{text[:120]!r}")


def _sum_usage(u1: dict, u2: dict) -> dict:
    return {"in": int(u1.get("in") or 0) + int(u2.get("in") or 0),
            "out": int(u1.get("out") or 0) + int(u2.get("out") or 0)}


def rerank_menu_llm(
    stage2_doc: dict,
    llm_fn,
    *,
    k: int = 5,
    variant: str = DEFAULT_PROMPT_VARIANT,
    table_order: str = DEFAULT_TABLE_ORDER,
    adapter: SystemAdapter | None = None,
    max_requests: int = MAX_REQUESTS,
) -> dict:
    """单案「模型看菜单点名补查后再排名」（表 = 第二层「只摆事实」表；终榜由模型给出；无门控）。"""
    adp = adapter or default_adapter()
    tbl = build_rerank_table(stage2_doc, order=table_order)
    menu = build_menu(stage2_doc, adp)                # 旧版产物在此报错，不调模型
    pool_services = list(stage2_doc["pool_services"])
    p1 = build_menu_prompt(tbl["text"], menu["text"], k=k, max_requests=max_requests)
    meta = {
        "variant": variant, "table_order": table_order, "table_view": TABLE_VIEW,
        "table_chars": tbl["chars"], "menu_chars": menu["chars"], "supplement_chars": 0,
        "requests": [], "rejected_requests": [], "request_trace": [],
    }
    try:
        raw1, u1_raw = llm_fn(p1)
    except Exception as ex:
        return {**meta, "status": S3_CALL_FAILED, "ranking": [], "usage": {}, "llm_calls": 1,
                "prompt_chars": len(p1), "error": f"step1:{repr(ex)[:180]}"}
    u1 = _usage(u1_raw)
    try:
        why, requests, dropped = parse_requests(raw1, pool_services, menu["candidates"], max_requests=max_requests)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**meta, "status": S3_PARSE_FAILED, "ranking": [], "usage": u1, "llm_calls": 1,
                "prompt_chars": len(p1), "error": f"step1_parse:{repr(ex)[:180]}", "raw_head": str(raw1)[:300]}
    meta.update(requests=requests, rejected_requests=dropped)
    if why:
        meta["open"] = why

    # 补查块：点到的每个候选渲染成一段事实，记法与尺子同第 6 列；段末给出现过的信号各一句说明
    by_svc = {c["service"]: c for c in stage2_doc["candidates"]}
    sections: list[str] = []
    blocks: list[dict] = []
    for req in requests:
        block = render_request_block(by_svc[req["service"]], adp)
        sections.append(request_section(req["service"], block))
        blocks.append(block)
        meta["request_trace"].append({**req, **block})
    legend = request_legend(blocks, adp)
    supplement = "\n".join(sections) + (f"\n{legend}" if legend else "")
    meta["supplement_chars"] = len(supplement)
    p2 = build_menu_final_prompt(tbl["text"], supplement, k=k, variant=variant)

    # 第 2 步：强制终判（不看第 1 步写下的文字，绝不继续循环）
    try:
        raw2, u2_raw = llm_fn(p2)
    except Exception as ex:
        return {**meta, "status": S3_CALL_FAILED, "ranking": [], "usage": u1, "llm_calls": 2,
                "prompt_chars": len(p1) + len(p2), "error": f"step2:{repr(ex)[:180]}"}
    try:
        ranking, reason = parse_ranking(raw2, pool_services, k=k)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**meta, "status": S3_PARSE_FAILED, "ranking": [], "usage": _sum_usage(u1, _usage(u2_raw)),
                "llm_calls": 2, "prompt_chars": len(p1) + len(p2),
                "error": f"step2_parse:{repr(ex)[:180]}", "raw_head": str(raw2)[:300]}
    out = {**meta, "status": S3_OK, "ranking": ranking, "usage": _sum_usage(u1, _usage(u2_raw)),
           "llm_calls": 2, "prompt_chars": len(p1) + len(p2)}
    if reason is not None:
        out["reason"] = reason
    return out
