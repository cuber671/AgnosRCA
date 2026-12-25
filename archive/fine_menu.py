"""第三层两步主线「粗选带点名 → 精排带补查」（fine_menu；delta_rca；GT 盲、零系统硬编码、无门控）。

两步主线（用户拍板）接上点名补查，至多 2 次 LLM 调用，一气呵成：
  1. 粗选：全表 + 四条选人规则（原 coarse 模式的规则；批 delta-coarse-nocut 起 coarse 改为只排序、不淘汰并删掉这四条，
     原文搬到本模块，一字未改——本模式历史跑批的提示词逐字节可复现）+ 补查菜单；回复三键——有序名单、每候选人一句
     入选事实、点名（requests）。点名只能点名单内的候选：名单顺序还没定下来，先把最可疑的选出来，再看谁的
     内部状态；一个不点也可以。
  2. 精排：名单内的精排表（行文逐字节同全表、按初步顺排列）+ 初步顺位与入选事实 + 点到的候选的补查块
     （与 menu_llm 同一渲染函数：同一记法、同一把尺子、同一套字符预算）+ 三条判读原则（与 fine 模式相同）。
     一条都没点时，第 2 步提示词与不带补查的精排提示词逐字节相同。

补查块的读法注写成对称的一句（menu_llm 实测的两种误读都封住）：点了但内部没变化的候选不因此更弱，
没被点到的候选也不因此更弱。终榜不看粗选写下的理由以外的第 1 步文字（理由本来就进精排提示词，是 fine 的既有设计）。
任一步调用 / 解析失败都如实入档（S3_CALL_FAILED / S3_PARSE_FAILED，error 前缀 step1:/step1_parse:/step2:/step2_parse:），
代码不替模型补榜。

AC@5 由粗选锁定：精排只能在名单内换顺序，补查不可能把真因挤出前 5（menu_llm 实测的挤位失败模式在结构上不存在）。
"""
from __future__ import annotations

import json
from typing import Any

from delta_rca.adapter import SystemAdapter, default_adapter
from delta_rca.policy import DEFAULT_GUARDRAILS
from delta_rca.stage1_nomination.semantic import normalize_name
from delta_rca.stage2_distill.table import TABLE_VIEW

from delta_rca.archive.coarse import REASON_CHARS
from delta_rca.stage3_rerank.contract import FINE_MENU_SCHEMA
from delta_rca.archive.fine import build_fine_prompt, build_fine_table, parse_fine
from delta_rca.stage3_rerank.menu_rerank import (
    MAX_REQUESTS, MENU_HEAD, SUPPLEMENT_HEAD, _brief, _sum_usage, build_menu,
    render_request_block, request_legend, request_section,
)
from delta_rca.stage3_rerank.prompt import DEFAULT_TABLE_ORDER, build_rerank_table
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED, _usage, extract_json_objects_reverse

FINE_MENU_MODE = "fine_menu"

# 本模式第 1 步的任务说明与四条选人规则：原 coarse 模式的文字，批 delta-coarse-nocut
# 起只在这里保留，供历史存档对照；主线粗选（只排序、不淘汰）不再使用。
COARSE_HEAD = (
    "You are choosing a shortlist of root-cause candidates for a microservice incident from a "
    "dual-window delta evidence table (fault window vs preceding baseline window). This is a "
    "high-recall first pass: a later step will rank the shortlisted candidates, so your job is to "
    "keep every plausible cause and to leave out only what the table gives no reason to suspect."
)
RULE_READ_EVERY_ROW = (
    "1. Read every row: rows are listed in the order candidates entered the pool, not by likelihood.\n"
)
RULE_KEEP_OWN_CHANGE = (
    "2. Keep a candidate when its own service changed, read relative to its own baseline scale, whatever the size: "
    "a health gauge that reached 0 ([reached 0]), signals that appeared from 0 ([from 0]), or the largest Nx scale "
    "figures. A candidate is not excluded just because other candidates show larger numbers.\n"
)
RULE_KEEP_CALL_CHAIN = (
    "3. Keep a candidate that sits on the calls of several others: when calls from other candidates into it failed "
    "or slowed (calls in), it belongs in the shortlist even if its own signals moved little; the same holds for a "
    "candidate whose calls out changed. When a call between two candidates changed, both are worth keeping.\n"
)
RULE_ONSET_IS_NOT_CHANGE = (
    "4. Alert onset and alert count (column 4) describe alerts, not the size of a change: do not choose by onset "
    "alone, and do not drop a candidate because it was silent or alerted later.\n"
)

# 补查块的读法注：对称的一句，两种误读都封住（menu_llm 实测：模型把「看了内部没变化」当成不利于该候选的证据）；
# 再加一句「块内比大小不是升降理由」（fine_menu 21 案验尸教训：受害者的等待类数字天然比真凶大）
FINE_MENU_NOTE = (
    "Requested facts: each block gives one shortlisted candidate's numbers for the categories it reports, on the "
    "same scale as column 6 (Nx scale). Read them with the same three rules. A candidate whose requested facts "
    "show no inside change is not weaker for having been requested, and a candidate with no requested facts is "
    "not weaker for that. Compare candidates by the direction of changed calls and by event facts, never by "
    "which block shows the largest number."
)


def build_coarse_menu_prompt(table_text: str, menu_text: str, *, k: int, max_requests: int = MAX_REQUESTS) -> str:
    """第 1 步提示词 = 粗选任务说明（与 coarse 模式相同）+ 全表 + 四条选人规则 + 点名机制说明 + 菜单 + 回复格式。

    回复格式：三键一次给出——先出名单（名单不受已生成文本的影响）、每个入选候选一句入选事实、再点名。"""
    if max_requests < 1:
        raise ValueError(f"max_requests 至少为 1：{max_requests!r}")
    ask = (
        "\nAfter your shortlist, decide which listed candidates you still cannot order confidently. The categories "
        "below show what is happening inside a candidate's own process and are not in the table. Request the "
        "shortlisted candidates whose inside state you need before the final ranking, and request all of them "
        "rather than only one or two; request nothing if the preliminary order already looks settled. You may "
        f"request at most {max_requests} candidates.\n\n"
    )
    reply = (
        "Reply with strict JSON only (plain text inside strings; no line breaks and no quotation marks inside strings):\n"
        f'{{"shortlist": ["<service1>", ..., "<service{k}>"],\n'
        ' "reasons": {"<service1>": "<one or two short sentences naming the facts in its row that make it worth '
        'a closer look>", ...},\n'
        ' "requests": [{"service": "<candidate>"}, ...]}\n'
        f"Rules for the JSON: shortlist lists the {k} most suspicious candidates, most suspicious first, using only "
        "service names from the first column of the table, each once, with a reason for every listed candidate; "
        f"requests name shortlisted candidates only, at most {max_requests}; requests may be an empty list."
    )
    return (
        COARSE_HEAD + "\n\n" + table_text + "\n\n"
        + f"Select the {k} most suspicious candidates, most suspicious first, following four selection rules:\n"
        + RULE_READ_EVERY_ROW + RULE_KEEP_OWN_CHANGE + RULE_KEEP_CALL_CHAIN + RULE_ONSET_IS_NOT_CHANGE
        + "Do not argue candidates out here and do not write rebuttals: deciding cause versus downstream effect "
        "is the later step's job.\n"
        + ask + MENU_HEAD + menu_text + "\n\n" + reply
    )


def parse_coarse_menu(
    text: str, pool_services: list[str], requestable: list[str], *, k: int, max_requests: int = MAX_REQUESTS,
) -> tuple[list[str], dict[str, str], list[dict], list[dict]]:
    """逆向多候选解析 {"shortlist": [...], "reasons": {...}?, "requests": [...]}：优先取最后一个名单合法的 JSON。

    名单与理由的契约同 coarse（池内、去重、截到 k；理由只收名单内非空文本）；requests 是硬性键：
    服务须在名单内（名单外丢弃留痕 reason=shortlist）、且在可补查名单内（reason=unreported），
    重复与超上限丢弃留痕。返回 (shortlist, reasons, requests, dropped)。"""
    objs = extract_json_objects_reverse(text)
    if not objs:
        raise ValueError(f"回复里没有合法 JSON 对象：{text[:120]!r}")
    have = set(requestable)
    last_err: Exception | None = None
    for obj in objs:
        raw = obj.get("shortlist")
        if not isinstance(raw, list) or not raw:
            last_err = ValueError("缺 shortlist 列表")
            continue
        shortlist: list[str] = []
        try:
            for item in raw:
                n = normalize_name(item, pool_services)
                if n is None:
                    raise ValueError(f"候选池外服务：{item!r}（合法池：{pool_services}）")
                if n not in shortlist:
                    shortlist.append(n)
        except ValueError as ex:
            last_err = ex
            continue
        shortlist = shortlist[:k]
        req_raw = obj.get("requests")
        if not isinstance(req_raw, list):
            last_err = ValueError(f"requests 不是列表：{req_raw!r}")
            continue
        chosen = set(shortlist)
        out: list[dict] = []
        dropped: list[dict] = []
        seen: set[str] = set()
        for item in req_raw:
            if not isinstance(item, dict):
                dropped.append({"item": _brief(item), "reason": "shape"})
                continue
            svc = normalize_name(item.get("service"), pool_services)
            if svc is None:
                dropped.append({"item": _brief(item), "reason": "pool"})
                continue
            if svc not in chosen:
                dropped.append({"item": _brief(item), "reason": "shortlist"})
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
        reasons: dict[str, str] = {}
        reasons_raw = obj.get("reasons")
        for name, val in (reasons_raw.items() if isinstance(reasons_raw, dict) else ()):
            n = normalize_name(name, pool_services)
            if n in chosen and isinstance(val, str) and val.strip():
                reasons[n] = val.strip()[:REASON_CHARS]
        return shortlist, reasons, out, dropped
    raise ValueError(f"无满足契约的粗选点名 JSON（{last_err}）：{text[:120]!r}")


def supplement_blob(sections: list[str], blocks: list[dict], adapter: SystemAdapter) -> str:
    """补查段全文（插在精排提示词顺位段与判读原则之间）：段首说明 + 各候选的补查块 + 信号说明 + 对称读法注。"""
    legend = request_legend(blocks, adapter)
    return (SUPPLEMENT_HEAD + "\n".join(sections)
            + (f"\n{legend}" if legend else "") + "\n" + FINE_MENU_NOTE)


def rerank_fine_menu_llm(
    stage2_doc: dict,
    llm_fn,
    *,
    k: int = DEFAULT_GUARDRAILS.top_k,
    table_order: str = DEFAULT_TABLE_ORDER,
    adapter: SystemAdapter | None = None,
    max_requests: int = MAX_REQUESTS,
) -> dict:
    """单案两步主线：粗选（带点名）→ 精排（带补查块）。终榜由模型给出，代码只做名单 / 排列校验与收纳。"""
    adp = adapter or default_adapter()
    tbl = build_rerank_table(stage2_doc, order=table_order)
    menu = build_menu(stage2_doc, adp)                # 旧版产物在此报错，不调模型（_require_on_demand）
    pool_services = list(stage2_doc["pool_services"])
    p1 = build_coarse_menu_prompt(tbl["text"], menu["text"], k=k, max_requests=max_requests)
    meta: dict[str, Any] = {
        "table_order": table_order, "table_view": TABLE_VIEW,
        "table_chars": tbl["chars"], "fine_table_chars": 0,
        "menu_chars": menu["chars"], "supplement_chars": 0,
        "shortlist": [], "reasons": {}, "requests": [], "rejected_requests": [], "request_trace": [],
    }
    try:
        raw1, u1_raw = llm_fn(p1)
    except Exception as ex:
        return {**meta, "status": S3_CALL_FAILED, "ranking": [], "usage": {}, "llm_calls": 1,
                "prompt_chars": len(p1), "error": f"step1:{repr(ex)[:180]}"}
    u1 = _usage(u1_raw)
    try:
        shortlist, reasons, requests, dropped = parse_coarse_menu(
            raw1, pool_services, menu["candidates"], k=k, max_requests=max_requests)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**meta, "status": S3_PARSE_FAILED, "ranking": [], "usage": u1, "llm_calls": 1,
                "prompt_chars": len(p1), "error": f"step1_parse:{repr(ex)[:180]}", "raw_head": str(raw1)[:300]}
    meta.update(shortlist=shortlist, reasons=reasons, requests=requests, rejected_requests=dropped)

    fine_tbl = build_fine_table(stage2_doc, shortlist)     # 名单含池外服务 / 名单内无行：在此报错，不调模型
    meta["fine_table_chars"] = fine_tbl["chars"]
    by_svc = {c["service"]: c for c in stage2_doc["candidates"]}
    sections: list[str] = []
    blocks: list[dict] = []
    for req in requests:
        block = render_request_block(by_svc[req["service"]], adp)
        sections.append(request_section(req["service"], block))
        blocks.append(block)
        meta["request_trace"].append({**req, **block})
    supplement = supplement_blob(sections, blocks, adp) if sections else ""
    meta["supplement_chars"] = len(supplement)
    p2 = build_fine_prompt(fine_tbl["text"], shortlist, reasons, supplement_text=supplement)

    # 第 2 步：精排（榜必须是名单的完整排列，绝不兜底补位）
    try:
        raw2, u2_raw = llm_fn(p2)
    except Exception as ex:
        return {**meta, "status": S3_CALL_FAILED, "ranking": [], "usage": u1, "llm_calls": 2,
                "prompt_chars": len(p1) + len(p2), "error": f"step2:{repr(ex)[:180]}"}
    try:
        ranking, changes = parse_fine(raw2, shortlist)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**meta, "status": S3_PARSE_FAILED, "ranking": [], "usage": _sum_usage(u1, _usage(u2_raw)),
                "llm_calls": 2, "prompt_chars": len(p1) + len(p2),
                "error": f"step2_parse:{repr(ex)[:180]}", "raw_head": str(raw2)[:300]}
    out = {**meta, "status": S3_OK, "ranking": ranking, "usage": _sum_usage(u1, _usage(u2_raw)),
           "llm_calls": 2, "prompt_chars": len(p1) + len(p2)}
    if changes:
        out["changes"] = changes
    return out


def fine_menu_doc(stage2_doc: dict, res: dict, *, model: str = "", k: int) -> dict:
    """把单案结果整成产物文档（schema = delta_rca.stage3.fine_menu@v1）。"""
    doc: dict[str, Any] = {
        "schema": FINE_MENU_SCHEMA, "session_id": stage2_doc["session_id"],
        "mode": FINE_MENU_MODE, "model": model, "k": k,
        "table_order": res["table_order"], "table_view": TABLE_VIEW,
        "pool_services": list(stage2_doc["pool_services"]),
        "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
        "shortlist": res["shortlist"], "requests": res["requests"], "ranking": res["ranking"],
        "status": res["status"], "usage": res["usage"],
        "prompt_chars": res["prompt_chars"], "table_chars": res["table_chars"],
        "fine_table_chars": res["fine_table_chars"], "menu_chars": res["menu_chars"],
        "supplement_chars": res["supplement_chars"], "request_trace": res["request_trace"],
        "rejected_requests": res["rejected_requests"], "llm_calls": res["llm_calls"],
    }
    for opt in ("reasons", "changes", "error", "raw_head"):
        if opt in res:
            doc[opt] = res[opt]
    return doc
