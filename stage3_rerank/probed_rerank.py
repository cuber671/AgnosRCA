"""第三层「模型自主决定 + 最多 1 轮受控点单」重排器（delta_rca；GT 盲、零系统硬编码、无门控）。

执行上限严格锁定为 1~2 次 LLM 调用（绝无开放式多轮循环），由模型自行决定是否需要补查：
  1. 第 1 次 LLM 调用：阅读第二层「只摆事实」表后，允许直接输出 {"ranking": [...]}（1 次调用结束），
     或输出 {"probe": [...]}（最多 2 个池内探针，越界服务名直接拦截）。
  2. 若模型申请补查：确定性代码执行 1~2 个探针（原始库查数 + 纯压缩小抄 <=760 字符/条），
     将切片拼回原表下方，第 2 次 LLM 调用强制输出最终 Top-5 JSON 并结束。

补查只补表格里没有的事实：探针只有日志模板与调用边明细两种（指标事实已在表里，指标探针已删除，
批 delta-probe-no-metrics）；模型若点单已删工具，按「点单全部非法」处理，第 1 步契约不满足、如实报错。
"""
from __future__ import annotations

import json
from typing import Any

from delta_rca.policy import DEFAULT_GUARDRAILS
from delta_rca.stage1_nomination.semantic import normalize_name
from delta_rca.stage2_distill.table import TABLE_VIEW

from .probes import PROBE_TOOLS, PROBE_VIEW, ProbeContext, execute_probe
from .prompt import (
    DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, PROMPT_HEAD, build_rerank_table, evidence_rules, reply_tail,
)
from .rerank import (
    S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED, _usage, _validate_ranking_obj,
    extract_json_objects_reverse, parse_ranking,
)

MAX_PROBES_PER_CASE = DEFAULT_GUARDRAILS.max_probes


def _tool_lines() -> str:
    """两个探针在提示词里的说明（小抄视图：只陈述每类小抄里有什么，不含判读口径）。
    只提供第二层表格里没有的两类事实：日志模板、调用边明细（指标事实已在表里，不设指标探针）。"""
    return (
        '   - {"tool": "probe_new_logs", "args": {"service": "<s1>"}} '
        "-> Logs: per-template counts in the two windows (ERROR level first, then templates new in the fault "
        "window, then largest increase) with first-seen time and sampled/total coverage; template text is kept "
        "verbatim (it may contain non-English log messages).\n"
        '   - {"tool": "probe_edge_detail", "args": {"src": "<s1>", "dst": "<s2>"}} '
        "-> Traces: dual-window span counts, error counts/rates, first error time, latency percentiles and error "
        "breakdown on s1 -> s2, as observed on the caller side.\n\n"
    )


def build_probe_or_rank_prompt(table_text: str, k: int = 5) -> str:
    """第 1 步提示词（框架文本 EN；小抄里拼接的日志原文可含中文）：与一次过堂同一份判读原则（evidence_rules），
    其后只追加「可选补查」的机制说明与工具清单；由模型自主决定直接出 Top-k 还是点单 1~2 个探针。"""
    probe_rule = (
        "\nOptional targeted probing: if the candidate table already makes rank 1 clear, answer with your "
        "ranking directly. If the top contenders remain hard to tell apart, you have ONE optional probe round "
        f"(at most {MAX_PROBES_PER_CASE} probes, ONLY using exact service names from column 1 of the table) "
        "to inspect targeted raw evidence first.\n\n"
    )
    return (
        PROMPT_HEAD + "\n\n" + table_text + evidence_rules(k) + probe_rule + _tool_lines()
        + "Choose ONE strict JSON response (no extra prose):\n"
        f'- If rank 1 is already unambiguous from the table: {{"ranking": ["<s1>", ..., "<s{k}>"]}}\n'
        '- If probing 1-2 targeted slices will resolve the top contenders: '
        '{"probe": [{"tool": "...", "args": {...}}]}'
    )


def build_final_prompt_with_probes(
    table_text: str,
    probe_text: str,
    k: int = 5,
    variant: str = DEFAULT_PROMPT_VARIANT,
) -> str:
    """第 2 步终判提示词：原表 + 纯压缩探针切片 + 与一次过堂同一份判读原则 + 一句「怎么用切片」的机制说明。"""
    slice_rule = (
        "Probe slices: each slice is the same kind of dual-window fact (base->fault numbers, no labels) for "
        "one probed candidate or call edge. Read them with the same four rules. A candidate that was not "
        "probed is not weaker for that.\n"
    )
    return (
        PROMPT_HEAD + "\n\n" + table_text
        + "\n\n# Targeted probe evidence (dual-window slices: raw facts, no labels)\n" + probe_text
        + evidence_rules(k) + slice_rule + reply_tail(k, variant)
    )


def _normalize_probe_call(item: Any, pool_services: list[str]) -> dict[str, Any]:
    """严格校验单条探针点单，越界池外服务名或未知工具名即 ValueError。"""
    if not isinstance(item, dict):
        raise ValueError(f"探针项非 dict：{item!r}")
    tool = str(item.get("tool") or "").strip()
    if tool not in PROBE_TOOLS:
        raise ValueError(f"非法探针名：{tool!r}")
    args = item.get("args")
    if not isinstance(args, dict):
        raise ValueError(f"探针缺 args dict：{item!r}")

    if tool == "probe_new_logs":
        n = normalize_name(args.get("service"), pool_services)
        if n is None:
            raise ValueError(f"probe_new_logs 池外服务：{args.get('service')!r}")
        return {"tool": tool, "args": {"service": n}}

    # probe_edge_detail
    s1 = normalize_name(args.get("src"), pool_services)
    s2 = normalize_name(args.get("dst"), pool_services)
    if s1 is None or s2 is None or s1 == s2:
        raise ValueError(f"probe_edge_detail 非法边参数：{args!r}")
    return {"tool": tool, "args": {"src": s1, "dst": s2}}


def parse_step1_response(
    text: str,
    pool_services: list[str],
    k: int = 5,
    max_probes: int = MAX_PROBES_PER_CASE,
) -> tuple[str, Any]:
    """逆向多候选解析第 1 步回复：优先取最后一个满足契约的 ('probe', [...]) 或 ('ranking', ...)。"""
    objs = extract_json_objects_reverse(text)
    if not objs:
        raise ValueError(f"回复无合法 JSON 对象：{text[:120]!r}")

    last_err: Exception | None = None
    for obj in objs:
        raw_probes = obj.get("probe") or obj.get("need_probe")
        if isinstance(raw_probes, list) and raw_probes:
            cleaned: list[dict[str, Any]] = []
            for item in raw_probes:
                try:
                    norm = _normalize_probe_call(item, pool_services)
                except ValueError:
                    continue
                if norm not in cleaned:
                    cleaned.append(norm)
                if len(cleaned) >= max_probes:
                    break
            if cleaned:
                return "probe", cleaned
            last_err = ValueError(f"探针请求全部非法或越界：{raw_probes!r}")
            if not obj.get("ranking"):
                continue
        if isinstance(obj.get("ranking"), list) and obj.get("ranking"):
            try:
                return "ranking", _validate_ranking_obj(obj, pool_services, k)
            except ValueError as ex:
                last_err = ex
    raise ValueError(f"无满足契约的第 1 步 JSON（{last_err}）：{text[:120]!r}")


def _sum_usage(u1: dict, u2: dict) -> dict:
    return {
        "in": int(u1.get("in") or 0) + int(u2.get("in") or 0),
        "out": int(u1.get("out") or 0) + int(u2.get("out") or 0),
    }


def rerank_probed_llm(
    stage2_doc: dict,
    llm_fn,
    probe_ctx: ProbeContext,
    *,
    k: int = 5,
    variant: str = DEFAULT_PROMPT_VARIANT,
    table_order: str = DEFAULT_TABLE_ORDER,
) -> dict:
    """单案模型自主决定「直判 或 最多 1 轮受控点单（日志 / 调用边）」重排（表 = 第二层「只摆事实」表；无门控）。"""
    tbl = build_rerank_table(stage2_doc, order=table_order)
    p1 = build_probe_or_rank_prompt(tbl["text"], k=k)
    pool_services = list(stage2_doc["pool_services"])
    meta = {
        "variant": variant, "table_order": table_order, "table_view": TABLE_VIEW, "probe_view": PROBE_VIEW,
        "table_chars": tbl["chars"],
    }
    try:
        raw1, u1_raw = llm_fn(p1)
    except Exception as ex:
        return {**meta, "status": S3_CALL_FAILED, "ranking": [], "usage": {},
                "probed": False, "probe_calls": [], "llm_calls": 1,
                "prompt_chars": len(p1), "error": f"step1:{repr(ex)[:180]}"}
    u1 = _usage(u1_raw)

    try:
        action, payload = parse_step1_response(raw1, pool_services, k=k)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**meta, "status": S3_PARSE_FAILED, "ranking": [], "usage": u1,
                "probed": False, "probe_calls": [], "llm_calls": 1,
                "prompt_chars": len(p1), "error": f"step1_parse:{repr(ex)[:180]}",
                "raw_head": str(raw1)[:300]}

    # 模型认为表内证据已够判 → 直接收口（仅 1 次 LLM 调用）
    if action == "ranking":
        rk, rsn = payload
        out = {**meta, "status": S3_OK, "ranking": rk, "usage": u1,
               "probed": False, "probe_calls": [], "llm_calls": 1, "prompt_chars": len(p1)}
        if rsn is not None:
            out["reason"] = rsn
        return out

    # 执行 1~2 个确定性探针（纯压缩小抄：日志 / 调用边）
    probe_calls: list[dict[str, Any]] = payload
    probe_summaries: list[str] = []
    probe_trace: list[dict[str, Any]] = []
    for call in probe_calls:
        try:
            pres = execute_probe(probe_ctx, call["tool"], call["args"])
            summary = pres["summary"]
            probe_summaries.append(summary)
            probe_trace.append({**call, "chars": len(summary), "summary": summary})
        except Exception as ex:
            msg = f"[{call['tool']}] PROBE_ERROR: {repr(ex)[:120]}"
            probe_summaries.append(msg)
            probe_trace.append({**call, "chars": len(msg), "error": repr(ex)[:120]})

    probe_text = "\n\n".join(probe_summaries)
    p2 = build_final_prompt_with_probes(tbl["text"], probe_text, k=k, variant=variant)

    # 第 2 步：强制终判（绝不继续循环）
    try:
        raw2, u2_raw = llm_fn(p2)
    except Exception as ex:
        return {**meta, "status": S3_CALL_FAILED, "ranking": [], "usage": u1,
                "probed": True, "probe_calls": probe_trace, "llm_calls": 2,
                "prompt_chars": len(p1) + len(p2), "error": f"step2:{repr(ex)[:180]}"}
    u_tot = _sum_usage(u1, _usage(u2_raw))

    try:
        rk, rsn = parse_ranking(raw2, pool_services, k=k)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**meta, "status": S3_PARSE_FAILED, "ranking": [], "usage": u_tot,
                "probed": True, "probe_calls": probe_trace, "llm_calls": 2,
                "prompt_chars": len(p1) + len(p2), "error": f"step2_parse:{repr(ex)[:180]}",
                "raw_head": str(raw2)[:300]}

    out = {
        **meta, "status": S3_OK, "ranking": rk, "usage": u_tot,
        "probed": True, "probe_calls": probe_trace, "llm_calls": 2,
        "prompt_chars": len(p1) + len(p2), "probe_chars": len(probe_text),
    }
    if rsn is not None:
        out["reason"] = rsn
    return out
