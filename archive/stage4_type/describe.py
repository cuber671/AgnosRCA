"""第四层 LLM 调用器（delta_rca；GT 盲、fail-visible；LLM 客户端注入 llm_fn(prompt) -> (text, usage)，不绑端点）。

解析复用第三层的逆向多候选扫描（从文本末尾向前取合法 JSON 对象，免疫前文夹带的花括号片段）：
取最后一个带合法 faults 列表的对象。faults 须覆盖每个所问服务、不重复（服务名轻度变体用第三层同一套
normalize_name 归一；条目书写顺序不限，按所问顺序归位）；缺项 = S4_PARSE_FAILED，代码不补缺的名次。
说法里的 undetermined（大小写、首尾空白与句号不计）归一成 UNDETERMINED，其余原样保留（首尾空白去掉、
超长截到入档上限）；代码不替模型改写、不替它归类。
载体检查（EN 载体）：说法里的字母只许是 ASCII 拉丁字母或带变音的拉丁字母，标点、数字、符号不限；
任何一名说法出现别的文字（中文、西里尔、希腊等）= 整案 S4_NON_ENGLISH，如实记违规、计错，代码不替它翻译。
"""
from __future__ import annotations

import json
import re

from delta_rca.stage1_nomination.semantic import normalize_name
from delta_rca.stage3_rerank.prompt import DEFAULT_TABLE_ORDER, build_rerank_table
from delta_rca.stage3_rerank.rerank import extract_json_objects_reverse
from delta_rca.stage2_distill.table import TABLE_VIEW

from .contract import S4_CALL_FAILED, S4_NON_ENGLISH, S4_OK, S4_PARSE_FAILED
from .prompt import UNDETERMINED, build_type_prompt

FAULT_CHARS = 200              # 入档说法字符上限（工程预算；裁判只读这句话）
BASIS_CHARS = 500              # 入档依据字符上限（工程预算；只收纳不解读）
RAW_HEAD_CHARS = 300

# 载体检查放行的非 ASCII 字母：性别符 / 微符 / 序数符 / 带变音的拉丁字母
_LATIN_EXTRA = re.compile(r"[\u00aa\u00b5\u00ba\u00c0-\u024f]")


class NonEnglishFault(ValueError):
    """模型的说法不是英文（EN 载体违规）。"""


def is_english_text(text: str) -> bool:
    """说法里的字母是否都是拉丁字母（ASCII 或带变音）；标点、数字、符号不限。"""
    return all(ch.isascii() or _LATIN_EXTRA.match(ch) or not ch.isalpha() for ch in text)


def normalize_fault(fault: str) -> str:
    """undetermined 归一（不算失败）；其余去首尾空白并截到入档上限。"""
    text = fault.strip()
    if text.rstrip(".").strip().lower() == UNDETERMINED:
        return UNDETERMINED
    return text[:FAULT_CHARS]


def parse_faults(text: str, services: list[str]) -> list[dict]:
    """逆向取最后一个带合法 faults 列表的 JSON 对象，返回按所问顺序归位的说法列表 [{service, fault, basis?}]。"""
    last_err = "回复里没有合法 JSON 对象"
    for obj in extract_json_objects_reverse(text):
        raw_items = obj.get("faults")
        if not isinstance(raw_items, list):
            last_err = "缺 faults 列表"
            continue
        items: list[dict] = []
        seen: set[str] = set()
        for x in raw_items:
            if not isinstance(x, dict) or not isinstance(x.get("service"), str) or not isinstance(x.get("fault"), str):
                last_err = f"faults 条目非法：{x!r}"
                break
            svc = normalize_name(x["service"], services)
            if svc is None or svc in seen:
                last_err = f"faults 条目的服务不在所问名单内或重复：{x['service']!r}"
                break
            fault = normalize_fault(x["fault"])
            if not fault:
                last_err = f"{svc} 的 fault 为空"
                break
            if not is_english_text(fault):
                raise NonEnglishFault(f"{svc} 的说法不是英文（EN 载体违规）：{fault[:80]!r}")
            seen.add(svc)
            basis = x.get("basis")
            basis = str(basis).strip()[:BASIS_CHARS] if basis is not None else ""
            items.append({"service": svc, "fault": fault, **({"basis": basis} if basis else {})})
        else:
            if seen != set(services):
                last_err = f"faults 没有覆盖每个所问服务：缺 {sorted(set(services) - seen)}"
                continue
            order = {s: i for i, s in enumerate(services)}
            return sorted(items, key=lambda it: order[it["service"]])
    raise ValueError(f"无满足契约的 faults JSON（{last_err}）：{text[:120]!r}")


def _usage(u: dict | None) -> dict:
    u = u or {}
    return {"in": int(u.get("input_tokens") or 0), "out": int(u.get("output_tokens") or 0)}


def build_type_call(stage2_doc: dict, services: list[str], *, table_order: str = DEFAULT_TABLE_ORDER) -> dict:
    """拼第四层提示词（表 = 第二层「只摆事实」表，第三层同一渲染）。被问的服务都必须是第二层候选池内的服务。"""
    pool = list(stage2_doc["pool_services"])
    bad = [s for s in services if s not in pool]
    if bad:
        raise ValueError(f"被问的服务不在第二层候选池内：{bad!r}（合法池：{pool}）")
    tbl = build_rerank_table(stage2_doc, order=table_order)
    prompt = build_type_prompt(tbl["text"], services)
    return {"prompt": prompt, "prompt_chars": len(prompt), "table_chars": tbl["chars"]}


def describe_faults(
    stage2_doc: dict,
    services: list[str],
    llm_fn,
    *,
    table_order: str = DEFAULT_TABLE_ORDER,
) -> dict:
    """单案：让模型用自己的话逐名说出所问服务的故障（1 次调用）。"""
    call = build_type_call(stage2_doc, services, table_order=table_order)
    base = {"table_order": table_order, "table_view": TABLE_VIEW,
            "prompt_chars": call["prompt_chars"], "table_chars": call["table_chars"]}
    try:
        raw, usage = llm_fn(call["prompt"])
    except Exception as ex:
        return {**base, "status": S4_CALL_FAILED, "items": [], "usage": {}, "error": repr(ex)[:200]}
    try:
        items = parse_faults(raw, services)
    except NonEnglishFault as ex:
        return {**base, "status": S4_NON_ENGLISH, "items": [], "usage": _usage(usage),
                "error": repr(ex)[:200], "raw_head": str(raw)[:RAW_HEAD_CHARS]}
    except (ValueError, json.JSONDecodeError) as ex:
        return {**base, "status": S4_PARSE_FAILED, "items": [], "usage": _usage(usage),
                "error": repr(ex)[:200], "raw_head": str(raw)[:RAW_HEAD_CHARS]}
    return {**base, "status": S4_OK, "items": items, "usage": _usage(usage)}
