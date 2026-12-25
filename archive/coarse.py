"""第三层初排（coarse；delta_rca；GT 盲、零系统硬编码、零门槛；只排序、不淘汰）。

第三层第一步。它读第二层的全表，给表里的每一个候选一个初步顺位和一句事实——不淘汰任何一行。谁是真因、谁是被带出来的
下游，以及名次的纠偏，都是下一步（精排）的活；交卷时再取前 k。

为什么只排序、不淘汰（2026-12-06 用户拍板，批 delta-coarse-nocut）：上一版粗选把 8~11 行砍到 5 行，四条选人规则是对着
早版粗选定的。零 LLM 核对：表里 1,448 行全部同时带自身变化与变化的调用，「有变化就保留」排除不了任何人，
砍到 5 行只能靠模型比「谁更可疑」；那四条规则在写它们时看过的案上多留下 3 个真因，在没看过的 77 案上多留下 0 个、还漏掉
2 个（总数仍是 127）。淘汰这一刀没有任何先验依据，所以不再切。

提示词 = 任务说明 + 全表 + 判读原则前两条（与一次过堂、精排字节级相同的那两条）+ 回复格式。粗选自己不带任何一条选人规则；
新增文字只有任务说明、一句输出要求与回复格式，按指纹冻结（tests/test_stage3_coarse.py）。

模型给出的顺位里缺了谁、写了表外的名字、把谁写了两遍，代码只做一件事：把缺的按表内行序补在末尾——「没有谁被淘汰」是代码
保证的事实，不靠模型自觉；写了什么、补了什么全部入档（appended / repair）。代码不比大小、不调门槛、不下判决。

产物契约 delta_rca.stage3.shortlist@v2：status=OK 时 shortlist 必须是表内全部候选的完整排列（不漏、不重、不编造），
appended 是代码补在末尾的那几个；失败态名单与补位为空。精排类模式读存档前先验契约（require_preorder）：旧版 v1 存档
（砍到 k 行的粗选）一律拒绝。评测口径（eval/coarse_eval.py）：名单覆盖、初步顺位前 1 / 前 3 / 前 k 覆盖、真因位次。
"""
from __future__ import annotations

import json

from delta_rca.policy import DEFAULT_GUARDRAILS
from delta_rca.stage1_nomination.semantic import normalize_name
from delta_rca.stage2_distill.table import TABLE_VIEW

from delta_rca.stage3_rerank.contract import SHORTLIST_SCHEMA
from delta_rca.archive.legacy_rules import RULE_CHANGE_VS_BACKGROUND, RULE_PROPAGATION_DIRECTION
from delta_rca.stage3_rerank.prompt import (
    DEFAULT_TABLE_ORDER, build_rerank_table, order_candidates_for_view,
)
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED, _usage, extract_json_objects_reverse

REASON_CHARS = 300            # 每条事实的入档上限（工程预算，字符）
UNKNOWN_CHARS = 80            # 模型写出的表外名字的入档上限（工程预算，字符）

COARSE_HEAD = (
    "You are giving a first, preliminary order to the root-cause candidates of a microservice incident from a "
    "dual-window delta evidence table (fault window vs preceding baseline window). A later step will read the "
    "same table and correct your order, so nothing is decided here: order every candidate of the table, most "
    "likely root cause first, and leave none out."
)


def build_coarse_prompt(table_text: str, n: int) -> str:
    """初排提示词 = 任务说明 + 第二层「只摆事实」表（全表原样）+ 判读原则前两条（共用原文，字节级相同）+ 回复格式。

    n = 表内候选数。回复：顺位在前（表内全部候选），每个候选一句事实在后——榜先出，不受已生成文本的影响。"""
    if n < 1:
        raise ValueError(f"表内候选数为 {n}，没有可排序的行")
    seats = ", ".join(f'"<service{i}>"' for i in range(1, n + 1))
    return (
        COARSE_HEAD + "\n\n" + table_text
        + f"\n\nOrder all {n} candidates of the table, most likely root cause first, following two evidence rules:\n"
        + RULE_CHANGE_VS_BACKGROUND + RULE_PROPAGATION_DIRECTION
        + "Reply with strict JSON only, no extra prose: the order first, then one short reason per candidate.\n"
        + f'{{"order": [{seats}],\n'
        + ' "reasons": {"<service1>": "<one or two short sentences naming the facts in its row that make it worth '
          'a closer look>", ...}}\n'
        + "Rules for the JSON: order lists every service in the first column of the table exactly once, most likely "
          "root cause first; give a reason for every candidate."
    )


def parse_order(text: str, table_services: list[str]) -> tuple[list[str], dict[str, str], dict]:
    """逆向多候选解析 {"order": [...], "reasons": {...}?}：优先取最后一个 order 里至少有一个表内候选的 JSON。

    名称规范化；表外的名字与重复的名字不进顺位、逐个留痕（repair：unknown 原样截断入档 / duplicates 计数）；
    事实只收顺位内服务的非空文本（逐条截断）。order 列表缺失、为空或全是表外名字都按不满足契约报 ValueError。"""
    objs = extract_json_objects_reverse(text)
    if not objs:
        raise ValueError(f"回复里没有合法 JSON 对象：{text[:120]!r}")
    last_err: Exception | None = None
    for obj in objs:
        raw = obj.get("order")
        if not isinstance(raw, list) or not raw:
            last_err = ValueError("缺 order 列表")
            continue
        out: list[str] = []
        unknown: list[str] = []
        dup = 0
        for item in raw:
            n = normalize_name(item, table_services)
            if n is None:
                unknown.append(str(item)[:UNKNOWN_CHARS])
            elif n in out:
                dup += 1
            else:
                out.append(n)
        if not out:
            last_err = ValueError(f"order 里没有表内候选：{raw[:5]!r}")
            continue
        reasons: dict[str, str] = {}
        reasons_raw = obj.get("reasons")
        for name, val in (reasons_raw.items() if isinstance(reasons_raw, dict) else ()):
            n = normalize_name(name, table_services)
            if n in out and isinstance(val, str) and val.strip():
                reasons[n] = val.strip()[:REASON_CHARS]
        return out, reasons, {"unknown": unknown, "duplicates": dup}
    raise ValueError(f"无满足契约的 order JSON（{last_err}）：{text[:120]!r}")


def complete_order(table_services: list[str], order: list[str]) -> list[str]:
    """模型漏排的候选，按表内行序补在顺位末尾（「不淘汰」由代码保证）；返回补上的那几个。"""
    seen = set(order)
    return [s for s in table_services if s not in seen]


def require_preorder(coarse_doc: dict) -> None:
    """精排类模式读粗选存档前的 fail-fast：只认 shortlist@v2（只排序、不淘汰），且名单必须是表内全部候选的完整排列。
    旧版 v1 存档（砍到 k 行）直接拒绝——免得新旧两种粗选混着跑而不自知。粗选失败的案子没有名单可排，照放行
    （精排记 S3_NO_SHORTLIST，不调模型）。"""
    if coarse_doc.get("schema") != SHORTLIST_SCHEMA:
        raise ValueError(
            f"粗选存档不是现行契约 {SHORTLIST_SCHEMA}（读到 {coarse_doc.get('schema')!r}）：旧版粗选把表砍到 k 行，"
            "现行精排只读「只排序、不淘汰」的存档，请先用现行粗选重新生成")
    if coarse_doc.get("status") == S3_OK:
        rows, sl = coarse_doc.get("table_services"), coarse_doc.get("shortlist")
        if (not isinstance(rows, list) or not isinstance(sl, list) or len(set(sl)) != len(sl)
                or sorted(sl) != sorted(rows)):
            raise ValueError("粗选存档的名单不是表内全部候选的完整排列（现行粗选不淘汰任何一行）")


def select_coarse_llm(
    stage2_doc: dict,
    llm_fn,
    *,
    k: int = DEFAULT_GUARDRAILS.top_k,
    table_order: str = DEFAULT_TABLE_ORDER,
) -> dict:
    """单案 LLM 初排：读全表，给表内每个候选一个初步顺位（顺位由模型给出，漏排的由代码补在末尾）。
    k 只入档（交卷时取前 k 名），不参与选人。"""
    tbl = build_rerank_table(stage2_doc, order=table_order)
    table_services = [c["service"] for c in order_candidates_for_view(stage2_doc["candidates"], table_order)]
    base: dict = {
        "k": k, "table_order": table_order, "table_view": TABLE_VIEW, "table_services": table_services,
        "shortlist": [], "reasons": {}, "appended": [], "repair": {"unknown": [], "duplicates": 0},
        "prompt_chars": 0, "table_chars": tbl["chars"], "usage": {},
    }
    prompt = build_coarse_prompt(tbl["text"], len(table_services))      # 表里没有候选行：在此报错，不调模型
    base["prompt_chars"] = len(prompt)
    try:
        raw, usage = llm_fn(prompt)
    except Exception as ex:
        return {**base, "status": S3_CALL_FAILED, "error": repr(ex)[:200]}
    try:
        order, reasons, repair = parse_order(raw, table_services)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**base, "status": S3_PARSE_FAILED, "usage": _usage(usage),
                "error": repr(ex)[:200], "raw_head": str(raw)[:300]}
    appended = complete_order(table_services, order)
    return {**base, "status": S3_OK, "shortlist": order + appended, "appended": appended, "reasons": reasons,
            "repair": repair, "usage": _usage(usage)}


def shortlist_doc(stage2_doc: dict, res: dict, *, model: str = "", k: int) -> dict:
    """把单案初排结果整成产物文档（schema = delta_rca.stage3.shortlist@v2）。"""
    doc = {
        "schema": SHORTLIST_SCHEMA, "session_id": stage2_doc["session_id"],
        "mode": "coarse", "model": model, "k": k,
        "table_order": res["table_order"], "table_view": res["table_view"],
        "pool_services": list(stage2_doc["pool_services"]),
        "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
        "table_services": list(res["table_services"]), "shortlist": list(res["shortlist"]),
        "appended": list(res["appended"]), "reasons": res["reasons"], "repair": res["repair"],
        "status": res["status"], "usage": res["usage"],
        "prompt_chars": res["prompt_chars"], "table_chars": res["table_chars"],
        "llm_calls": 1,
    }
    for opt in ("error", "raw_head"):
        if opt in res:
            doc[opt] = res[opt]
    return doc
