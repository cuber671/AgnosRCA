"""第三层精排（fine；delta_rca；GT 盲、零系统硬编码、零门槛；纠偏而非重洗）。

吃初排落盘的名单产物（delta_rca.stage3.shortlist@v2：表内全部候选的初步顺位——粗选只排序、不淘汰），给名单里的候选定最终
名次——不换人、不补人，名单外的候选不进提示词。粗选只给粗略的先后；谁是真因、谁是顺着调用链被带出来的下游，在这里定。

输入三样：粗选的有序名单（初步顺位）、粗选给每个入选服务写的一句事实、这几行在第二层「只摆事实」表里的原文行
（逐字节同全表，按初步顺排列）。提示词 = 任务说明 + 精排表 + 初步顺位与入选事实 + 判读原则 + 回复格式：
  - 判读原则前两条与一次过堂字节级相同（自身直接变化优先于下游症状、调用传播方向），只教读法，不下判决；
  - 第三条是精排的立场（用户拍板）：纠偏而非重洗——粗选顺位已经基于全表，行里没有破绽（落在别的入选候选的下游、
    自身变化不如下面那位直接）就保留原位；初步名次靠后本身不是压住它的理由；
    批 delta-coarse-nocut 订正：主线纯精排的第三条用首版原文——批 delta-fine-menu-v2 对着 21 个错案加的「直接性」一句
    （DIRECTNESS_NOTE）不带进来，那句只留在两步主线（fine_menu）；三个精排变体的三条原则因此逐字节相同；
  - 不强迫给每个候选写反对理由（M3 实测：强迫写会把真因自己说服掉，一次过堂 105 → 83）；
  - 回复先出榜、后写改动说明：榜不受已生成文本的影响，说明只写「动了哪些位置、依据行里哪些数字」，入档供复盘。

产物契约 delta_rca.stage3.fine@v1：status=OK 时终榜必须是名单的完整排列（无缺漏 / 无重复 / 无编造），
否则按解析失败如实入档，代码不照初步顺位兜底补位；粗选失败的案子没有名单可排，不调模型，记 S3_NO_SHORTLIST。
评测口径（eval/fine_eval.py）：AC@1 / AC@3 / AC@5 / MRR@5，另给「真因进了名单」的条件分母，以及逐案配对
（升到第 1 = 挽回、掉出第 1 = 误杀、进出前三、原样不动）。
"""
from __future__ import annotations

import json
from typing import Any

from delta_rca.stage1_nomination.semantic import normalize_name
from delta_rca.stage2_distill.table import TABLE_HEADER, TABLE_LEGEND, TABLE_VIEW, _clock

from delta_rca.archive.coarse import require_preorder
from delta_rca.stage3_rerank.contract import FINE_SCHEMA, S3_NO_SHORTLIST
from delta_rca.archive.legacy_rules import RULE_CHANGE_VS_BACKGROUND, RULE_PROPAGATION_DIRECTION
from delta_rca.stage3_rerank.prompt import build_rerank_table
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED, _usage, extract_json_objects_reverse

CHANGES_CHARS = 1200           # 改动说明的入档上限（工程预算，字符；实测模型写 4~6 句、约 650 字符）

# 模型写的粗选理由常带排版符号（实测 142 案里 7 案：→ – ’）；进提示词前换成 ASCII 写法，换不掉的非 ASCII 字符去掉
_ASCII_MAP = str.maketrans({
    "→": "->", "←": "<-", "–": "-", "—": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "×": "x", "≥": ">=", "≤": "<=",
})


def _ascii(text: str) -> str:
    return "".join(ch if ord(ch) < 128 else "" for ch in text.translate(_ASCII_MAP))


def full_permutation(raw: Any, shortlist: list[str]) -> list[str]:
    """把模型给的榜规范化成名单的完整排列：名称规范化；名单外、重复、缺一个都按不满足契约报 ValueError
    （不截断、不补位）。精排类模式（fine / hypo_fine / gap_fine）共用。"""
    if not shortlist:
        raise ValueError("名单为空，无可排列的候选")
    if not isinstance(raw, list) or not raw:
        raise ValueError("缺 ranking 列表")
    out: list[str] = []
    for item in raw:
        n = normalize_name(item, shortlist)
        if n is None:
            raise ValueError(f"名单外服务：{item!r}（合法名单：{shortlist}）")
        if n in out:
            raise ValueError(f"ranking 含重复服务：{item!r}")
        out.append(n)
    if len(out) != len(shortlist):
        raise ValueError(f"终榜不是名单的完整排列：缺 {sorted(set(shortlist) - set(out))}")
    return out

FINE_HEAD = (
    "You are deciding the final order of the shortlisted root-cause candidates for a microservice incident. "
    "A first pass read the full dual-window delta evidence table (fault window vs preceding baseline window), "
    "kept every plausible cause and gave them a preliminary order. Your job is to correct that order where the "
    "rows show it is wrong, not to reshuffle it."
)


def build_fine_table(stage2_doc: dict, shortlist: list[str]) -> dict:
    """精排表 = 窗口说明 + 表头 + 图例 + 名单内候选的行；行文取自全表渲染结果（逐字节相同，含第 9 列小注），
    按初步顺排列。名单外的行不进。"""
    if not shortlist:
        raise ValueError("名单为空，无可展示的候选行")
    if len(set(shortlist)) != len(shortlist):
        raise ValueError(f"名单含重复服务：{shortlist!r}")
    bad = [s for s in shortlist if s not in set(stage2_doc["pool_services"])]
    if bad:
        raise ValueError(f"名单含候选池外服务：{bad!r}（合法池：{stage2_doc['pool_services']}）")
    rows = {
        line.split(" | ", 1)[0]: line
        for line in build_rerank_table(stage2_doc)["text"].splitlines()
        if not line.startswith(("#", "Fault window"))
    }
    missing = [s for s in shortlist if s not in rows]
    if missing:
        raise ValueError(f"名单内服务在全表里没有行：{missing!r}")
    w, bw = stage2_doc["window"], stage2_doc["baseline_window"]
    out = [
        f"Fault window {_clock(w['start'])}..{_clock(w['end'])} UTC "
        f"(baseline {_clock(bw['start'])}..{_clock(bw['end'])}). "
        f"Shortlisted candidates: {len(shortlist)} of {stage2_doc['k']} in the full table, listed in the "
        "preliminary order of the first pass.",
        TABLE_HEADER,
        TABLE_LEGEND,
        *(rows[s] for s in shortlist),
    ]
    text = "\n".join(out)
    return {"text": text, "chars": len(text), "est_tokens": max(1, round(len(text) / 4))}


# 批 delta-fine-menu-v2 加的一句：直接性由调用方向与事件事实决定，
# 不由连续量的幅度决定。单独成常量：只有两步主线（fine_menu）第 2 步带着它——那是它实测时的原文；主线纯精排自批
# delta-coarse-nocut 起与因果假设精排、先出榜后补缺口一样，用不带它的首版原文（correction_rule(k, directness=False)）：
# 存档 94 那次本来就没有这句（142 案提示词字符数与「不带这句」的渲染逐案相同），去掉它才让「名单变长」成为相对 94
# 唯一的改动。这句的去留留给跨表 / 跨底座的独立验证，不默认带进新主线。
DIRECTNESS_NOTE = (
    "Directness is decided by the direction of changed calls (who calls whom) and by event facts ([reached 0], "
    "[from 0]), never by the size of continuous numbers: a candidate whose health gauge reached 0 or whose "
    "signal appeared from 0 must not be placed behind a candidate that merely shows larger continuous "
    "figures, and between two candidates with no changed call between them a larger figure alone is no "
    "reason to swap them. "
)


def correction_rule(k: int, *, directness: bool = True) -> str:
    """精排第三条：纠偏而非重洗。只写什么算破绽、什么不算理由，不带判决词、不带门槛。
    directness=True 带上批 delta-fine-menu-v2 加的那句（DIRECTNESS_NOTE）；False = 批 delta-stage3-fine 的首版原文。"""
    return (
        "3. Correct the preliminary order, do not reshuffle it: the first pass read every candidate of the full "
        "table. Keep a candidate where the first pass put it unless its row shows one of two flaws: its failures "
        "or slowdowns sit on calls into another listed candidate that itself changed (so it sits downstream of "
        "that candidate), or its own change is less direct than that of a candidate placed below it. "
        + (DIRECTNESS_NOTE if directness else "")
        + "A lower preliminary position is by itself no reason to keep a candidate down. "
        f"Output all {k} listed candidates, each exactly once.\n"
    )


def fine_rule(k: int) -> str:
    """两步主线（fine_menu）第 2 步的第三条（带 DIRECTNESS_NOTE；文本与批 delta-fine-menu-v2 实测时逐字节相同）。
    主线纯精排不用它（见 build_fine_prompt 的 directness）。"""
    return correction_rule(k)


def fine_reply(k: int) -> str:
    """回复格式：严格 JSON，榜在前、改动说明在后。"""
    seats = ", ".join(f'"<service{i}>"' for i in range(1, k + 1))
    return (
        "Reply with strict JSON only (plain text inside strings; no line breaks and no quotation marks inside "
        "strings):\n"
        f'{{"ranking": [{seats}],\n'
        ' "changes": "<one or two sentences: for each position you moved relative to the preliminary order, the '
        'numbers in the rows that justify it; put unchanged if you kept the preliminary order>"}\n'
        f"Rules for the JSON: ranking lists all {k} shortlisted candidates, each exactly once, most likely root "
        "cause first."
    )


def build_fine_prompt(
    table_text: str, shortlist: list[str], reasons: dict[str, str] | None = None,
    supplement_text: str = "", *, directness: bool = True,
) -> str:
    """精排提示词 = 任务说明 + 精排表 + 初步顺位与初排给出的事实 + 补查段（可选）+ 三条原则 + 回复格式
    （纯 ASCII）。补查段为空时与不带补查的精排提示词逐字节相同；非空时由调用方给出整段文本（含段首说明
    与读法注），插在顺位段与判读原则之间。directness=True 用带 DIRECTNESS_NOTE 的第三条（两步主线第 2 步的
    原文）；False 用首版原文（主线纯精排，与存档 94 那次、因果假设精排、先出榜后补缺口逐字节相同）。"""
    reasons = reasons or {}
    lines = [
        FINE_HEAD, "", table_text, "",
        "Preliminary order from the first pass, with the facts it gave for listing each candidate:",
    ]
    for i, svc in enumerate(shortlist, 1):
        why = " ".join(_ascii(reasons.get(svc) or "").split())
        lines.append(f"{i}. {svc}: {why}" if why else f"{i}. {svc}")
    body = "\n".join(lines)
    if supplement_text:
        body += "\n\n" + supplement_text
    return (
        body
        + "\n\nOrder these candidates, most likely root cause first, following three evidence rules:\n"
        + RULE_CHANGE_VS_BACKGROUND
        + RULE_PROPAGATION_DIRECTION
        + correction_rule(len(shortlist), directness=directness)
        + fine_reply(len(shortlist))
    )


def parse_fine(text: str, shortlist: list[str]) -> tuple[list[str], str]:
    """逆向多候选解析 {"ranking": [...], "changes"?}：优先取最后一个「终榜是名单完整排列」的 JSON。

    名单保持模型给出的顺序，名称规范化；缺一个、多一个、重复都按不满足契约处理（不截断、不补位）。
    改动说明只收非空文本（逐条截断），没写即为空串。"""
    objs = extract_json_objects_reverse(text)
    if not objs:
        raise ValueError(f"回复里没有合法 JSON 对象：{text[:120]!r}")
    last_err: Exception | None = None
    for obj in objs:
        try:
            out = full_permutation(obj.get("ranking"), shortlist)
        except ValueError as ex:
            last_err = ex
            continue
        ch = obj.get("changes")
        return out, (str(ch).strip()[:CHANGES_CHARS] if isinstance(ch, str) else "")
    raise ValueError(f"无满足契约的终榜 JSON（终榜必须是名单的完整排列；{last_err}）：{text[:120]!r}")


def rerank_fine_llm(stage2_doc: dict, coarse_doc: dict, llm_fn, *, model: str = "") -> dict:
    """单案 LLM 精排：只在粗选名单内定最终名次（榜由模型给出，代码只做完整排列校验与收纳）。"""
    if coarse_doc.get("session_id") != stage2_doc.get("session_id"):
        raise ValueError(
            f"案号不一致（session_id）：粗选 {coarse_doc.get('session_id')!r} vs 第二层 {stage2_doc.get('session_id')!r}")
    require_preorder(coarse_doc)                     # 只认 shortlist@v2（只排序、不淘汰）；砍到 k 行的旧版存档直接拒绝
    k = int(coarse_doc["k"])
    shortlist = list(coarse_doc.get("shortlist") or [])
    base: dict[str, Any] = {
        "k": k, "table_order": coarse_doc.get("table_order", ""), "table_view": TABLE_VIEW,
        "coarse_status": coarse_doc.get("status", ""), "coarse_model": coarse_doc.get("model", ""),
        "shortlist": shortlist, "ranking": [], "usage": {},
        "prompt_chars": 0, "table_chars": 0, "llm_calls": 0,
    }
    if coarse_doc.get("status") != S3_OK or not shortlist:
        return {**base, "status": S3_NO_SHORTLIST}
    tbl = build_fine_table(stage2_doc, shortlist)           # 名单含池外服务 / 名单内无行：在此报错，不调模型
    prompt = build_fine_prompt(tbl["text"], shortlist, coarse_doc.get("reasons") or {}, directness=False)
    base.update(prompt_chars=len(prompt), table_chars=tbl["chars"], llm_calls=1)
    try:
        raw, usage = llm_fn(prompt)
    except Exception as ex:
        return {**base, "status": S3_CALL_FAILED, "error": repr(ex)[:200]}
    try:
        ranking, changes = parse_fine(raw, shortlist)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**base, "status": S3_PARSE_FAILED, "usage": _usage(usage),
                "error": repr(ex)[:200], "raw_head": str(raw)[:300]}
    out = {**base, "status": S3_OK, "ranking": ranking, "usage": _usage(usage)}
    if changes:
        out["changes"] = changes
    return out


def fine_doc(stage2_doc: dict, res: dict, *, model: str = "") -> dict:
    """把单案精排结果整成产物文档（schema = delta_rca.stage3.fine@v1）。"""
    doc: dict[str, Any] = {
        "schema": FINE_SCHEMA, "session_id": stage2_doc["session_id"],
        "mode": "fine", "model": model, "k": res["k"],
        "table_order": res["table_order"], "table_view": res["table_view"],
        "pool_services": list(stage2_doc["pool_services"]),
        "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
        "coarse_status": res["coarse_status"], "coarse_model": res["coarse_model"],
        "shortlist": res["shortlist"], "ranking": res["ranking"],
        "status": res["status"], "usage": res["usage"],
        "prompt_chars": res["prompt_chars"], "table_chars": res["table_chars"],
        "llm_calls": res["llm_calls"],
    }
    for opt in ("changes", "error", "raw_head"):
        if opt in res:
            doc[opt] = res[opt]
    return doc
