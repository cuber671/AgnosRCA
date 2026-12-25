"""第三层精排「先立因果角色假设、再做纠偏裁决」（hypo_fine；delta_rca；GT 盲、零系统硬编码、零门槛；纯表内、不补查）。

动机：纯精排（fine）直接出榜，榜不受已生成文本影响；但模型对「谁推谁、谁被连累」的读法不稳定（同批 16 个误杀案里，
把被调方说成在调用方下游 6 案、真因调用榜首却把真因当受害者 3 案）。一次过堂试过「出榜前先写因果梳理」是负结果
（105 → 83）：格式强迫给每个候选写反对理由，模型给真因也写了一条、随后自己信了。本模块测当时未测的弱化形式——
只立假设、不写反例，并把判别写成可核查的结构：

  第 1 步  每个候选一条角色假设（按初步顺位）：role 取自 {source, dragged, minor, contested}（通用因果角色，按调用方向
          定义，词表单源在 contract.HYPO_ROLES）+ facts（行里对得上这个角色的数字）+ needs（一条表里没有、能定下这个
          角色的观测，以及它会把角色指向哪一边；行里已经定得下来就写 none）。needs 记的是「缺什么」而不是「看到了
          什么」：这一步表是唯一证据。没有、也不要求替某个候选写反对理由的栏位。
  第 2 步  三个通用因果维度的横向对比，各一段、点名候选与数字：direction（名单内每一对变化调用边，谁推谁、谁被拖）、
          own_change（谁的自身状态有实质变化、谁只是顺着调用起伏）、spread（谁的变化顺着调用链解释了其他候选的变化、
          谁的变化孤立或只是小基线上的大倍数）。
  第 3 步  纠偏：被连累的候选不排在连累它的候选之上；对比分不出高下的两个候选之间保持初步顺位。

判读原则与纯精排共用：前两条与一次过堂字节级相同；第三条用批 delta-stage3-fine 的首版原文（correction_rule(k,
directness=False)）——批 delta-fine-menu-v2 加的「直接性」一句（fine.DIRECTNESS_NOTE）不带进来。

回复先写假设与对比、最后出榜（榜是在立完假设、做完对比之后写出的，不是先有第一印象再找理由）；改动说明写在榜后。
产物契约 delta_rca.stage3.hypo_fine@v1：status=OK 时假设必须覆盖名单上的每个候选、终榜必须是名单的完整排列；
任一不满足按解析失败如实入档（代码不照初步顺位补位、也不替模型补假设）；粗选失败的案子没有名单可排，不调模型。
代码只渲染事实、校验形状、收纳入档：不排序、不判角色、不下判决。
"""
from __future__ import annotations

import json
from typing import Any

from delta_rca.stage1_nomination.semantic import normalize_name
from delta_rca.stage2_distill.table import TABLE_VIEW

from delta_rca.archive.coarse import require_preorder
from delta_rca.stage3_rerank.contract import HYPO_FINE_SCHEMA, HYPO_ROLES, S3_NO_SHORTLIST
from delta_rca.archive.fine import CHANGES_CHARS, _ascii, build_fine_table, correction_rule
from delta_rca.archive.legacy_rules import RULE_CHANGE_VS_BACKGROUND, RULE_PROPAGATION_DIRECTION
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED, _usage, extract_json_objects_reverse

HYPO_FINE_MODE = "hypo_fine"
ROLES = ("source", "dragged", "minor", "contested")     # 提示词里的定义顺序；词表单源在 contract.HYPO_ROLES
DIMENSIONS = ("direction", "own_change", "spread")      # 第 2 步的三个横向对比维度

FACTS_CHARS = 360          # 入档上限（工程预算，字符）
NEEDS_CHARS = 240
COMPARE_CHARS = 800

HYPO_HEAD = (
    "You are deciding the final order of the shortlisted root-cause candidates for a microservice incident. "
    "A first pass read the full dual-window delta evidence table (fault window vs preceding baseline window), "
    "kept every plausible cause and gave them a preliminary order. Usually several of the listed candidates moved "
    "as well; what separates them is their causal role: which of them drives the change and which is dragged by "
    "it. Work in three steps: give one role hypothesis per candidate, compare the candidates along three causal "
    "dimensions, then correct the preliminary order where that comparison clearly disagrees with it."
)

STEP_HYPOTHESES = (
    "Step 1, one role hypothesis per listed candidate, in the preliminary order. State the role that fits its row "
    "and the numbers that fit the role; do not write arguments against a candidate. role is one of: source (its "
    "own change is where the incident starts, and the changes of other listed candidates can be read as effects "
    "of calls involving it); dragged (its changes are effects of another listed candidate's change, through calls "
    "between them); minor (its own change is small and no changed call links it to the others); contested (the "
    "table does not settle whether it is the source or is dragged). facts gives the numbers in its row that fit "
    "the role. needs names one observation that is not in the table and would settle this role, and says which "
    "way it would point; write none when the row already settles the role. needs records what is missing, not "
    "what was seen: in this step the table is the only evidence.\n"
)

STEP_COMPARE = (
    "Step 2, compare the listed candidates along three causal dimensions, naming candidates and numbers from the "
    "table. direction (for every changed call between two listed candidates, caller -> callee in columns 7 and 8: "
    "which side drives the change and which side is dragged); own_change (which candidates show a substantive "
    "change of their own state, and which move only along calls to or from another candidate); spread (whose "
    "change accounts for the changes of the other candidates through the call chain, and which changes are "
    "isolated or large only as a ratio on a small baseline).\n"
)

STEP_CORRECT = (
    "Step 3, correct the preliminary order. A candidate whose role is dragged does not stay above the candidate "
    "that drags it. Where the comparison does not separate two candidates, keep the preliminary order between "
    "them.\n"
)


def hypo_reply(k: int) -> str:
    """回复格式：严格 JSON；假设 → 三维对比 → 榜 → 改动说明。角色在示例里是占位符（不拿哪个候选示范某个角色）。"""
    seats = ", ".join(f'"<service{i}>"' for i in range(1, k + 1))
    return (
        "Reply with strict JSON only (plain text inside strings; no line breaks and no quotation marks inside "
        "strings):\n"
        '{"hypotheses": [{"service": "<candidate>", "role": "<source | dragged | minor | contested>", '
        '"facts": "<numbers from its row that fit the role>", "needs": "<one observation not in the table that '
        'would settle its role, or none>"}, ...],\n'
        ' "direction": "<changed calls between listed candidates: which side drives, which is dragged>",\n'
        ' "own_change": "<whose own state changed, who moves only along calls>",\n'
        ' "spread": "<whose change accounts for the others, which changes are isolated>",\n'
        f' "ranking": [{seats}],\n'
        ' "changes": "<one or two sentences: for the final number 1 and for each position you moved relative to '
        'the preliminary order, the numbers in the rows that justify it; put unchanged if you kept the preliminary '
        'order>"}\n'
        f"Rules for the JSON: hypotheses has exactly {k} entries, one per listed candidate; ranking lists all {k} "
        "shortlisted candidates, each exactly once, most likely root cause first."
    )


def build_hypo_prompt(table_text: str, shortlist: list[str], reasons: dict[str, str] | None = None) -> str:
    """因果假设精排提示词 = 任务说明 + 精排表 + 初步顺位与粗选给出的入选事实 + 三步机制 + 三条判读原则 + 回复格式
    （纯 ASCII；补查菜单、点名一概没有）。"""
    if not shortlist:
        raise ValueError("名单为空，无可立假设的候选")
    reasons = reasons or {}
    lines = [
        HYPO_HEAD, "", table_text, "",
        "Preliminary order from the first pass, with the facts it gave for listing each candidate:",
    ]
    for i, svc in enumerate(shortlist, 1):
        why = " ".join(_ascii(reasons.get(svc) or "").split())
        lines.append(f"{i}. {svc}: {why}" if why else f"{i}. {svc}")
    return (
        "\n".join(lines) + "\n\n" + STEP_HYPOTHESES + STEP_COMPARE + STEP_CORRECT + "\n"
        + "Order these candidates, most likely root cause first, following three evidence rules:\n"
        + RULE_CHANGE_VS_BACKGROUND + RULE_PROPAGATION_DIRECTION + correction_rule(len(shortlist), directness=False)
        + hypo_reply(len(shortlist))
    )


def _text(v: Any, cap: int) -> str:
    return v.strip()[:cap] if isinstance(v, str) else ""


def parse_hypo(text: str, shortlist: list[str]) -> tuple[list[dict], dict[str, str], list[str], str]:
    """逆向多候选解析 {"hypotheses": [...], "direction", "own_change", "spread", "ranking", "changes"?}：优先取最后一个
    「假设覆盖名单上每个候选、角色在词表内、榜是名单完整排列」的 JSON。

    hypotheses 收两种写法：列表（每条带 service 与 role）或「服务名 → 角色 / 条目」的字典。名称规范化；假设按名单
    （初步顺位）重排；facts / needs 只收文本（逐条截断），没写即为空串。返回 (hypotheses, comparison, ranking, changes)。"""
    if not shortlist:
        raise ValueError("名单为空，无可立假设的候选")
    objs = extract_json_objects_reverse(text)
    if not objs:
        raise ValueError(f"回复里没有合法 JSON 对象：{text[:120]!r}")
    last_err: Exception | None = None
    for obj in objs:
        raw_h = obj.get("hypotheses")
        if isinstance(raw_h, list):
            entries: list[tuple[Any, Any]] = [(h.get("service"), h) if isinstance(h, dict) else (None, None) for h in raw_h]
        elif isinstance(raw_h, dict):
            entries = list(raw_h.items())
        else:
            last_err = ValueError(f"缺 hypotheses，或它不是列表 / 字典：{raw_h!r}")
            continue
        by: dict[str, tuple[str, str, str]] = {}
        err: Exception | None = None
        for name, item in entries:
            role_raw = item.get("role") if isinstance(item, dict) else item
            svc = normalize_name(name, shortlist) if isinstance(name, str) else None
            role = role_raw.strip().lower() if isinstance(role_raw, str) else ""
            if svc is None:
                err = ValueError(f"假设里的服务不在名单内：{name!r}（合法名单：{shortlist}）")
            elif svc in by:
                err = ValueError(f"假设里重复出现同一候选：{svc!r}")
            elif role not in HYPO_ROLES:
                err = ValueError(f"角色不在词表 {'/'.join(ROLES)}：{role_raw!r}（{svc}）")
            if err is not None:
                break
            body = item if isinstance(item, dict) else {}
            by[svc] = (role, _text(body.get("facts"), FACTS_CHARS), _text(body.get("needs"), NEEDS_CHARS))
        if err is None and len(by) != len(shortlist):
            err = ValueError(f"假设没有覆盖名单上的每个候选：缺 {[s for s in shortlist if s not in by]}")
        if err is not None:
            last_err = err
            continue
        raw_rk = obj.get("ranking")
        if not isinstance(raw_rk, list) or not raw_rk:
            last_err = ValueError("缺 ranking 列表")
            continue
        out: list[str] = []
        try:
            for item in raw_rk:
                n = normalize_name(item, shortlist)
                if n is None:
                    raise ValueError(f"名单外服务：{item!r}（合法名单：{shortlist}）")
                if n in out:
                    raise ValueError(f"ranking 含重复服务：{item!r}")
                out.append(n)
        except ValueError as ex:
            last_err = ex
            continue
        if len(out) != len(shortlist):
            last_err = ValueError(f"终榜不是名单的完整排列：缺 {[s for s in shortlist if s not in out]}")
            continue
        hyps = [{"service": s, "role": by[s][0], "facts": by[s][1], "needs": by[s][2]} for s in shortlist]
        cmp_ = {d: _text(obj.get(d), COMPARE_CHARS) for d in DIMENSIONS}
        ch = obj.get("changes")
        return hyps, cmp_, out, (str(ch).strip()[:CHANGES_CHARS] if isinstance(ch, str) else "")
    raise ValueError(
        f"无满足契约的因果假设精排 JSON（假设须覆盖名单上每个候选、终榜须是名单的完整排列；{last_err}）：{text[:120]!r}")


def rerank_hypo_fine_llm(stage2_doc: dict, coarse_doc: dict, llm_fn, *, model: str = "") -> dict:
    """单案 LLM 因果假设精排：只在粗选名单内定最终名次（榜与角色假设都由模型给出，代码只做形状校验与收纳）。"""
    if coarse_doc.get("session_id") != stage2_doc.get("session_id"):
        raise ValueError(
            f"案号不一致（session_id）：粗选 {coarse_doc.get('session_id')!r} vs 第二层 {stage2_doc.get('session_id')!r}")
    require_preorder(coarse_doc)                     # 只认 shortlist@v2（只排序、不淘汰）；砍到 k 行的旧版存档直接拒绝
    k = int(coarse_doc["k"])
    shortlist = list(coarse_doc.get("shortlist") or [])
    base: dict[str, Any] = {
        "k": k, "table_order": coarse_doc.get("table_order", ""), "table_view": TABLE_VIEW,
        "coarse_status": coarse_doc.get("status", ""), "coarse_model": coarse_doc.get("model", ""),
        "shortlist": shortlist, "ranking": [], "hypotheses": [], "comparison": {}, "usage": {},
        "prompt_chars": 0, "table_chars": 0, "llm_calls": 0,
    }
    if coarse_doc.get("status") != S3_OK or not shortlist:
        return {**base, "status": S3_NO_SHORTLIST}
    tbl = build_fine_table(stage2_doc, shortlist)           # 名单含池外服务 / 名单内无行：在此报错，不调模型
    prompt = build_hypo_prompt(tbl["text"], shortlist, coarse_doc.get("reasons") or {})
    base.update(prompt_chars=len(prompt), table_chars=tbl["chars"], llm_calls=1)
    try:
        raw, usage = llm_fn(prompt)
    except Exception as ex:
        return {**base, "status": S3_CALL_FAILED, "error": repr(ex)[:200]}
    try:
        hyps, cmp_, ranking, changes = parse_hypo(raw, shortlist)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**base, "status": S3_PARSE_FAILED, "usage": _usage(usage),
                "error": repr(ex)[:200], "raw_head": str(raw)[:300]}
    out = {**base, "status": S3_OK, "ranking": ranking, "hypotheses": hyps, "comparison": cmp_, "usage": _usage(usage)}
    if changes:
        out["changes"] = changes
    return out


def hypo_fine_doc(stage2_doc: dict, res: dict, *, model: str = "") -> dict:
    """把单案结果整成产物文档（schema = delta_rca.stage3.hypo_fine@v1）。"""
    doc: dict[str, Any] = {
        "schema": HYPO_FINE_SCHEMA, "session_id": stage2_doc["session_id"],
        "mode": HYPO_FINE_MODE, "model": model, "k": res["k"],
        "table_order": res["table_order"], "table_view": res["table_view"],
        "pool_services": list(stage2_doc["pool_services"]),
        "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
        "coarse_status": res["coarse_status"], "coarse_model": res["coarse_model"],
        "shortlist": res["shortlist"], "ranking": res["ranking"],
        "hypotheses": res["hypotheses"], "comparison": res["comparison"],
        "status": res["status"], "usage": res["usage"],
        "prompt_chars": res["prompt_chars"], "table_chars": res["table_chars"],
        "llm_calls": res["llm_calls"],
    }
    for opt in ("changes", "error", "raw_head"):
        if opt in res:
            doc[opt] = res[opt]
    return doc
