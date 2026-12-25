"""第三层因果对位精排（causal_fine；delta_rca；GT 盲、零系统硬编码、零门槛；通用设计，不含案件特例）。

批 delta-causal-fine（2026-12-06，用户给定设计：先排榜 → 标明谁是源头、谁是被连累、哪里缺证据 → 缺证据就去补查，
有实锤才调名次）。它把纯精排「按两条读法微调名次」升级成带因果定位的精排，每案至多 2 次 LLM 调用，顺序不可反：

  第 1 步（只凭表）  回复顺序固定：榜 → 因果定位 → 缺口 → 补查请求。榜写在最前，不受已生成文本的影响。
                     · 榜：在初排名单内定名次，只做局部换位（有破绽的那一对才动，其余位置不动）；
                     · 因果定位：给终榜前 k 名各写一条——关系（self_change 自身变化驱动 / dragged 被另一个候选拖累 /
                       unsettled 表里定不下来、待补）+ 一句话依据（行里对得上的数字，或缺的那个事实）；不写长篇推演；
                     · 缺口：对标成 unsettled 的候选，点名它与对照的那个候选之间表里定不下什么、什么事实能定下来；
                     · 补查请求：一条缺口至多对应一次取数，至多 policy.max_probes 条；没有 unsettled 就不补查。
  取数              与先出榜后补缺口同一套机制（gap_fine.run_request）：工具只声明能力边界，全部取自适配器目录与第二层
                     产物；取不到是客观状态 unavailable，原样交给模型，本案不报错；整轮都取不到则在收尾时报错。
  第 2 步（实锤才调）  提示词 = 同一张表 + 模型自己只凭表写下的榜与因果定位 + 缺口原文 + 取回的事实 + 判读原则 + 读法注。
                     回复先逐条核对（每条缺口一条：事实把它定下来了没有、指向谁），再出终榜，最后只给实锤那一对
                     重写定位（依据里引取回的事实）。
  实锤才调（强制）    实锤 = 核对写了定下来、且这条缺口至少取到一条事实；没定下来、没取到的都不算（指向两边写在
                     核对文字里，代码不读，由评价去数）。终榜只许是只凭表的榜、或把实锤缺口那两个人对换之后的样子
                     （allowed_finals 全部枚举，不比大小），定位也只重写实锤那一对；越界的第 2 步整份不采纳，
                     记 S3_OVERREACH 并留痕（step2_rejected），榜与定位沿用第 1 步。这一条与提示词里「只在事实定下来的
                     那一对之间换位」是同一条规则——不只写在提示词里，代码也把关。
  失败可见           第 1 步调用 / 解析失败 → S3_CALL_FAILED / S3_PARSE_FAILED（榜、定位、缺口全空，代码不补位）；
                     第 2 步调用 / 解析失败 → 终榜与因果定位沿用第 1 步只凭表的那份（都是模型给的），step2_status 如实入档。

判读原则四条：前两条与一次过堂 / 初排 / 纯精排字节级相同（表怎么读）；第三条 = 三组通用因果对照（自身变化还是被传导、
调用链方向与连带、定得下来还是定不下来），只教辨析视角，不下判决；第四条 = 纠偏而非重洗，加上「只动有破绽的那一对」
的局部约束，两句破绽与三句措辞取自纯精排首版第三条，逐字节。

因果定位写坏的（名单外、前 k 名以外、关系不在词表、重复）逐条丢弃留痕；榜有效就不因定位缺漏或没写而整案作废。

文字来源与披露：提示词里只有 (a) 既有文字原样复用——纯精排的任务说明、顺位段、两条共用原则、首版第三条的破绽与措辞，
先出榜后补缺口的工具能力边界、缺口 / 补查 / 核对的回复格式与读法注；(b) 用户 2026-12-06 给定的三组对照、局部纠偏、
因果定位与「缺证据就补查、实锤才调名次」。不含从任何单个错案反推出来的句子，不含服务名 / 信号名 / 案号 / 门槛。
「方向优先于幅度、不靠告警先后」这一取向与两条共用原则同向，也与此前看过的错案方向一致（测试集知情），所以本变体的
要靠另一个底座 / 新数据上的独立验证。v1 文字在任何一次实测之前冻结。

产物契约 delta_rca.stage3.causal_fine@v1（结构同 gap_fine@v1，另带榜后因果定位）。代码只渲染事实、校验形状、收纳入档：
不排序、不判关系、不判缺口、不下判决。
"""
from __future__ import annotations

import json
from typing import Any

from delta_rca.adapter import SystemAdapter, default_adapter
from delta_rca.policy import DEFAULT_GUARDRAILS
from delta_rca.stage1_nomination.semantic import normalize_name
from delta_rca.stage2_distill.table import TABLE_VIEW

from delta_rca.archive.coarse import require_preorder
from delta_rca.stage3_rerank.contract import CAUSAL_RELATIONS, CAUSAL_FINE_SCHEMA, S3_NO_SHORTLIST, S3_OVERREACH, STEP2_NOT_NEEDED
from delta_rca.archive.fine import FINE_HEAD, _ascii, build_fine_table, full_permutation
from delta_rca.archive.gap_fine import (
    MAX_GAPS, MAX_REQUESTS, READ_NOTE, _keep_checks, _keep_gaps, _keep_requests, _preliminary_lines, declared_tools,
    fact_header, run_request, tool_lines,
)
from delta_rca.stage3_rerank.menu_rerank import _sum_usage
from delta_rca.archive.legacy_rules import RULE_CHANGE_VS_BACKGROUND, RULE_PROPAGATION_DIRECTION
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED, _usage, extract_json_objects_reverse

CAUSAL_FINE_MODE = "causal_fine"
RELATIONS = ("self_change", "dragged", "unsettled")   # 提示词里的定义顺序；词表单源在 contract.CAUSAL_RELATIONS

BASIS_CHARS = 300          # 因果定位一句话的入档上限（工程预算，字符）

# 第 1 步任务说明 = 纯精排的原句 + 榜先出、榜后定位、定不下来才补查
RANK_HEAD = FINE_HEAD + (
    " Give the order first. After it, state for each of the leading candidates of your order what drives its change: "
    "the relation that fits its row best, and in one sentence the numbers that support it or the fact that is missing. "
    "Where the table leaves a pair unsettled, you may then ask for facts that are not in the table."
)
# 第 2 步任务说明：先对位（核对），后出榜，最后重写定位
FINAL_HEAD = FINE_HEAD + (
    " You have already given an order from the table alone, stated for the leading candidates what drives their change, "
    "and asked for facts on the pairs the table left unsettled. Those facts are below. Check each unsettled pair against "
    "its facts first, then give your final order and state the relations again."
)

RULES_HEAD = "\n\nOrder these candidates, most likely root cause first, following four evidence rules:\n"

# 原则 3：三组通用因果对照（接在两条共用原则之后）。只教看什么、按什么读，不下判决
CONTRASTS = (
    "3. Compare the candidates along three causal contrasts, naming the numbers in the rows that support each reading:\n"
    "   a. Own change or carried change: does the candidate's change start in its own service, shown on its own signals "
    "in column 6 and read relative to each signal's own baseline scale; or does it sit only on calls to or from another "
    "candidate that also changed (columns 7, 8 and 9), so that the change is carried to it across that call?\n"
    "   b. Direction along the call chain: for every changed call between two listed candidates, read which side drives "
    "the change and which side is dragged. The side that changed on its own signals reads as driving. A caller whose "
    "failures or slowdowns sit on calls into a callee that itself changed reads as under pressure from that callee; a "
    "callee whose only changes sit on calls coming in from a caller that itself changed reads as dragged by that "
    "caller. Decide this by the direction of the changed calls and by which side changed on its own signals, not by "
    "which side shows the larger figure or alerted first.\n"
    "   c. Settled or unsettled: say so when the rows do not settle a pair, because both candidates changed on their "
    "own signals, no changed call links them, or the fact that would separate them (which side moved first, what "
    "happens inside a service) is not in the table. Do not force a reading on such a pair: name the missing fact "
    "after the ranking and do not build a chain of causes that the rows do not show.\n"
)


def restraint_rule(k: int) -> str:
    """原则 4：按因果破绽做局部换位，不整榜重排。两句破绽与三句措辞取自首版第三条（correction_rule(k, directness=False)）
    逐字节；只加了「只动有破绽的那一对」「数字大不是上移的理由」「定不下来的一对不动」。"""
    return (
        "4. Correct the preliminary order by local moves only, do not reshuffle it: the first pass read every "
        "candidate of the full table. Keep a candidate where the first pass put it unless its row shows one of two "
        "flaws: its failures or slowdowns sit on calls into another listed candidate that itself changed (so it sits "
        "downstream of that candidate), or its own change is less direct than that of a candidate placed below it. "
        "Change only the positions of a pair that shows such a flaw; every other candidate stays where the first pass "
        "put it. A lower preliminary position is by itself no reason to keep a candidate down, a larger figure by "
        "itself no reason to move a candidate up, and an unsettled pair is no reason to move at all. Output all "
        f"{k} listed candidates, each exactly once.\n"
    )


def _rules(n_list: int) -> str:
    """四条原则的完整文本：两步提示词共用（字节级相同）。"""
    return RULES_HEAD + RULE_CHANGE_VS_BACKGROUND + RULE_PROPAGATION_DIRECTION + CONTRASTS + restraint_rule(n_list)


def causal_ask(n_gaps: int, n_requests: int) -> str:
    """缺口与补查的机制说明（接在四条原则之后）：榜后先写定位，再对标成 unsettled 的候选写缺口，按缺口补查，
    没有 unsettled 就不补，工具是表外事实的唯一来源。取数那一段与先出榜后补缺口（gap_fine.gap_ask）逐字节相同。"""
    return (
        "\nAfter your ranking and your causal notes, write down what the table leaves unsettled, then ask for the facts "
        "that would decide it. A gap is a pair of listed candidates whose order the table does not settle: it does not "
        "settle which of the two drives the change and which is dragged by it. Write a gap for a candidate you marked "
        "unsettled, naming the candidate it was compared with; write no gap when you marked none. For each gap name the "
        "pair, what is open between them, and one fact that is not in the table and would settle it, including which "
        f"candidate each outcome would point to. Write at most {n_gaps} gaps, starting with the pair whose order matters "
        f"most for the top of your ranking. Then request facts for your gaps, at most {n_requests} requests: each request "
        "serves one gap and names only the two candidates of that gap. Request nothing when the table already settles "
        "every pair you would name. The tools below are the only sources of facts that are not in the table; one request "
        "returns facts for one candidate or for one call between two candidates, and may answer that it has no data or "
        "is unavailable.\n\n"
    )


_BASIS_TABLE = ("one sentence: the numbers in its row and in the rows of the candidates it was compared with that support "
                "the relation, or the fact that is missing to settle it")
_BASIS_FACTS = ("one sentence: the numbers in the rows or the requested facts that support the relation, or what is still "
                "missing to settle it")

# 缺口 / 补查 / 核对三行回复格式：与先出榜后补缺口（gap_fine.gap_reply / final_reply）逐字节相同
GAPS_LINE = (
    ' "gaps": [{"between": ["<candidate>", "<candidate>"], "undecided": "<what the table leaves open about which '
    'of the two drives the change and which is dragged>", "settling": "<one fact not in the table that would '
    'settle it, and which candidate each outcome would point to>"}, ...],\n'
)
REQS_LINE = (
    ' "requests": [{"tool": "<one of the tools above>", "gap": <index of the gap it serves, starting at 0>, '
    '"service": "<candidate>"}, {"tool": "edge", "gap": <index of the gap it serves, starting at 0>, '
    '"src": "<candidate>", "dst": "<candidate>"}, ...]}\n'
)
CHECKS_LINE = (
    '{"checks": [{"gap": <index>, "settled": "<yes | no>", "reading": "<which of the two candidates the requested '
    'facts put on the driving side and which on the dragged side, naming the facts; when not settled, what is '
    'missing>"}, ...],\n'
)


def _causal_line(basis_hint: str, *, key: str = "<service1>", last: bool = False) -> str:
    """回复示例里 causal 那一行。key 是候选名的占位（第 1 步用榜上的座位，第 2 步用 <candidate>）；
    last=True（它是最后一个键）以 }} 收尾，否则以 }, 收尾、后面还要接缺口与补查。"""
    return (f' "causal": {{"{key}": {{"relation": "<self_change | dragged | unsettled>", "basis": "<'
            + basis_hint + '">"}, ...}' + ("}\n" if last else ",\n"))


def _relation_rules_table(n: int) -> str:
    """第 1 步：定位写给终榜前 n 名；关系词表按契约顺序逐个定义。"""
    return (
        f"causal has one entry for each of the first {n} candidates of your ranking and for no other; relation is "
        "self_change when its own signals moved and that is where its part in the incident starts, dragged when its "
        "failures or slowdowns sit on calls involving another listed candidate that itself changed, and unsettled "
        "when the rows do not settle between it and the candidate it was compared with"
    )


def _relation_rules_facts() -> str:
    """第 2 步：定位只为「核对里写定下来了的那一对」重写，其余候选的定位沿用第 1 步（代码同样只收这一对的）。"""
    return (
        "causal has one entry for each of the two candidates of a gap you marked settled, and for no other; relation "
        "is self_change when the requested facts show that its own change came first and drives the other candidate "
        "of that gap, dragged when they show that its failures or slowdowns come from calls involving the other "
        "candidate of that gap, and unsettled when that is what the facts still leave"
    )


def causal_gap_reply(n: int, k: int, n_gaps: int, n_requests: int) -> str:
    """第 1 步回复格式：严格 JSON，榜 → 因果定位（终榜前 n 名，n = min(k, 名单人数)）→ 缺口 → 补查。"""
    seats = ", ".join(f'"<service{i}>"' for i in range(1, k + 1))
    return (
        "Reply with strict JSON only (plain text inside strings; no line breaks and no quotation marks inside "
        "strings):\n"
        f'{{"ranking": [{seats}],\n'
        + _causal_line(_BASIS_TABLE)
        + GAPS_LINE + REQS_LINE
        + f"Rules for the JSON: ranking lists all {k} listed candidates, each exactly once, most likely root cause first; "
        + _relation_rules_table(n)
        + f"; gaps names two distinct listed candidates; gaps and requests may be empty lists; at most {n_gaps} gaps and "
          f"at most {n_requests} requests; a request names the gap it serves by its index and only candidates of that gap, "
          "with service for one candidate and src and dst for a call."
    )


def causal_final_reply(n_gaps: int, k: int) -> str:
    """第 2 步回复格式：严格 JSON，逐条核对 → 终榜 → 实锤那一对的定位（核对写在榜之前）。
    榜只许是「只凭表的榜 + 实锤缺口那两个人对换」——代码按同一条规则强制，越界的第 2 步整份不采纳。"""
    seats = ", ".join(f'"<service{i}>"' for i in range(1, k + 1))
    return (
        "Reply with strict JSON only (plain text inside strings; no line breaks and no quotation marks inside "
        "strings):\n"
        + CHECKS_LINE
        + f' "ranking": [{seats}],\n'
        + _causal_line(_BASIS_FACTS, key="<candidate>", last=True)
        + f"Rules for the JSON: checks has one entry per gap ({n_gaps} here), gap being its index; ranking is your order "
          "from the table alone with only one kind of change: the two candidates of a gap you marked settled are "
          f"swapped, and every other candidate keeps its position; ranking lists all {k} listed candidates, each "
          "exactly once; "
        + _relation_rules_facts()
        + "."
    )


def build_causal_rank_prompt(
    table_text: str, shortlist: list[str], reasons: dict[str, str] | None = None, *, tools_text: str,
    max_gaps: int = MAX_GAPS, max_requests: int = MAX_REQUESTS, k: int = DEFAULT_GUARDRAILS.top_k,
) -> str:
    """第 1 步提示词 = 任务说明 + 精排表 + 初步顺位与初排给出的事实 + 四条原则 + 缺口说明 + 工具能力边界 + 回复格式
    （纯 ASCII）。k = 交卷取前几名，也是榜后要写定位的人数上限。"""
    if not shortlist:
        raise ValueError("名单为空，无可排列的候选")
    if not tools_text:
        raise ValueError("tools_text 为空：没有任何可声明的补查数据源")
    if max_gaps < 1 or max_requests < 1:
        raise ValueError(f"max_gaps / max_requests 至少为 1：{max_gaps!r} {max_requests!r}")
    if k < 1:
        raise ValueError(f"k 至少为 1：{k!r}")
    body = "\n".join([RANK_HEAD, "", table_text, "", *_preliminary_lines(shortlist, reasons or {})])
    return (body + _rules(len(shortlist)) + causal_ask(max_gaps, max_requests) + tools_text
            + causal_gap_reply(min(k, len(shortlist)), len(shortlist), max_gaps, max_requests))


def build_causal_final_prompt(
    table_text: str, shortlist: list[str], initial_ranking: list[str], initial_causal: list[dict], gaps: list[dict],
    fact_blocks: list[dict],
) -> str:
    """第 2 步提示词 = 任务说明 + 同一张表 + 模型只凭表写下的榜与因果定位 + 缺口原文 + 取回的事实（取不到也照写）
    + 同四条原则 + 读法注 + 回复格式。框架文字纯 ASCII；日志小抄里的模板原文可含非 ASCII。"""
    if not shortlist:
        raise ValueError("名单为空，无可排列的候选")
    if len(initial_ranking) != len(shortlist) or set(initial_ranking) != set(shortlist):
        raise ValueError(f"只凭表的榜必须是名单的完整排列：{initial_ranking!r}（名单 {shortlist!r}）")
    notes = {c["service"]: c for c in initial_causal}
    lines = [FINAL_HEAD, "", table_text, "",
             "Your own order from the table alone, with the relations you stated after it:"]
    for i, svc in enumerate(initial_ranking, 1):
        c = notes.get(svc)
        lines.append(f"{i}. {svc} | {_ascii(c['relation'])} | {_ascii(c['basis'])}" if c else f"{i}. {svc}")
    if gaps:
        lines += ["", "The gaps you named after that order, as written:"]
        for i, g in enumerate(gaps):
            a, b = g["between"]
            lines.append(f"gap {i}, between {a} and {b}: open: {_ascii(g['undecided'])} | "
                         f"would settle it: {_ascii(g['settling'])}")
    lines += ["", "# Requested facts (not in the table; dual-window base->fault; no labels)"]
    for f in fact_blocks:
        lines.append(fact_header(f))
        lines += [f"    {ln}" for ln in (f["text"] or "unavailable").splitlines() if ln.strip()]
    return ("\n".join(lines) + _rules(len(shortlist)) + READ_NOTE + causal_final_reply(len(gaps), len(shortlist)))


def settled_gap_indices(gaps: list[dict], checks: list[dict], facts: list[dict]) -> list[int]:
    """被实锤定下来的缺口序号：核对写了定下来（settled=yes），且这条缺口的补查至少取到一条事实。
    没定下来、没取到的都不算实锤（指向两边写在核对文字里，代码不读，由评价去数）。只数、不判。"""
    fetched = {f["gap"] for f in facts if f.get("status") == "ok"}
    return [c["gap"] for c in checks if c["settled"] == "yes" and c["gap"] in fetched]


def allowed_finals(initial_ranking: list[str], gaps: list[dict], settled: list[int]) -> list[list[str]]:
    """第 2 步允许交的终榜（全部枚举出来，不比大小、不打分）：只凭表的榜本身，加上把任意几个实锤缺口的那两个人
    对换之后的样子；缺口以外的人位置不动。只认「对换」这一种改动，是与提示词里「只在事实定下来的那一对之间换位」
    同一条规则的代码表述。"""
    reach = [list(initial_ranking)]
    for i in settled:
        a, b = gaps[i]["between"]
        more = []
        for rk in reach:
            r = list(rk)
            x, y = r.index(a), r.index(b)
            r[x], r[y] = r[y], r[x]
            more.append(r)
        reach += more
    return reach


def _final_notes(
    first: list[dict], second: list[dict], gaps: list[dict], settled: list[int], final: list[str], n: int,
) -> tuple[list[dict], list[dict]]:
    """终榜的因果定位（只拼装、不判断）：实锤缺口那两个人用第 2 步重写的（没重写就沿用第 1 步的）；其余候选一律沿用
    第 1 步的——没被实锤碰到的定位不许改。只收终榜前 n 名。第 2 步给实锤缺口以外的人写的定位逐条丢弃留痕。"""
    keep = {svc for i in settled for svc in gaps[i]["between"]}
    before = {c["service"]: c for c in first}
    after = {c["service"]: c for c in second}
    notes = [(dict(after[s]) if s in keep and s in after else dict(before[s]))
             for s in final[:n] if (s in keep and s in after) or s in before]
    dropped = [{"service": s, "reason": "outside_settled_gap"} for s in after if s not in keep]
    return notes, dropped


def _text(v: Any, cap: int) -> str:
    return v.strip()[:cap] if isinstance(v, str) else ""


def _causal_notes(block: Any, ranking: list[str], shortlist: list[str], n: int) -> tuple[list[dict], list[dict]]:
    """榜后因果定位的规范化（第 1、2 步共用）。收两种写法：以候选名为键的对象（值是 {relation, basis} 或一个关系词），
    或 [{service, relation, basis}] 列表。名称规范化；只留终榜前 n 名、关系在词表内的定位，按终榜排；名单外、前 n 名
    以外、关系不在词表、重复的逐条丢弃留痕（{service, reason}）。block 缺席 = 没写定位，返回 ([], [])；不是对象 / 列表
    报 ValueError（这份 JSON 不合规）。返回 (causal, dropped)。"""
    if block is None:
        return [], []
    if isinstance(block, dict):
        entries: list[tuple[Any, Any]] = list(block.items())
    elif isinstance(block, list):
        entries = [(e.get("service") if isinstance(e, dict) else None, e) for e in block]
    else:
        raise ValueError(f"causal 不是对象 / 列表：{block!r}")
    top = ranking[:n]
    by: dict[str, dict] = {}
    dropped: list[dict] = []
    for name, item in entries:
        svc = normalize_name(name, shortlist) if isinstance(name, str) else None
        if svc is None:                                             # 没写是哪个候选，或写了名单外的名字
            dropped.append({"service": name if isinstance(name, str) else "", "reason": "service"})
            continue
        rel_raw = item.get("relation") if isinstance(item, dict) else item
        rel = rel_raw.strip().lower() if isinstance(rel_raw, str) else ""
        if svc in by:
            reason = "duplicate"
        elif svc not in top:
            reason = "outside_top"
        elif rel not in CAUSAL_RELATIONS:
            reason = "relation"
        else:
            by[svc] = {"service": svc, "relation": rel,
                       "basis": _text(item.get("basis"), BASIS_CHARS) if isinstance(item, dict) else ""}
            continue
        dropped.append({"service": svc, "reason": reason})
    return [by[s] for s in top if s in by], dropped


def _check_n(n: int, n_list: int) -> None:
    if not 0 < n <= n_list:
        raise ValueError(f"因果定位的人数须在 1..{n_list}：{n!r}")


def parse_causal_rank(
    text: str, shortlist: list[str], tools: tuple[str, ...], *, n: int, max_gaps: int = MAX_GAPS,
    max_requests: int = MAX_REQUESTS,
) -> tuple[list[str], list[dict], list[dict], list[dict], list[dict], list[dict]]:
    """逆向多候选解析第 1 步回复 {"ranking", "causal"?, "gaps", "requests"}：优先取最后一个「榜是名单完整排列、
    causal 是对象或列表（或没写）、gaps 与 requests 都是列表」的 JSON。

    causal 按 _causal_notes 规范化；缺口与补查的校验规则与先出榜后补缺口是同一份（_keep_gaps / _keep_requests），
    写坏或超上限的逐条丢弃留痕。返回 (ranking, causal, gaps, requests, dropped, causal_dropped)。"""
    if not shortlist:
        raise ValueError("名单为空，无可排列的候选")
    _check_n(n, len(shortlist))
    objs = extract_json_objects_reverse(text)
    if not objs:
        raise ValueError(f"回复里没有合法 JSON 对象：{text[:120]!r}")
    last_err: Exception | None = None
    for obj in objs:
        try:
            ranking = full_permutation(obj.get("ranking"), shortlist)
        except ValueError as ex:
            last_err = ex
            continue
        raw_gaps, raw_reqs = obj.get("gaps"), obj.get("requests")
        if not isinstance(raw_gaps, list) or not isinstance(raw_reqs, list):
            last_err = ValueError("缺 gaps / requests 列表（没有定不下来的一对、不补查时写空列表）")
            continue
        try:
            causal, causal_dropped = _causal_notes(obj.get("causal"), ranking, shortlist, n)
        except ValueError as ex:
            last_err = ex
            continue
        gaps, dropped = _keep_gaps(raw_gaps, shortlist, max_gaps)
        reqs, dropped_reqs = _keep_requests(raw_reqs, tools, gaps, max_requests)
        return ranking, causal, gaps, reqs, dropped + dropped_reqs, causal_dropped
    raise ValueError(
        f"无满足契约的第 1 步 JSON（榜须是名单的完整排列、causal 须是对象或列表、gaps 与 requests 须是列表；{last_err}）："
        f"{text[:120]!r}")


def parse_causal_final(text: str, shortlist: list[str], n_gaps: int, n: int) -> tuple[list[dict], list[str], list[dict], list[dict]]:
    """逆向多候选解析第 2 步回复 {"checks", "ranking", "causal"?}：优先取最后一个「核对覆盖每条缺口恰好一次、
    榜是名单完整排列、causal 是对象或列表（或没写）」的 JSON。核对按 _keep_checks 规范化（settled 只认 yes，true 也算，
    其余按 no）。返回 (checks 按缺口序号排, ranking, causal, causal_dropped)。"""
    if not shortlist:
        raise ValueError("名单为空，无可排列的候选")
    _check_n(n, len(shortlist))
    objs = extract_json_objects_reverse(text)
    if not objs:
        raise ValueError(f"回复里没有合法 JSON 对象：{text[:120]!r}")
    last_err: Exception | None = None
    for obj in objs:
        raw_c = obj.get("checks")
        if not isinstance(raw_c, list):
            last_err = ValueError("缺 checks 列表")
            continue
        try:
            checks = _keep_checks(raw_c, n_gaps)
        except ValueError as ex:
            last_err = ex
            continue
        try:
            ranking = full_permutation(obj.get("ranking"), shortlist)
        except ValueError as ex:
            last_err = ex
            continue
        try:
            causal, causal_dropped = _causal_notes(obj.get("causal"), ranking, shortlist, n)
        except ValueError as ex:
            last_err = ex
            continue
        return checks, ranking, causal, causal_dropped
    raise ValueError(
        f"无满足契约的第 2 步 JSON（核对须覆盖每条缺口、榜须是名单的完整排列、causal 须是对象或列表；{last_err}）："
        f"{text[:120]!r}")


def rerank_causal_fine_llm(
    stage2_doc: dict, coarse_doc: dict, llm_fn, *, probe_ctx=None, adapter: SystemAdapter | None = None,
    max_gaps: int = MAX_GAPS, max_requests: int = MAX_REQUESTS,
) -> dict:
    """单案因果对位精排：只在初排名单内定最终名次（两份榜、因果定位、缺口都由模型给出，代码只做形状校验与收纳）。"""
    if coarse_doc.get("session_id") != stage2_doc.get("session_id"):
        raise ValueError(
            f"案号不一致（session_id）：粗选 {coarse_doc.get('session_id')!r} vs 第二层 {stage2_doc.get('session_id')!r}")
    require_preorder(coarse_doc)                     # 只认 shortlist@v2（只排序、不淘汰）；砍到 k 行的旧版存档直接拒绝
    adp = adapter or default_adapter()
    tools = declared_tools(stage2_doc, adp)
    k = int(coarse_doc["k"])
    shortlist = list(coarse_doc.get("shortlist") or [])
    base: dict[str, Any] = {
        "k": k, "table_order": coarse_doc.get("table_order", ""), "table_view": TABLE_VIEW,
        "coarse_status": coarse_doc.get("status", ""), "coarse_model": coarse_doc.get("model", ""),
        "shortlist": shortlist, "initial_ranking": [], "ranking": [], "initial_causal": [], "causal": [],
        "causal_expected": 0, "causal_dropped": [],
        "gaps": [], "requests": [], "rejected_requests": [], "facts": [], "checks": [],
        "step2_status": STEP2_NOT_NEEDED, "supplemented": False,
        "usage": {}, "prompt_chars": 0, "table_chars": 0, "llm_calls": 0,
    }
    if coarse_doc.get("status") != S3_OK or not shortlist:
        return {**base, "status": S3_NO_SHORTLIST}
    tbl = build_fine_table(stage2_doc, shortlist)           # 名单含池外服务 / 名单内无行：在此报错，不调模型
    n = min(k, len(shortlist))
    p1 = build_causal_rank_prompt(tbl["text"], shortlist, coarse_doc.get("reasons") or {}, tools_text=tool_lines(stage2_doc, adp),
                                  max_gaps=max_gaps, max_requests=max_requests, k=k)
    base.update(prompt_chars=len(p1), table_chars=tbl["chars"], llm_calls=1)

    # 第 1 步：只凭表出榜，榜后写因果定位、缺口与补查
    try:
        raw1, u1_raw = llm_fn(p1)
    except Exception as ex:
        return {**base, "status": S3_CALL_FAILED, "error": f"step1:{repr(ex)[:180]}"}
    u1 = _usage(u1_raw)
    try:
        initial, causal, gaps, requests, dropped, causal_dropped = parse_causal_rank(
            raw1, shortlist, tools, n=n, max_gaps=max_gaps, max_requests=max_requests)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**base, "status": S3_PARSE_FAILED, "usage": u1, "error": f"step1_parse:{repr(ex)[:180]}",
                "raw_head": str(raw1)[:300]}
    meta: dict[str, Any] = {**base, "status": S3_OK, "usage": u1, "initial_ranking": initial, "initial_causal": causal,
                            "causal_expected": n, "causal_dropped": [{"step": 1, **d} for d in causal_dropped],
                            "gaps": gaps, "requests": requests, "rejected_requests": dropped}
    if not requests:                                        # 没有定不下来的一对、或补查全被丢弃：1 次调用结束
        return {**meta, "ranking": list(initial), "causal": [dict(c) for c in causal]}

    # 取数：每条补查一条事实记录（取不到也是客观状态）
    by_svc = {c["service"]: c for c in stage2_doc["candidates"]}
    facts = [run_request(r, by_svc=by_svc, adapter=adp, probe_ctx=probe_ctx) for r in requests]
    meta.update(facts=facts, supplemented=True)
    p2 = build_causal_final_prompt(tbl["text"], shortlist, initial, causal, gaps, facts)
    meta.update(prompt_chars=len(p1) + len(p2), llm_calls=2)

    # 第 2 步：逐条对位后再出榜。实锤才调名次（代码强制）：终榜只许是只凭表的榜、或实锤缺口那两个人对换之后的样子，
    # 定位也只重写实锤那一对；越界的第 2 步整份不采纳，榜与定位沿用第 1 步（都是模型给的），如实入档
    try:
        raw2, u2_raw = llm_fn(p2)
    except Exception as ex:
        return {**meta, "ranking": list(initial), "causal": [dict(c) for c in causal],
                "step2_status": S3_CALL_FAILED, "error": f"step2:{repr(ex)[:180]}"}
    u_tot = _sum_usage(u1, _usage(u2_raw))
    try:
        checks, final, causal2, causal_dropped2 = parse_causal_final(raw2, shortlist, len(gaps), n)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**meta, "ranking": list(initial), "causal": [dict(c) for c in causal], "usage": u_tot,
                "step2_status": S3_PARSE_FAILED, "error": f"step2_parse:{repr(ex)[:180]}", "raw_head": str(raw2)[:300]}
    settled = settled_gap_indices(gaps, checks, facts)
    if final not in allowed_finals(initial, gaps, settled):
        # 被拒的第 2 步不留第 2 步的丢弃痕迹（契约：第 2 步的留痕只在第 2 步成功时才有）；模型那份回复整体留在 step2_rejected
        return {**meta, "usage": u_tot, "ranking": list(initial), "causal": [dict(c) for c in causal], "step2_status": S3_OVERREACH,
                "error": f"step2_overreach:换了不该换的位置（实锤缺口 {settled}；终榜 {final}，只凭表的榜 {initial}）"[:200],
                "raw_head": str(raw2)[:300],
                "step2_rejected": {"ranking": final, "causal": causal2, "checks": checks}}
    causal_f, dropped_f = _final_notes(causal, causal2, gaps, settled, final, n)
    return {**meta, "usage": u_tot, "ranking": final, "causal": causal_f, "checks": checks, "step2_status": S3_OK,
            "causal_dropped": [*meta["causal_dropped"], *[{"step": 2, **d} for d in causal_dropped2],
                               *[{"step": 2, **d} for d in dropped_f]]}


def causal_fine_doc(stage2_doc: dict, res: dict, *, model: str = "") -> dict:
    """把单案结果整成产物文档（schema = delta_rca.stage3.causal_fine@v1）。"""
    doc: dict[str, Any] = {
        "schema": CAUSAL_FINE_SCHEMA, "session_id": stage2_doc["session_id"],
        "mode": CAUSAL_FINE_MODE, "model": model, "k": res["k"],
        "table_order": res["table_order"], "table_view": res["table_view"],
        "pool_services": list(stage2_doc["pool_services"]),
        "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
        "coarse_status": res["coarse_status"], "coarse_model": res["coarse_model"],
        "shortlist": res["shortlist"], "initial_ranking": res["initial_ranking"],
        "initial_causal": res["initial_causal"], "causal": res["causal"],
        "causal_expected": res["causal_expected"], "causal_dropped": res["causal_dropped"],
        "gaps": res["gaps"], "requests": res["requests"], "rejected_requests": res["rejected_requests"],
        "facts": res["facts"], "checks": res["checks"], "ranking": res["ranking"],
        "status": res["status"], "step2_status": res["step2_status"], "supplemented": res["supplemented"],
        "usage": res["usage"], "prompt_chars": res["prompt_chars"], "table_chars": res["table_chars"],
        "llm_calls": res["llm_calls"],
    }
    for opt in ("error", "raw_head", "step2_rejected"):
        if opt in res:
            doc[opt] = res[opt]
    return doc
