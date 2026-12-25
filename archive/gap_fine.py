"""第三层精排「先出榜、后补缺口」（gap_fine；delta_rca；GT 盲、零系统硬编码、零门槛；通用设计，不含案件特例）。

流程每案至多 2 次 LLM 调用，顺序不可反：
  第 1 步（只凭表）   提示词 = 纯精排的任务说明 + 精排表 + 初步顺位与入选事实 + 三条判读原则（前两条与一次过堂
                     字节级相同，第三条与纯精排首版字节级相同）+ 缺口与工具说明 + 回复格式。回复先出榜
                     （initial_ranking）与改动说明，再写缺口（gaps：名单内哪两个候选的先后表里定不下来、什么事实能
                     定下来、各指向谁），再按缺口发补查请求（requests）。没有缺口就不补查，本案 1 次调用结束。
  取数               每条请求 = 一条缺口 × 一个数据族，至多 policy.max_probes 条。工具只声明能力边界（查什么对象、
                     返回什么、什么情况下没有内容），全部取自适配器目录与第二层产物：inside_state 只在产物带按需事实时
                     声明；logs 与 edge 走既有探针（纯压缩小抄，不超过 policy.max_slice_chars 字符）。数据源取不到是
                     客观状态 unavailable，原样交给模型，本案不报错；整轮都取不到则在收尾时报错（产物已落盘）。
  第 2 步（对位后纠偏） 提示词 = 同一张表 + 模型自己只凭表写下的榜与改动说明 + 缺口原文（不重写）+ 取回的事实
                     + 同三条判读原则 + 读法注（事实对着它所服务的缺口读；没取到、或指不向一边 = 该缺口仍未定；
                     被查的不因此更强、没被查的不因此更弱；只在事实定下来的那条缺口的两个候选之间换位，其余位置不动）。
                     回复先逐条核对（checks，每条缺口一条），再出终榜。核对没覆盖每条缺口按解析失败处理。
  失败可见           第 1 步调用 / 解析失败 → S3_CALL_FAILED / S3_PARSE_FAILED（两份榜全空，代码不补位）；
                     第 2 步调用 / 解析失败 → 终榜沿用第 1 步只凭表的榜（那份榜也是模型给的），step2_status 如实入档。

通用性声明：本模块的提示词文字只有两个来源——(a) 既有文字原样复用（纯精排的任务说明、顺位段、判读原则前两条与
第三条首版）；(b) 用户 2026-12-06 给定的四条约束（先出榜与缺口分析再调工具、没缺口不调；工具只声明能力边界、模型在
硬预算内自己取舍；取不到就如实降级；拿到后先印证再纠偏）。不含从任何错案反推出来的句子，不含服务名 / 信号名 / 案号 /
门槛；v1 文字在任何一次实测之前冻结。

产物契约 delta_rca.stage3.gap_fine@v1。代码只渲染事实、校验形状、收纳入档：不排序、不判缺口、不下判决。
"""
from __future__ import annotations

import json
from typing import Any

from delta_rca.adapter import SystemAdapter, default_adapter
from delta_rca.policy import DEFAULT_GUARDRAILS
from delta_rca.stage1_nomination.semantic import normalize_name
from delta_rca.stage2_distill.table import TABLE_VIEW

from delta_rca.archive.coarse import require_preorder
from delta_rca.stage3_rerank.contract import GAP_FINE_SCHEMA, S3_NO_SHORTLIST, STEP2_NOT_NEEDED
from delta_rca.archive.fine import CHANGES_CHARS, FINE_HEAD, _ascii, build_fine_table, correction_rule, full_permutation
from delta_rca.stage3_rerank.menu_rerank import _brief, _sum_usage, render_request_block, request_legend
from delta_rca.archive.legacy_rules import RULE_CHANGE_VS_BACKGROUND, RULE_PROPAGATION_DIRECTION
from delta_rca.stage3_rerank.probes import ProbeContext, execute_probe
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED, _usage, extract_json_objects_reverse

GAP_FINE_MODE = "gap_fine"
MAX_GAPS = DEFAULT_GUARDRAILS.max_probes          # 每案最多写几条缺口（一条缺口至多对应一次补查）
MAX_REQUESTS = DEFAULT_GUARDRAILS.max_probes      # 每案最多补查几条（一条 = 一条缺口 × 一个数据族）
TOOLS = ("inside_state", "logs", "edge")          # 工具词表的提示顺序；可声明哪些由 declared_tools 按数据源决定
_PROBES = {"logs": "probe_new_logs", "edge": "probe_edge_detail"}   # 工具 → 既有探针名

GAP_TEXT_CHARS = 400         # 缺口两段文字的入档上限（工程预算，字符）
READING_CHARS = 500          # 核对文字的入档上限
REASON_CHARS = 200           # 取不到的原因入档上限

READ_NOTE = (
    "Requested facts: each block gives facts that are not in the table, for one candidate or for one call between two "
    "listed candidates, and belongs to the gap it was requested for. Check each gap against its requested facts before "
    "changing anything: say which of the two candidates the facts put on the driving side and which on the dragged "
    "side, naming the facts. A gap stays unsettled when its facts are unavailable, say nothing about the pair, or "
    "point to both sides. A candidate that was requested is not stronger for having been requested, and a candidate "
    "that was not requested is not weaker for that. Change your order from the table alone only between the two "
    "candidates of a gap that the facts settle; keep every other position.\n"
)

_TOOL_TEXT = {
    "inside_state": (
        '   - {{"tool": "inside_state", "service": "<candidate>"}}: what is happening inside that candidate\'s own '
        'service that the table does not show, for the categories it reports ({groups}), in the notation of column '
        '6; answers that there is no data for a candidate that reports none.\n'
    ),
    "logs": (
        '   - {{"tool": "logs", "service": "<candidate>"}}: the warning and error log templates of that candidate: how '
        'often each template occurs in each window, whether it is new in the fault window, and when it was first seen '
        'relative to the start of the fault window; template text is kept verbatim; answers with the row counts when the '
        'candidate logged nothing at warning level or above in either window.\n'
    ),
    "edge": (
        '   - {{"tool": "edge", "src": "<candidate>", "dst": "<candidate>"}}: the call from src to dst as observed by '
        'src: span and error counts and error rates in each window, when the first error occurred relative to the '
        'start of the fault window, latency percentiles, and the error groups; answers that there are no direct spans '
        'when no such call was recorded.\n'
    ),
}


def gap_ask(n_gaps: int, n_requests: int) -> str:
    """缺口与补查的机制说明（接在三条判读原则之后）：榜之后写缺口，按缺口补查，没缺口不补，工具是表外事实的唯一来源。"""
    return (
        "\nAfter your ranking, write down what the table leaves undecided, then ask for the facts that would decide "
        "it. A gap is a pair of listed candidates whose order the table does not settle: it does not settle which of "
        "the two drives the change and which is dragged by it. For each gap name the pair, what is open between them, "
        "and one fact that is not in the table and would settle it, including which candidate each outcome would point "
        f"to. Write at most {n_gaps} gaps. Then request facts for your gaps, at most {n_requests} requests: each "
        "request serves one gap and names only the two candidates of that gap. Request nothing when the table already "
        "settles every pair you would name. The tools below are the only sources of facts that are not in the table; "
        "one request returns facts for one candidate or for one call between two candidates, and may answer that it "
        "has no data or is unavailable.\n\n"
    )


def declared_tools(stage2_doc: dict, adapter: SystemAdapter) -> tuple[str, ...]:
    """本案可声明的工具（保持 TOOLS 顺序）。inside_state 只在第二层产物带按需事实、且适配器目录里有按需信号时声明：
    数据源不在就不声明，不猜。"""
    cands = stage2_doc.get("candidates") or []
    has_inside = (bool(cands) and all(isinstance(c, dict) and "on_demand_facts" in c for c in cands)
                  and any(m.on_demand for m in adapter.metrics))
    out = tuple(t for t in TOOLS if t != "inside_state")
    return ("inside_state", *out) if has_inside else out


def tool_lines(stage2_doc: dict, adapter: SystemAdapter) -> str:
    """工具的能力边界，一行一个：查什么对象、返回什么、什么情况下没有内容。类别与说明取自适配器目录，不写在代码里。"""
    lines: list[str] = []
    for tool in declared_tools(stage2_doc, adapter):
        if tool == "inside_state":
            groups = [g for g in adapter.metric_groups if any(m.on_demand and m.group == g for m in adapter.metrics)]
            text = _TOOL_TEXT[tool].format(groups="; ".join(f"{g}: {adapter.metric_groups[g]}" for g in groups))
        else:
            text = _TOOL_TEXT[tool].format()
        lines.append(text)
    return "Tools:\n" + "".join(lines)


def gap_reply(k: int, n_gaps: int, n_requests: int) -> str:
    """第 1 步回复格式：严格 JSON，榜 → 改动说明 → 缺口 → 补查（榜写在缺口之前）。"""
    seats = ", ".join(f'"<service{i}>"' for i in range(1, k + 1))
    return (
        "Reply with strict JSON only (plain text inside strings; no line breaks and no quotation marks inside "
        "strings):\n"
        f'{{"ranking": [{seats}],\n'
        ' "changes": "<one or two sentences: for each position you moved relative to the preliminary order, the numbers '
        'in the rows that justify it; put unchanged if you kept the preliminary order>",\n'
        ' "gaps": [{"between": ["<candidate>", "<candidate>"], "undecided": "<what the table leaves open about which '
        'of the two drives the change and which is dragged>", "settling": "<one fact not in the table that would '
        'settle it, and which candidate each outcome would point to>"}, ...],\n'
        ' "requests": [{"tool": "<one of the tools above>", "gap": <index of the gap it serves, starting at 0>, '
        '"service": "<candidate>"}, {"tool": "edge", "gap": <index of the gap it serves, starting at 0>, '
        '"src": "<candidate>", "dst": "<candidate>"}, ...]}\n'
        f"Rules for the JSON: ranking lists all {k} shortlisted candidates, each exactly once, most likely root cause "
        f"first; gaps names two distinct listed candidates; gaps and requests may be empty lists; at most {n_gaps} "
        f"gaps and at most {n_requests} requests; a request names the gap it serves by its index and only candidates "
        "of that gap, with service for one candidate and src and dst for a call."
    )


def final_reply(n_gaps: int, k: int) -> str:
    """第 2 步回复格式：严格 JSON，逐条核对 → 终榜 → 改动说明（核对写在榜之前）。"""
    seats = ", ".join(f'"<service{i}>"' for i in range(1, k + 1))
    return (
        "Reply with strict JSON only (plain text inside strings; no line breaks and no quotation marks inside "
        "strings):\n"
        '{"checks": [{"gap": <index>, "settled": "<yes | no>", "reading": "<which of the two candidates the requested '
        'facts put on the driving side and which on the dragged side, naming the facts; when not settled, what is '
        'missing>"}, ...],\n'
        f' "ranking": [{seats}],\n'
        ' "changes": "<one or two sentences: for each position you moved relative to your order from the table alone, '
        'the facts that justify it; put unchanged if you kept it>"}\n'
        f"Rules for the JSON: checks has one entry per gap ({n_gaps} here), gap being its index; ranking lists all {k} "
        "shortlisted candidates, each exactly once, most likely root cause first."
    )


def _preliminary_lines(shortlist: list[str], reasons: dict[str, str]) -> list[str]:
    lines = ["Preliminary order from the first pass, with the facts it gave for listing each candidate:"]
    for i, svc in enumerate(shortlist, 1):
        why = " ".join(_ascii(reasons.get(svc) or "").split())
        lines.append(f"{i}. {svc}: {why}" if why else f"{i}. {svc}")
    return lines


def build_gap_rank_prompt(
    table_text: str, shortlist: list[str], reasons: dict[str, str] | None = None, *, tools_text: str,
    max_gaps: int = MAX_GAPS, max_requests: int = MAX_REQUESTS,
) -> str:
    """第 1 步提示词 = 纯精排到第 2 条原则为止的全部文字 + 第三条首版 + 缺口说明 + 工具能力边界 + 回复格式（纯 ASCII）。"""
    if not shortlist:
        raise ValueError("名单为空，无可排列的候选")
    if not tools_text:
        raise ValueError("tools_text 为空：没有任何可声明的补查数据源")
    if max_gaps < 1 or max_requests < 1:
        raise ValueError(f"max_gaps / max_requests 至少为 1：{max_gaps!r} {max_requests!r}")
    body = "\n".join([FINE_HEAD, "", table_text, "", *_preliminary_lines(shortlist, reasons or {})])
    return (
        body
        + "\n\nOrder these candidates, most likely root cause first, following three evidence rules:\n"
        + RULE_CHANGE_VS_BACKGROUND
        + RULE_PROPAGATION_DIRECTION
        + correction_rule(len(shortlist), directness=False)
        + gap_ask(max_gaps, max_requests)
        + tools_text
        + gap_reply(len(shortlist), max_gaps, max_requests)
    )


def fact_header(f: dict) -> str:
    """一条取回事实在提示词里的标题（工具 + 对象）。"""
    if f["tool"] == "edge":
        return f"[edge {f['args']['src']} -> {f['args']['dst']}]"
    return f"[{f['tool']} for {f['args']['service']}]"


def build_gap_final_prompt(
    table_text: str, shortlist: list[str], initial_ranking: list[str], changes: str, gaps: list[dict],
    fact_blocks: list[dict],
) -> str:
    """第 2 步提示词 = 任务说明 + 同一张表 + 模型只凭表写下的榜与改动说明 + 缺口原文 + 取回的事实（取不到也照写）
    + 同三条判读原则 + 读法注 + 回复格式。框架文字纯 ASCII；日志小抄里的模板原文可含非 ASCII。"""
    if len(initial_ranking) != len(shortlist) or set(initial_ranking) != set(shortlist):
        raise ValueError(f"只凭表的榜必须是名单的完整排列：{initial_ranking!r}（名单 {shortlist!r}）")
    lines = [FINE_HEAD, "", table_text, "",
             "Your own order from the table alone, with the changes you made to the preliminary order of the first pass:"]
    lines += [f"{i}. {svc}" for i, svc in enumerate(initial_ranking, 1)]
    lines.append(f"changes: {_ascii(changes) if changes else 'none written'}")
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
    return (
        "\n".join(lines)
        + "\n\nOrder these candidates, most likely root cause first, following three evidence rules:\n"
        + RULE_CHANGE_VS_BACKGROUND
        + RULE_PROPAGATION_DIRECTION
        + correction_rule(len(shortlist), directness=False)
        + READ_NOTE
        + final_reply(len(gaps), len(shortlist))
    )



def _text(v: Any, cap: int) -> str:
    return v.strip()[:cap] if isinstance(v, str) else ""


def _gap_index(v: Any) -> int:
    """缺口序号：非负整数，或纯数字字符串；其余返回 -1。"""
    if isinstance(v, bool):
        return -1
    if isinstance(v, int):
        return v
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return -1


def _keep_gaps(raw_gaps: list, shortlist: list[str], max_gaps: int) -> tuple[list[dict], list[dict]]:
    """缺口逐条规范化（先出榜后补缺口与因果对位精排共用，规则只此一份）：每条取名单内两个不同的候选（between），
    undecided / settling 只收文本（逐条截断）；写坏或超上限的逐条丢弃留痕。返回 (gaps, dropped)。"""
    gaps: list[dict] = []
    dropped: list[dict] = []
    for g in raw_gaps:
        names: list[str] = []
        if isinstance(g, dict) and isinstance(g.get("between"), list):
            for x in g["between"]:
                n = normalize_name(x, shortlist) if isinstance(x, str) else None
                if n is not None and n not in names:
                    names.append(n)
        if not isinstance(g, dict):
            dropped.append({"kind": "gap", "item": _brief(g), "reason": "shape"})
        elif len(names) != 2:
            dropped.append({"kind": "gap", "item": _brief(g), "reason": "between"})
        elif len(gaps) >= max_gaps:
            dropped.append({"kind": "gap", "item": _brief(g), "reason": "cap"})
        else:
            gaps.append({"between": names, "undecided": _text(g.get("undecided"), GAP_TEXT_CHARS),
                         "settling": _text(g.get("settling"), GAP_TEXT_CHARS)})
    return gaps, dropped


def _keep_requests(raw_reqs: list, tools: tuple[str, ...], gaps: list[dict], max_requests: int) -> tuple[list[dict], list[dict]]:
    """补查请求逐条规范化（两个模式共用，规则只此一份）：每条须工具在声明之列、挂在一条留下的缺口上、只点该缺口的
    那两个候选（edge 给 src 与 dst 且两端不同，其余给 service）、不重复、不超上限；不合规的逐条丢弃留痕，
    reason 说明是哪一条。返回 (requests, dropped)。"""
    reqs: list[dict] = []
    dropped: list[dict] = []
    for r in raw_reqs:
        if not isinstance(r, dict):
            dropped.append({"kind": "request", "item": _brief(r), "reason": "shape"})
            continue
        tool = str(r.get("tool") or "").strip().lower()
        gi = _gap_index(r.get("gap"))
        reason = ""
        args: dict[str, str] | None = None
        if tool not in tools:
            reason = "tool"
        elif not 0 <= gi < len(gaps):
            reason = "gap"
        else:
            pair = gaps[gi]["between"]
            if tool == "edge":
                a, b = normalize_name(r.get("src"), pair), normalize_name(r.get("dst"), pair)
                if a is not None and b is not None and a != b:
                    args = {"src": a, "dst": b}
            else:
                s = normalize_name(r.get("service"), pair)
                if s is not None:
                    args = {"service": s}
            if args is None:
                reason = "object"
            elif any(x["tool"] == tool and x["args"] == args for x in reqs):
                reason = "duplicate"
            elif len(reqs) >= max_requests:
                reason = "cap"
        if reason:
            dropped.append({"kind": "request", "item": _brief(r), "reason": reason})
        else:
            reqs.append({"tool": tool, "args": args, "gap": gi})
    return reqs, dropped


def _keep_checks(raw_checks: list, n_gaps: int) -> list[dict]:
    """第 2 步核对规范化（两个模式共用，规则只此一份）：每条缺口恰好核对一次；settled 只认 yes（不分大小写；true 也算），
    其余一律按 no；核对文字只收文本（截断）。不合规直接 ValueError。返回按缺口序号排的核对。"""
    by_gap: dict[int, dict] = {}
    for c in raw_checks:
        gi = _gap_index(c.get("gap")) if isinstance(c, dict) else -1
        if not 0 <= gi < n_gaps:
            raise ValueError(f"核对引用了不存在的缺口：{c!r}（本案 {n_gaps} 条缺口）")
        if gi in by_gap:
            raise ValueError(f"同一条缺口核对两次：第 {gi} 条")
        settled = str(c.get("settled") or "").strip().lower()
        by_gap[gi] = {"gap": gi, "settled": "yes" if settled in ("yes", "true") else "no",
                      "reading": _text(c.get("reading"), READING_CHARS)}
    if len(by_gap) != n_gaps:
        raise ValueError(f"核对没有覆盖每条缺口：缺 {[i for i in range(n_gaps) if i not in by_gap]}")
    return [by_gap[i] for i in range(n_gaps)]


def parse_gap_rank(
    text: str, shortlist: list[str], tools: tuple[str, ...], *, max_gaps: int = MAX_GAPS, max_requests: int = MAX_REQUESTS,
) -> tuple[list[str], str, list[dict], list[dict], list[dict]]:
    """逆向多候选解析第 1 步回复 {"ranking", "changes"?, "gaps", "requests"}：优先取最后一个「榜是名单完整排列、
    gaps 与 requests 都是列表」的 JSON。

    gaps 每条取名单内两个不同的候选（between），undecided / settling 只收文本（逐条截断）；写坏或超上限的缺口逐条
    丢弃留痕。requests 每条须：工具在声明之列、挂在一条留下的缺口上、只点该缺口的那两个候选（edge 给 src 与 dst 且
    两端不同，其余给 service）、不重复、不超上限；不合规的逐条丢弃留痕，kind / reason 说明是哪一条、为什么。
    返回 (ranking, changes, gaps, requests, dropped)。"""
    if not shortlist:
        raise ValueError("名单为空，无可排列的候选")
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
            last_err = ValueError("缺 gaps / requests 列表（没有缺口、不补查时写空列表）")
            continue
        gaps, dropped = _keep_gaps(raw_gaps, shortlist, max_gaps)
        reqs, dropped_reqs = _keep_requests(raw_reqs, tools, gaps, max_requests)
        ch = obj.get("changes")
        return ranking, (str(ch).strip()[:CHANGES_CHARS] if isinstance(ch, str) else ""), gaps, reqs, dropped + dropped_reqs
    raise ValueError(f"无满足契约的第 1 步 JSON（榜须是名单的完整排列、gaps 与 requests 须是列表；{last_err}）：{text[:120]!r}")


def parse_gap_final(text: str, shortlist: list[str], n_gaps: int) -> tuple[list[dict], list[str], str]:
    """逆向多候选解析第 2 步回复 {"checks", "ranking", "changes"?}：优先取最后一个「核对覆盖每条缺口恰好一次、
    榜是名单完整排列」的 JSON。核对按 _keep_checks 规范化（settled 只认 yes，true 也算，其余按 no）。
    返回 (checks 按缺口序号排, ranking, changes)。"""
    if not shortlist:
        raise ValueError("名单为空，无可排列的候选")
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
        ch = obj.get("changes")
        return checks, ranking, (str(ch).strip()[:CHANGES_CHARS] if isinstance(ch, str) else "")
    raise ValueError(f"无满足契约的第 2 步 JSON（核对须覆盖每条缺口、榜须是名单的完整排列；{last_err}）：{text[:120]!r}")


def run_request(req: dict, *, by_svc: dict[str, dict], adapter: SystemAdapter, probe_ctx: ProbeContext | None) -> dict:
    """执行一条补查：只取数与渲染，不判读。返回一条事实记录 {tool, args, gap, status, text, ...}：
    status=ok（取到，含「该对象没有数据」这种如实回答）或 unavailable（数据源取不到，原因入档，原样交给模型）。"""
    tool, args = req["tool"], req["args"]
    out: dict[str, Any] = {"tool": tool, "args": dict(args), "gap": req["gap"], "status": "unavailable", "text": ""}
    try:
        if tool == "inside_state":
            block = render_request_block(by_svc[args["service"]], adapter)     # 与点名补查同一渲染：记法、尺子、预算同第 6 列
            legend = request_legend([block], adapter)
            out.update(status="ok", text=block["text"] + (f"\n{legend}" if legend else ""),
                       meta={"moved": int(block["moved"])})
        else:
            if probe_ctx is None:
                raise ValueError("no data source configured for this run")
            res = execute_probe(probe_ctx, _PROBES[tool], args)
            mode = str(res.get("mode") or "")
            if tool == "logs":                                   # 供评价侧数「取回的内容有没有东西」（不进提示词）
                meta: dict[str, Any] = {"changed_templates": len(res.get("items") or [])}
            else:
                st = res.get("stats") or {}
                meta = {"spans": [int((st.get(w) or {}).get("total") or 0) for w in ("base", "fault")]}
            out.update(text=str(res["summary"]), mode=mode, meta=meta)
            if mode == "unavailable":
                out["error"] = str(res["summary"])[:REASON_CHARS]
            else:
                out["status"] = "ok"
    except Exception as ex:                                   # 数据源取不到不中断本案：如实记状态，原因入档
        out.update(status="unavailable", error=repr(ex)[:REASON_CHARS],
                   text="unavailable (the request could not be completed)")
    return out


def environment_note(n_unavailable: int, n_executed: int) -> str:
    """整轮补查取不到数据的小结文字；没有取不到的返回空串。"""
    if n_executed <= 0 or n_unavailable <= 0:
        return ""
    return f"补查取不到数据 {n_unavailable}/{n_executed} 条"


def require_environment(n_unavailable: int, n_executed: int) -> None:
    """整轮执行的补查全部取不到 = 数据源不可用（不是补查实测）：收尾时报错，产物已落盘。"""
    if n_executed > 0 and n_unavailable == n_executed:
        raise ValueError(f"本轮执行的 {n_executed} 条补查全部取不到数据（unavailable）：数据源不可用，结果不能当作补查实测")


def rerank_gap_fine_llm(
    stage2_doc: dict, coarse_doc: dict, llm_fn, *, probe_ctx: ProbeContext | None = None,
    adapter: SystemAdapter | None = None, max_gaps: int = MAX_GAPS, max_requests: int = MAX_REQUESTS,
) -> dict:
    """单案「先出榜、后补缺口」精排：只在粗选名单内定最终名次（两份榜都由模型给出，代码只做形状校验与收纳）。"""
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
        "shortlist": shortlist, "initial_ranking": [], "ranking": [], "gaps": [], "requests": [],
        "rejected_requests": [], "facts": [], "checks": [], "step2_status": STEP2_NOT_NEEDED,
        "supplemented": False, "usage": {}, "prompt_chars": 0, "table_chars": 0, "llm_calls": 0,
    }
    if coarse_doc.get("status") != S3_OK or not shortlist:
        return {**base, "status": S3_NO_SHORTLIST}
    tbl = build_fine_table(stage2_doc, shortlist)           # 名单含池外服务 / 名单内无行：在此报错，不调模型
    p1 = build_gap_rank_prompt(tbl["text"], shortlist, coarse_doc.get("reasons") or {},
                               tools_text=tool_lines(stage2_doc, adp), max_gaps=max_gaps, max_requests=max_requests)
    base.update(prompt_chars=len(p1), table_chars=tbl["chars"], llm_calls=1)

    # 第 1 步：只凭表出榜，榜后写缺口与补查
    try:
        raw1, u1_raw = llm_fn(p1)
    except Exception as ex:
        return {**base, "status": S3_CALL_FAILED, "error": f"step1:{repr(ex)[:180]}"}
    u1 = _usage(u1_raw)
    try:
        initial, changes, gaps, requests, dropped = parse_gap_rank(
            raw1, shortlist, tools, max_gaps=max_gaps, max_requests=max_requests)
    except (ValueError, json.JSONDecodeError) as ex:
        return {**base, "status": S3_PARSE_FAILED, "usage": u1, "error": f"step1_parse:{repr(ex)[:180]}",
                "raw_head": str(raw1)[:300]}
    meta: dict[str, Any] = {**base, "status": S3_OK, "usage": u1, "initial_ranking": initial, "gaps": gaps,
                            "requests": requests, "rejected_requests": dropped}
    if changes:
        meta["changes"] = changes
    if not requests:                                        # 没有缺口、或补查全被丢弃：1 次调用结束，终榜 = 只凭表的榜
        return {**meta, "ranking": list(initial)}

    # 取数：每条补查一条事实记录（取不到也是客观状态）
    by_svc = {c["service"]: c for c in stage2_doc["candidates"]}
    facts = [run_request(r, by_svc=by_svc, adapter=adp, probe_ctx=probe_ctx) for r in requests]
    meta.update(facts=facts, supplemented=True)
    p2 = build_gap_final_prompt(tbl["text"], shortlist, initial, changes, gaps, facts)
    meta.update(prompt_chars=len(p1) + len(p2), llm_calls=2)

    # 第 2 步：逐条对位后再出榜（第 2 步失败 = 沿用只凭表的榜，如实入档）
    try:
        raw2, u2_raw = llm_fn(p2)
    except Exception as ex:
        return {**meta, "ranking": list(initial), "step2_status": S3_CALL_FAILED, "error": f"step2:{repr(ex)[:180]}"}
    u_tot = _sum_usage(u1, _usage(u2_raw))
    try:
        checks, final, final_changes = parse_gap_final(raw2, shortlist, len(gaps))
    except (ValueError, json.JSONDecodeError) as ex:
        return {**meta, "ranking": list(initial), "step2_status": S3_PARSE_FAILED, "usage": u_tot,
                "error": f"step2_parse:{repr(ex)[:180]}", "raw_head": str(raw2)[:300]}
    out = {**meta, "ranking": final, "checks": checks, "step2_status": S3_OK, "usage": u_tot}
    if final_changes:
        out["final_changes"] = final_changes
    return out


def gap_fine_doc(stage2_doc: dict, res: dict, *, model: str = "") -> dict:
    """把单案结果整成产物文档（schema = delta_rca.stage3.gap_fine@v1）。"""
    doc: dict[str, Any] = {
        "schema": GAP_FINE_SCHEMA, "session_id": stage2_doc["session_id"],
        "mode": GAP_FINE_MODE, "model": model, "k": res["k"],
        "table_order": res["table_order"], "table_view": res["table_view"],
        "pool_services": list(stage2_doc["pool_services"]),
        "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
        "coarse_status": res["coarse_status"], "coarse_model": res["coarse_model"],
        "shortlist": res["shortlist"], "initial_ranking": res["initial_ranking"],
        "gaps": res["gaps"], "requests": res["requests"], "rejected_requests": res["rejected_requests"],
        "facts": res["facts"], "checks": res["checks"], "ranking": res["ranking"],
        "status": res["status"], "step2_status": res["step2_status"], "supplemented": res["supplemented"],
        "usage": res["usage"], "prompt_chars": res["prompt_chars"], "table_chars": res["table_chars"],
        "llm_calls": res["llm_calls"],
    }
    for opt in ("changes", "final_changes", "error", "raw_head"):
        if opt in res:
            doc[opt] = res[opt]
    return doc
