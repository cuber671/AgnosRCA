"""第三层「先出榜、后补缺口」精排（gap_fine）单元测试（delta_rca；全离线，零 LLM / ES / Prom / GT）。

锁语义：
- 第 1 步提示词 = 纯精排的任务说明 + 精排表 + 初步顺位与入选事实 + 三条判读原则（前两条与一次过堂字节级相同，
  第三条与纯精排首版字节级相同、不含对着错案加的「直接性」一句）+ 缺口与工具说明 + 回复格式；榜写在缺口之前；
- 工具声明的是能力边界（查什么对象、返回什么、什么情况下没有内容），全部取自适配器目录与第二层产物：
  快照里没有按需事实就不声明 inside_state；代码里不出现目录的信号名 / 类别名；
- 缺口只写名单内两个候选；补查必须挂在一条缺口上、只点该缺口的那两个候选、不超预算；非法补查逐条丢弃留痕；
- 数据源取不到是客观状态（unavailable），原样交给模型，本案不报错；第 2 步调用 / 解析失败时沿用第 1 步的表内榜
  （那份榜也是模型给的），并如实入档 step2_status；
- 第 2 步回复先逐条对位（每条缺口一条核对），再出榜；核对没覆盖每条缺口按解析失败处理；
- 产物契约 delta_rca.stage3.gap_fine@v1 与其它产物互相不可冒充；代码不排序、不判缺口、零浮点字面量、GT 盲；
- 提示词纯 ASCII、零判决词。
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.adapter import default_adapter                                            # noqa: E402
from delta_rca.archive import gap_fine
from delta_rca.archive import run_stage3_legacy as run_stage3                                 # noqa: E402
from delta_rca.archive.run_stage3_legacy import run_stage3_case                           # noqa: E402
from delta_rca.archive.coarse import shortlist_doc                                 # noqa: E402
from delta_rca.stage3_rerank.contract import (                                           # noqa: E402
    CAUSAL_FINE_MODES,
    FINE_MENU_MODES, FINE_MODES, GAP_FINE_MODES, GAP_FINE_SCHEMA, HYPO_FINE_MODES, RANKING_MODES,
    REQUEST_TOOLS, SHORTLIST_MODES, VALID_MODES, validate_fine, validate_fine_menu, validate_gap_fine,
    validate_hypo_fine, validate_ranking, validate_shortlist,
)
from delta_rca.archive.fine import (                                               # noqa: E402
    DIRECTNESS_NOTE, FINE_HEAD, build_fine_prompt, build_fine_table, correction_rule, fine_rule,
)
from delta_rca.archive.gap_fine import (                                           # noqa: E402
    GAP_FINE_MODE, MAX_GAPS, MAX_REQUESTS, READ_NOTE, TOOLS, build_gap_final_prompt, build_gap_rank_prompt,
    declared_tools, final_reply, gap_ask, gap_fine_doc, gap_reply, parse_gap_final, parse_gap_rank,
    rerank_gap_fine_llm, tool_lines,
)
from delta_rca.archive.legacy_rules import RULE_CHANGE_VS_BACKGROUND, RULE_PROPAGATION_DIRECTION  # noqa: E402
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED        # noqa: E402

VERDICT_WORDS = ("NEW", "SURGE", "ZERO_DIP", "SATURATION", "DROP", "CHRONIC", "QUIET", "NO_DATA", "FLAT",
                 "STRONG_DELTA", "MODERATE_DELTA", "VICTIM_ONLY", "pre-existing", "mild-rise",
                 "rate-insignificant", "no-baseline", "in_err", "out_err", "own_NEW", "UP", "DOWN")


def _verdict_hits(text: str) -> list[str]:
    hits = [w for w in VERDICT_WORDS if re.search(rf"(?<![A-Za-z_]){re.escape(w)}(?![A-Za-z_])", text)]
    return hits + (["chronic"] if "chronic" in text.lower() else [])


def _met(sig, base, fault, change, **extra):
    d = {"signal": sig, "unit": "", "modality": "metric", "status": "CHANGED", "base": base, "fault": fault,
         "ratio": fault / base if base else None, "change": change, "from_zero": False}
    d.update(extra)
    return d


def _dip(sig="up_status"):
    return {"signal": sig, "unit": "bool", "modality": "metric", "status": "ZERO_DIP", "base": 1.0, "fault": 0.0,
            "fault_min": 0.0, "fault_max": 0.0, "ratio": 0.0, "change": -1.0, "from_zero": False}


def _edge(caller, callee, base=100, fault=500, change=4.0, **extra):
    e = {"caller": caller, "callee": callee, "kind": "latency", "unit": "ms", "status": "CHANGED",
         "base": base, "fault": fault, "ratio": fault / base, "change": change, "from_zero": False}
    e.update(extra)
    return e


def _cand(svc, own=(), e_in=(), e_out=()):
    return {
        "service": svc, "role": "business",
        "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                   "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2, "topo_tag": "origin-like"},
        "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": 4 + len(own),
        "own_deltas": list(own), "magnitudes": {s["signal"]: s["change"] for s in own},
        "edges_in_new": list(e_in), "edges_out_new": list(e_out),
    }


_ON_DEMAND = [
    {"signal": "process_cpu", "modality": "metric", "unit": "ratio", "status": "CHANGED", "base": 0.03, "fault": 0.05,
     "ratio": 1.9, "change": 0.9, "magnitude": 0.9, "from_zero": False},
    {"signal": "executor_queued", "modality": "metric", "unit": "", "status": "CHANGED", "base": 0.0, "fault": 4.0,
     "ratio": None, "change": 0.0, "magnitude": None, "from_zero": True},
    {"signal": "jvm_heap_used", "modality": "metric", "unit": "ratio", "status": "FLAT", "base": 0.4, "fault": 0.41,
     "ratio": 1.0, "change": 0.02, "magnitude": 0.02, "from_zero": False},
]


def _s2_doc(on_demand=False):
    cands = [
        _cand("svc-a", own=[_met("http_latency_p95", 0.5, 4.7, 8.1)], e_out=[_edge("svc-a", "svc-c", change=12.0)]),
        _cand("svc-b", own=[_dip()], e_in=[_edge("svc-a", "svc-b", kind="error")]),
        _cand("svc-c", own=[_met("threads_running", 10.0, 30.0, 2.0)], e_in=[_edge("svc-a", "svc-c", change=12.0)]),
        _cand("svc-d"),
        _cand("svc-e", own=[_met("cpu_throttling", 0.0, 0.06, 0.06, from_zero=True)]),
        _cand("svc-f", own=[_met("http_error_rate", 0.01, 0.05, 4.3)], e_out=[_edge("svc-f", "svc-a")]),
        _cand("svc-g"),
    ]
    if on_demand:
        for c in cands:
            c["on_demand_facts"] = [dict(f) for f in _ON_DEMAND] if c["service"] in ("svc-a", "svc-b") else []
    return {
        "session_id": "session-888888",
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": 6, "k": len(cands),
        "stage1_gates": {"agree_top1": False, "n_paths_top1": 1},
        "stage1_prior_order": [c["service"] for c in cands],
        "pool_services": [c["service"] for c in cands],
        "added_services": [], "candidates": cands,
        "active_edges": [], "edge_magnitudes": {}, "flat_total": 0,
        "config": {"guardrails": {"min_points": 2}},
    }


# 初步顺位故意与池序不同：svc-f / svc-c 不在名单里
SHORTLIST = ["svc-a", "svc-d", "svc-g", "svc-b", "svc-e"]
REASONS = {"svc-a": "http_latency_p95 rose 8.1x scale", "svc-b": "up_status reached 0",
           "svc-e": "cpu_throttling appeared from 0"}
INITIAL = ["svc-b", "svc-a", "svc-e", "svc-g", "svc-d"]
GAPS = [{"between": ["svc-b", "svc-a"], "undecided": "which of the two drives the change and which is dragged",
         "settling": "when the first error on the call between them occurred; earlier on svc-b side points to svc-b"}]
REQS = [{"tool": "logs", "gap": 0, "service": "svc-b"}, {"tool": "edge", "gap": 0, "src": "svc-a", "dst": "svc-b"}]
FINAL = ["svc-a", "svc-b", "svc-e", "svc-g", "svc-d"]
CHECKS = [{"gap": 0, "settled": "yes", "reading": "svc-b error template from 0 first +4.0s: svc-b drives, svc-a is dragged"}]
LOG_TEXT = "[logs:svc-b] templates 0 -> 1; rows 0 -> 3\n  - ERR from 0 (0->3, z1.7) first +4.0s: something failed"
EDGE_TEXT = ("[edge:svc-a->svc-b] observed by svc-a (caller side) | spans 10->12 | err 0(0.0%)->5(41.7%) first +4.0s\n"
             "  lat p50 10ms->20ms, p95 50ms->300ms, p99 80ms->900ms, max 90ms->1200ms")


def _coarse(doc, **over):
    # 初排存档按 shortlist@v2 造：名单 = 表内全部候选（夹具里把 SHORTLIST 当作「表内有谁」）；精排函数只吃名单，不看表的大小
    res = {"table_order": "pool", "table_view": "facts", "prompt_chars": 10, "table_chars": 10,
           "status": S3_OK, "table_services": SHORTLIST, "shortlist": SHORTLIST, "appended": [],
           "repair": {"unknown": [], "duplicates": 0}, "reasons": REASONS, "usage": {}}
    res.update(over)
    return shortlist_doc(doc, res, model="fake", k=5)


def _reply1(**over) -> str:
    obj = {"ranking": INITIAL, "changes": "svc-b to the top: up_status reached 0", "gaps": GAPS, "requests": REQS}
    obj.update(over)
    return json.dumps(obj)


def _reply2(**over) -> str:
    obj = {"checks": CHECKS, "ranking": FINAL, "changes": "kept: no gap settled"}
    obj.update(over)
    return json.dumps(obj)


def _fake_probe(ctx, tool, args):
    if tool == "probe_new_logs":
        return {"tool": tool, "service": args["service"], "view": "digest", "mode": "own", "items": [],
                "templates": [0, 1], "summary": LOG_TEXT.replace("svc-b", args["service"])}
    return {"tool": tool, "src": args["src"], "dst": args["dst"], "view": "digest", "mode": "edge", "stats": {},
            "summary": EDGE_TEXT.replace("svc-a", args["src"]).replace("svc-b", args["dst"])}


def _never(p):
    raise AssertionError("不应调用模型")


def _never_probe(ctx, tool, args):
    raise AssertionError("不应取数")


# ---- 1. 提示词 ----

def test_gap_rank_prompt_is_plain_fine_plus_gap_and_tool_section_with_the_ranking_first():
    doc = _s2_doc()
    tbl = build_fine_table(doc, SHORTLIST)["text"]
    p = build_gap_rank_prompt(tbl, SHORTLIST, REASONS, tools_text=tool_lines(doc, default_adapter()),
                              max_gaps=MAX_GAPS, max_requests=MAX_REQUESTS)
    plain = build_fine_prompt(tbl, SHORTLIST, REASONS)
    head = plain[: plain.index(fine_rule(len(SHORTLIST)))]                 # 纯精排到第 2 条原则为止的前缀
    rule3 = correction_rule(len(SHORTLIST), directness=False)
    assert p.startswith(head + rule3)                                        # 表、顺位、前两条原则逐字节相同
    assert DIRECTNESS_NOTE not in p                                          # 对着错案加的那句不带进来
    tail = p[len(head) + len(rule3):]
    assert tail.startswith(gap_ask(MAX_GAPS, MAX_REQUESTS))                 # 榜之后才写缺口
    ask, tools, reply = gap_ask(MAX_GAPS, MAX_REQUESTS), tool_lines(doc, default_adapter()), gap_reply(5, MAX_GAPS, MAX_REQUESTS)
    at = [tail.index(x[:40]) for x in (ask, tools, reply)]
    assert at == sorted(at) and len(set(at)) == 3                            # 缺口说明 → 工具 → 回复格式
    assert p.endswith(reply) and p.startswith(FINE_HEAD) and "svc-f | " not in p
    # 回复格式：榜 → 改动说明 → 缺口 → 补查；缺口 / 补查可以为空
    keys = ['"ranking"', '"changes"', '"gaps"', '"requests"']
    assert [reply.index(x) for x in keys] == sorted(reply.index(x) for x in keys)
    for must in ("Request nothing", '"between"', '"undecided"', '"settling"', '"gap"', "unavailable",
                 f"at most {MAX_GAPS}", f"at most {MAX_REQUESTS}"):
        assert must in p, must
    body = build_gap_rank_prompt("TABLE", SHORTLIST, {}, tools_text=tool_lines(doc, default_adapter()),
                                 max_gaps=MAX_GAPS, max_requests=MAX_REQUESTS)
    assert all(ord(ch) < 128 for ch in body) and _verdict_hits(body) == []
    with pytest.raises(ValueError):
        build_gap_rank_prompt("T", [], {}, tools_text="Tools:\n")


def test_tool_lines_state_capability_boundaries_from_the_catalog_and_the_snapshot():
    plain, rich = _s2_doc(), _s2_doc(on_demand=True)
    adp = default_adapter()
    assert TOOLS == ("inside_state", "logs", "edge")
    assert declared_tools(plain, adp) == ("logs", "edge")                   # 快照里没有按需事实就不声明
    assert declared_tools(rich, adp) == ("inside_state", "logs", "edge")
    lines = tool_lines(rich, adp)
    for tool, args in (("inside_state", ('"service"',)), ("logs", ('"service"',)), ("edge", ('"src"', '"dst"'))):
        assert f'{{"tool": "{tool}"' in lines, tool
        assert all(a in lines for a in args), args
    on_demand_groups = [g for g in adp.metric_groups if any(m.on_demand and m.group == g for m in adp.metrics)]
    assert on_demand_groups and all(g in lines for g in on_demand_groups)  # 能查什么取自目录，不写在代码里
    assert all(ord(ch) < 128 for ch in lines)
    assert "inside_state" not in tool_lines(plain, adp)
    with pytest.raises(ValueError, match="tools_text"):
        build_gap_rank_prompt("T", SHORTLIST, {}, tools_text="", max_gaps=1, max_requests=1)


def test_gap_final_prompt_shows_own_order_gaps_as_written_and_requested_facts_then_asks_to_check():
    doc = _s2_doc()
    tbl = build_fine_table(doc, SHORTLIST)["text"]
    facts = [
        {"tool": "logs", "args": {"service": "svc-b"}, "gap": 0, "status": "ok", "text": LOG_TEXT},
        {"tool": "edge", "args": {"src": "svc-a", "dst": "svc-b"}, "gap": 0, "status": "unavailable", "text": "x"},
    ]
    p = build_gap_final_prompt(tbl, SHORTLIST, INITIAL, "svc-b to the top", GAPS, facts)
    assert p.startswith(FINE_HEAD) and tbl in p
    i_table, i_order, i_gap, i_fact, i_rule, i_note, i_reply = (
        p.index(tbl), p.index("Your own order from the table alone"), p.index("gap 0, between svc-b and svc-a"),
        p.index("# Requested facts"), p.index("following three evidence rules"), p.index(READ_NOTE), p.index(final_reply(1, 5)))
    assert i_table < i_order < i_gap < i_fact < i_rule < i_note < i_reply           # 先对位（读缺口与事实），后出榜
    assert "\n".join(f"{i}. {s}" for i, s in enumerate(INITIAL, 1)) in p and "svc-b to the top" in p
    assert GAPS[0]["undecided"] in p and GAPS[0]["settling"] in p                  # 第 1 步写下的缺口原样带过来
    assert "[logs for svc-b]" in p and "[edge svc-a -> svc-b]" in p
    assert all(ln.strip() in p for ln in LOG_TEXT.splitlines())                 # 小抄逐行带进第 2 步
    assert "unavailable" in p                                                     # 取不到 = 客观状态，照样给模型看
    assert RULE_CHANGE_VS_BACKGROUND in p and RULE_PROPAGATION_DIRECTION in p
    assert correction_rule(len(SHORTLIST), directness=False) in p and DIRECTNESS_NOTE not in p
    assert all(ord(ch) < 128 for ch in p) and _verdict_hits(p) == []
    for must in ("not stronger for having been requested", "not weaker for that", "keep every other position"):
        assert must in READ_NOTE, must
    with pytest.raises(ValueError):
        build_gap_final_prompt("T", SHORTLIST, INITIAL[:4], "", GAPS, facts)       # 榜必须是名单的完整排列


# ---- 2. 解析 ----

def test_parse_gap_rank_requires_a_full_permutation_and_ties_requests_to_gaps():
    rk, ch, gaps, reqs, dropped = parse_gap_rank(_reply1(), SHORTLIST, ("logs", "edge"), max_gaps=2, max_requests=2)
    assert rk == INITIAL and ch == "svc-b to the top: up_status reached 0" and gaps == GAPS
    assert reqs == [{"tool": "logs", "args": {"service": "svc-b"}, "gap": 0},
                    {"tool": "edge", "args": {"src": "svc-a", "dst": "svc-b"}, "gap": 0}] and dropped == []
    # 没有缺口、没有补查：合法（空列表）
    rk, ch, gaps, reqs, dropped = parse_gap_rank(json.dumps({"ranking": INITIAL, "gaps": [], "requests": []}), SHORTLIST, TOOLS)
    assert rk == INITIAL and gaps == reqs == dropped == [] and ch == ""
    # 名称规范化、缺口文字只收字符串并截断、大小写不敏感的工具名
    messy = {"ranking": ["Svc-B", "SVC-A", "svc-e", "svc_g", "svc-d"], "gaps": [
        {"between": ["svc-a", "svc-b", "svc-a"], "undecided": "x" * 999, "settling": 7}],
        "requests": [{"tool": " Edge ", "gap": "0", "src": "svc-b", "dst": "svc-a"}]}
    rk, ch, gaps, reqs, dropped = parse_gap_rank(json.dumps(messy), SHORTLIST, TOOLS, max_gaps=2, max_requests=2)
    assert rk == INITIAL and [g["between"] for g in gaps] == [["svc-a", "svc-b"]]
    assert len(gaps[0]["undecided"]) == gap_fine.GAP_TEXT_CHARS and gaps[0]["settling"] == ""
    assert reqs == [{"tool": "edge", "args": {"src": "svc-b", "dst": "svc-a"}, "gap": 0}]
    # 榜不是名单的完整排列 / 缺键 → 解析失败（代码不补位）
    for bad in ({"gaps": [], "requests": []}, {"ranking": INITIAL[:4], "gaps": [], "requests": []},
                {"ranking": [*INITIAL[:4], "svc-f"], "gaps": [], "requests": []},
                {"ranking": INITIAL, "requests": []}, {"ranking": INITIAL, "gaps": {}, "requests": []},
                {"ranking": INITIAL, "gaps": []}, {"ranking": INITIAL, "gaps": [], "requests": {}}, "not json"):
        with pytest.raises(ValueError):
            parse_gap_rank(json.dumps(bad) if isinstance(bad, dict) else bad, SHORTLIST, TOOLS)
    with pytest.raises(ValueError):
        parse_gap_rank(_reply1(), [], TOOLS)


def test_parse_gap_rank_drops_illegal_requests_and_gaps_with_a_trace():
    two = [{"between": ["svc-b", "svc-a"], "undecided": "d1", "settling": "s1"},
           {"between": ["svc-b", "svc-e"], "undecided": "d2", "settling": "s2"}]
    reqs = [
        {"tool": "inside_state", "gap": 0, "service": "svc-b"},      # 未声明的工具 → tool
        {"tool": "logs", "gap": 5, "service": "svc-b"},              # 缺口序号越界 → gap
        {"tool": "logs", "gap": 0, "service": "svc-e"},              # 不是该缺口那两个候选 → object
        {"tool": "edge", "gap": 0, "src": "svc-a", "dst": "svc-a"},  # 两端相同 → object
        {"tool": "logs", "gap": 0, "service": "svc-f"},              # 名单外 → object
        {"tool": "logs", "gap": 1, "service": "svc-b", "extra": 1},  # 合法
        "logs",                                                       # 形状不对 → shape
        {"tool": "logs", "gap": 1, "service": "svc-b"},               # 重复 → duplicate
        {"tool": "edge", "gap": 1, "src": "svc-b", "dst": "svc-e"},   # 超出预算 → cap
    ]
    rk, ch, gaps, out, dropped = parse_gap_rank(
        json.dumps({"ranking": INITIAL, "gaps": [*two, {"between": ["svc-b"], "undecided": "d3"}], "requests": reqs}),
        SHORTLIST, ("logs", "edge"), max_gaps=2, max_requests=1)
    assert len(gaps) == 2 and out == [{"tool": "logs", "args": {"service": "svc-b"}, "gap": 1}]
    assert [(d["kind"], d["reason"]) for d in dropped] == [
        ("gap", "between"), ("request", "tool"), ("request", "gap"), ("request", "object"), ("request", "object"),
        ("request", "object"), ("request", "shape"), ("request", "duplicate"), ("request", "cap")]
    assert all("item" in d for d in dropped)                            # 坏缺口、坏补查逐条留痕
    # 坏缺口（只点了一个候选）丢弃留痕；全部补查非法 → 按没有补查处理（dropped 留痕），不是解析失败
    rk, ch, gaps, out, dropped = parse_gap_rank(
        json.dumps({"ranking": INITIAL, "gaps": [{"between": ["svc-b"]}], "requests": [{"tool": "logs", "gap": 0, "service": "svc-b"}]}),
        SHORTLIST, ("logs", "edge"))
    assert rk == INITIAL and gaps == [] and out == []
    assert [(d["kind"], d["reason"]) for d in dropped] == [("gap", "between"), ("request", "gap")]


def test_parse_gap_final_requires_one_check_per_gap_before_the_ranking():
    checks, rk, ch = parse_gap_final(_reply2(), SHORTLIST, n_gaps=1)
    assert checks == CHECKS and rk == FINAL and ch.startswith("kept")
    # settled 只认 yes（不分大小写）；核对文字只收字符串并截断
    checks, *_ = parse_gap_final(json.dumps({"checks": [{"gap": "0", "settled": "Yes", "reading": ["x"]}], "ranking": FINAL}), SHORTLIST, 1)
    assert checks == [{"gap": 0, "settled": "yes", "reading": ""}]
    checks, *_ = parse_gap_final(json.dumps({"checks": [{"gap": 0, "settled": "maybe", "reading": "r" * 999}], "ranking": FINAL}), SHORTLIST, 1)
    assert checks[0]["settled"] == "no" and len(checks[0]["reading"]) == gap_fine.READING_CHARS
    for bad in ({"ranking": FINAL},                                    # 没有核对
                {"checks": [], "ranking": FINAL},                      # 核对漏了这条缺口
                {"checks": CHECKS * 2, "ranking": FINAL},              # 同一条缺口核对两次
                {"checks": [{"gap": 3, "settled": "no", "reading": "r"}], "ranking": FINAL},
                {"checks": CHECKS, "ranking": FINAL[:4]},               # 榜不是完整排列
                {"checks": CHECKS, "ranking": [*FINAL[:4], "svc-f"]}, "no json"):
        with pytest.raises(ValueError):
            parse_gap_final(json.dumps(bad) if isinstance(bad, dict) else bad, SHORTLIST, 1)
    # 没有缺口就不会有第 2 步；真给了 n_gaps=0 的回复也要求核对为空
    assert parse_gap_final(json.dumps({"checks": [], "ranking": FINAL}), SHORTLIST, 0)[1] == FINAL
    with pytest.raises(ValueError):
        parse_gap_final(_reply2(), SHORTLIST, 0)


# ---- 3. 单案流程 ----

def test_no_gap_case_ends_after_one_call_with_the_table_only_ranking():
    doc, coarse = _s2_doc(), _coarse(_s2_doc())
    seen = []
    llm = lambda p: (seen.append(p) or _reply1(gaps=[], requests=[]), {"input_tokens": 700, "output_tokens": 120})  # noqa: E731
    d = run_stage3_case(doc, mode=GAP_FINE_MODE, model="fake", llm_fn=llm, coarse_doc=coarse)
    assert d["status"] == S3_OK and d["ranking"] == INITIAL == d["initial_ranking"]
    assert d["gaps"] == [] and d["requests"] == [] and d["facts"] == [] and d["checks"] == []
    assert d["step2_status"] == "NOT_NEEDED" and d["supplemented"] is False and d["llm_calls"] == 1
    assert len(seen) == 1 and d["usage"] == {"in": 700, "out": 120} and d["prompt_chars"] == len(seen[0])
    assert d["changes"] == "svc-b to the top: up_status reached 0" and "final_changes" not in d
    validate_gap_fine(d, doc["pool_services"])


def test_gap_case_runs_the_requested_tools_then_checks_then_reranks(monkeypatch):
    doc, coarse = _s2_doc(), _coarse(_s2_doc())
    calls = []
    monkeypatch.setattr(gap_fine, "execute_probe", lambda ctx, tool, args: (calls.append((tool, args)) or _fake_probe(ctx, tool, args)))
    seen = []

    def llm(p):
        seen.append(p)
        return (_reply1() if len(seen) == 1 else _reply2()), {"input_tokens": 700 * len(seen), "output_tokens": 100}

    d = run_stage3_case(doc, mode=GAP_FINE_MODE, model="fake", llm_fn=llm, coarse_doc=coarse, probe_ctx=object())
    assert d["status"] == S3_OK and d["initial_ranking"] == INITIAL and d["ranking"] == FINAL
    assert d["step2_status"] == "OK" and d["supplemented"] is True and d["llm_calls"] == 2
    assert calls == [("probe_new_logs", {"service": "svc-b"}), ("probe_edge_detail", {"src": "svc-a", "dst": "svc-b"})]
    assert d["gaps"] == GAPS and d["rejected_requests"] == []
    assert [(f["tool"], f["args"], f["gap"], f["status"]) for f in d["facts"]] == [
        ("logs", {"service": "svc-b"}, 0, "ok"), ("edge", {"src": "svc-a", "dst": "svc-b"}, 0, "ok")]
    assert d["facts"][0]["text"] == LOG_TEXT and d["facts"][1]["text"] == EDGE_TEXT
    assert d["checks"] == CHECKS and d["final_changes"] == "kept: no gap settled"
    assert d["usage"] == {"in": 2100, "out": 200} and d["llm_calls"] == 2
    assert d["prompt_chars"] == sum(len(p) for p in seen) and all(ord(ch) < 128 for p in seen for ch in p)
    assert "[logs for svc-b]" in seen[1] and "[edge svc-a -> svc-b]" in seen[1]
    validate_gap_fine(d, doc["pool_services"])
    rec = run_stage3._record(d)
    assert rec["shortlist"] == SHORTLIST and rec["initial_ranking"] == INITIAL and rec["ranking"] == FINAL
    assert rec["llm_calls"] == 2 and rec["n_requests"] == 2 and rec["n_unavailable"] == 0 and rec["n_rejected"] == 0
    assert rec["supplemented"] is True and rec["step2_status"] == "OK" and rec["tools"] == ["logs", "edge"]


def test_unavailable_data_is_handed_to_the_model_as_a_state_and_never_fails_the_case(monkeypatch):
    doc, coarse = _s2_doc(), _coarse(_s2_doc())

    def probe(ctx, tool, args):
        if tool == "probe_new_logs":
            raise OSError("connection refused")
        return {"tool": tool, "src": args["src"], "dst": args["dst"], "view": "digest", "mode": "unavailable",
                "items": [], "summary": f"[edge:{args['src']}->{args['dst']}] traces unavailable (no trace store or query failed)"}

    monkeypatch.setattr(gap_fine, "execute_probe", probe)
    seen = []
    llm = lambda p: (seen.append(p) or (_reply1() if len(seen) == 1 else _reply2(checks=[{"gap": 0, "settled": "no", "reading": "nothing returned"}], ranking=INITIAL, changes="unchanged")),  # noqa: E731
                     {"input_tokens": 5, "output_tokens": 1})
    d = run_stage3_case(doc, mode=GAP_FINE_MODE, model="fake", llm_fn=llm, coarse_doc=coarse, probe_ctx=object())
    assert d["status"] == S3_OK and d["step2_status"] == "OK" and d["llm_calls"] == 2
    assert [f["status"] for f in d["facts"]] == ["unavailable", "unavailable"]
    assert "OSError" in d["facts"][0]["error"] and "unavailable" in d["facts"][0]["text"] and "unavailable" in d["facts"][1]["text"]
    assert d["ranking"] == INITIAL and "traces unavailable" in seen[1]
    rec = run_stage3._record(d)
    assert rec["n_unavailable"] == 2
    assert gap_fine.environment_note(0, 2) == "" and "1/2" in gap_fine.environment_note(1, 2)
    assert gap_fine.environment_note(0, 0) == "" and "2/2" in gap_fine.environment_note(2, 2)
    with pytest.raises(ValueError, match="unavailable"):              # 整轮都取不到 = 环境问题，要响
        gap_fine.require_environment(2, 2)
    for ok in ((0, 2), (1, 2), (0, 0)):
        gap_fine.require_environment(*ok)


def test_step2_failure_keeps_the_table_only_ranking_and_says_so(monkeypatch):
    doc, coarse = _s2_doc(), _coarse(_s2_doc())
    monkeypatch.setattr(gap_fine, "execute_probe", _fake_probe)

    def boom_after_first(p):
        if not boom_after_first.n:
            boom_after_first.n += 1
            return _reply1(), {"input_tokens": 5, "output_tokens": 1}
        raise RuntimeError("timeout")

    boom_after_first.n = 0
    d = rerank_gap_fine_llm(doc, coarse, boom_after_first, probe_ctx=object())
    assert d["status"] == S3_OK and d["ranking"] == INITIAL == d["initial_ranking"]
    assert d["step2_status"] == S3_CALL_FAILED and d["supplemented"] is True and d["llm_calls"] == 2
    assert "step2:" in d["error"] and d["checks"] == [] and len(d["facts"]) == 2 and d["usage"] == {"in": 5, "out": 1}
    # 第 2 步核对没覆盖缺口：解析失败，同样沿用表内榜
    seen = []
    llm = lambda p: (seen.append(p) or (_reply1() if len(seen) == 1 else _reply2(checks=[])), {"input_tokens": 1})  # noqa: E731
    d = rerank_gap_fine_llm(doc, coarse, llm, probe_ctx=object())
    assert d["status"] == S3_OK and d["ranking"] == INITIAL and d["step2_status"] == S3_PARSE_FAILED
    assert "step2_parse:" in d["error"] and d["checks"] == []


def test_step1_failures_are_recorded_empty_and_shortlist_less_cases_make_no_call():
    doc, coarse = _s2_doc(), _coarse(_s2_doc())

    def boom(p):
        raise RuntimeError("timeout")

    fail = rerank_gap_fine_llm(doc, coarse, boom)
    assert fail["status"] == S3_CALL_FAILED and fail["ranking"] == [] and fail["initial_ranking"] == []
    assert fail["llm_calls"] == 1 and fail["step2_status"] == "NOT_NEEDED" and "timeout" in fail["error"]
    bad = rerank_gap_fine_llm(doc, coarse, lambda p: (json.dumps({"ranking": INITIAL[:4], "gaps": [], "requests": []}), {}))
    assert bad["status"] == S3_PARSE_FAILED and bad["ranking"] == [] and bad["initial_ranking"] == []
    nod = run_stage3_case(doc, mode=GAP_FINE_MODE, model="fake", llm_fn=_never,
                          coarse_doc=_coarse(doc, status=S3_PARSE_FAILED, shortlist=[], reasons={}))
    assert nod["status"] == "S3_NO_SHORTLIST" and nod["ranking"] == [] and nod["initial_ranking"] == []
    assert nod["llm_calls"] == 0 and nod["usage"] == {} and nod["prompt_chars"] == 0 and nod["supplemented"] is False
    with pytest.raises(ValueError, match="coarse_doc"):
        run_stage3_case(doc, mode=GAP_FINE_MODE, model="fake", llm_fn=_never)
    with pytest.raises(ValueError, match="session"):
        rerank_gap_fine_llm(doc, {**coarse, "session_id": "session-000000"}, _never)
    with pytest.raises(ValueError, match="候选池外|完整排列"):
        rerank_gap_fine_llm(doc, {**coarse, "shortlist": ["ghost"]}, _never)


def test_all_requests_dropped_means_no_supplement_and_the_drops_are_kept(monkeypatch):
    doc, coarse = _s2_doc(), _coarse(_s2_doc())
    monkeypatch.setattr(gap_fine, "execute_probe", _never_probe)
    off = [{"tool": "logs", "gap": 0, "service": "svc-e"}, {"tool": "metrics", "gap": 0, "service": "svc-b"}]
    seen = []
    llm = lambda p: (seen.append(p) or _reply1(requests=off), {"input_tokens": 1})  # noqa: E731
    d = rerank_gap_fine_llm(doc, coarse, llm, probe_ctx=object())
    assert d["status"] == S3_OK and d["ranking"] == INITIAL and d["llm_calls"] == 1 and len(seen) == 1
    assert d["supplemented"] is False and d["step2_status"] == "NOT_NEEDED" and d["facts"] == []
    assert [(r["kind"], r["reason"]) for r in d["rejected_requests"]] == [("request", "object"), ("request", "tool")]
    assert len(d["gaps"]) == 1


def test_inside_state_request_renders_the_candidates_on_demand_facts_with_the_catalog_legend():
    doc, coarse = _s2_doc(on_demand=True), _coarse(_s2_doc(on_demand=True))
    adp = default_adapter()
    monkey = pytest.MonkeyPatch()
    monkey.setattr(gap_fine, "execute_probe", _never_probe)                  # 节点自身状态不查 ES / Prom
    seen = []
    llm = lambda p: (seen.append(p) or _reply1(requests=[{"tool": "inside_state", "gap": 0, "service": "svc-a"}]),  # noqa: E402, E731
                     {"input_tokens": 1})
    try:
        d = rerank_gap_fine_llm(doc, coarse, llm, adapter=adp)
    finally:
        monkey.undo()
    assert d["facts"][0]["tool"] == "inside_state" and d["facts"][0]["status"] == "ok"
    text = d["facts"][0]["text"]
    assert "process_cpu" in text and "[from 0] executor_queued" in text
    assert "jvm_heap_used" not in text.split("where:")[0]                    # 没变的信号不列，只报条数
    assert adp.spec_by_name["process_cpu"].desc in text                       # 说明取自目录
    assert "1 signal with zero change not listed" in text
    assert "[inside_state for svc-a]" in seen[1] and "inside_state" in seen[0]
    # 不上报按需事实的候选：工具如实回答没有数据，不报错
    block = gap_fine.run_request({"tool": "inside_state", "args": {"service": "svc-d"}, "gap": 0},
                                 by_svc={c["service"]: c for c in doc["candidates"]}, adapter=adp, probe_ctx=None)
    assert block["status"] == "ok" and block["text"].endswith("no data for this candidate")


# ---- 4. 契约 ----

def test_gap_fine_contract_and_other_contracts_stay_separate(monkeypatch):
    doc, coarse = _s2_doc(), _coarse(_s2_doc())
    monkeypatch.setattr(gap_fine, "execute_probe", _fake_probe)
    seen = []

    def llm(p):
        seen.append(p)
        return (_reply1() if len(seen) == 1 else _reply2()), {"input_tokens": 700 * len(seen), "output_tokens": 100}

    d = run_stage3_case(doc, mode=GAP_FINE_MODE, model="fake", llm_fn=llm, coarse_doc=coarse, probe_ctx=object())
    assert d["schema"] == GAP_FINE_SCHEMA and d["mode"] == GAP_FINE_MODE and d["model"] == "fake" and d["k"] == 5
    assert d["coarse_status"] == S3_OK and d["table_view"] == "facts" and d["pool_services"] == doc["pool_services"]
    assert d["table_chars"] == len(build_fine_table(doc, SHORTLIST)["text"])
    validate_gap_fine(d, doc["pool_services"])
    assert VALID_MODES == RANKING_MODES | SHORTLIST_MODES | FINE_MODES | FINE_MENU_MODES | HYPO_FINE_MODES | GAP_FINE_MODES | CAUSAL_FINE_MODES
    assert GAP_FINE_MODES == frozenset({GAP_FINE_MODE}) and REQUEST_TOOLS == frozenset(TOOLS)
    for other in (validate_fine, validate_shortlist, validate_ranking, validate_fine_menu, validate_hypo_fine):
        with pytest.raises(ValueError, match="schema 不符"):
            other(d, doc["pool_services"])
    with pytest.raises(ValueError, match="非法 mode"):
        validate_gap_fine({**d, "mode": "fine"})
    with pytest.raises(ValueError, match="非法 status"):
        validate_gap_fine({**d, "status": "S3_GATED"})
    with pytest.raises(ValueError, match="缺顶层字段"):
        validate_gap_fine({k: v for k, v in d.items() if k != "initial_ranking"}, doc["pool_services"])
    for key, bad in (("initial_ranking", FINAL[:4]), ("ranking", [*FINAL[:4], "svc-f"]), ("ranking", "svc-a"),
                     ("gaps", [{"between": ["svc-b"], "undecided": "", "settling": ""}]),
                     ("gaps", [{"between": ["svc-b", "svc-f"], "undecided": "", "settling": ""}]),
                     ("requests", [{"tool": "metrics", "args": {"service": "svc-b"}, "gap": 0}]),
                     ("requests", [{"tool": "logs", "args": {"service": "svc-e"}, "gap": 0}]),       # 不在该缺口的那两个候选里
                     ("requests", [{"tool": "logs", "args": {"service": "svc-b"}, "gap": 3}]),
                     ("requests", [{"tool": "logs", "args": {"service": "svc-b"}, "gap": 0}] * 2),
                     ("requests", [{"tool": "edge", "args": {"src": "svc-a", "dst": "svc-a"}, "gap": 0}]),
                     ("facts", d["facts"][:1]),                                             # 每条补查必须有一条结果
                     ("facts", [{**d["facts"][0], "status": "maybe"}]),
                     ("facts", [{**d["facts"][0], "text": 5}]),
                     ("checks", []), ("checks", CHECKS * 2), ("checks", [{"gap": 9, "settled": "yes", "reading": ""}]),
                     ("checks", [{"gap": 0, "settled": "perhaps", "reading": ""}]),
                     ("step2_status", "MAYBE"), ("supplemented", "yes")):
        with pytest.raises(ValueError):
            validate_gap_fine({**d, key: bad}, doc["pool_services"])
    # 第 2 步失败：沿用表内榜合法，但不许带着核对记录
    ok_fallback = {**d, "ranking": INITIAL, "checks": [], "step2_status": S3_CALL_FAILED}
    validate_gap_fine(ok_fallback, doc["pool_services"])
    with pytest.raises(ValueError, match="checks"):
        validate_gap_fine({**ok_fallback, "checks": CHECKS}, doc["pool_services"])
    # 第 1 步失败：两份榜、缺口、补查、事实都得是空的
    dead = {**d, "status": S3_PARSE_FAILED, "ranking": [], "initial_ranking": []}
    with pytest.raises(ValueError, match="非空"):
        validate_gap_fine(dead, doc["pool_services"])
    fine_dead = {**dead, "gaps": [], "requests": [], "facts": [], "rejected_requests": [], "checks": [],
                 "step2_status": "NOT_NEEDED", "supplemented": False}
    validate_gap_fine(fine_dead, doc["pool_services"])
    # 名单里有池外服务 / 重复即拒绝（名单长度不再受 k 限制：现行初排的名单 = 表内全部候选）
    for bad_sl in (["ghost"], ["svc-a", "svc-a"]):
        with pytest.raises(ValueError):
            validate_gap_fine({**fine_dead, "shortlist": bad_sl}, doc["pool_services"])
    # 纯精排 / 因果假设精排的产物过不了本契约
    plain = run_stage3_case(doc, mode="fine", model="fake", coarse_doc=coarse, llm_fn=lambda p: (json.dumps({"ranking": FINAL}), {}))
    with pytest.raises(ValueError, match="schema 不符"):
        validate_gap_fine(plain, doc["pool_services"])
    # --mode gap_fine 必须给粗选存档：在任何目录创建 / 密钥读取 / LLM 调用之前就报错
    with pytest.raises(SystemExit):
        run_stage3.main(["--mode", GAP_FINE_MODE, "--stage2-dir", "delta_rca/outputs/stage2_m3_gen_v4",
                         "--out", "delta_rca/outputs/never_gap"])


# ---- 5. 静态锁：代码不排序、不判缺口；零门槛；零系统事实 ----

def test_gap_module_carries_no_ranking_logic_and_no_system_facts():
    path = Path(run_stage3.__file__).with_name("gap_fine.py")
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, float)] == []
    assert "sorted(" not in src and ".sort(" not in src
    adp = default_adapter()
    names = sorted({m.signal for m in adp.metrics} | set(adp.metric_groups))
    lits = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    hit = [s for s in names if any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(s)}(?![A-Za-z0-9_])", t) for t in lits)]
    assert hit == []                                                               # 目录信号名 / 类别名不进算法代码
    assert not any(re.search(r"session-\d", t) for t in lits)                      # 零案号
    for banned in ("ground-truth", "gt_target", "BARO_RECORDS", "inspected_cases"):
        assert banned not in src                                                  # GT 盲；台账不进运行时
    for phrase in (DIRECTNESS_NOTE, fine_rule(5)):                                # 对着错案加的句子不带进来
        assert phrase[:60] not in src


# ---- 6. 跑批入口：完整命令行路径（假传输层 + 合成存档，零网络）----

def _fake_archive(tmp_path, monkeypatch, *, probe):
    """在临时目录里放一份第二层产物与粗选存档；传输层换成脚本化假模型；输出目录守卫指到临时目录。"""
    import types
    doc = _s2_doc()
    s2_dir, coarse_dir = tmp_path / "s2", tmp_path / "coarse"
    s2_dir.mkdir(), coarse_dir.mkdir()
    (s2_dir / "session-888888.json").write_text(json.dumps(doc), encoding="utf-8")
    coarse = _coarse(doc)
    (coarse_dir / "session-888888.json").write_text(json.dumps(coarse, ensure_ascii=False), encoding="utf-8")
    (coarse_dir / "config.json").write_text(json.dumps({"mode": "coarse", "stage2_dir": str(s2_dir)}), encoding="utf-8")
    seen: list[str] = []

    def call_llm(prompt, key, model, effort):
        seen.append(prompt)
        return (_reply1() if len(seen) == 1 else _reply2(ranking=INITIAL, changes="unchanged")), {"input_tokens": 10, "output_tokens": 2}

    monkeypatch.setitem(sys.modules, "run_zeroshot", types.SimpleNamespace(_load_api_key=lambda: "k", call_llm=call_llm))
    monkeypatch.setattr(run_stage3, "_guard_out", lambda p: tmp_path / "out")
    monkeypatch.setattr(run_stage3, "build_es_client", lambda: None)                 # 不连真实数据源
    monkeypatch.setattr(gap_fine, "execute_probe", _fake_probe if probe else _never_probe)
    return s2_dir, coarse_dir, tmp_path / "out", seen


def test_cli_gap_fine_full_path_and_all_unavailable_is_loud(tmp_path, monkeypatch):
    s2_dir, coarse_dir, out, seen = _fake_archive(tmp_path, monkeypatch, probe=False)
    args = ["--coarse-dir", str(coarse_dir), "--out", "ignored", "--mode", GAP_FINE_MODE, "--model", "fake",
            "--workers", "1", "--sessions", "session-888888"]
    with pytest.raises(ValueError, match="unavailable"):              # 数据源没接上：两条补查都取不到 → 收尾报错
        run_stage3.main(args)
    d = json.loads((out / "session-888888.json").read_text(encoding="utf-8"))      # 产物已落盘，本案没报错
    assert d["status"] == S3_OK and d["ranking"] == INITIAL and d["step2_status"] == "OK"
    assert [f["status"] for f in d["facts"]] == ["unavailable", "unavailable"] and d["supplemented"] is True
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    rec = json.loads((out / "run_records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert cfg["mode"] == GAP_FINE_MODE and cfg["n"] == 1 and rec["n_unavailable"] == 2 and rec["tools"] == ["logs", "edge"]
    assert len(seen) == 2 and "unavailable" in seen[1]


def test_cli_gap_fine_with_data_completes_quietly(tmp_path, monkeypatch, capsys):
    s2_dir, coarse_dir, out, seen = _fake_archive(tmp_path, monkeypatch, probe=True)
    run_stage3.main(["--coarse-dir", str(coarse_dir), "--out", "ignored", "--mode", GAP_FINE_MODE, "--model", "fake",
                     "--workers", "1", "--sessions", "session-888888"])
    d = json.loads((out / "session-888888.json").read_text(encoding="utf-8"))
    assert d["status"] == S3_OK and all(f["status"] == "ok" for f in d["facts"])
    assert "写缺口 1/1 案，发起补查 1/1 案、共 2 条（取到 2、取不到 0" in capsys.readouterr().out
