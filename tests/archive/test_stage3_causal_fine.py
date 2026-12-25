"""第三层因果对位精排（causal_fine）单元测试（delta_rca；全离线，零 LLM / ES / Prom / GT）。

锁语义（用户 2026-12-06 给定设计：先排榜 → 标明谁是源头、谁是被连累、哪里缺证据 → 缺证据就去补查，有实锤才调名次）：
- 第 1 步回复顺序固定：榜 → 因果定位 → 缺口 → 补查；榜写在最前，不受已生成文本的影响；
  因果定位只写给终榜前 k 名，每人两样（关系 self_change / dragged / unsettled + 一句话依据或缺口），不写长篇推演；
- 判读原则四条：前两条与一次过堂 / 初排 / 纯精排字节级相同；第三条 = 三组通用因果对照（只教辨析视角，不带判决词、
  不带门槛）；第四条 = 纠偏而非重洗，只动有破绽的那一对（两句破绽与三句措辞取自首版第三条，逐字节）；
  不带着对着错案加的那句（DIRECTNESS_NOTE）；
- 缺口只跟在 unsettled 后面：没有 unsettled 就不补查，本案 1 次调用结束；缺口 / 补查 / 核对的校验规则与
  先出榜后补缺口是同一份（_keep_gaps / _keep_requests / _keep_checks），工具能力边界、取数、读法注也是同一份；
- 第 2 步先逐条核对、后出终榜、最后重写定位；只在事实定下来的那一对之间换位（读法注）；第 2 步失败沿用第 1 步的
  榜与定位（都是模型给的），step2_status 如实入档；第 1 步失败一律空（代码不补位、不补定位）；
- 因果定位写坏的逐条丢弃留痕，榜有效就不因定位缺漏整案作废；关系词表 = 契约词表 CAUSAL_RELATIONS；
- 粗选失败案不调模型；旧版砍到 k 行的存档被拒绝；产物与其他契约互相不可冒充；
- 代码不排序、不判关系、不判缺口；零浮点、零目录信号名、零案号、GT 盲。
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.adapter import default_adapter                                            # noqa: E402
import delta_rca.archive.gap_fine as gap_fine                                      # noqa: E402
from delta_rca.archive import run_stage3_legacy as run_stage3                                           # noqa: E402
from delta_rca.archive.run_stage3_legacy import run_stage3_case                           # noqa: E402
from delta_rca.archive.causal_fine import (                                        # noqa: E402
    BASIS_CHARS, CAUSAL_FINE_MODE, CONTRASTS, FINAL_HEAD, RELATIONS, RANK_HEAD, allowed_finals, build_causal_final_prompt,
    build_causal_rank_prompt, causal_ask, causal_fine_doc, causal_final_reply, causal_gap_reply, parse_causal_final,
    parse_causal_rank, rerank_causal_fine_llm, restraint_rule, settled_gap_indices,
)
from delta_rca.archive.coarse import shortlist_doc                                 # noqa: E402
from delta_rca.stage3_rerank.contract import (                                           # noqa: E402
    CAUSAL_FINE_MODES, CAUSAL_FINE_SCHEMA, CAUSAL_RELATIONS, FINE_MENU_MODES, FINE_MODES, GAP_FINE_MODES, S3_OVERREACH,
    HYPO_FINE_MODES, RANKING_MODES, SHORTLIST_MODES, VALID_MODES, validate_causal_fine, validate_fine,
    validate_fine_menu, validate_gap_fine, validate_hypo_fine, validate_ranking, validate_shortlist,
)
from delta_rca.archive.fine import (                                               # noqa: E402
    DIRECTNESS_NOTE, FINE_HEAD, build_fine_prompt, build_fine_table, correction_rule, fine_rule,
)
from delta_rca.archive.gap_fine import (                                           # noqa: E402
    GAP_FINE_MODE, GAP_TEXT_CHARS, MAX_GAPS, MAX_REQUESTS, READ_NOTE, TOOLS, final_reply, gap_ask, gap_reply, tool_lines,
)
from delta_rca.archive.legacy_rules import RULE_CHANGE_VS_BACKGROUND, RULE_PROPAGATION_DIRECTION  # noqa: E402
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED       # noqa: E402

VERDICT_WORDS = ("NEW", "SURGE", "ZERO_DIP", "SATURATION", "DROP", "CHRONIC", "QUIET", "NO_DATA", "FLAT",
                 "STRONG_DELTA", "MODERATE_DELTA", "VICTIM_ONLY", "pre-existing", "mild-rise",
                 "rate-insignificant", "no-baseline", "in_err", "out_err", "own_NEW", "UP", "DOWN")

# 模型可见文字的指纹 sha256 前 16 位（表换成占位串、11 人名单）——提示词改一个字这里就红，改提示词必须换版本并如实披露
FROZEN_RANK_SHA16 = "a98802e48b74a87a"
FROZEN_FINAL_SHA16 = "1c16fdcaddab24c3"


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


def _s2_doc():
    cands = [
        _cand("svc-a", own=[_met("http_latency_p95", 0.5, 4.7, 8.1)], e_out=[_edge("svc-a", "svc-c", change=12.0)]),
        _cand("svc-b", own=[_dip()], e_in=[_edge("svc-a", "svc-b", kind="error")]),
        _cand("svc-c", own=[_met("threads_running", 10.0, 30.0, 2.0)], e_in=[_edge("svc-a", "svc-c", change=12.0)]),
        _cand("svc-d"),
        _cand("svc-e", own=[_met("cpu_throttling", 0.0, 0.06, 0.06, from_zero=True)]),
        _cand("svc-f", own=[_met("http_error_rate", 0.01, 0.05, 4.3)], e_out=[_edge("svc-f", "svc-a")]),
        _cand("svc-g"),
    ]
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
FINAL = ["svc-a", "svc-b", "svc-e", "svc-g", "svc-d"]
GAPS = [{"between": ["svc-b", "svc-a"], "undecided": "which of the two drives the change and which is dragged",
         "settling": "when the first error on the call between them occurred; earlier on svc-b side points to svc-b"}]
REQS = [{"tool": "logs", "gap": 0, "service": "svc-b"}, {"tool": "edge", "gap": 0, "src": "svc-a", "dst": "svc-b"}]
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


def _note(svc, relation, basis=""):
    return {"service": svc, "relation": relation, "basis": basis}


# 模型第 1 步写的因果定位（按只凭表的榜）：svc-b 自身变化驱动；svc-a 与它谁推谁表里定不下来 → 就这一对写缺口、去补查
NOTES1 = [_note("svc-b", "self_change", "up_status reached 0 in the fault window"),
          _note("svc-a", "unsettled", "calls out -> svc-b err 100->500; which side moved first is not in the table"),
          _note("svc-e", "self_change", "cpu_throttling appeared from 0")]
CAUSAL1 = {c["service"]: {"relation": c["relation"], "basis": c["basis"]} for c in NOTES1}
# 第 2 步对位之后重写的定位（依据里可以引取回的事实）
NOTES2 = [_note("svc-a", "self_change", "edge errors first +4.0s on the call into svc-b"),
          _note("svc-b", "dragged", "calls in from svc-a failed 5x"),
          _note("svc-e", "self_change", "cpu_throttling appeared from 0"),
          _note("svc-g", "unsettled", "still not in the table"),
          _note("svc-d", "unsettled", "no changed call links it to the others")]
CAUSAL2 = {c["service"]: {"relation": c["relation"], "basis": c["basis"]} for c in NOTES2}


def _reply1(**over) -> str:
    obj = {"ranking": INITIAL, "causal": CAUSAL1, "gaps": GAPS, "requests": REQS}
    obj.update(over)
    return json.dumps(obj)


def _reply2(**over) -> str:
    obj = {"checks": CHECKS, "ranking": FINAL, "causal": CAUSAL2}
    obj.update(over)
    return json.dumps(obj)


def _fake_probe(ctx, tool, args):
    if tool == "probe_new_logs":
        return {"tool": tool, "service": args["service"], "view": "digest", "mode": "own", "items": [],
                "templates": [0, 1], "summary": LOG_TEXT.replace("svc-b", args["service"])}
    return {"tool": tool, "src": args["src"], "dst": args["dst"], "view": "digest", "mode": "edge", "stats": {},
            "summary": EDGE_TEXT.replace("svc-a", args["src"]).replace("svc-b", args["dst"])}


def _doc(doc, res):
    return causal_fine_doc(doc, res)                                   # 单案结果 → 产物文档（契约认的是文档）


def _template_json(reply: str) -> dict:
    """回复格式里的 JSON 示例：占位说明换成字符串、省略号去掉之后必须是合法 JSON；返回解析结果（键序保留）。"""
    t = reply[reply.index("{"):reply.rindex("}") + 1]
    t = re.sub(r"<index[^<>]*>", "0", t)                                    # 序号占位 → 数字
    return json.loads(re.sub(r"<[^<>]*>", "x", t).replace(", ...", ""))


def _never(p):
    raise AssertionError("不应调用模型")


def _never_probe(ctx, tool, args):
    raise AssertionError("不应取数")


ELEVEN = [f"svc-{c}" for c in "abcdefghijk"]

# ---- 1. 提示词 ----


def test_causal_rank_prompt_is_four_rules_then_gaps_and_tools_with_the_ranking_first():
    doc = _s2_doc()
    tbl = build_fine_table(doc, SHORTLIST)["text"]
    tools = tool_lines(doc, default_adapter())
    reply = causal_gap_reply(5, len(SHORTLIST), MAX_GAPS, MAX_REQUESTS)
    p = build_causal_rank_prompt(tbl, SHORTLIST, REASONS, tools_text=tools)
    low = p.lower()
    assert all(ord(ch) < 128 for ch in p) and p.startswith(RANK_HEAD) and _verdict_hits(p) == []
    assert RANK_HEAD.startswith(FINE_HEAD + " ")                       # 任务说明 = 纯精排原句 + 榜先出、榜后定位、定不下来才补查
    plain = build_fine_prompt(tbl, SHORTLIST, REASONS, directness=False)
    anchor = "Order these candidates, most likely root cause first, following"

    def mid(s: str) -> str:                                           # 任务说明之后、判读原则之前 = 表 + 初步顺位段
        return s[s.index("\n\n"):s.index(anchor)]

    assert mid(p) == mid(plain) and "svc-f | " not in p               # 表与顺位段逐字节相同；从判读原则起才分叉
    assert "\n1. svc-a: http_latency_p95 rose 8.1x scale" in p and "\n5. svc-e: cpu_throttling appeared from 0" in p
    typed = build_causal_rank_prompt("TABLE", ["svc-a"], {"svc-a": "a→b – c’s\n中文"}, tools_text="Tools:\n")
    assert "\n1. svc-a: a->b - c's\n" in typed and all(ord(ch) < 128 for ch in typed)
    # 顺序：顺位 → 原则 1、2（共用原文）→ 原则 3（三组对照）→ 原则 4（克制纠偏）→ 缺口说明 → 工具 → 回复格式（榜 → 定位 → 缺口 → 补查）
    at = [p.index(x) for x in (
        "Preliminary order from the first pass", "following four evidence rules", RULE_CHANGE_VS_BACKGROUND,
        RULE_PROPAGATION_DIRECTION, CONTRASTS, restraint_rule(len(SHORTLIST)), causal_ask(MAX_GAPS, MAX_REQUESTS), tools,
        '"ranking"', '"causal"', '"gaps"', '"requests"')]
    assert at == sorted(at) and len(set(at)) == len(at) and p.endswith(reply)
    lines = [l for l in CONTRASTS.splitlines() if l.strip()]
    assert lines[0].startswith("3. Compare the candidates along three causal contrasts")
    assert [l.lstrip()[:2] for l in lines[1:]] == ["a.", "b.", "c."]
    for must in (
            # a 自身变化还是被传导
            "a. own change or carried change", "does the candidate's change start in its own service",
            "carried to it across that call",
            # b 调用链方向与连带：谁推谁、谁被拖；不单看数字大或先告警
            "b. direction along the call chain", "which side drives the change and which side is dragged",
            "reads as under pressure from that callee", "reads as dragged by that caller",
            "not by which side shows the larger figure or alerted first",
            # c 定得下来还是定不下来：不硬猜，榜后写缺口
            "c. settled or unsettled", "say so when the rows do not settle a pair",
            "do not force a reading on such a pair", "name the missing fact after the ranking",
            "do not build a chain of causes that the rows do not show",
            # 4 克制纠偏：只许局部换位
            "4. correct the preliminary order by local moves only, do not reshuffle it",
            "change only the positions of a pair that shows such a flaw",
            "every other candidate stays where the first pass put it",
            "no reason to move a candidate up", "an unsettled pair is no reason to move at all",
            "all 5 listed candidates, each exactly once"):
        assert must in low, must
    # 两句破绽与三句既有措辞取自首版第三条，逐字节相同（只加了「只动这一对」的约束）
    first = correction_rule(5, directness=False)
    for kept in (
            "Keep a candidate where the first pass put it unless its row shows one of two flaws: its failures or "
            "slowdowns sit on calls into another listed candidate that itself changed (so it sits downstream of that "
            "candidate), or its own change is less direct than that of a candidate placed below it.",
            "A lower preliminary position is by itself no reason to keep a candidate down",
            "Output all 5 listed candidates, each exactly once."):
        assert kept in restraint_rule(5) and kept in first, kept
    # 语气锁：三组对照与克制纠偏只讲辨析视角——读法写成 reads as（三个读法各一次）、a 组是问句，
    # 没有绝对化的判词（must / always / never …）；判决词、目录信号名、案号另由静态锁把关
    own = (CONTRASTS + restraint_rule(len(SHORTLIST)) + causal_ask(MAX_GAPS, MAX_REQUESTS)).lower()
    for absolute in ("must ", "always", "never", "certainly", "definitely", "undoubtedly", "is the root cause",
                     "proves", "proven", "without doubt", "for sure", "is certainly"):
        assert absolute not in own, absolute
    assert CONTRASTS.count("reads as") == 3 and CONTRASTS.count("?") >= 1        # a 组以问句给出
    for reading in ("reads as driving", "reads as under pressure from that callee", "reads as dragged by that caller"):
        assert reading in low, reading
    # 缺口只跟在 unsettled 后面；取数机制的说明与先出榜后补缺口逐字节相同
    ask, gask = causal_ask(MAX_GAPS, MAX_REQUESTS), gap_ask(MAX_GAPS, MAX_REQUESTS)
    tail = "Then request facts for your gaps"
    assert ask[ask.index(tail):] == gask[gask.index(tail):]
    shared = ("A gap is a pair of listed candidates whose order the table does not settle: it does not settle which of "
              "the two drives the change and which is dragged by it.")
    assert shared in ask and shared in gask
    for must in ("after your ranking and your causal notes", "write a gap for a candidate you marked unsettled",
                 "write no gap when you marked none", f"at most {MAX_GAPS} gaps", f"at most {MAX_REQUESTS} requests"):
        assert must in low, must
    # 缺口 / 补查两行与先出榜后补缺口的回复格式逐字节相同
    greply = gap_reply(5, MAX_GAPS, MAX_REQUESTS)
    for key in (' "gaps": [{', ' "requests": [{'):
        seg = reply[reply.index(key):]
        assert seg[:seg.index("\n") + 1] in greply, key
    tail_rule = ("a request names the gap it serves by its index and only candidates of that gap, with service for one "
                 "candidate and src and dst for a call.")
    assert tail_rule in reply and tail_rule in greply
    assert f"gaps and requests may be empty lists; at most {MAX_GAPS} gaps and at most {MAX_REQUESTS} requests" in reply
    # 回复示例本身是合法 JSON（定位在中间，后面还要接缺口与补查），键序：榜 → 定位 → 缺口 → 补查
    assert list(_template_json(reply)) == ["ranking", "causal", "gaps", "requests"]
    assert list(_template_json(reply)["causal"]["x"]) == ["relation", "basis"]
    # 回复格式：榜在前；定位只写终榜前 k 名；关系词表按契约顺序逐个定义；每个定位一句话
    assert '"<service5>"' in reply and '"<service6>"' not in reply
    assert '"relation": "<self_change | dragged | unsettled>"' in reply
    assert "one entry for each of the first 5 candidates of your ranking and for no other" in reply
    assert "one sentence" in reply and "the fact that is missing to settle it" in reply
    defs = [reply.index(x) for x in ("relation is self_change when", "dragged when", "and unsettled when")]
    assert defs == sorted(defs) and RELATIONS == ("self_change", "dragged", "unsettled") and set(RELATIONS) == CAUSAL_RELATIONS
    r3 = causal_gap_reply(3, 3, MAX_GAPS, MAX_REQUESTS)
    assert "first 3 candidates" in r3 and "all 3 listed candidates" in r3
    short = build_causal_rank_prompt("TABLE", SHORTLIST[:3], {}, tools_text="T\n")
    assert "first 3 candidates" in short and "all 3 listed candidates" in short      # 名单比 k 短：只写名单里这几个人
    # 不带着对着错案加的那句；不借榜前假设的步骤；不让模型再写一遍改动说明
    body = build_causal_rank_prompt("TABLE", SHORTLIST, REASONS, tools_text="TOOLS\n").lower()
    assert DIRECTNESS_NOTE not in p and "never by the size of continuous numbers" not in p
    assert correction_rule(5, directness=False) not in p and fine_rule(5) not in p
    assert _verdict_hits(body) == []
    for gone in ("against", "rebuttal", "contenders", "ruled_out", "hypothes", "step 1", "threshold", "listwise",
                 "menu", '"changes"', "put unchanged"):
        assert gone not in body, gone
    with pytest.raises(ValueError):
        build_causal_rank_prompt("T", [], {}, tools_text="Tools:\n")
    with pytest.raises(ValueError, match="tools_text"):
        build_causal_rank_prompt("T", SHORTLIST, {}, tools_text="")
    with pytest.raises(ValueError, match="至少为 1"):
        build_causal_rank_prompt("T", SHORTLIST, {}, tools_text="T\n", max_gaps=0)
    with pytest.raises(ValueError, match="至少为 1"):
        build_causal_rank_prompt("T", SHORTLIST, {}, tools_text="T\n", k=0)
    frozen = build_causal_rank_prompt("TABLE", ELEVEN, {}, tools_text="TOOLS\n")
    assert hashlib.sha256(frozen.encode()).hexdigest()[:16] == FROZEN_RANK_SHA16


def test_causal_final_prompt_shows_own_order_notes_gaps_facts_then_asks_to_check_first():
    doc = _s2_doc()
    tbl = build_fine_table(doc, SHORTLIST)["text"]
    facts = [
        {"tool": "logs", "args": {"service": "svc-b"}, "gap": 0, "status": "ok", "text": LOG_TEXT},
        {"tool": "edge", "args": {"src": "svc-a", "dst": "svc-b"}, "gap": 0, "status": "unavailable", "text": "x"},
    ]
    p = build_causal_final_prompt(tbl, SHORTLIST, INITIAL, NOTES1, GAPS, facts)
    reply = causal_final_reply(len(GAPS), len(SHORTLIST))
    assert p.startswith(FINAL_HEAD) and FINAL_HEAD.startswith(FINE_HEAD + " ") and tbl in p
    i_table, i_order, i_gap, i_fact, i_rule, i_read, i_reply = (
        p.index(tbl), p.index("Your own order from the table alone"), p.index("gap 0, between svc-b and svc-a"),
        p.index("# Requested facts"), p.index("following four evidence rules"), p.index(READ_NOTE), p.index(reply))
    assert i_table < i_order < i_gap < i_fact < i_rule < i_read < i_reply     # 先读自己的定位、缺口与事实，再核对，后出榜
    assert "\n1. svc-b | self_change | up_status reached 0 in the fault window\n" in p        # 第 1 步的定位原样带过来
    assert "\n2. svc-a | unsettled | calls out -> svc-b err 100->500; which side moved first is not in the table\n" in p
    assert "\n4. svc-g\n5. svc-d\n" in p                                   # 没写定位的只列名字
    assert GAPS[0]["undecided"] in p and GAPS[0]["settling"] in p          # 第 1 步写下的缺口原样带过来
    assert "[logs for svc-b]" in p and "[edge svc-a -> svc-b]" in p
    assert all(ln.strip() in p for ln in LOG_TEXT.splitlines())            # 小抄逐行带进第 2 步
    assert "unavailable" in p                                              # 取不到 = 客观状态，照样给模型看
    assert RULE_CHANGE_VS_BACKGROUND in p and RULE_PROPAGATION_DIRECTION in p
    assert CONTRASTS in p and restraint_rule(len(SHORTLIST)) in p and DIRECTNESS_NOTE not in p
    assert all(ord(ch) < 128 for ch in p) and _verdict_hits(p) == []
    for must in ("not stronger for having been requested", "not weaker for that", "keep every other position"):
        assert must in READ_NOTE, must
    # 回复示例本身是合法 JSON，键序：核对 → 终榜 → 定位（定位是最后一个键）
    assert list(_template_json(reply)) == ["checks", "ranking", "causal"]
    assert list(_template_json(reply)["checks"][0]) == ["gap", "settled", "reading"]
    # 回复格式：核对 → 终榜 → 因果定位；核对那一行与先出榜后补缺口逐字节相同
    keys = ['"checks"', '"ranking"', '"causal"']
    assert [reply.index(x) for x in keys] == sorted(reply.index(x) for x in keys)
    check_line = reply.splitlines(keepends=True)[1]                       # 第一行是「只回 JSON」的固定说明
    assert check_line.startswith('{"checks": [{') and check_line in final_reply(len(GAPS), 5)
    assert f"checks has one entry per gap ({len(GAPS)} here), gap being its index" in reply
    assert '"relation": "<self_change | dragged | unsettled>"' in reply and '"causal": {"<candidate>": {' in reply
    assert "causal has one entry for each of the two candidates of a gap you marked settled, and for no other" in reply
    assert ("ranking is your order from the table alone with only one kind of change: the two candidates of a gap you "
            "marked settled are swapped, and every other candidate keeps its position") in reply
    assert '"<service5>"' in reply and '"<service6>"' not in reply
    with pytest.raises(ValueError):
        build_causal_final_prompt("T", SHORTLIST, INITIAL[:4], [], GAPS, facts)      # 只凭表的榜必须是名单的完整排列
    frozen = build_causal_final_prompt(
        "TABLE", ELEVEN, ELEVEN, [_note("svc-a", "unsettled", "b")], [{"between": ["svc-a", "svc-b"], "undecided": "u", "settling": "s"}],
        [{"tool": "logs", "args": {"service": "svc-a"}, "gap": 0, "status": "ok", "text": "x"}])
    assert hashlib.sha256(frozen.encode()).hexdigest()[:16] == FROZEN_FINAL_SHA16


# ---- 2. 解析 ----


def test_parse_causal_rank_keeps_valid_notes_and_ties_requests_to_gaps():
    rk, notes, gaps, reqs, dropped, cd = parse_causal_rank(_reply1(), SHORTLIST, ("logs", "edge"), n=5)
    assert rk == INITIAL and notes == NOTES1 and gaps == GAPS and dropped == [] and cd == []
    assert reqs == [{"tool": "logs", "args": {"service": "svc-b"}, "gap": 0},
                    {"tool": "edge", "args": {"src": "svc-a", "dst": "svc-b"}, "gap": 0}]
    # 没有定不下来的一对：缺口 / 补查写空列表，合法；没写定位 = 榜照收、定位为空
    bare = {"ranking": INITIAL, "gaps": [], "requests": []}
    assert parse_causal_rank(json.dumps(bare), SHORTLIST, TOOLS, n=5) == (INITIAL, [], [], [], [], [])
    # 定位收几种写法：对象（值是 {relation, basis} 或一个关系词）、列表；名称规范化；关系大小写不敏感；没写 basis 的记空串
    e_dragged = _note("svc-e", "dragged")
    forms = [
        ({"SERVICE-SVC_B": {"relation": "Self_Change", "basis": NOTES1[0]["basis"]},
          "SVC-A": {"relation": "UNSETTLED", "basis": NOTES1[1]["basis"]}, "Service-Svc-E": {"relation": "dragged"}},
         [NOTES1[0], NOTES1[1], e_dragged]),
        ({"svc-b": "Self_Change", "svc-a": "unsettled", "svc-e": "DRAGGED"},
         [_note("svc-b", "self_change"), _note("svc-a", "unsettled"), e_dragged]),
        ([{"service": "svc-b", "relation": "self_change", "basis": NOTES1[0]["basis"]},
          {"service": "svc-a", "relation": "unsettled", "basis": NOTES1[1]["basis"]}, {"service": "svc-e", "relation": "dragged"}],
         [NOTES1[0], NOTES1[1], e_dragged]),
        ([{"service": "svc-b", "relation": "self_change"}, {"service": "svc-a", "relation": "unsettled"}],
         [_note("svc-b", "self_change"), _note("svc-a", "unsettled")]),
    ]
    for form, want in forms:
        rk, notes, gaps, reqs, dropped, cd = parse_causal_rank(_reply1(causal=form, gaps=[], requests=[]), SHORTLIST, TOOLS, n=5)
        assert (rk, notes, gaps, reqs, dropped, cd) == (INITIAL, want, [], [], [], [])
    # 榜有效时定位写坏的逐条丢弃留痕、不作废整案：名单外、终榜前 n 名以外、关系不在词表、重复、没写是哪个候选
    messy = {**CAUSAL1, "svc-f": {"relation": "self_change"}, "ghost": "dragged", "svc-b": {"relation": "root_cause"}}
    rk, notes, gaps, reqs, dropped, cd = parse_causal_rank(_reply1(causal=messy), SHORTLIST, TOOLS, n=5)
    assert rk == INITIAL and notes == NOTES1[1:] and gaps == GAPS and dropped == []
    assert sorted((d["service"], d["reason"]) for d in cd) == [("ghost", "service"), ("svc-b", "relation"), ("svc-f", "service")]
    twice = [{"service": "svc-b", "relation": "self_change"}, {"service": "svc-b", "relation": "dragged"}]
    rk, notes, gaps, reqs, dropped, cd = parse_causal_rank(_reply1(causal=twice, gaps=[], requests=[]), SHORTLIST, TOOLS, n=5)
    assert cd == [{"service": "svc-b", "reason": "duplicate"}] and notes == [_note("svc-b", "self_change")]   # 同一个候选写了两遍：留先写的那条
    nameless = parse_causal_rank(json.dumps({**bare, "causal": [{"relation": "self_change"}] * 5}), SHORTLIST, TOOLS, n=5)
    assert nameless[1] == [] and nameless[5] == [{"service": "", "reason": "service"}] * 5
    rk, notes, gaps, reqs, dropped, cd = parse_causal_rank(_reply1(causal=CAUSAL1, gaps=[], requests=[]), SHORTLIST, TOOLS, n=2)
    assert [n["service"] for n in notes] == ["svc-b", "svc-a"] and cd == [{"service": "svc-e", "reason": "outside_top"}]   # 只认终榜前 n 名
    # 这份 JSON 不合规时退回前一个合规的：榜不是完整排列、定位 / 缺口 / 补查不是对象或列表、缺榜
    good = _reply1()
    for bad in ({"ranking": INITIAL, "causal": "all self_change", "gaps": GAPS, "requests": REQS},
                {"ranking": INITIAL[:4], "causal": CAUSAL1, "gaps": [], "requests": []},
                {"ranking": [*INITIAL[:4], "svc-f"], "causal": CAUSAL1, "gaps": [], "requests": []},
                {"ranking": INITIAL, "causal": CAUSAL1},                             # 没有定不下来的一对也要写空列表
                {"ranking": INITIAL, "causal": CAUSAL1, "gaps": "none", "requests": []},
                {"ranking": INITIAL, "causal": CAUSAL1, "gaps": [], "requests": None},
                {"shortlist": INITIAL, "causal": CAUSAL1, "gaps": [], "requests": []},
                {"causal": CAUSAL1, "gaps": [], "requests": []}):
        assert parse_causal_rank(json.dumps(bad) + "\n" + good, SHORTLIST, TOOLS, n=5)[0] == INITIAL
        with pytest.raises(ValueError):
            parse_causal_rank(json.dumps(bad), SHORTLIST, TOOLS, n=5)
    # 缺口 / 补查的校验规则与先出榜后补缺口是同一份：同一份输入，两边解析出的缺口、补查、丢弃相同
    messy_gr = {"ranking": INITIAL, "gaps": [{"between": ["svc-a", "svc-b", "svc-a"], "undecided": "x" * 999, "settling": 7}],
                "requests": [{"tool": " Edge ", "gap": "0", "src": "svc-b", "dst": "svc-a"}]}
    a = parse_causal_rank(json.dumps({**messy_gr, "causal": CAUSAL1}), SHORTLIST, TOOLS, n=5)
    b = gap_fine.parse_gap_rank(json.dumps(messy_gr), SHORTLIST, TOOLS)
    assert a[2:5] == (b[2], b[3], b[4]) and a[2] == [{"between": ["svc-a", "svc-b"], "undecided": "x" * GAP_TEXT_CHARS, "settling": ""}]
    for no in ("no json", "```json\n[]\n```"):
        with pytest.raises(ValueError):
            parse_causal_rank(no, SHORTLIST, TOOLS, n=5)
    with pytest.raises(ValueError):
        parse_causal_rank(good, [], TOOLS, n=5)
    for n in (0, 6, -1):
        with pytest.raises(ValueError):
            parse_causal_rank(good, SHORTLIST, TOOLS, n=n)
    long_ = _reply1(causal={**CAUSAL1, "svc-b": {"relation": "self_change", "basis": "b" * (BASIS_CHARS + 300)}}, gaps=[], requests=[])
    rk, notes, *_ = parse_causal_rank(long_, SHORTLIST, TOOLS, n=5)
    assert rk == INITIAL and len(notes[0]["basis"]) == BASIS_CHARS and set(notes[0]) == {"service", "relation", "basis"}


def test_parse_causal_final_requires_one_check_per_gap_then_ranking_and_notes():
    checks, rk, notes, cd = parse_causal_final(_reply2(), SHORTLIST, len(GAPS), 5)
    assert checks == CHECKS and rk == FINAL and notes == NOTES2 and cd == []
    assert parse_causal_final(json.dumps({"checks": CHECKS, "ranking": FINAL}), SHORTLIST, 1, 5) == (CHECKS, FINAL, [], [])
    typed = {"checks": [{"gap": "0", "settled": "TRUE", "reading": 5}], "ranking": FINAL, "causal": {"svc-a": "Self_Change"}}
    assert parse_causal_final(json.dumps(typed), SHORTLIST, 1, 5) == ([{"gap": 0, "settled": "yes", "reading": ""}], FINAL,
                                                                      [_note("svc-a", "self_change")], [])
    good = _reply2()
    for bad in ({"ranking": FINAL, "causal": CAUSAL2},                               # 缺核对
                {"checks": [], "ranking": FINAL, "causal": CAUSAL2},                 # 核对没覆盖缺口
                {"checks": [{"gap": 3, "settled": "yes", "reading": "x"}], "ranking": FINAL},
                {"checks": CHECKS * 2, "ranking": FINAL},
                {"checks": CHECKS, "ranking": FINAL[:4], "causal": CAUSAL2},
                {"checks": CHECKS, "ranking": [*FINAL[:4], "svc-f"], "causal": CAUSAL2},
                {"checks": CHECKS, "ranking": FINAL, "causal": "all self_change"}):
        assert parse_causal_final(json.dumps(bad) + "\n" + good, SHORTLIST, 1, 5)[1] == FINAL    # 末尾不合规 → 退回前一个
        with pytest.raises(ValueError):
            parse_causal_final(json.dumps(bad), SHORTLIST, 1, 5)
    for no in ("no json", "[]"):
        with pytest.raises(ValueError):
            parse_causal_final(no, SHORTLIST, 1, 5)
    with pytest.raises(ValueError):
        parse_causal_final(good, [], 1, 5)
    for n in (0, 6):
        with pytest.raises(ValueError):
            parse_causal_final(good, SHORTLIST, 1, n)


# ---- 3. 单案流程 ----


def test_no_request_case_ends_after_one_call_with_the_table_only_ranking():
    doc, coarse = _s2_doc(), _coarse(_s2_doc())
    seen: list[str] = []
    llm = lambda p: (seen.append(p) or _reply1(gaps=[], requests=[]), {"input_tokens": 700, "output_tokens": 120})  # noqa: E731
    d = run_stage3_case(doc, mode=CAUSAL_FINE_MODE, model="fake", llm_fn=llm, coarse_doc=coarse)
    assert d["schema"] == CAUSAL_FINE_SCHEMA and d["mode"] == CAUSAL_FINE_MODE and d["status"] == S3_OK and d["model"] == "fake"
    assert d["k"] == 5 and d["coarse_status"] == S3_OK and d["pool_services"] == doc["pool_services"] and d["table_view"] == "facts"
    assert d["shortlist"] == SHORTLIST and d["ranking"] == INITIAL == d["initial_ranking"]      # 名单原样保留 = 初步顺位
    assert d["causal"] == NOTES1 == d["initial_causal"] and d["causal_expected"] == 5 and d["causal_dropped"] == []
    assert d["gaps"] == [] and d["requests"] == [] and d["facts"] == [] and d["checks"] == [] and d["rejected_requests"] == []
    assert d["step2_status"] == "NOT_NEEDED" and d["supplemented"] is False and d["llm_calls"] == 1
    assert len(seen) == 1 and d["usage"] == {"in": 700, "out": 120} and d["prompt_chars"] == len(seen[0])
    assert d["table_chars"] == len(build_fine_table(doc, SHORTLIST)["text"])
    assert all(ord(ch) < 128 for ch in seen[0]) and seen[0].startswith(RANK_HEAD) and "svc-f | " not in seen[0]
    assert "inside_state" not in seen[0]                                      # 第二层产物里没有按需事实就不声明这个工具
    validate_causal_fine(d, doc["pool_services"])
    rec = run_stage3._record(d)
    assert rec["initial_causal"] == NOTES1 and rec["causal"] == NOTES1 and rec["n_causal"] == len(NOTES1) and rec["n_dropped"] == 0
    assert (rec["n_moved_initial"], rec["n_moved_final"], rec["n_gaps"], rec["n_requests"], rec["llm_calls"]) == (5, 0, 0, 0, 1)
    assert rec["top1_relation"] == rec["initial_top1_relation"] == "self_change"


def test_request_case_fetches_checks_then_reranks_and_relabels(monkeypatch):
    doc, coarse = _s2_doc(), _coarse(_s2_doc())
    calls = []
    monkeypatch.setattr(gap_fine, "execute_probe",
                        lambda ctx, tool, args: (calls.append((tool, args)) or _fake_probe(ctx, tool, args)))
    seen: list[str] = []

    def llm(p):
        seen.append(p)
        return (_reply1() if len(seen) == 1 else _reply2()), {"input_tokens": 700 * len(seen), "output_tokens": 100}

    d = run_stage3_case(doc, mode=CAUSAL_FINE_MODE, model="fake", llm_fn=llm, coarse_doc=coarse, probe_ctx=object())
    assert d["status"] == S3_OK and d["initial_ranking"] == INITIAL and d["ranking"] == FINAL      # 两份榜都是模型给的
    assert d["initial_causal"] == NOTES1 and d["causal"] == [NOTES2[0], NOTES2[1], NOTES1[2]] and d["causal_expected"] == 5
    assert d["step2_status"] == "OK" and d["supplemented"] is True and d["llm_calls"] == 2 and "step2_rejected" not in d
    assert calls == [("probe_new_logs", {"service": "svc-b"}), ("probe_edge_detail", {"src": "svc-a", "dst": "svc-b"})]
    assert d["gaps"] == GAPS and d["rejected_requests"] == [] and d["checks"] == CHECKS
    assert d["causal_dropped"] == [{"step": 2, "service": s, "reason": "outside_settled_gap"} for s in ("svc-e", "svc-g", "svc-d")]
    # ^ 没被实锤碰到的人：第 2 步写的定位不收，沿用第 1 步
    assert [(f["tool"], f["args"], f["gap"], f["status"]) for f in d["facts"]] == [
        ("logs", {"service": "svc-b"}, 0, "ok"), ("edge", {"src": "svc-a", "dst": "svc-b"}, 0, "ok")]
    assert d["facts"][0]["text"] == LOG_TEXT and d["facts"][1]["text"] == EDGE_TEXT
    assert d["usage"] == {"in": 2100, "out": 200} and d["prompt_chars"] == sum(len(p) for p in seen)
    assert all(ord(ch) < 128 for p in seen for ch in p)
    tbl = build_fine_table(doc, SHORTLIST)["text"]
    assert seen[0] == build_causal_rank_prompt(tbl, SHORTLIST, REASONS, tools_text=tool_lines(doc, default_adapter()))
    assert seen[1] == build_causal_final_prompt(tbl, SHORTLIST, INITIAL, NOTES1, GAPS, d["facts"])
    assert "[logs for svc-b]" in seen[1] and "[edge svc-a -> svc-b]" in seen[1] and "1. svc-b | self_change" in seen[1]
    validate_causal_fine(d, doc["pool_services"])
    rec = run_stage3._record(d)
    assert rec["llm_calls"] == 2 and rec["n_requests"] == 2 and rec["n_unavailable"] == 0 and rec["n_rejected"] == 0
    assert rec["supplemented"] is True and rec["step2_status"] == "OK" and rec["tools"] == ["logs", "edge"]
    assert rec["causal"] == [NOTES2[0], NOTES2[1], NOTES1[2]] and rec["initial_causal"] == NOTES1 and rec["n_causal"] == 3
    assert (rec["n_moved_initial"], rec["n_moved_final"]) == (5, 2)
    assert rec["top1_relation"] == "self_change" and rec["initial_top1_relation"] == "self_change"


def test_failures_are_visible_and_step2_failure_keeps_the_table_only_ranking(monkeypatch):
    doc, coarse = _s2_doc(), _coarse(_s2_doc())
    monkeypatch.setattr(gap_fine, "execute_probe", _fake_probe)

    def boom_after_first(p):
        if not boom_after_first.n:
            boom_after_first.n += 1
            return _reply1(), {"input_tokens": 5, "output_tokens": 1}
        raise RuntimeError("timeout")

    boom_after_first.n = 0
    d = rerank_causal_fine_llm(doc, coarse, boom_after_first, probe_ctx=object())
    assert d["status"] == S3_OK and d["ranking"] == INITIAL == d["initial_ranking"]
    assert d["causal"] == NOTES1 == d["initial_causal"]                 # 第 2 步失败：沿用第 1 步的榜与定位（都是模型给的）
    assert d["step2_status"] == S3_CALL_FAILED and d["supplemented"] is True and d["llm_calls"] == 2
    assert "step2:" in d["error"] and d["checks"] == [] and len(d["facts"]) == 2 and d["usage"] == {"in": 5, "out": 1}
    validate_causal_fine(_doc(doc, d), doc["pool_services"])
    # 第 2 步核对没覆盖缺口：解析失败，同样沿用第 1 步的榜与定位
    seen: list[str] = []
    llm = lambda p: (seen.append(p) or (_reply1() if len(seen) == 1 else _reply2(checks=[])), {"input_tokens": 1})  # noqa: E731
    d = rerank_causal_fine_llm(doc, coarse, llm, probe_ctx=object())
    assert d["status"] == S3_OK and d["ranking"] == INITIAL and d["causal"] == NOTES1 and d["step2_status"] == S3_PARSE_FAILED
    assert "step2_parse:" in d["error"] and d["checks"] == [] and d["usage"] == {"in": 2, "out": 0}
    validate_causal_fine(_doc(doc, d), doc["pool_services"])
    # 第 2 步给实锤那一对重写的定位写坏了（关系不在词表）：那一条丢弃留痕、这个人的定位沿用第 1 步；榜照收
    seen = []
    llm = lambda p: (seen.append(p) or (_reply1() if len(seen) == 1 else _reply2(causal={**CAUSAL2, "svc-a": "root_cause"})),  # noqa: E731
                     {"input_tokens": 1})
    d = rerank_causal_fine_llm(doc, coarse, llm, probe_ctx=object())
    assert d["step2_status"] == "OK" and d["ranking"] == FINAL
    assert d["causal"] == [NOTES1[1], NOTES2[1], NOTES1[2]]             # svc-a 沿用第 1 步的 unsettled；svc-b 用第 2 步的
    assert d["causal_dropped"] == [{"step": 2, "service": "svc-a", "reason": "relation"},
                                   *[{"step": 2, "service": s, "reason": "outside_settled_gap"} for s in ("svc-e", "svc-g", "svc-d")]]
    validate_causal_fine(_doc(doc, d), doc["pool_services"])

    def boom(p):
        raise RuntimeError("timeout")

    fail = rerank_causal_fine_llm(doc, coarse, boom)                    # 第 1 步失败：榜、定位、缺口全空，代码不补位、不补定位
    assert fail["status"] == S3_CALL_FAILED and fail["ranking"] == [] and fail["initial_ranking"] == []
    assert fail["causal"] == [] and fail["initial_causal"] == [] and fail["causal_expected"] == 0 and fail["causal_dropped"] == []
    assert fail["llm_calls"] == 1 and fail["step2_status"] == "NOT_NEEDED" and fail["supplemented"] is False
    assert "timeout" in fail["error"] and "step1:" in fail["error"]
    validate_causal_fine(_doc(doc, fail), doc["pool_services"])
    bad = rerank_causal_fine_llm(doc, coarse, lambda p: (json.dumps({"ranking": INITIAL, "causal": CAUSAL1}), {}))
    assert bad["status"] == S3_PARSE_FAILED and bad["ranking"] == [] and bad["causal"] == [] and "gaps" in bad["error"]
    validate_causal_fine(_doc(doc, bad), doc["pool_services"])
    # 粗选失败案：没有名单可排，不调模型
    nod = run_stage3_case(doc, mode=CAUSAL_FINE_MODE, model="fake", llm_fn=_never,
                          coarse_doc=_coarse(doc, status=S3_PARSE_FAILED, shortlist=[], reasons={}))
    assert nod["status"] == "S3_NO_SHORTLIST" and nod["ranking"] == [] and nod["initial_ranking"] == [] and nod["causal"] == []
    assert (nod["llm_calls"], nod["usage"], nod["prompt_chars"], nod["causal_expected"]) == (0, {}, 0, 0)
    assert nod["supplemented"] is False and nod["step2_status"] == "NOT_NEEDED"
    validate_causal_fine(nod, doc["pool_services"])
    # 入参不对直接报错；旧版（砍到 k 行）存档拒绝
    with pytest.raises(ValueError, match="coarse_doc"):
        run_stage3_case(doc, mode=CAUSAL_FINE_MODE, model="fake", llm_fn=_never)
    with pytest.raises(ValueError, match="session"):
        rerank_causal_fine_llm(doc, {**coarse, "session_id": "session-000000"}, _never)
    with pytest.raises(ValueError, match="shortlist@v2"):
        rerank_causal_fine_llm(doc, {**coarse, "schema": "delta_rca.stage3.shortlist@v1"}, _never)
    with pytest.raises(ValueError, match="候选池外|完整排列"):
        rerank_causal_fine_llm(doc, {**coarse, "shortlist": ["ghost"]}, _never)


def test_all_requests_dropped_means_no_supplement(monkeypatch):
    doc, coarse = _s2_doc(), _coarse(_s2_doc())
    monkeypatch.setattr(gap_fine, "execute_probe", _never_probe)
    off = [{"tool": "logs", "gap": 0, "service": "svc-e"}, {"tool": "metrics", "gap": 0, "service": "svc-b"}]
    seen: list[str] = []
    llm = lambda p: (seen.append(p) or _reply1(requests=off), {"input_tokens": 1})  # noqa: E731
    d = rerank_causal_fine_llm(doc, coarse, llm, probe_ctx=object())
    assert d["status"] == S3_OK and d["ranking"] == INITIAL and d["causal"] == NOTES1 and d["llm_calls"] == 1 and len(seen) == 1
    assert d["supplemented"] is False and d["step2_status"] == "NOT_NEEDED" and d["facts"] == [] and d["checks"] == []
    assert [(r["kind"], r["reason"]) for r in d["rejected_requests"]] == [("request", "object"), ("request", "tool")]
    assert len(d["gaps"]) == 1
    validate_causal_fine(_doc(doc, d), doc["pool_services"])


def test_allowed_finals_are_the_table_only_order_plus_swaps_of_gaps_settled_by_fetched_facts():
    init = ["a", "b", "c", "d", "e"]
    gap = lambda x, y: {"between": [x, y], "undecided": "", "settling": ""}  # noqa: E731
    gaps = [gap("a", "b"), gap("c", "e")]
    # 实锤 = 核对写了定下来（yes）且这条缺口至少取到一条事实；没定下来、没取到的都不算
    assert settled_gap_indices(gaps, [{"gap": 0, "settled": "yes"}, {"gap": 1, "settled": "no"}],
                               [{"gap": 0, "status": "ok"}, {"gap": 1, "status": "ok"}]) == [0]
    assert settled_gap_indices(gaps, [{"gap": 0, "settled": "no"}, {"gap": 1, "settled": "yes"}],
                               [{"gap": 0, "status": "ok"}, {"gap": 1, "status": "unavailable"}]) == []
    assert settled_gap_indices(gaps, [{"gap": 0, "settled": "true"}, {"gap": 1, "settled": "yes"}],
                               [{"gap": 0, "status": "unavailable"}, {"gap": 1, "status": "ok"}, {"gap": 1, "status": "unavailable"}]) == [1]
    assert settled_gap_indices([], [], []) == []
    # 允许的终榜 = 只凭表的榜本身 + 每个实锤缺口把那两个人对换（两条都实锤时也可以都换）
    assert allowed_finals(init, gaps, []) == [init]
    assert allowed_finals(init, gaps, [0]) == [init, ["b", "a", "c", "d", "e"]]
    assert allowed_finals(init, gaps, [0, 1]) == [init, ["b", "a", "c", "d", "e"], ["a", "b", "e", "d", "c"], ["b", "a", "e", "d", "c"]]
    share = [gap("a", "b"), gap("a", "c")]                                 # 两条缺口共用一个人：依次对换
    assert allowed_finals(init, share, [0, 1]) == [init, ["b", "a", "c", "d", "e"], ["c", "b", "a", "d", "e"], ["b", "c", "a", "d", "e"]]


def test_step2_accepts_only_a_swap_inside_a_gap_settled_by_fetched_facts(monkeypatch):
    """实锤才调名次（代码强制，不只写在提示词里）：终榜只许是只凭表的榜、或实锤缺口那两个人对换之后的样子；
    没定下来、没取到事实的缺口换了位、或动了缺口以外的人 = 越界，整份第 2 步不采纳，榜与定位沿用第 1 步。"""
    doc, coarse = _s2_doc(), _coarse(_s2_doc())

    def run(reply2, probe=_fake_probe):
        monkeypatch.setattr(gap_fine, "execute_probe", probe)
        seen: list[str] = []
        llm = lambda p: (seen.append(p) or (_reply1() if len(seen) == 1 else reply2), {"input_tokens": 10, "output_tokens": 5})  # noqa: E731
        return rerank_causal_fine_llm(doc, coarse, llm, probe_ctx=object())

    ok = run(_reply2())                                    # 核对 = 定下来、两条事实都取到：这一对可以对换
    assert ok["step2_status"] == "OK" and ok["ranking"] == FINAL and ok["usage"] == {"in": 20, "out": 10}
    assert ok["checks"] == CHECKS and "step2_rejected" not in ok
    assert [(c["service"], c["relation"]) for c in ok["causal"]] == [("svc-a", "self_change"), ("svc-b", "dragged"), ("svc-e", "self_change")]
    validate_causal_fine(_doc(doc, ok), doc["pool_services"])
    kept = run(_reply2(ranking=INITIAL))                   # 定下来了也可以不换；实锤那一对的定位照样按第 2 步重写
    assert kept["step2_status"] == "OK" and kept["ranking"] == INITIAL
    assert [(c["service"], c["relation"]) for c in kept["causal"]] == [("svc-b", "dragged"), ("svc-a", "self_change"), ("svc-e", "self_change")]
    # 没定下来（no）却换了位：越界
    no = [{"gap": 0, "settled": "no", "reading": "nothing decisive"}]
    over = run(_reply2(checks=no))
    assert over["status"] == S3_OK and over["step2_status"] == S3_OVERREACH and over["supplemented"] is True
    assert over["ranking"] == INITIAL == over["initial_ranking"] and over["causal"] == NOTES1 == over["initial_causal"]
    assert over["checks"] == [] and "step2_overreach" in over["error"] and over["usage"] == {"in": 20, "out": 10} and over["llm_calls"] == 2
    assert over["step2_rejected"]["ranking"] == FINAL and over["step2_rejected"]["checks"] == no
    assert over["step2_rejected"]["causal"] == NOTES2                   # 模型第 2 步写的那份定位原样留痕（没被采纳）
    od = _doc(doc, over)
    validate_causal_fine(od, doc["pool_services"])
    rec = run_stage3._record(od)
    assert rec["step2_status"] == S3_OVERREACH and rec["ranking"] == INITIAL and rec["n_overreach"] == 1
    for key, bad in (("step2_rejected", None), ("step2_rejected", {"ranking": FINAL[:4], "causal": [], "checks": []}),
                     ("step2_rejected", {"ranking": FINAL, "causal": "x", "checks": []}),
                     ("ranking", FINAL), ("checks", no)):
        with pytest.raises(ValueError):
            validate_causal_fine({**od, key: bad}, doc["pool_services"])
    with pytest.raises(ValueError, match="step2_rejected"):
        validate_causal_fine({**_doc(doc, ok), "step2_rejected": {"ranking": FINAL, "causal": [], "checks": []}}, doc["pool_services"])

    def nothing(ctx, tool, args):                          # 数据源取不到：核对写着 yes 也不算实锤
        return {"tool": tool, "view": "digest", "mode": "unavailable", "items": [], "stats": {}, "summary": "traces unavailable"}

    blind = run(_reply2(), probe=nothing)
    assert [f["status"] for f in blind["facts"]] == ["unavailable", "unavailable"] and blind["step2_status"] == S3_OVERREACH
    assert blind["ranking"] == INITIAL and blind["causal"] == NOTES1
    # 动了缺口以外的人：越界（哪怕缺口那一对也换了）
    for stray in (["svc-b", "svc-e", "svc-a", "svc-g", "svc-d"], ["svc-a", "svc-e", "svc-b", "svc-g", "svc-d"], list(reversed(INITIAL))):
        assert run(_reply2(ranking=stray))["step2_status"] == S3_OVERREACH
        assert run(_reply2(ranking=stray))["ranking"] == INITIAL

    def half(ctx, tool, args):                             # 两条补查只取到一条：取到的那条也算事实
        return nothing(ctx, tool, args) if tool == "probe_new_logs" else _fake_probe(ctx, tool, args)

    assert run(_reply2(), probe=half)["step2_status"] == "OK" and run(_reply2(), probe=half)["ranking"] == FINAL


def test_a_rejected_second_step_leaves_no_second_step_traces_and_the_product_still_passes_the_contract(monkeypatch):
    """第 2 步越界被拒、而模型那份回复里还带着写坏的定位（前 k 名以外的人、词表外的关系、名单外的名字）：
    被拒的第 2 步不留第 2 步的丢弃痕迹（契约：第 2 步的留痕只在第 2 步成功时才有），产物照样过契约——
    2026-12-06 首次实测就栽在这条不一致上：4 案模型已答完，校验抛异常、产物没落盘，整批的汇总也没写成。
    第 2 步被采纳时，同样的写坏定位照常逐条留痕（标 step 2）。"""
    doc = _s2_doc()
    seven = ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e", "svc-f", "svc-g"]          # 名单 7 人、k = 5：第 6 名起在前 k 名以外
    coarse = _coarse(doc, shortlist=seven, table_services=seven)
    initial, final = ["svc-b", "svc-a", "svc-e", "svc-g", "svc-d", "svc-c", "svc-f"], ["svc-a", "svc-b", "svc-e", "svc-g", "svc-d", "svc-c", "svc-f"]
    first = json.dumps({"ranking": initial, "causal": CAUSAL1, "gaps": GAPS, "requests": REQS})
    stray = {"svc-c": {"relation": "self_change", "basis": "ranked sixth"},
             "svc-f": {"relation": "caused_it_all", "basis": ""},
             "svc-zzz": {"relation": "dragged", "basis": ""}}
    monkeypatch.setattr(gap_fine, "execute_probe", _fake_probe)

    def run(checks):
        seen: list[str] = []
        reply2 = json.dumps({"checks": checks, "ranking": final, "causal": {**CAUSAL2, **stray}})
        llm = lambda p: (seen.append(p) or (first if len(seen) == 1 else reply2), {"input_tokens": 10, "output_tokens": 5})  # noqa: E741
        return rerank_causal_fine_llm(doc, coarse, llm, probe_ctx=object())

    over = run([{"gap": 0, "settled": "no", "reading": "nothing decisive"}])          # 没定下来却换了位：越界
    assert over["step2_status"] == S3_OVERREACH and over["ranking"] == initial and over["causal"] == NOTES1
    assert over["step2_rejected"]["causal"] == NOTES2 and over["causal_dropped"] == []
    od = _doc(doc, over)
    validate_causal_fine(od, doc["pool_services"])                                   # 修前：这里抛「causal_dropped 条目非法」
    assert run_stage3._record(od)["n_overreach"] == 1

    ok = run(CHECKS)                                                                 # 定下来且事实取到：这一份被采纳
    assert ok["step2_status"] == "OK" and ok["ranking"] == final
    # 写坏的三条（解析时丢弃）+ 第 2 步给实锤那一对以外的人写的三条（只重写实锤那一对，其余沿用第 1 步）都留痕、都标 step 2
    assert sorted(d["service"] for d in ok["causal_dropped"]) == ["svc-c", "svc-d", "svc-e", "svc-f", "svc-g", "svc-zzz"]
    assert {d["step"] for d in ok["causal_dropped"]} == {2}
    assert {d["reason"] for d in ok["causal_dropped"]} <= {"outside_top", "relation", "service", "duplicate", "outside_settled_gap"}
    assert sorted(d["service"] for d in ok["causal_dropped"] if d["reason"] == "outside_settled_gap") == ["svc-d", "svc-e", "svc-g"]
    assert [(c["service"], c["relation"]) for c in ok["causal"]] == [("svc-a", "self_change"), ("svc-b", "dragged"), ("svc-e", "self_change")]
    validate_causal_fine(_doc(doc, ok), doc["pool_services"])


# ---- 4. 契约 ----


def test_causal_fine_contract_and_other_contracts_stay_separate(monkeypatch):
    doc, coarse = _s2_doc(), _coarse(_s2_doc())
    monkeypatch.setattr(gap_fine, "execute_probe", _fake_probe)
    seen: list[str] = []

    def llm(p):
        seen.append(p)
        return (_reply1() if len(seen) == 1 else _reply2()), {"input_tokens": 700 * len(seen), "output_tokens": 100}

    d = run_stage3_case(doc, mode=CAUSAL_FINE_MODE, model="fake", llm_fn=llm, coarse_doc=coarse, probe_ctx=object())
    validate_causal_fine(d, doc["pool_services"])
    assert (VALID_MODES == RANKING_MODES | SHORTLIST_MODES | FINE_MODES | FINE_MENU_MODES | HYPO_FINE_MODES | GAP_FINE_MODES
            | CAUSAL_FINE_MODES)
    assert CAUSAL_FINE_MODES == frozenset({CAUSAL_FINE_MODE})
    for other in (validate_fine, validate_shortlist, validate_ranking, validate_fine_menu, validate_hypo_fine, validate_gap_fine):
        with pytest.raises(ValueError, match="schema 不符"):
            other(d, doc["pool_services"])
    with pytest.raises(ValueError, match="非法 mode"):
        validate_causal_fine({**d, "mode": GAP_FINE_MODE})
    with pytest.raises(ValueError, match="非法 status"):
        validate_causal_fine({**d, "status": "S3_GATED"})
    with pytest.raises(ValueError, match="缺顶层字段"):
        validate_causal_fine({k: v for k, v in d.items() if k != "initial_causal"}, doc["pool_services"])
    # 因果定位：各自只许写自己那份榜的前 causal_expected 名、关系在词表内、不重复、basis 是字符串
    n = lambda s, r, b="": {"service": s, "relation": r, "basis": b}  # noqa: E731
    for key, ranking in (("initial_causal", "initial_ranking"), ("causal", "ranking")):
        for bad in ([n("svc-f", "self_change")], [n("svc-b", "root_cause")], [n("svc-b", "self_change")] * 2,
                    [n("svc-b", "self_change", 5)], [{"service": "svc-b"}], "all self_change", [[n("svc-b", "self_change")]]):
            with pytest.raises(ValueError):
                validate_causal_fine({**d, key: bad}, doc["pool_services"])
        with pytest.raises(ValueError, match="前"):
            validate_causal_fine({**d, key: [n(ranking[4], "unsettled")], "causal_expected": 4}, doc["pool_services"])
    for bad_exp in (0, 4, 6, -1, 2.0, True, "5"):
        with pytest.raises(ValueError):
            validate_causal_fine({**d, "causal_expected": bad_exp}, doc["pool_services"])
    for bad_drop in ({}, [{"service": "svc-f"}], [{"reason": 3}], ["x"], [{"step": 3, "service": "svc-a", "reason": "relation"}],
                     [{"step": True, "service": "svc-a", "reason": "relation"}]):
        with pytest.raises(ValueError):
            validate_causal_fine({**d, "causal_dropped": bad_drop}, doc["pool_services"])
    validate_causal_fine({**d, "causal_dropped": [{"step": 1, "service": "svc-f", "reason": "service"},
                                                   {"step": 2, "service": "svc-a", "reason": "duplicate"}]}, doc["pool_services"])
    # 第 2 步没成功就不许有第 2 步的留痕
    with pytest.raises(ValueError, match="causal_dropped"):
        validate_causal_fine({**d, "ranking": INITIAL, "causal": NOTES1, "checks": [], "step2_status": S3_CALL_FAILED,
                              "causal_dropped": [{"step": 2, "service": "svc-a", "reason": "relation"}]}, doc["pool_services"])
    # 结构同先出榜后补缺口：核对没覆盖缺口、补查与事实对不上、两份榜不是完整排列都拒绝
    for key, bad in (("checks", []), ("checks", [{"gap": 9, "settled": "yes", "reading": ""}]),
                     ("requests", d["requests"][:1]), ("facts", d["facts"][:1]),
                     ("initial_ranking", FINAL[:4]), ("ranking", [*FINAL[:4], "svc-f"])):
        with pytest.raises(ValueError):
            validate_causal_fine({**d, key: bad}, doc["pool_services"])
    # 第 1 步失败：两份榜、定位、缺口、补查、事实都得是空的
    dead = {**d, "status": S3_PARSE_FAILED, "ranking": [], "initial_ranking": [], "causal": [], "initial_causal": [],
            "causal_expected": 0, "causal_dropped": [], "gaps": [], "requests": [], "facts": [], "rejected_requests": [],
            "checks": [], "step2_status": "NOT_NEEDED", "supplemented": False}
    validate_causal_fine(dead, doc["pool_services"])
    for key, bad in (("initial_causal", NOTES1), ("causal", NOTES2), ("causal_expected", 5), ("causal_dropped", [{"step": 1, "service": "svc-f", "reason": "service"}])):
        with pytest.raises(ValueError, match="非空"):
            validate_causal_fine({**dead, key: bad}, doc["pool_services"])
    for bad_sl in (["ghost"], ["svc-a", "svc-a"]):
        with pytest.raises(ValueError):
            validate_causal_fine({**dead, "shortlist": bad_sl}, doc["pool_services"])
    # 纯精排的产物过不了本契约
    plain = run_stage3_case(doc, mode="fine", model="fake", coarse_doc=coarse, llm_fn=lambda p: (json.dumps({"ranking": FINAL}), {}))
    with pytest.raises(ValueError, match="schema 不符"):
        validate_causal_fine(plain, doc["pool_services"])
    # --mode causal_fine 必须给初排存档：在任何目录创建 / 密钥读取 / LLM 调用之前就报错
    with pytest.raises(SystemExit):
        run_stage3.main(["--mode", CAUSAL_FINE_MODE, "--stage2-dir", "delta_rca/outputs/stage2_m3_gen_v4",
                         "--out", "delta_rca/outputs/never_causal"])


# ---- 5. 静态锁：代码不排序、不判关系、不判缺口；零门槛；零系统事实；不带榜前假设 ----

def test_causal_module_carries_no_ranking_logic_no_pre_ranking_machinery_and_no_system_facts():
    path = Path(run_stage3.__file__).with_name("causal_fine.py")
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
    idents = {t.string for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.NAME}
    for bad in ("hypotheses", "STEP_HYPOTHESES", "STEP_COMPARE", "HYPO_ROLES", "changes"):
        assert bad not in idents, bad                                             # 榜前假设的机制、改动说明都不进本模块的代码
    for shared in ("RULE_CHANGE_VS_BACKGROUND", "RULE_PROPAGATION_DIRECTION", "build_fine_table", "full_permutation",
                   "_keep_gaps", "_keep_requests", "_keep_checks", "run_request", "READ_NOTE", "declared_tools",
                   "tool_lines", "fact_header"):
        assert shared in idents, shared                                           # 两条共用原则、精排表、取数与校验都是复用，不另写一份


# ---- 6. 跑批入口：完整命令行路径（假传输层 + 合成存档，零网络）----

def _fake_archive(tmp_path, monkeypatch, *, probe, name):
    """在临时目录里放一份第二层产物与初排存档；传输层换成脚本化假模型；输出目录守卫指到临时目录。"""
    import types
    base = tmp_path / name
    doc = _s2_doc()
    s2_dir, coarse_dir = base / "s2", base / "coarse"
    s2_dir.mkdir(parents=True), coarse_dir.mkdir()
    (s2_dir / "session-888888.json").write_text(json.dumps(doc), encoding="utf-8")
    (coarse_dir / "session-888888.json").write_text(json.dumps(_coarse(doc), ensure_ascii=False), encoding="utf-8")
    (coarse_dir / "config.json").write_text(json.dumps({"mode": "coarse", "stage2_dir": str(s2_dir)}), encoding="utf-8")
    seen: list[str] = []

    def call_llm(prompt, key, model, effort):
        seen.append(prompt)
        return (_reply1() if len(seen) == 1 else _reply2(ranking=INITIAL, causal=NOTES1)), {"input_tokens": 10, "output_tokens": 2}

    monkeypatch.setitem(sys.modules, "run_zeroshot", types.SimpleNamespace(_load_api_key=lambda: "k", call_llm=call_llm))
    monkeypatch.setattr(run_stage3, "_guard_out", lambda p: base / "out")
    monkeypatch.setattr(run_stage3, "build_es_client", lambda: None)             # 不连真实数据源
    monkeypatch.setattr(gap_fine, "execute_probe", _fake_probe if probe else _never_probe)
    return coarse_dir, base / "out", seen


def test_cli_causal_fine_full_path(tmp_path, monkeypatch, capsys):
    args = ["--workers", "1", "--sessions", "session-888888", "--model", "fake", "--out", "ignored", "--mode", CAUSAL_FINE_MODE]
    coarse_dir, out, seen = _fake_archive(tmp_path, monkeypatch, probe=True, name="with_data")
    run_stage3.main(["--coarse-dir", str(coarse_dir), *args])
    d = json.loads((out / "session-888888.json").read_text(encoding="utf-8"))
    assert d["status"] == S3_OK and all(f["status"] == "ok" for f in d["facts"]) and d["ranking"] == INITIAL
    assert d["initial_causal"] == NOTES1 and d["causal"] == NOTES1
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    rec = json.loads((out / "run_records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert cfg["mode"] == CAUSAL_FINE_MODE and cfg["n"] == 1 and rec["llm_calls"] == 2 and len(seen) == 2
    assert rec["n_causal"] == len(NOTES1) and rec["causal"] == NOTES1 and rec["n_requests"] == 2 and rec["tools"] == ["logs", "edge"]
    out_text = capsys.readouterr().out
    assert "榜后因果定位" in out_text and "写缺口 1/1 案" in out_text
    # 数据源没接上：两条补查都取不到 → 本案不报错、产物落盘，收尾时报错
    coarse_dir, out, seen = _fake_archive(tmp_path, monkeypatch, probe=False, name="no_data")
    with pytest.raises(ValueError, match="unavailable"):
        run_stage3.main(["--coarse-dir", str(coarse_dir), *args])
    d = json.loads((out / "session-888888.json").read_text(encoding="utf-8"))
    assert d["status"] == S3_OK and d["step2_status"] == "OK" and d["ranking"] == INITIAL
    assert [f["status"] for f in d["facts"]] == ["unavailable", "unavailable"] and d["supplemented"] is True
    assert len(seen) == 2 and "unavailable" in seen[1]
