"""第三层「先立因果角色假设、再做纠偏裁决」精排（hypo_fine）单元测试（delta_rca；全离线，零 LLM / ES / Prom / GT）。

锁语义：
- 输入与纯精排相同（粗选存档的有序名单 + 入选事实 + 名单内原文行，逐字节同全表、按初步顺排列），只在名单内定名次：
  不换人、不补人、不补查（纯表内：提示词里没有菜单、没有点名）；
- 提示词 = 三步机制：每个候选一条角色假设（只写角色、行里对得上的数字、需要而表里没有的观测；不写反对理由）
  → 三维横向对比（方向 / 自身变化 / 传播面）→ 纠偏；判读原则前两条与一次过堂字节级相同，第三条与纯精排首版
  （批 delta-stage3-fine）字节级相同——不含对着 21 个错案加的「直接性」一句（测试集迭代，留作独立验证的消融臂）；
- 假设先于榜写出（预注册）：hypotheses 必须覆盖名单上的每个候选、角色取自契约词表；终榜必须是名单的完整排列；
  任一不满足按解析失败如实入档——代码不照初步顺位补位、也不替模型补假设；
- 失败可见：调用 / 解析失败 → S3_CALL_FAILED / S3_PARSE_FAILED（榜与假设为空）；粗选失败案不调模型；
- 产物契约 delta_rca.stage3.hypo_fine@v1 与粗选 / 精排 / 终榜 / 两步主线产物互相不可冒充；
- 代码不排序、不判角色：榜 = 模型 JSON 里的 ranking 原样；模块零浮点字面量、不含目录信号名 / 服务名 / 案号、GT 盲；
- 提示词纯 ASCII、零判决词；
- 评价口径：精排口径照用（AC@1 / AC@3 / MRR@5、相对初步顺位的挽回 / 误杀），另按角色假设摆事实（读 GT，只在评价侧）。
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
from delta_rca.archive.hypo_fine_eval import autopsy, role_stats                             # noqa: E402
from delta_rca.archive import run_stage3_legacy as run_stage3                                           # noqa: E402
from delta_rca.archive.run_stage3_legacy import run_stage3_case                           # noqa: E402
from delta_rca.archive.coarse import shortlist_doc                                 # noqa: E402
from delta_rca.stage3_rerank.contract import (                                           # noqa: E402
    CAUSAL_FINE_MODES,
    FINE_MENU_MODES, FINE_MODES, GAP_FINE_MODES, HYPO_FINE_MODES, HYPO_FINE_SCHEMA, HYPO_ROLES, RANKING_MODES,
    SHORTLIST_MODES, VALID_MODES, validate_fine, validate_fine_menu, validate_hypo_fine,
    validate_ranking, validate_shortlist,
)
from delta_rca.archive.fine import (                                               # noqa: E402
    CHANGES_CHARS, DIRECTNESS_NOTE, FINE_HEAD, build_fine_table, correction_rule, fine_rule,
)
from delta_rca.archive.hypo_fine import (                                          # noqa: E402
    COMPARE_CHARS, DIMENSIONS, FACTS_CHARS, HYPO_HEAD, HYPO_FINE_MODE, NEEDS_CHARS, ROLES,
    build_hypo_prompt, hypo_fine_doc, parse_hypo, rerank_hypo_fine_llm,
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
FINAL = ["svc-b", "svc-a", "svc-e", "svc-g", "svc-d"]
REASONS = {"svc-a": "http_latency_p95 rose 8.1x scale", "svc-b": "up_status reached 0",
           "svc-e": "cpu_throttling appeared from 0"}
_ROW = re.compile(r"^svc-[a-z] \| ")


def _coarse(doc, **over):
    # 初排存档按 shortlist@v2 造：名单 = 表内全部候选（夹具里把 SHORTLIST 当作「表内有谁」）；精排函数只吃名单，不看表的大小
    res = {"table_order": "pool", "table_view": "facts", "prompt_chars": 10, "table_chars": 10,
           "status": S3_OK, "table_services": SHORTLIST, "shortlist": SHORTLIST, "appended": [],
           "repair": {"unknown": [], "duplicates": 0}, "reasons": REASONS, "usage": {}}
    res.update(over)
    return shortlist_doc(doc, res, model="fake", k=5)


def _hyp(svc, role, facts="row numbers", needs="none"):
    return {"service": svc, "role": role, "facts": facts, "needs": needs}


# 模型写的假设：按初步顺位；svc-g 的角色胶着（表里定不下来）
HYPS = [_hyp("svc-a", "dragged", "calls out to svc-b failed 5x", "svc-b inside state"),
        _hyp("svc-d", "minor"),
        _hyp("svc-g", "contested", "none of its signals moved", "who calls svc-g"),
        _hyp("svc-b", "source", "up_status reached 0"),
        _hyp("svc-e", "dragged")]
COMPARE = {"direction": "svc-a -> svc-b failed 5x: svc-b drives", "own_change": "svc-b up_status reached 0",
           "spread": "svc-b accounts for svc-a"}


def _reply(**over) -> str:
    obj = {"hypotheses": HYPS, **COMPARE, "ranking": FINAL, "changes": "svc-b to the top: up_status reached 0"}
    obj.update(over)
    return json.dumps(obj)


def _never(p):
    raise AssertionError("不应调用模型")


# ---- 1. 提示词 ----

def test_hypo_prompt_states_hypotheses_first_then_comparison_then_rules_and_reply():
    doc = _s2_doc()
    ft = build_fine_table(doc, SHORTLIST)
    p = build_hypo_prompt(ft["text"], SHORTLIST, REASONS)
    low = p.lower()
    assert all(ord(ch) < 128 for ch in p) and p.startswith(HYPO_HEAD) and _verdict_hits(p) == []
    assert HYPO_HEAD.startswith(". ".join(FINE_HEAD.split(". ")[:2]) + ". ")      # 开头两句与纯精排相同
    # 只列名单内的行（逐字节同全表、按初步顺排列）+ 初步顺位与粗选给出的入选事实
    rows = [l for l in ft["text"].splitlines() if _ROW.match(l)]
    assert [r.split(" | ")[0] for r in rows] == SHORTLIST and "svc-f | " not in p and "svc-c | " not in p
    assert "\n1. svc-a: http_latency_p95 rose 8.1x scale" in p and "\n5. svc-e: cpu_throttling appeared from 0" in p
    typed = build_hypo_prompt("TABLE", ["svc-a"], {"svc-a": "a→b – c’s\n中文"})
    assert "\n1. svc-a: a->b - c's\n" in typed and all(ord(ch) < 128 for ch in typed)
    # 顺序：表 → 初步顺位 → 第 1 步（角色假设）→ 第 2 步（三维对比）→ 第 3 步（纠偏）→ 三条判读原则 → 回复格式
    at = [p.index(x) for x in (
        "Preliminary order from the first pass", "Step 1, one role hypothesis per listed candidate",
        "Step 2, compare the listed candidates", "Step 3, correct the preliminary order",
        RULE_CHANGE_VS_BACKGROUND, RULE_PROPAGATION_DIRECTION, correction_rule(5, directness=False),
        "Reply with strict JSON only")]
    assert at == sorted(at) and len(set(at)) == len(at)
    # 角色词表 = 契约词表，在提示词里按同一顺序逐个定义；三个对比维度都在
    assert ROLES == ("source", "dragged", "minor", "contested") and set(ROLES) == HYPO_ROLES
    step1 = p[p.index("Step 1,"):p.index("Step 2,")]
    assert [r for r in ROLES if f"{r} (" in step1] == list(ROLES)
    assert DIMENSIONS == ("direction", "own_change", "spread")
    step2 = p[p.index("Step 2,"):p.index("Step 3,")]
    assert [d for d in DIMENSIONS if f"{d} (" in step2] == list(DIMENSIONS)
    for must in (
            # 先立假设、别写反例：只写角色、对得上的数字、需要而表里没有的观测
            "do not write arguments against a candidate", "one observation that is not in the table and would settle this role",
            "the table is the only evidence", "in the preliminary order",
            # 三维横向对比：谁推谁 / 自身突变 vs 外部连带 / 主导 vs 孤立大倍数
            "which side drives the change and which side is dragged", "caller -> callee",
            "substantive change of their own state", "move only along calls to or from another candidate",
            "accounts for the changes of the other candidates through the call chain",
            "large only as a ratio on a small baseline",
            # 克制纠偏、保住对的
            "does not stay above the candidate that drags it", "keep the preliminary order between them",
            "correct the preliminary order, do not reshuffle it", "no reason to keep a candidate down",
            "all 5 listed candidates, each exactly once"):
        assert must in low, must
    # v2 那句（对着错案加的「直接性」）不在；不借旧变体的反对理由；纯表内：没有菜单与点名
    assert correction_rule(5) not in p and "never by the size of continuous numbers" not in p
    # （表本身的图例带 no thresholds 一句：禁用词只查占位表之外的提示词正文）
    body = build_hypo_prompt("TABLE", SHORTLIST, REASONS).lower()
    for gone in ("ruled_out", "contenders", "rebuttal", "threshold", "listwise", "menu", "request", "probe"):
        assert gone not in body, gone
    # 回复格式：假设 → 三维对比 → 榜 → 改动说明；角色是占位符（不拿榜首先位的候选示范某个角色）
    keys = ['"hypotheses"', '"direction"', '"own_change"', '"spread"', '"ranking"', '"changes"']
    assert [p.index(x) for x in keys] == sorted(p.index(x) for x in keys)
    assert '"role": "<source | dragged | minor | contested>"' in p and '"<service5>"' in p and '"<service6>"' not in p
    assert "exactly 5 entries" in p and "put unchanged if you kept the preliminary order" in low
    p3 = build_hypo_prompt("TABLE", SHORTLIST[:3], {})
    assert "exactly 3 entries" in p3 and "all 3 listed candidates" in p3 and '"<service4>"' not in p3
    with pytest.raises(ValueError):
        build_hypo_prompt("TABLE", [], {})


def test_correction_rule_keeps_the_first_wording_and_makes_the_v2_sentence_opt_in():
    assert fine_rule(5) == correction_rule(5)                         # 纯精排 / 两步主线的现行文本（v2）一字不变
    first = correction_rule(5, directness=False)
    assert fine_rule(5) == first.replace("placed below it. A lower", "placed below it. " + DIRECTNESS_NOTE + "A lower")
    assert DIRECTNESS_NOTE in fine_rule(5) and DIRECTNESS_NOTE not in first
    for must in ("correct the preliminary order, do not reshuffle it", "keep a candidate where the first pass put it unless",
                 "no reason to keep a candidate down", "all 5 listed candidates, each exactly once"):
        assert must in first.lower(), must
    assert "all 3 listed candidates" in correction_rule(3, directness=False)


# ---- 2. 解析 ----

def test_parse_hypo_requires_a_hypothesis_per_candidate_and_a_full_permutation():
    typed = [{**h, "service": "service-" + h["service"].upper().replace("-", "_")} for h in HYPS]
    hyps, cmp_, rk, ch = parse_hypo("```json\n" + _reply(hypotheses=typed) + "\n```", SHORTLIST)
    assert [h["service"] for h in hyps] == SHORTLIST                     # 按名单（初步顺位）重排，名称规范化
    assert [h["role"] for h in hyps] == ["dragged", "minor", "contested", "source", "dragged"]
    assert hyps[3] == {"service": "svc-b", "role": "source", "facts": "up_status reached 0", "needs": "none"}
    assert hyps[0]["facts"] == "calls out to svc-b failed 5x" and hyps[2]["needs"] == "who calls svc-g"
    assert cmp_ == COMPARE and rk == FINAL and ch == "svc-b to the top: up_status reached 0"
    # 假设写成「服务名 → 角色 / 内容」的字典也算；角色大小写不敏感；没写 facts / needs 的记空串
    for as_dict in ({h["service"]: h["role"].title() for h in HYPS},
                    {h["service"]: {"role": h["role"].upper()} for h in HYPS}):
        hyps2, cmp2, rk2, ch2 = parse_hypo(json.dumps({"hypotheses": as_dict, **COMPARE, "ranking": FINAL}), SHORTLIST)
        assert [h["role"] for h in hyps2] == [h["role"] for h in HYPS] and rk2 == FINAL
        assert all(h["facts"] == "" and h["needs"] == "" for h in hyps2) and cmp2 == COMPARE and ch2 == ""
    for bad in ({"hypotheses": HYPS[:4], **COMPARE, "ranking": FINAL},                       # 少一个候选的假设
                {"hypotheses": [*HYPS[:4], _hyp("svc-f", "minor")], **COMPARE, "ranking": FINAL},   # 名单外的候选
                {"hypotheses": [_hyp("svc-a", "root cause"), *HYPS[1:]], **COMPARE, "ranking": FINAL},  # 角色不在词表
                {"hypotheses": [_hyp("svc-a", "source")] * 5, **COMPARE, "ranking": FINAL},  # 重复即缺漏
                {"hypotheses": HYPS, **COMPARE, "ranking": FINAL[:4]},                       # 榜不是完整排列
                {"hypotheses": HYPS, **COMPARE, "ranking": [*FINAL[:4], "svc-f"]},
                {"hypotheses": HYPS, **COMPARE},                                             # 缺榜
                {**COMPARE, "ranking": FINAL},                                               # 缺假设（直接出榜不算）
                {"ranking": FINAL},                                                          # 纯精排格式不能冒充
                {"hypotheses": "all dragged", **COMPARE, "ranking": FINAL},
                {"hypotheses": {h["service"]: 1 for h in HYPS}, **COMPARE, "ranking": FINAL}):
        with pytest.raises(ValueError):
            parse_hypo(json.dumps(bad), SHORTLIST)
    for no in ("no json", "```json\n[]\n```"):
        with pytest.raises(ValueError):
            parse_hypo(no, SHORTLIST)
    with pytest.raises(ValueError):
        parse_hypo(_reply(), [])
    # 前文夹带片段仍取末尾合法对象；末尾那个不合约时退回前一个合约对象
    assert parse_hypo('note {"x": 1}\n' + _reply(), SHORTLIST)[0] == [
        {**h} for h in sorted(HYPS, key=lambda h: SHORTLIST.index(h["service"]))]
    assert parse_hypo(_reply() + "\n" + json.dumps({"ranking": FINAL[:4]}), SHORTLIST)[2] == FINAL
    # 入档文字各设上限（工程预算，字符）
    long_ = _reply(hypotheses=[_hyp(h["service"], h["role"], "f" * (FACTS_CHARS + 50), "n" * (NEEDS_CHARS + 50)) for h in HYPS],
                   direction="d" * (COMPARE_CHARS + 50), changes="c" * (CHANGES_CHARS + 50))
    hyps3, cmp3, _, ch3 = parse_hypo(long_, SHORTLIST)
    assert (len(hyps3[0]["facts"]), len(hyps3[0]["needs"]), len(cmp3["direction"]), len(ch3)) == (
        FACTS_CHARS, NEEDS_CHARS, COMPARE_CHARS, CHANGES_CHARS)


# ---- 3. 端到端 + 契约 ----

def test_run_stage3_case_hypo_fine_end_to_end_and_contracts_stay_separate():
    doc = _s2_doc()
    coarse = _coarse(doc)
    seen: list[str] = []

    def llm(p):
        seen.append(p)
        return _reply(), {"input_tokens": 700, "output_tokens": 210}

    d = run_stage3_case(doc, mode=HYPO_FINE_MODE, model="fake", llm_fn=llm, coarse_doc=coarse)
    assert d["schema"] == HYPO_FINE_SCHEMA and d["mode"] == HYPO_FINE_MODE and d["status"] == S3_OK and d["model"] == "fake"
    assert d["shortlist"] == SHORTLIST and d["ranking"] == FINAL                # 名单原样保留 = 初步顺位；榜 = 模型给的
    assert d["hypotheses"] == HYPS and d["comparison"] == COMPARE
    assert d["changes"] == "svc-b to the top: up_status reached 0"
    assert d["pool_services"] == doc["pool_services"] and d["k"] == 5 and d["coarse_status"] == S3_OK
    assert d["llm_calls"] == 1 and d["usage"] == {"in": 700, "out": 210} and d["table_view"] == "facts"
    assert d["prompt_chars"] == len(seen[0]) and d["table_chars"] == len(build_fine_table(doc, SHORTLIST)["text"])
    assert all(ord(ch) < 128 for ch in seen[0]) and seen[0].startswith(HYPO_HEAD) and "svc-f | " not in seen[0]
    validate_hypo_fine(d, doc["pool_services"])
    # 各产物契约互相不可冒充
    assert VALID_MODES == RANKING_MODES | SHORTLIST_MODES | FINE_MODES | FINE_MENU_MODES | HYPO_FINE_MODES | GAP_FINE_MODES | CAUSAL_FINE_MODES
    assert FINE_MODES == frozenset({"fine"}) and HYPO_FINE_MODES == frozenset({HYPO_FINE_MODE})
    for other in (validate_fine, validate_shortlist, validate_ranking, validate_fine_menu):
        with pytest.raises(ValueError, match="schema 不符"):
            other(d, doc["pool_services"])
    with pytest.raises(ValueError, match="非法 mode"):
        validate_hypo_fine({**d, "mode": "fine"})
    with pytest.raises(ValueError, match="非法 status"):
        validate_hypo_fine({**d, "status": "S3_GATED"})
    # status=OK：假设必须覆盖名单上的每个候选、角色在词表内；终榜必须是名单的完整排列
    one = [_hyp(s, "minor") for s in SHORTLIST]
    for bad_h in ([], one[:4], [*one[:4], _hyp("svc-f", "source")], [_hyp("svc-a", "root cause"), *one[1:]],
                  [_hyp("svc-a", "source")] * 5, "all dragged", {s: "minor" for s in SHORTLIST}):
        with pytest.raises(ValueError):
            validate_hypo_fine({**d, "hypotheses": bad_h}, doc["pool_services"])
    with pytest.raises(ValueError, match="不是字典"):
        validate_hypo_fine({**d, "comparison": "text"}, doc["pool_services"])
    for bad_rk in (FINAL[:4], [*FINAL[:4], "svc-f"], [*FINAL[:4], FINAL[0]], ["ghost"] * 5, "svc-b"):
        with pytest.raises(ValueError):
            validate_hypo_fine({**d, "ranking": bad_rk}, doc["pool_services"])
    for bad_sl in (["ghost"], ["svc-a", "svc-a"], SHORTLIST + ["svc-f"]):
        with pytest.raises(ValueError):
            validate_hypo_fine({**d, "shortlist": bad_sl, "ranking": [], "hypotheses": []}, doc["pool_services"])
    with pytest.raises(ValueError, match="非空"):
        validate_hypo_fine({**d, "status": S3_PARSE_FAILED}, doc["pool_services"])      # 失败态不许带着榜
    with pytest.raises(ValueError, match="非空"):
        validate_hypo_fine({**d, "status": S3_PARSE_FAILED, "ranking": []}, doc["pool_services"])   # 也不许带着假设
    # 模型漏写一个候选的假设：解析失败如实入档，代码不补假设、不照初步顺位补位
    miss = run_stage3_case(doc, mode=HYPO_FINE_MODE, model="fake", coarse_doc=coarse,
                           llm_fn=lambda p: (json.dumps({"hypotheses": HYPS[:4], **COMPARE, "ranking": FINAL}),
                                             {"input_tokens": 5}))
    assert miss["status"] == S3_PARSE_FAILED and miss["ranking"] == []
    assert miss["hypotheses"] == [] and miss["comparison"] == {} and "changes" not in miss
    assert miss["usage"] == {"in": 5, "out": 0} and "raw_head" in miss and "假设" in miss["error"]
    validate_hypo_fine(miss, doc["pool_services"])

    def boom(p):
        raise RuntimeError("timeout")

    fail = rerank_hypo_fine_llm(doc, coarse, boom)
    assert fail["status"] == S3_CALL_FAILED and fail["ranking"] == [] and fail["hypotheses"] == [] and "timeout" in fail["error"]
    # 粗选失败案：没有名单可排，不调模型
    nod = run_stage3_case(doc, mode=HYPO_FINE_MODE, model="fake", llm_fn=_never, coarse_doc=_coarse(doc, status=S3_PARSE_FAILED, shortlist=[], reasons={}))
    assert nod["status"] == "S3_NO_SHORTLIST" and nod["ranking"] == [] and nod["shortlist"] == [] and nod["hypotheses"] == []
    assert nod["llm_calls"] == 0 and nod["usage"] == {} and nod["prompt_chars"] == 0
    validate_hypo_fine(nod, doc["pool_services"])
    # 入参不对直接报错
    with pytest.raises(ValueError, match="coarse_doc"):
        run_stage3_case(doc, mode=HYPO_FINE_MODE, model="fake", llm_fn=_never)
    with pytest.raises(ValueError, match="session"):
        rerank_hypo_fine_llm(doc, {**coarse, "session_id": "session-000000"}, _never)
    with pytest.raises(ValueError, match="候选池外|完整排列"):
        rerank_hypo_fine_llm(doc, {**coarse, "shortlist": ["ghost"]}, _never)
    # 纯精排产物不能顶着本契约过关，本契约的产物也过不了纯精排
    plain = run_stage3_case(doc, mode="fine", model="fake", coarse_doc=coarse,
                            llm_fn=lambda p: (json.dumps({"ranking": FINAL}), {}))
    with pytest.raises(ValueError, match="schema 不符"):
        validate_hypo_fine(plain, doc["pool_services"])
    with pytest.raises(ValueError, match="缺顶层字段"):
        validate_hypo_fine({**plain, "schema": HYPO_FINE_SCHEMA, "mode": HYPO_FINE_MODE}, doc["pool_services"])
    # run_records 带初步顺位与终榜（配对评价用）
    rec = run_stage3._record(d)
    assert rec["shortlist"] == SHORTLIST and rec["ranking"] == FINAL and rec["llm_calls"] == 1
    assert rec["usage"] == {"in": 700, "out": 210} and rec["prompt_chars"] == len(seen[0])
    # --mode hypo_fine 必须给粗选存档：在任何目录创建 / 密钥读取 / LLM 调用之前就报错
    with pytest.raises(SystemExit):
        run_stage3.main(["--mode", HYPO_FINE_MODE, "--stage2-dir", "delta_rca/outputs/stage2_m3_gen_v4",
                         "--out", "delta_rca/outputs/never_hypo"])


def test_hypo_fine_cli_requires_a_coarse_archive_before_touching_the_run(monkeypatch):
    def boom(p):
        raise AssertionError("参数检查应当在建目录 / 读密钥 / 调模型之前完成")

    monkeypatch.setattr(run_stage3, "_guard_out", boom)
    with pytest.raises(SystemExit):
        run_stage3.main(["--mode", HYPO_FINE_MODE, "--stage2-dir", "delta_rca/outputs/stage2_m3_gen_v4",
                         "--out", "delta_rca/outputs/never_hypo"])
    with pytest.raises(SystemExit):
        run_stage3.main(["--mode", "fine", "--out", "delta_rca/outputs/never_hypo"])       # 既有行为不变


# ---- 4. 静态锁：代码不排序、不判角色；零门槛；零系统事实 ----

def test_hypo_module_carries_no_ranking_logic_and_no_system_facts():
    path = Path(run_stage3.__file__).with_name("hypo_fine.py")
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, float)] == []
    assert "sorted(" not in src and ".sort(" not in src                          # 榜与假设都不由代码重排
    adp = default_adapter()
    names = sorted({m.signal for m in adp.metrics} | set(adp.metric_groups))
    lits = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    hit = [s for s in names if any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(s)}(?![A-Za-z0-9_])", t) for t in lits)]
    assert hit == []                                                               # 目录信号名 / 类别名不进算法代码
    assert not any(re.search(r"session-\d", t) for t in lits)                      # 零案号
    for banned in ("ground-truth", "gt_target", "BARO_RECORDS"):
        assert banned not in src                                                  # GT 盲


# ---- 5. 评价口径 ----

def test_hypo_fine_eval_role_stats_read_gt_on_the_evaluation_side_only():
    gt = {"session-1": "svc-b", "session-2": "svc-a", "session-3": "svc-d", "session-4": "svc-c",
          "session-5": "svc-b", "session-6": "svc-b", "session-7": "svc-e"}
    doc = lambda sid, **kw: {"session_id": sid, "status": "OK", "shortlist": SHORTLIST, "ranking": FINAL,  # noqa: E731
                             "hypotheses": HYPS, "comparison": COMPARE, **kw}
    contested = [_hyp("svc-a", "dragged"), _hyp("svc-d", "minor"), _hyp("svc-g", "contested"),
                 _hyp("svc-b", "contested"), _hyp("svc-e", "minor")]
    docs = [
        doc("session-1"),                                                   # 真因 svc-b（初步第 4）角色 source → 升到第 1：挽回
        doc("session-2"),                                                   # 真因 svc-a（初步第 1）角色 dragged → 掉出第 1：误杀
        doc("session-3", ranking=SHORTLIST, hypotheses=[_hyp(s, "minor") for s in SHORTLIST]),   # 真因 svc-d 角色 minor，原样不动
        doc("session-4"),                                                   # 真因不在名单
        doc("session-5", ranking=["svc-a", "svc-b", "svc-e", "svc-g", "svc-d"], hypotheses=contested),   # 真因角色 contested
        doc("session-6", status=S3_PARSE_FAILED, ranking=[], hypotheses=[], comparison={}),  # 失败案
        doc("session-7", hypotheses=[_hyp(s, "source", needs="x") for s in SHORTLIST]),     # 真因 svc-e（初步第 5）
    ]
    s = role_stats(docs, gt, k=5)
    assert s["n_ok"] == 6 and s["tc_in_shortlist"] == 5                    # 真因不在名单的案进 n_ok、不进真因角色统计；失败案两者都不进
    assert s["tc_role"] == {
        "source": {"n": 2, "top1": 1, "top3": 2}, "dragged": {"n": 1, "top1": 0, "top3": 1},
        "minor": {"n": 1, "top1": 0, "top3": 1}, "contested": {"n": 1, "top1": 0, "top3": 1}}
    assert s["top1_role"] == {"source": 4, "dragged": 1, "minor": 1}
    assert s["mis_killed"] == {"n": 1, "tc_role": {"dragged": 1}, "winner_role": {"source": 1}}
    assert s["rescued"] == {"n": 1, "tc_role": {"source": 1}, "displaced_role": {"dragged": 1}}
    assert s["kept_top1"] == 0 and s["top1_changed"] == 4 and s["unchanged_order"] == 1   # session-5 的第 1 名没换
    assert s["contested_per_case"] == {0: 2, 1: 3, 2: 1}                   # 每案角色胶着的候选个数
    assert s["needs_named"] == 11                                           # needs 写了东西的假设条数
    assert s["roles_assigned"] == {"source": 8, "dragged": 7, "minor": 10, "contested": 5}


def test_hypo_fine_eval_autopsy_states_role_hypotheses_of_mis_killed_cases(capsys):
    gt = {"session-2": "svc-a", "session-3": "svc-b"}
    doc = {"session_id": "session-2", "status": "OK", "shortlist": SHORTLIST, "ranking": FINAL, "hypotheses": HYPS,
           "comparison": COMPARE, "changes": "svc-b to the top: up_status reached 0"}
    bare = {"session_id": "session-3", "status": "OK", "shortlist": SHORTLIST, "ranking": FINAL, "hypotheses": []}
    autopsy(["session-2", "session-3"], {"session-2": doc, "session-3": bare}, gt)
    out = capsys.readouterr().out
    assert "session-2：真因 svc-a｜初步第 1 → 最终第 2" in out
    assert "真因 svc-a：角色 dragged｜数字 calls out to svc-b failed 5x｜needs svc-b inside state" in out
    assert "排在真因前面的 svc-b：角色 source｜数字 up_status reached 0｜needs none" in out
    assert "direction：svc-a -> svc-b failed 5x: svc-b drives" in out and "spread：svc-b accounts for svc-a" in out
    assert "改动说明：svc-b to the top: up_status reached 0" in out
    assert "session-3：真因 svc-b｜初步第 4 → 最终第 1" in out                 # 挽回案也摆得出事实（真因前面无人）
    assert "真因 svc-b：（没有角色假设）" in out and "own_change：（未写）" in out and "改动说明：（未写）" in out
