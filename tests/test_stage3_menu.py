"""第三层「模型看菜单点名补查」（menu_llm）单元测试（delta_rca；全离线，零 LLM/ES/Prom/GT）。

锁语义：
- 第二层把按需补查信号（适配器 on_demand）的事实算好、随候选入档（on_demand_facts），但不进表；
- 菜单只列适配器里标 on_demand 的类别，每类写明回答的问题与各条信号量什么，并列出本案哪些候选有这类数据；
  类别名与信号说明全部取自适配器，代码里不写任何一个；
- 点名粒度是候选：服务须在池内且有可补查事实，去重、截到上限；非法条目丢弃并留痕；没有 requests 键即解析失败；
- 补查块 = 该候选的全部按需事实，与第 6 列同一记法、同一把尺子：可比变化按幅度降序、从零出现排后、
  没变的只报条数，装不下写明省略数；
- 两步提示词共用一次过堂的判读原则（字节级相同）；终榜不看第 1 步写下的文字；
- 失败可见：任一步调用 / 解析失败都如实入档，代码不替模型补榜。
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.adapter import MetricSpec, default_adapter                                   # noqa: E402
from delta_rca.policy import CHANGED, FLAT                                                   # noqa: E402
from delta_rca.stage2_distill import table as T                                              # noqa: E402
from delta_rca.stage2_distill.run_stage2 import run_stage2_case                               # noqa: E402
from delta_rca.stage3_rerank import menu_rerank as MR                                         # noqa: E402
from delta_rca.stage3_rerank.contract import RANKING_MODES, validate_ranking                   # noqa: E402
from delta_rca.stage3_rerank.menu_rerank import (                                             # noqa: E402
    MENU_MODE, build_menu, build_menu_final_prompt, build_menu_prompt, parse_requests, render_request_block,
    request_section, rerank_menu_llm,
)
from delta_rca.stage3_rerank.prompt import PROMPT_HEAD, evidence_rules                         # noqa: E402
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED              # noqa: E402
from delta_rca.stage3_rerank.run_stage3 import run_stage3_case                                # noqa: E402

VERDICT_WORDS = ("NEW", "SURGE", "ZERO_DIP", "SATURATION", "DROP", "CHRONIC", "QUIET", "NO_DATA", "FLAT",
                 "STRONG_DELTA", "MODERATE_DELTA", "VICTIM_ONLY", "UP", "DOWN")
GROUPS = {
    "rt_mem": "Is the service's own runtime short of memory?",
    "rt_thr": "Are threads of the service's own runtime piling up?",
    "rt_pool": "Is the service waiting for a connection out of its own pool?",
}


def _spec(signal, group, *, on_demand=False, unit="x", profile="rate_count", desc="") -> MetricSpec:
    return MetricSpec(signal=signal, expr=signal, owner_mode="application", tier="context", unit=unit,
                      profile=profile, group=group, desc=desc, on_demand=on_demand)


def _adapter():
    """合成适配器：三个按需类别 + 一条照常进表的同类别信号；类别与说明都是合成的。"""
    base = default_adapter()
    return replace(base, metric_groups=dict(GROUPS), metrics=(
        _spec("rt_in_table", "rt_mem", unit="ratio", profile="ratio_err", desc="a signal that stays in the table"),
        _spec("rt_pause", "rt_mem", on_demand=True, unit="s/s", profile="ratio_res", desc="fraction of time stopped"),
        _spec("rt_heap", "rt_mem", on_demand=True, unit="B", desc="heap bytes in use"),
        _spec("rt_threads", "rt_thr", on_demand=True, unit="thr", desc="live threads"),
        _spec("rt_acquire", "rt_pool", on_demand=True, unit="s", profile="latency", desc="mean wait for a connection"),
    ))


def _fact(signal, base, fault, status=CHANGED, magnitude=None, from_zero=False, unit="x", lo=None, hi=None):
    d = {"signal": signal, "modality": "metric", "tier": "context", "unit": unit, "status": status,
         "base": base, "fault": fault, "base_std": 0.0, "fault_max": hi if hi is not None else fault,
         "fault_min": lo if lo is not None else fault, "ratio": None, "delta": None, "change": None,
         "magnitude": magnitude, "from_zero": from_zero}
    if status != FLAT and not from_zero:
        d.update(ratio=round(fault / base, 2) if base else None, delta=round(fault - base, 4),
                 change=round((fault - base) / base, 4) if base else None)
    return d


def _cand(svc, on_demand=()):
    return {
        "service": svc, "role": "business",
        "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None},
                   "b_score": None, "bearing": True, "first_onset": "2026-11-10T16:17:00Z",
                   "alert_count": 1, "topo_tag": "origin-like"},
        "stage2_added": False, "added_reason": None, "added_triggers": [],
        "n_observed": 0, "own_deltas": [], "magnitudes": {},
        "edges_in_new": [], "edges_out_new": [], "on_demand_facts": list(on_demand),
    }


def _s2_doc():
    cands = [
        _cand("svc-a", [_fact("rt_pause", 0.001, 0.05, magnitude=49.0, unit="s/s", lo=0.0, hi=0.1),
                        _fact("rt_heap", 2e8, 2.1e8, magnitude=0.05, unit="B"),
                        _fact("rt_acquire", 0.001, 0.001, status=FLAT, unit="s")]),
        _cand("svc-b", [_fact("rt_threads", 10, 30, magnitude=2.0, unit="thr"),
                        _fact("rt_heap", 0, 5e6, from_zero=True, unit="B", lo=0, hi=2e7)]),
        _cand("svc-c", []),
    ]
    return {
        "session_id": "session-777777",
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": 3, "k": 3, "stage1_gates": {"agree_top1": False, "n_paths_top1": 1},
        "stage1_prior_order": [c["service"] for c in cands],
        "pool_services": [c["service"] for c in cands],
        "added_services": [], "candidates": cands, "active_edges": [], "edge_magnitudes": {},
        "flat_total": 0, "config": {"guardrails": {"min_points": 2}},
    }


# ---- 1. 第二层：按需补查事实入档但不进表 ----

MEMBERS = ["api-gateway", "auth-service", "mysql"]
ROLES = {"api-gateway": "business", "auth-service": "business", "mysql": "platform"}
FLAGS = {m: True for m in MEMBERS}


def _s1_doc(pool=("api-gateway",)):
    pool_rec = [{"service": s, "paths": ["A"], "rank": {"A": i + 1, "B": None, "C": None}, "b_score": None,
                 "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 3, "topo_tag": "victim-like"}
                for i, s in enumerate(pool)]
    return {"session_id": "session-999999", "model": "fake", "k": len(pool), "pool": pool_rec,
            "prior_order": list(pool), "gates": {"agree_top1": False, "n_paths_top1": 1},
            "topo": {"tags": {s: "isolated" for s in MEMBERS}}}


def _tel():
    return {"window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
            "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
            "metrics": {"api-gateway": {
                "cpu_ratio": [{"base": [0.1, 0.1, 0.1], "fault": [0.9, 0.9, 0.9]}],
                "http_request_rate": [{"base": [5, 5, 5], "fault": [6, 6, 6]}],        # 按需：变了
                "cpu_throttling": [{"base": [0, 0, 0], "fault": [0, 0, 0]}],            # 按需：没变
            }},
            "edge_metrics": {}, "logs": {}, "client_edges": {}, "dep_traces": {}, "errors": []}


def test_stage2_keeps_on_demand_facts_in_the_doc_but_out_of_the_table():
    base = default_adapter()
    metrics = tuple(replace(m, on_demand=True) if m.signal in ("http_request_rate", "cpu_throttling") else m
                    for m in base.metrics)
    adp = replace(base, metrics=metrics)
    doc = run_stage2_case(_s1_doc(), _tel(), members=MEMBERS, roles=ROLES, candidate_flags=FLAGS, adapter=adp)
    api = {c["service"]: c for c in doc["candidates"]}["api-gateway"]
    assert [x["signal"] for x in api["own_deltas"]] == ["cpu_ratio"] and api["n_observed"] == 1
    facts = {x["signal"]: x for x in api["on_demand_facts"]}
    assert facts["http_request_rate"]["status"] == CHANGED and facts["http_request_rate"]["magnitude"] == 0.2
    assert facts["cpu_throttling"]["status"] == FLAT                          # 没变的也入档：补查块要报「几条没变」
    assert "http_request_rate" not in doc["table"]["text"]
    plain = run_stage2_case(_s1_doc(), _tel(), members=MEMBERS, roles=ROLES, candidate_flags=FLAGS)
    assert "http_request_rate" in plain["table"]["text"]                      # 不标 on_demand 时同一条信号照常进表
    assert "on_demand_facts" not in {k for c in plain["candidates"] for k in c} or all(
        not c["on_demand_facts"] for c in plain["candidates"])


# ---- 2. 菜单 ----

def test_menu_lists_on_demand_categories_and_the_candidates_that_have_them():
    menu = build_menu(_s2_doc(), _adapter())
    text = menu["text"]
    assert text.splitlines() == [
        "- rt_mem: Is the service's own runtime short of memory?",
        "    rt_pause [s/s]: fraction of time stopped",
        "    rt_heap [B]: heap bytes in use",
        "- rt_thr: Are threads of the service's own runtime piling up?",
        "    rt_threads [thr]: live threads",
        "- rt_pool: Is the service waiting for a connection out of its own pool?",
        "    rt_acquire [s]: mean wait for a connection",
        "Candidates that have them (the others have no such data):",
        "    svc-a: rt_mem, rt_pool",
        "    svc-b: rt_mem, rt_thr",
    ]
    assert "rt_in_table" not in text and "svc-c" not in text          # 进表的信号不列；没有可补查事实的候选不列
    assert all(ord(ch) < 128 for ch in text)
    assert menu["groups"] == {"rt_mem": ["rt_pause", "rt_heap"], "rt_thr": ["rt_threads"], "rt_pool": ["rt_acquire"]}
    assert menu["candidates"] == ["svc-a", "svc-b"]
    assert menu["reporters"] == {"svc-a": ["rt_mem", "rt_pool"], "svc-b": ["rt_mem", "rt_thr"]}


def test_menu_fails_fast_on_stage2_docs_without_on_demand_facts():
    doc = _s2_doc()
    for c in doc["candidates"]:
        c.pop("on_demand_facts")
    with pytest.raises(ValueError, match="重新生成"):
        build_menu(doc, _adapter())
    doc["candidates"][0].pop("service")
    with pytest.raises(ValueError):
        build_menu(doc, _adapter())


# ---- 3. 点单解析 ----

def test_parse_requests_normalizes_dedupes_caps_and_records_dropped_items():
    pool, have = ["svc-a", "svc-b", "svc-c", "svc-d"], ["svc-a", "svc-b", "svc-d"]
    text = json.dumps({"open": "Two candidates could each be the source.", "requests": [
        {"service": "Svc-A"}, {"service": "service-svc_b"}, {"service": "svc-a"}, {"category": "rt_mem"},
        {"service": "svc-c"}, {"service": "elsewhere"}, {"service": "svc-d"}]})
    why, reqs, dropped = parse_requests(text, pool, have, max_requests=2)
    assert why == "Two candidates could each be the source."
    assert reqs == [{"service": "svc-a"}, {"service": "svc-b"}]
    assert [d["reason"] for d in dropped] == ["duplicate", "pool", "unreported", "pool", "cap"]
    why0, reqs0, dropped0 = parse_requests('{"open": "nothing", "requests": []}', ["svc-a"], ["svc-a"], max_requests=4)
    assert (why0, reqs0, dropped0) == ("nothing", [], [])
    with pytest.raises(ValueError):                                       # 没有 requests 键
        parse_requests('{"ranking": ["svc-a"]}', ["svc-a"], ["svc-a"], max_requests=4)
    with pytest.raises(ValueError):                                       # requests 不是列表
        parse_requests('{"requests": "all"}', ["svc-a"], ["svc-a"], max_requests=4)


# ---- 4. 补查块 ----

def test_render_request_block_uses_the_table_notation_and_scale():
    adp = _adapter()
    by = {c["service"]: c for c in _s2_doc()["candidates"]}
    a = render_request_block(by["svc-a"], adp)
    assert a["text"] == ("rt_pause 0.001->0.05s/s (0..0.1; 50x; 49x scale); "
                         "rt_heap 200000000->210000000B (1.05x; 0.05x scale); 1 signal with zero change not listed")
    assert a["shown"] == 2 and a["flat"] == 1 and a["data"] is True and a["moved"] == 2
    assert a["signals"] == ["rt_pause", "rt_heap"]
    b = render_request_block(by["svc-b"], adp)                           # 可比按幅度在前、从零出现排后
    assert b["text"] == "rt_threads 10->30thr (3x; 2x scale); [from 0] rt_heap 0->5000000B (0..20000000)"
    c = render_request_block(by["svc-c"], adp)
    assert c["data"] is False and c["text"] == "no data for this candidate" and c["signals"] == []
    quiet = render_request_block(_cand("svc-q", [_fact("rt_acquire", 1, 1, status=FLAT, unit="s"),
                                                 _fact("rt_heap", 1, 1, status=FLAT, unit="B")]), adp)
    assert quiet["text"] == "2 signals with zero change" and quiet["flat"] == 2 and quiet["shown"] == 0


def test_render_block_shares_the_column_6_budgets_and_truncates_from_the_tail(monkeypatch):
    """补查块沿用第 6 列的字符预算：装不下从尾部整体省略并写明省略数；预算再小也不静默。"""
    adp = replace(_adapter(), metrics=tuple(_spec(f"rt_{i}", "rt_many", on_demand=True, desc="d") for i in range(1, 8)),
                  metric_groups={"rt_many": "?"})
    cand = _cand("svc-a", [_fact(f"rt_{i}", 1, 2, magnitude=float(i), unit="u") for i in range(1, 8)])
    block = render_request_block(cand, adp)
    assert block["text"].startswith("rt_7 1->2u (2x; 1x scale); rt_6 1->2u (2x; 1x scale); rt_5 1->2u")
    assert block["shown"] == 7 and "not listed" not in block["text"] and block["signals"][0] == "rt_7"
    monkeypatch.setattr(T, "OWN_CHARS", 60)
    block = render_request_block(cand, adp)
    assert block["text"] == "rt_7 1->2u (2x; 1x scale); (+6 less significant not listed)" and block["shown"] == 1
    monkeypatch.setattr(T, "OWN_CHARS", 30)
    block = render_request_block(cand, adp)
    assert block["text"] == "(+7 less significant not listed)" and block["shown"] == 0


# ---- 5. 提示词 ----

def _no_verdict_words(text: str) -> list[str]:
    import re
    return [w for w in VERDICT_WORDS if re.search(rf"(?<![A-Za-z_]){re.escape(w)}(?![A-Za-z_])", text)]


def test_menu_prompts_share_the_single_pass_rules_and_final_call_is_clean():
    menu = build_menu(_s2_doc(), _adapter())
    p1 = build_menu_prompt("TABLE", menu["text"], k=5, max_requests=4)
    assert p1.startswith(PROMPT_HEAD) and evidence_rules(5) in p1 and menu["text"] in p1
    assert "at most 4 candidates" in p1 and '"requests"' in p1 and "listed under the candidates line" in p1
    adp = _adapter()
    blocks = [render_request_block(c, adp) for c in _s2_doc()["candidates"][:2]]
    supplement = ("\n".join(request_section(c["service"], b) for c, b in zip(_s2_doc()["candidates"], blocks))
                  + "\n" + MR.request_legend(blocks, adp))
    assert supplement.splitlines()[0] == "## svc-a" and "## svc-b" in supplement
    p2 = build_menu_final_prompt("TABLE", supplement, k=5)
    assert p2.startswith(PROMPT_HEAD) and evidence_rules(5) in p2 and p2.count(evidence_rules(5)) == 1
    assert "# Requested runtime-state facts" in p2 and blocks[0]["text"] in p2 and blocks[1]["text"] in p2
    assert ("where: rt_pause = fraction of time stopped; rt_heap = heap bytes in use; rt_threads = live threads" in p2)
    assert "not weaker" in p2                                                 # 列出过的信号各一句说明，只写一次
    for p in (p1, p2):
        assert all(ord(ch) < 128 for ch in p) and _no_verdict_words(p) == []
    with pytest.raises(ValueError):
        build_menu_prompt("TABLE", menu["text"], k=5, max_requests=0)


# ---- 6. 端到端 ----

def _llm_script(*replies):
    """按调用顺序吐出回复；每次回复是 (text, usage)。"""
    it = iter(replies)
    seen: list[str] = []

    def llm(p):
        seen.append(p)
        text, usage = next(it)
        return text, usage
    llm.seen = seen
    return llm


REQ = json.dumps({"open": "svc-a and svc-b both changed.", "requests": [{"service": "svc-a"}, {"service": "svc-b"}]})
NONE = json.dumps({"open": "nothing", "requests": []})
RANK = json.dumps({"ranking": ["svc-b", "svc-a", "svc-c"]})


def test_menu_llm_two_calls_and_the_final_call_never_sees_step1_text():
    llm = _llm_script((REQ, {"input_tokens": 10, "output_tokens": 2}), (RANK, {"input_tokens": 20, "output_tokens": 3}))
    doc = run_stage3_case(_s2_doc(), mode=MENU_MODE, model="fake", llm_fn=llm, k=3, adapter=_adapter())
    assert doc["status"] == S3_OK and doc["mode"] == "menu_llm" and doc["llm_calls"] == 2
    assert doc["ranking"] == ["svc-b", "svc-a", "svc-c"] and doc["usage"] == {"in": 30, "out": 5}
    assert doc["requests"] == [{"service": "svc-a"}, {"service": "svc-b"}]
    assert doc["open"] == "svc-a and svc-b both changed." and doc["rejected_requests"] == []
    assert len(llm.seen) == 2
    assert "- rt_mem: Is the service's own runtime short of memory?" in llm.seen[0]
    assert "# Requested runtime-state facts" in llm.seen[1] and "## svc-a\n    rt_pause 0.001->0.05s/s" in llm.seen[1]
    assert "## svc-b\n    rt_threads 10->30thr" in llm.seen[1]
    assert "both changed" not in llm.seen[1]                              # 第 1 步写下的文字不进终榜提示词
    validate_ranking(doc, doc["pool_services"])
    assert "menu_llm" in RANKING_MODES


def test_menu_llm_with_no_requests_still_ranks_in_a_second_call():
    llm = _llm_script((NONE, {}), (RANK, {}))
    doc = run_stage3_case(_s2_doc(), mode=MENU_MODE, model="fake", llm_fn=llm, k=3, adapter=_adapter())
    assert doc["status"] == S3_OK and doc["requests"] == [] and doc["llm_calls"] == 2
    assert "# Requested runtime-state facts" not in llm.seen[1] and doc["supplement_chars"] == 0


def test_menu_llm_failures_are_visible_and_never_backfilled():
    doc = _s2_doc()
    adp = _adapter()
    r = rerank_menu_llm(doc, _llm_script(("{not json", {})), k=3, adapter=adp)
    assert r["status"] == S3_PARSE_FAILED and r["ranking"] == [] and r["llm_calls"] == 1
    assert r["error"].startswith("step1_parse:") and "raw_head" in r
    r = rerank_menu_llm(doc, _llm_script((REQ, {}), ('{"ranking": ["outside"]}', {})), k=3, adapter=adp)
    assert r["status"] == S3_PARSE_FAILED and r["ranking"] == [] and r["llm_calls"] == 2
    assert r["error"].startswith("step2_parse:")

    def boom(p):
        raise RuntimeError("endpoint down")
    r = rerank_menu_llm(doc, boom, k=3, adapter=adp)
    assert r["status"] == S3_CALL_FAILED and r["ranking"] == [] and r["llm_calls"] == 1
    doc = run_stage3_case(_s2_doc(), mode=MENU_MODE, model="fake", llm_fn=boom, k=3, adapter=adp)
    assert doc["status"] == S3_CALL_FAILED and doc["ranking"] == [] and doc["requests"] == []
    with pytest.raises(ValueError, match="重新生成"):
        stale = _s2_doc()
        for c in stale["candidates"]:
            c.pop("on_demand_facts")
        rerank_menu_llm(stale, _llm_script((REQ, {}), (RANK, {})), k=3, adapter=adp)
    with pytest.raises(ValueError, match="llm_fn"):
        run_stage3_case(doc, mode=MENU_MODE, model="fake", k=3, adapter=adp)
