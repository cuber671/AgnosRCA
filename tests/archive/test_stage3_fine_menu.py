"""第三层两步主线「粗选带点名 → 精排带补查」（fine_menu）单元测试（delta_rca；全离线，零 LLM/ES/Prom/GT）。

锁语义：
- 第 1 步 = 粗选：全表 + 四条选人规则 + 补查菜单；回复带三键（shortlist / reasons / requests）；
  点名只能点名单内的候选（名单外即使有数据也丢弃留痕，reason=shortlist），有数据才可点（reason=unreported）；
- 第 2 步 = 精排：粗选的精排表 + 初步顺位与入选事实 + 补查块，三条判读原则不动；
  一条没点时第 2 步提示词与不带补查的精排提示词逐字节相同；
- 补查块 = menu_llm 同一渲染函数（同一记法、同一预算），注一句对称读法：点了但内部没变化不因此更弱、
  没被点到也不因此更弱（menu_llm 实测的两种误读都封住）；
- 失败可见：任一步调用 / 解析失败如实入档（step1:/step1_parse:/step2:/step2_parse:），代码不替模型补榜；
- 契约 delta_rca.stage3.fine_menu@v1：status=OK 时终榜必须是名单的完整排列，requests 只含名单内服务。
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.adapter import MetricSpec, default_adapter                                   # noqa: E402
from delta_rca.policy import CHANGED, FLAT                                                   # noqa: E402
from delta_rca.archive import fine_menu as FM                                           # noqa: E402
from delta_rca.stage3_rerank.contract import FINE_MENU_MODES, validate_fine_menu               # noqa: E402
from delta_rca.archive.coarse import REASON_CHARS                                          # noqa: E402
from delta_rca.archive.fine import FINE_HEAD, build_fine_prompt, build_fine_table          # noqa: E402
from delta_rca.archive.fine_menu import (                                                  # noqa: E402
    COARSE_HEAD, RULE_KEEP_CALL_CHAIN, RULE_KEEP_OWN_CHANGE, RULE_ONSET_IS_NOT_CHANGE, RULE_READ_EVERY_ROW,
    FINE_MENU_MODE, build_coarse_menu_prompt, parse_coarse_menu, rerank_fine_menu_llm,
)
from delta_rca.stage3_rerank.menu_rerank import (                                                # noqa: E402
    MENU_HEAD, SUPPLEMENT_HEAD, build_menu, render_request_block,
)
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED                 # noqa: E402
from delta_rca.archive.run_stage3_legacy import _record, run_stage3_case                            # noqa: E402

VERDICT_WORDS = ("NEW", "SURGE", "ZERO_DIP", "SATURATION", "DROP", "CHRONIC", "QUIET", "NO_DATA", "FLAT",
                 "STRONG_DELTA", "MODERATE_DELTA", "VICTIM_ONLY", "UP", "DOWN")
GROUPS = {
    "rt_mem": "Is the service's own runtime short of memory?",
    "rt_thr": "Are threads of the service's own runtime piling up?",
}


def _spec(signal, group, *, on_demand=False, unit="x", profile="rate_count", desc="") -> MetricSpec:
    return MetricSpec(signal=signal, expr=signal, owner_mode="application", tier="context", unit=unit,
                      profile=profile, group=group, desc=desc, on_demand=on_demand)


def _adapter():
    base = default_adapter()
    return replace(base, metric_groups=dict(GROUPS), metrics=(
        _spec("rt_in_table", "rt_mem", unit="ratio", profile="ratio_err", desc="a signal that stays in the table"),
        _spec("rt_pause", "rt_mem", on_demand=True, unit="s/s", profile="ratio_res", desc="fraction of time stopped"),
        _spec("rt_heap", "rt_mem", on_demand=True, unit="B", desc="heap bytes in use"),
        _spec("rt_threads", "rt_thr", on_demand=True, unit="thr", desc="live threads"),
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
                        _fact("rt_in_table", 0.1, 0.5, magnitude=4.0, unit="ratio")]),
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


def _no_verdict_words(text: str) -> list[str]:
    import re
    return [w for w in VERDICT_WORDS if re.search(rf"(?<![A-Za-z_]){re.escape(w)}(?![A-Za-z_])", text)]


def _llm_script(*replies):
    it = iter(replies)
    seen: list[str] = []

    def llm(p):
        seen.append(p)
        text, usage = next(it)
        return text(p) if callable(text) else (text, usage)
    llm.seen = seen
    return llm


# ---- 1. 第 1 步提示词：粗选规则 + 菜单 + 点名格式 ----

def test_coarse_menu_prompt_keeps_the_coarse_rules_and_adds_the_menu():
    p = build_coarse_menu_prompt("TABLE", "MENU-TEXT", k=5, max_requests=4)
    assert p.startswith(COARSE_HEAD) and "TABLE" in p
    for rule in (RULE_READ_EVERY_ROW, RULE_KEEP_OWN_CHANGE, RULE_KEEP_CALL_CHAIN, RULE_ONSET_IS_NOT_CHANGE):
        assert rule in p
    assert MENU_HEAD in p and "MENU-TEXT" in p
    assert "at most 4 candidates" in p and "shortlisted candidates" in p
    assert '"shortlist"' in p and '"reasons"' in p and '"requests"' in p
    assert all(ord(ch) < 128 for ch in p) and _no_verdict_words(p) == []
    with pytest.raises(ValueError):
        build_coarse_menu_prompt("TABLE", "MENU-TEXT", k=5, max_requests=0)


# ---- 2. 第 1 步解析：名单 + 只点名单内、有数据的候选 ----

def test_parse_coarse_menu_restricts_requests_to_the_shortlist_and_keeps_dropped_reasons():
    pool, reporters = ["svc-a", "svc-b", "svc-c", "svc-d"], ["svc-a", "svc-b", "svc-d"]
    text = json.dumps({"shortlist": ["Svc-A", "svc-b"], "reasons": {"svc-a": "gauge hit 0", "svc-z": "ignore"},
                       "requests": [{"service": "svc-a"}, {"service": "svc-c"}, {"service": "svc-b"},
                                    {"service": "svc-a"}, {"service": "elsewhere"}, {"service": "svc-d"}]})
    sl, reasons, reqs, dropped = parse_coarse_menu(text, pool, reporters, k=2, max_requests=2)
    assert sl == ["svc-a", "svc-b"] and reasons == {"svc-a": "gauge hit 0"}
    assert reqs == [{"service": "svc-a"}, {"service": "svc-b"}]
    assert [d["reason"] for d in dropped] == ["shortlist", "duplicate", "pool", "shortlist"]
    # svc-d 虽有数据但不在 2 席名单里：先按「名单外」丢弃，轮不到容量上限
    sl0, reasons0, reqs0, dropped0 = parse_coarse_menu(
        '{"shortlist": ["svc-a"], "requests": []}', pool, reporters, k=2, max_requests=4)
    assert (sl0, reasons0, reqs0, dropped0) == (["svc-a"], {}, [], [])
    with pytest.raises(ValueError):                                       # 没有 requests 键
        parse_coarse_menu('{"shortlist": ["svc-a"]}', pool, reporters, k=2, max_requests=4)
    with pytest.raises(ValueError):                                       # shortlist 全在池外
        parse_coarse_menu('{"shortlist": ["nope"], "requests": []}', pool, reporters, k=2, max_requests=4)
    with pytest.raises(ValueError):                                       # 没有 shortlist
        parse_coarse_menu('{"requests": []}', pool, reporters, k=2, max_requests=4)


# ---- 3. 第 2 步提示词：不带补查 = 精排原样（逐字节），带补查 = 原则不动 + 补查段 + 对称读法 ----

SHORTLIST = ["svc-a", "svc-b"]
REASONS = {"svc-a": "gauge hit 0", "svc-b": "threads up 3x"}


def test_zero_requests_fine_prompt_is_byte_identical_to_the_plain_fine_prompt():
    ft = build_fine_table(_s2_doc(), SHORTLIST)
    assert build_fine_prompt(ft["text"], SHORTLIST, REASONS) == \
        build_fine_prompt(ft["text"], SHORTLIST, REASONS, supplement_text="")


def test_fine_menu_prompt_keeps_the_fine_rules_and_adds_the_supplement_section():
    adp = _adapter()
    doc = _s2_doc()
    by = {c["service"]: c for c in doc["candidates"]}
    blocks = [render_request_block(by["svc-a"], adp), render_request_block(by["svc-b"], adp)]
    sections = [FM.request_section(s, b) for s, b in zip(SHORTLIST, blocks)]
    supplement = FM.supplement_blob(sections, blocks, adp)
    ft = build_fine_table(doc, SHORTLIST)
    plain = build_fine_prompt(ft["text"], SHORTLIST, REASONS)
    p = build_fine_prompt(ft["text"], SHORTLIST, REASONS, supplement_text=supplement)
    assert p.startswith(plain.split("\n\nOrder these candidates")[0])     # 说明与顺位段原样在前
    assert "Order these candidates, most likely root cause first, following three evidence rules:" in p
    assert SUPPLEMENT_HEAD in p and "## svc-a" in p and blocks[0]["text"] in p and blocks[1]["text"] in p
    assert "where: rt_pause = fraction of time stopped" in p
    assert "not weaker for having been requested" in p and "no requested facts is not weaker" in p
    assert "never by which block shows the largest number" in p    # 块内比大小不是升降理由（验尸教训）
    assert "1. svc-a: gauge hit 0" in p and "2. svc-b: threads up 3x" in p
    body = plain.split("\n\nOrder these candidates")[0]
    assert p == body + "\n\n" + supplement + plain[len(body):]      # 补查段只插在顺位段与判读原则之间
    assert all(ord(ch) < 128 for ch in p) and _no_verdict_words(p) == []


# ---- 4. 端到端：两次调用，第 2 步带补查块 ----

STEP1 = json.dumps({"shortlist": ["svc-a", "svc-b"],
                    "reasons": {"svc-a": "gauge hit 0", "svc-b": "threads up"},
                    "requests": [{"service": "svc-a"}, {"service": "svc-b"}]})
STEP1_NONE = json.dumps({"shortlist": ["svc-a", "svc-b"], "reasons": {}, "requests": []})
STEP2 = json.dumps({"ranking": ["svc-b", "svc-a"], "changes": "svc-b first: threads tripled"})


def test_fine_menu_two_calls_and_the_second_call_carries_the_blocks():
    llm = _llm_script((STEP1, {"input_tokens": 10, "output_tokens": 2}), (STEP2, {"input_tokens": 20, "output_tokens": 3}))
    doc = run_stage3_case(_s2_doc(), mode=FINE_MENU_MODE, model="fake", llm_fn=llm, k=3, adapter=_adapter())
    assert doc["status"] == S3_OK and doc["mode"] == FINE_MENU_MODE and doc["llm_calls"] == 2
    assert doc["shortlist"] == ["svc-a", "svc-b"] and doc["ranking"] == ["svc-b", "svc-a"]
    assert doc["requests"] == [{"service": "svc-a"}, {"service": "svc-b"}] and doc["rejected_requests"] == []
    assert doc["usage"] == {"in": 30, "out": 5} and doc["changes"] == "svc-b first: threads tripled"
    assert doc["reasons"] == {"svc-a": "gauge hit 0", "svc-b": "threads up"}
    assert len(llm.seen) == 2
    p1, p2 = llm.seen
    assert COARSE_HEAD in p1 and MENU_HEAD in p1 and FINE_HEAD in p2
    assert "## svc-a\n    rt_pause 0.001->0.05s/s" in p2 and "## svc-b\n    rt_threads 10->30thr" in p2
    assert "not weaker for having been requested" in p2
    assert [t["service"] for t in doc["request_trace"]] == ["svc-a", "svc-b"]
    validate_fine_menu(doc, doc["pool_services"])
    assert FINE_MENU_MODES == {FINE_MENU_MODE}
    rec = _record(doc)
    assert rec["shortlist"] == ["svc-a", "svc-b"] and rec["ranking"] == ["svc-b", "svc-a"]
    assert rec["n_requests"] == 2 and rec["llm_calls"] == 2


def test_fine_menu_with_no_requests_keeps_the_plain_fine_prompt():
    llm = _llm_script((STEP1_NONE, {}), (STEP2, {}))
    doc = run_stage3_case(_s2_doc(), mode=FINE_MENU_MODE, model="fake", llm_fn=llm, k=3, adapter=_adapter())
    assert doc["status"] == S3_OK and doc["requests"] == [] and doc["supplement_chars"] == 0
    ft = build_fine_table(_s2_doc(), ["svc-a", "svc-b"])
    assert llm.seen[1] == build_fine_prompt(ft["text"], ["svc-a", "svc-b"], {})   # 逐字节 = 不带补查的精排提示词


def test_fine_menu_failures_are_visible_and_never_backfilled():
    doc = _s2_doc()
    adp = _adapter()
    r = rerank_fine_menu_llm(doc, _llm_script(("{not json", {})), k=3, adapter=adp)
    assert r["status"] == S3_PARSE_FAILED and r["ranking"] == [] and r["llm_calls"] == 1
    assert r["error"].startswith("step1_parse:") and "raw_head" in r
    r = rerank_fine_menu_llm(doc, _llm_script((STEP1, {}), ('{"ranking": ["svc-a", "outside"]}', {})),
                             k=3, adapter=adp)
    assert r["status"] == S3_PARSE_FAILED and r["ranking"] == [] and r["llm_calls"] == 2
    assert r["error"].startswith("step2_parse:")

    def boom(p):
        raise RuntimeError("endpoint down")
    r = rerank_fine_menu_llm(doc, boom, k=3, adapter=adp)
    assert r["status"] == S3_CALL_FAILED and r["ranking"] == [] and r["llm_calls"] == 1 and r["shortlist"] == []
    r = rerank_fine_menu_llm(doc, _llm_script((STEP1, {}), boom), k=3, adapter=adp)
    assert r["status"] == S3_CALL_FAILED and r["ranking"] == [] and r["llm_calls"] == 2
    assert r["shortlist"] == ["svc-a", "svc-b"] and r["error"].startswith("step2:")
    stale = _s2_doc()
    for c in stale["candidates"]:
        c.pop("on_demand_facts")
    with pytest.raises(ValueError, match="重新生成"):
        rerank_fine_menu_llm(stale, _llm_script((STEP1, {}), (STEP2, {})), k=3, adapter=adp)
    with pytest.raises(ValueError, match="llm_fn"):
        run_stage3_case(doc, mode=FINE_MENU_MODE, model="fake", k=3, adapter=adp)


# ---- 5. 契约 ----

def _ok_doc():
    return {"schema": "delta_rca.stage3.fine_menu@v1", "session_id": "s", "mode": FINE_MENU_MODE,
            "model": "m", "k": 3, "pool_services": ["svc-a", "svc-b", "svc-c"],
            "shortlist": ["svc-a", "svc-b"], "requests": [{"service": "svc-b"}],
            "ranking": ["svc-b", "svc-a"], "status": "OK"}


def test_contract_fine_menu_locks_the_permutation_and_request_scope():
    validate_fine_menu(_ok_doc(), ["svc-a", "svc-b", "svc-c"])
    bad = _ok_doc() | {"ranking": ["svc-a", "svc-c"]}                     # 不是名单的完整排列
    with pytest.raises(ValueError, match="完整排列"):
        validate_fine_menu(bad)
    with pytest.raises(ValueError, match="shortlist"):
        validate_fine_menu(_ok_doc() | {"requests": [{"service": "svc-c"}]})   # 点了名单外
    with pytest.raises(ValueError, match="重复"):
        validate_fine_menu(_ok_doc() | {"requests": [{"service": "svc-b"}, {"service": "svc-b"}]})
    with pytest.raises(ValueError, match="非法 mode"):
        validate_fine_menu(_ok_doc() | {"mode": "menu_llm"})
    with pytest.raises(ValueError, match="schema"):
        validate_fine_menu(_ok_doc() | {"schema": "delta_rca.stage3.fine@v1"})
    with pytest.raises(ValueError, match="ranking 非空"):
        validate_fine_menu(_ok_doc() | {"status": "S3_CALL_FAILED"})
    with pytest.raises(ValueError, match="requests"):
        validate_fine_menu({k: v for k, v in _ok_doc().items() if k != "requests"})
