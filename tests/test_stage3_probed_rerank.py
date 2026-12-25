"""第三层模型自主单轮受控补查（probed_llm）单元测试（delta_rca；全离线，零 LLM/ES/Prom/GT）。

锁语义：
- 无门控、无候选分档：probed_llm 下每案都由模型自行决定「直接输出 ranking（1 次调用）」或「点单 1~2 个探针 + 终判（最多 2 次调用）」，代码不再替模型截断补查权限或点名胶着候选；
- 硬上限与安全拦截：超过 2 个探针自动截断为 2；池外服务名探针被拦截 / fail-visible；
- 全部提示词纯 ASCII；契约校验通过；run_stage3_case(mode='probed_llm') 端到端闭环；
- 终榜归属：终榜一律由 LLM 给出（selective_* 与零 LLM 对照打分器 mode=heuristic 均已删除）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.stage3_rerank import probed_rerank as PR                  # noqa: E402
from delta_rca.stage3_rerank.contract import validate_ranking            # noqa: E402
from delta_rca.stage3_rerank.probed_rerank import (                      # noqa: E402
    build_final_prompt_with_probes, build_probe_or_rank_prompt,
    parse_step1_response, rerank_probed_llm,
)
from delta_rca.stage3_rerank.probes import ProbeContext                  # noqa: E402
from delta_rca.stage3_rerank.rerank import S3_OK, S3_PARSE_FAILED        # noqa: E402
from delta_rca.stage3_rerank.run_stage3 import run_stage3_case           # noqa: E402


def _cand(svc, role="business", own=()):
    return {
        "service": svc, "role": role,
        "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None},
                   "b_score": None, "bearing": True, "first_onset": "2026-11-10T16:17:00Z",
                   "alert_count": 1, "topo_tag": "origin-like"},
        "stage2_added": False, "added_reason": None, "added_triggers": [],
        "n_observed": 4,
        "own_deltas": list(own), "magnitudes": {},
        "edges_in_new": [], "edges_out_new": [],
    }


def _s2_doc(svcs=("svc-a", "svc-b", "svc-c"), active_edges=()):
    cands = [_cand(svc) for svc in svcs]
    return {
        "session_id": "session-888888",
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": len(cands), "k": len(cands),
        "stage1_gates": {"agree_top1": False, "n_paths_top1": 1},
        "stage1_prior_order": [c["service"] for c in cands],
        "pool_services": [c["service"] for c in cands],
        "added_services": [], "candidates": cands,
        "active_edges": list(active_edges), "edge_magnitudes": {}, "flat_total": 0,
        "config": {"guardrails": {"min_points": 2}},
    }


def _pctx(pool, s2_doc=None):
    return ProbeContext(
        session_id="session-888888",
        window={"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        baseline_window={"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        pool_services=list(pool), members=list(pool),
        roles={s: "business" for s in pool}, dependencies=[], prom=None, es=None,
        stage2_doc=s2_doc,
    )


def test_gate_and_contention_code_are_removed():
    """无门控锁：代码不再做清晰/胶着分流，也不再替模型圈定胶着候选。"""
    for gone in ("should_probe", "contention_candidates", "describe_gate_reasons", "probe_targets"):
        assert not hasattr(PR, gone), f"已删门控符号 {gone} 仍存在"
    p = build_probe_or_rank_prompt("TABLE", k=5)
    assert all(ord(c) < 128 for c in p)
    assert "detected by the gate" not in p and "tied contenders" not in p
    assert '{"probe":' in p and '{"ranking":' in p
    with pytest.raises(TypeError):
        build_probe_or_rank_prompt("TABLE", k=5, tied=["svc-a"])


def test_parse_step1_caps_probes_and_blocks_outside_pool():
    pool = ["svc-a", "svc-b", "svc-c"]
    raw = (
        '{"probe": ['
        '{"tool": "probe_new_logs", "args": {"service": "ghost-svc"}},'
        '{"tool": "probe_new_logs", "args": {"service": "svc-a"}},'
        '{"tool": "probe_edge_detail", "args": {"src": "svc-a", "dst": "svc-b"}},'
        '{"tool": "probe_edge_detail", "args": {"src": "svc-b", "dst": "svc-c"}}'
        ']}'
    )
    act, calls = parse_step1_response(raw, pool, k=3)
    assert act == "probe" and len(calls) == 2
    assert calls[0]["tool"] == "probe_new_logs" and calls[0]["args"]["service"] == "svc-a"
    assert calls[1]["tool"] == "probe_edge_detail"

    with pytest.raises(ValueError):
        parse_step1_response('{"probe": [{"tool": "probe_new_logs", "args": {"service": "ghost"}}]}', pool)

    chatty_probe = (
        'Log sample {"msg": "timeout"} shows ambiguity between svc-a and svc-b.\n'
        '{"probe": [{"tool": "probe_edge_detail", "args": {"src": "svc-a", "dst": "svc-b"}}]}'
    )
    act2, calls2 = parse_step1_response(chatty_probe, pool, k=3)
    assert act2 == "probe" and len(calls2) == 1 and calls2[0]["tool"] == "probe_edge_detail"


def test_metrics_probe_requests_are_rejected_and_only_logs_and_edges_remain():
    """补查只补表里没有的事实：指标探针已删，模型若仍点单（旧提示词记忆 / 幻觉）一律拦截——
    单独点单 → 第 1 步契约不满足（fail-visible）；与合法探针混在一起 → 只执行合法的那条。"""
    pool = ["svc-a", "svc-b", "svc-c"]
    metrics = '{"tool": "probe_metrics_burst", "args": {"services": ["svc-a", "svc-b"]}}'
    with pytest.raises(ValueError):
        parse_step1_response('{"probe": [' + metrics + ']}', pool, k=3)
    mixed = '{"probe": [' + metrics + ', {"tool": "probe_edge_detail", "args": {"src": "svc-b", "dst": "svc-c"}}]}'
    act, calls = parse_step1_response(mixed, pool, k=3)
    assert act == "probe" and calls == [{"tool": "probe_edge_detail", "args": {"src": "svc-b", "dst": "svc-c"}}]
    assert "probe_metrics_burst" not in build_probe_or_rank_prompt("TABLE", k=5)
    assert "probe_new_logs" in build_probe_or_rank_prompt("TABLE", k=5)
    assert "probe_edge_detail" in build_probe_or_rank_prompt("TABLE", k=5)


def test_probed_llm_lets_model_decide_direct_or_probe_for_every_case():
    doc = _s2_doc()
    # 即使有唯一 ZERO_DIP，也不再被门控剥夺补查权：由模型自己决定直接答还是点单
    doc["candidates"][0]["own_deltas"] = [
        {"signal": "up_status", "modality": "metric", "status": "ZERO_DIP", "tier": "primary",
         "unit": "bool", "base": 1.0, "fault": 0.5, "fault_min": 0.0, "fault_max": 1.0,
         "ratio": 0.5, "change": -0.5, "magnitude": 1.0}
    ]
    doc["candidates"][0]["magnitudes"] = {"up_status": 1.0}

    # 1. 模型自己判断表内已清晰 → 第 1 步直接输出 ranking（1 次调用，probed=False）
    seen1 = []
    def llm_direct(p):
        seen1.append(p)
        assert all(ord(c) < 128 for c in p)
        return '{"ranking": ["svc-a", "svc-b", "svc-c"]}', {"input_tokens": 500, "output_tokens": 20}
    r1 = run_stage3_case(doc, mode="probed_llm", model="fake", llm_fn=llm_direct,
                         probe_ctx=_pctx(doc["pool_services"], doc), k=3)
    assert r1["status"] == S3_OK and not r1["probed"] and r1["llm_calls"] == 1 and len(seen1) == 1
    assert "probe_new_logs" in seen1[0]                         # 模型收到了自主点单选项（无门控拦截）
    assert "gated" not in r1 and "gate_reasons" not in r1 and "contention" not in r1

    # 2. 同一份案子，模型决定先查 2 个探针 → 执行探针 → 第 2 步强制终判（2 次调用，probed=True）
    prompts_seen = []
    def llm_two_step(p):
        prompts_seen.append(p)
        assert all(ord(c) < 128 for c in p)
        if len(prompts_seen) == 1:
            return ('{"probe": [{"tool": "probe_edge_detail", "args": {"src": "svc-a", "dst": "svc-b"}}, '
                    '{"tool": "probe_new_logs", "args": {"service": "svc-a"}}]}'), {"input_tokens": 600, "output_tokens": 30}
        assert "# Targeted probe evidence" in p
        return '{"ranking": ["svc-b", "svc-a", "svc-c"]}', {"input_tokens": 800, "output_tokens": 20}
    r2 = run_stage3_case(doc, mode="probed_llm", model="fake", llm_fn=llm_two_step,
                         probe_ctx=_pctx(doc["pool_services"], doc), k=3)
    assert r2["status"] == S3_OK and r2["probed"] and r2["llm_calls"] == 2
    assert r2["ranking"][0] == "svc-b" and len(r2["probe_calls"]) == 2
    assert r2["usage"] == {"in": 1400, "out": 50}

    # 3. 提示词 ASCII 锁（含 listwise_reason 有界 1 句理由放前面）
    assert all(ord(c) < 128 for c in build_probe_or_rank_prompt("TABLE"))
    assert all(ord(c) < 128 for c in build_final_prompt_with_probes("TABLE", "SLICE"))
    p_rsn = build_final_prompt_with_probes("TABLE", "SLICE", variant="listwise_reason")
    assert all(ord(c) < 128 for c in p_rsn) and p_rsn.index('"reason"') < p_rsn.index('"ranking"')

    # 4. 第 1 步非法回复 fail-visible
    bad = rerank_probed_llm(doc, lambda p: ("not json", {}), _pctx(doc["pool_services"], doc), k=3)
    assert bad["status"] == S3_PARSE_FAILED and bad["ranking"] == []


def test_only_llm_modes_exist_and_no_scorer_or_gate():
    """终榜归属锁：只剩 llm / probed_llm 两种模式，终榜一律由 LLM 给出；打分器、selective_* 与门控均已删除。"""
    doc = _s2_doc()
    for bad_mode in ("selective_probed", "selective_llm", "heuristic"):
        with pytest.raises(ValueError):
            run_stage3_case(doc, mode=bad_mode, model="fake", llm_fn=lambda p: ("x", {}), k=3)
    ok = run_stage3_case(doc, mode="llm", model="fake",
                         llm_fn=lambda p: ('{"ranking": ["svc-b", "svc-a", "svc-c"]}', {}), k=3)
    with pytest.raises(ValueError, match="非法 mode"):
        validate_ranking({**ok, "mode": "selective_probed"}, ok["pool_services"])
    assert not (ROOT / "delta_rca/stage3_rerank/heuristic.py").exists()
    assert "class HeuristicWeights" not in (ROOT / "delta_rca/policy.py").read_text(encoding="utf-8")
    src = (ROOT / "delta_rca/stage3_rerank/run_stage3.py").read_text(encoding="utf-8")
    for gone in ("heuristic_rerank(", "clear_heuristic", "selective", "should_probe", "force_gate", "force-gate"):
        assert gone not in src, gone
