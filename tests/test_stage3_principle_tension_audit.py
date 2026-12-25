"""现役原则张力审计单元测试（delta_rca/eval；全离线，零 LLM / ES / Prom；GT 用合成字典）。

审计 A：现役原则把谁提升到第 1 名（相对具体防御句基线），提升者有没有印证（传播方向 / 多族信号）× 提升对错。
审计 B：现役原则下第 1 名的证据形态（状态事件 / 方向 / 跨族多信号 / 单族多信号 / 无），与对错交叉。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.eval.stage3_principle_tension_audit import (          # noqa: E402
    audit_a, audit_b, evidence_kind, family_of, row_profile,
)


def _sig(name, modality="metric", status="CHANGED", **kw):
    return {"signal": name, "modality": modality, "status": status, "magnitude": 0.5, **kw}


def _cand(svc, own=(), edges_in=(), edges_out=()):
    return {"service": svc, "own_deltas": list(own), "edges_in_new": list(edges_in),
            "edges_out_new": list(edges_out)}


def _doc(cands):
    return {"candidates": cands}


GROUPS = {"cpu_throttling": "cpu", "mem_ratio": "memory", "http_error_rate": "http_server"}


def _fam(rec):
    return family_of(rec, GROUPS)


def test_family_of_maps_by_modality_and_group_and_skips_events():
    assert _fam(_sig("cpu_throttling")) == "metric:cpu"
    assert _fam(_sig("warn_logs", modality="log")) == "log"
    assert _fam(_sig("dep_trace_p95", modality="trace")) == "trace"
    zd = _sig("up_status", status="ZERO_DIP")
    assert _fam(zd) == "metric:up_status" and family_of(zd, GROUPS, skip_event=True) is None
    fz = _sig("error_logs", modality="log", from_zero=True)
    assert family_of(fz, GROUPS, skip_event=True) is None            # 从零出现也是事件，不进族计数
    unknown = _sig("weird_new_signal")
    assert _fam(unknown) == "metric:weird_new_signal"                # 目录外的信号自成一族（不猜）


def test_row_profile_reads_state_direction_and_families():
    state = _sig("up_status", status="ZERO_DIP", magnitude=1.0)
    a = row_profile(_cand("svc-a", own=[state]), GROUPS)
    assert a["has_state"] is True and a["families"] == set() and a["has_direction"] is False
    edge = {"caller": "svc-x", "callee": "svc-a", "kind": "error"}
    b = row_profile(_cand("svc-a", own=[_sig("cpu_throttling"), _sig("mem_ratio")], edges_in=[edge]), GROUPS)
    assert b["has_state"] is False and b["families"] == {"metric:cpu", "metric:memory"}
    assert b["has_direction"] is True and b["n_moved"] == 2
    c = row_profile(_cand("svc-a", own=[_sig("http_error_rate", status="FLAT", magnitude=0.0)]), GROUPS)
    assert c["n_moved"] == 0                                          # FLAT 不算动了


def test_audit_a_counts_promotions_by_corroboration_and_correctness():
    state = _sig("up_status", status="ZERO_DIP", magnitude=1.0)
    multi = [_sig("cpu_throttling"), _sig("mem_ratio")]
    docs = {
        "s1": _doc([_cand("svc-tc", own=[state]), _cand("svc-x", own=multi)]),
        "s2": _doc([_cand("svc-y", own=[_sig("http_error_rate")]), _cand("svc-tc", own=[state])]),
        "s3": _doc([_cand("svc-tc", own=[multi[0]])]),
    }
    v8 = {"s1": ["svc-x", "svc-tc"], "s2": ["svc-y", "svc-tc"], "s3": ["svc-tc"]}
    v9 = {"s1": ["svc-tc", "svc-x"], "s2": ["svc-tc", "svc-y"], "s3": ["svc-tc"]}
    gt = {"s1": "svc-tc", "s2": "svc-y", "s3": "svc-tc"}
    res = audit_a(v8_ranks=v8, v9_ranks=v9, docs=docs, gt=gt, groups=GROUPS)
    # s1: 提升svc-tc（有状态事件、无方向、无族）→ 对；s2: 提升svc-tc（无印证）→ 错；s3: 未变，不进
    assert res["promoted_n"] == 2
    assert (res["cell"]["yes"]["correct"], res["cell"]["yes"]["wrong"]) == (0, 0)
    assert (res["cell"]["no"]["correct"], res["cell"]["no"]["wrong"]) == (1, 1)
    assert res["no_corr_wrong_ids"] == ["s2"]


def test_audit_b_classifies_top1_evidence_kind():
    state = _sig("up_status", status="ZERO_DIP", magnitude=1.0)
    docs = {
        "s1": _doc([_cand("svc-a", own=[state])]),                                        # state_only
        "s2": _doc([_cand("svc-b", own=[_sig("cpu_throttling")], edges_in=[{"caller": "x", "callee": "svc-b"}])]),
        "s3": _doc([_cand("svc-c", own=[_sig("cpu_throttling"), _sig("mem_ratio")])]),    # cross_family
        "s4": _doc([_cand("svc-d", own=[_sig("cpu_throttling"), _sig("mem_ratio", status="FLAT", magnitude=0.0)])]),
        "s5": _doc([_cand("svc-e", own=[])]),                                             # none
    }
    v9 = {"s1": ["svc-a"], "s2": ["svc-b"], "s3": ["svc-c"], "s4": ["svc-d"], "s5": ["svc-e"]}
    gt = {"s1": "svc-a", "s2": "svc-b", "s3": "svc-d", "s4": "svc-d", "s5": "svc-e"}
    res = audit_b(v9_ranks=v9, docs=docs, gt=gt, groups=GROUPS)
    assert res["kind"]["state_only"]["n"] == 1
    assert res["kind"]["direction"]["n"] == 1 and res["kind"]["direction"]["correct"] == 1
    assert res["kind"]["cross_family"]["n"] == 1 and res["kind"]["cross_family"]["correct"] == 0
    assert res["kind"]["single_family"]["n"] == 1 and res["kind"]["single_family"]["correct"] == 1
    assert res["kind"]["none"]["n"] == 1 and res["kind"]["none"]["correct"] == 1


def test_evidence_kind_priority_direction_first():
    edge = {"caller": "x", "callee": "svc-a"}
    prof = {"has_state": True, "has_direction": True, "n_families": 0}
    assert evidence_kind(prof) == "direction"                       # 方向印证优先于状态事件
