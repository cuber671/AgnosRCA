"""消融臂 w/ Verdict-Edge（ablations/verdict_edge.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 方向尾巴：可比边 = z 非空且非 from_zero，取 z 最大者（先 in 后 out）；in 边 → "| in<-caller"，
   out 边 → "| out->callee"；无可比边 → 空尾巴；z 为 None 的候选也照加尾巴（边与自身显著性独立）；
2. 排序语义与正式判决段同源（同一 verdict_ranking）：同序不同文，只多尾巴；
3. 组装：事实表逐字节在前 + 增强判决段在后 + 判读原则/回复格式不动；
4. 静态锁：零浮点字面量、零案号、不导入评价侧（读 GT）模块。
"""
from __future__ import annotations

import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.ablations import verdict_edge as VE                                              # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                    # noqa: E402
    build_rerank_prompt, evidence_rules, reply_tail, verdict_block, verdict_ranking,
)

K = 5
POOL = ["svc-a", "svc-b", "svc-c"]


def _metric(sig, base, fault, sd):
    chg = (fault - base) / max(abs(base), sd)
    return {"signal": sig, "modality": "metric", "tier": "primary", "unit": "s", "status": "CHANGED",
            "base": base, "fault": fault, "base_std": sd, "fault_max": fault, "fault_min": fault,
            "ratio": round(fault / base, 2), "delta": fault - base, "change": round(chg, 4),
            "magnitude": round(abs(chg), 4)}


def _cand(svc, own, edges_in=(), edges_out=()):
    return {"service": svc, "role": "business",
            "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                       "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2,
                       "topo_tag": "origin-like"},
            "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": len(own) + 3,
            "own_deltas": list(own), "magnitudes": {s["signal"]: s.get("magnitude") for s in own},
            "edges_in_new": list(edges_in), "edges_out_new": list(edges_out)}


def _edge(caller, callee, z, from_zero=False):
    return {"caller": caller, "callee": callee, "kind": "error", "status": "NEW_ERR", "base": 0, "fault": 3,
            "delta": 3, "ratio": None, "z": z, "magnitude": z, "from_zero": from_zero, "src": "topo", "unit": "calls"}


def _doc(cands):
    return {"session_id": "session-999990",
            "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
            "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
            "stage1_k": len(cands), "k": len(cands), "stage1_gates": {},
            "stage1_prior_order": [c["service"] for c in cands], "pool_services": [c["service"] for c in cands],
            "added_services": [], "candidates": cands,
            "active_edges": [], "edge_magnitudes": {}, "flat_total": 4, "config": {"guardrails": {"min_points": 2}}}


# ---------- 1：方向尾巴 ----------

def test_edge_note_picks_the_strongest_comparable_edge():
    cand = _cand("svc-a", [_metric("m", 1.0, 2.0, 0.1)],
                 edges_in=[_edge("svc-x", "svc-a", 1.5), _edge("svc-y", "svc-a", 2.5)],
                 edges_out=[_edge("svc-a", "svc-b", 3.0)])
    assert VE.edge_note(cand) == " | out->svc-b"                     # 取 z 最大者（in/out 合并比）
    only_in = _cand("svc-a", [_metric("m", 1.0, 2.0, 0.1)], edges_in=[_edge("svc-x", "svc-a", 1.5)])
    assert VE.edge_note(only_in) == " | in<-svc-x"
    fz = _cand("svc-a", [_metric("m", 1.0, 2.0, 0.1)], edges_in=[_edge("svc-x", "svc-a", 9.9, from_zero=True)])
    assert VE.edge_note(fz) == ""                                    # from_zero 边不可比
    none = _cand("svc-a", [_metric("m", 1.0, 2.0, 0.1)])
    assert VE.edge_note(none) == ""                                  # 无边不加尾巴
    malformed = _cand("svc-a", [_metric("m", 1.0, 2.0, 0.1)], edges_in=["not-a-dict"])
    assert VE.edge_note(malformed) == ""                             # 形状不对的边条目跳过（不炸）


# ---------- 2：排序同源、尾巴只增不改 ----------

def test_block_keeps_the_formal_order_and_only_adds_notes():
    hi = _cand("svc-a", [_metric("m_hi", 1.0, 3.0, 0.1)], edges_out=[_edge("svc-a", "svc-b", 2.0)])
    lo = _cand("svc-b", [_metric("m_lo", 10.0, 10.5, 2.0)], edges_in=[_edge("svc-a", "svc-b", 1.0)])
    quiet = _cand("svc-c", [])
    cands = [hi, lo, quiet]
    block = VE.verdict_edge_block(cands)
    formal = verdict_block(cands)
    assert [line.split(" ")[1] for line in block.splitlines()[1:]] == \
           [line.split(" ")[1] for line in formal.splitlines()[1:]]  # 名次与服务完全同序（同一 verdict_ranking）
    lines = block.splitlines()
    assert lines[0].startswith("Evidence-layer verdict")
    assert re.match(r"^1\. svc-a \(z[\d.]+\) \| out->svc-b$", lines[1])
    assert re.match(r"^2\. svc-b \(z[\d.]+\) \| in<-svc-a$", lines[2])
    assert lines[3] == "3. svc-c (no comparable z)"                  # 无自身显著性、无边：与正式同文


# ---------- 3：组装 ----------

def test_append_builds_the_prompt_with_the_enhanced_block():
    hi = _cand("svc-a", [_metric("m_hi", 1.0, 3.0, 0.1)], edges_out=[_edge("svc-a", "svc-b", 2.0)])
    doc = _doc([hi])
    from delta_rca.stage3_rerank.prompt import build_rerank_table
    tbl = build_rerank_table(doc)
    built = VE.append_verdict_edge_block(tbl, doc)
    prompt = build_rerank_prompt(built["text"], K)
    assert built["text"].startswith(tbl["text"])                     # 事实表逐字节在前
    assert VE.VERDICT_EDGE_HEAD in built["text"] and "out->svc-b" in built["text"]
    assert prompt.endswith(evidence_rules(K) + reply_tail(K))        # 判读原则与回复格式仍在最后、不动
    assert built["chars"] == len(built["text"]) > tbl["chars"]


# ---------- 4：静态锁 ----------

def test_module_has_no_float_literals_case_ids_or_eval_side_imports():
    src = Path(VE.__file__).read_text(encoding="utf-8")
    floats = [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
              if t.type == tokenize.NUMBER and re.search(r"[.eE]", t.string)]
    assert not floats, floats
    assert not re.search(r"session-\d", src)
    modules = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            modules.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module)
    assert not [m for m in modules if m and re.search(r"eval|ground|truth|baselines", m)], modules
