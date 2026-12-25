"""消融臂 w/ Model-Select（ablations/model_select.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 点名解析：只认 {"wanted": [四栏名子集]}——非法 JSON / 越界名 / 重复名 / 非列表全抛错；合法时按固定顺序归一；
2. 装栏：点名子集按固定顺序渲染（渲染件与正式分支同源）；全四栏与 always_append 的四栏表逐字节相同；
   空点名原样返回裸核表；点名了数据缺失的栏 → 抛错；
3. 菜单提示词：裸核表在前、四栏说明与 {"wanted"} 指令在后；不含判读原则 / 判决段；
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

from delta_rca.ablations import model_select as MS                                              # noqa: E402
from delta_rca.ablations.always_append import always_append_table as AA_full                    # noqa: E402
from delta_rca.stage3_rerank.prompt import build_rerank_table, evidence_rules, reply_tail       # noqa: E402
from delta_rca.stage3_rerank import routing as R                                                 # noqa: E402

POOL = ["svc-a", "svc-b", "svc-c"]
K = 5


def _metric(sig, base, fault, sd):
    chg = (fault - base) / max(abs(base), sd)
    return {"signal": sig, "modality": "metric", "tier": "primary", "unit": "s", "status": "CHANGED",
            "base": base, "fault": fault, "base_std": sd, "fault_max": fault, "fault_min": fault,
            "ratio": round(fault / base, 2), "delta": fault - base, "change": round(chg, 4),
            "magnitude": round(abs(chg), 4)}


def _cand(svc, own):
    return {"service": svc, "role": "business",
            "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                       "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2,
                       "topo_tag": "origin-like"},
            "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": len(own) + 3,
            "own_deltas": list(own), "magnitudes": {s["signal"]: s.get("magnitude") for s in own},
            "edges_in_new": [], "edges_out_new": []}


def _doc():
    return {"session_id": "session-999990",
            "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
            "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
            "stage1_k": 3, "k": 3, "stage1_gates": {}, "stage1_prior_order": POOL,
            "pool_services": POOL, "added_services": [],
            "candidates": [_cand("svc-a", [_metric("m_hi", 1.0, 2.0, 0.1)]),
                           _cand("svc-b", [_metric("m_lo", 10.0, 10.5, 2.0)]),
                           _cand("svc-c", [])],
            "active_edges": [], "edge_magnitudes": {}, "flat_total": 2, "config": {"guardrails": {"min_points": 2}}}


RULE = {s: "UpLatency(x3)" for s in POOL}
SWEEP = {s: "raw_q 1->2 (2x)" for s in POOL}
LOGS = {s: "none" for s in POOL}
CALLS = {s: "err 0->1" for s in POOL}


def _tbl9():
    return build_rerank_table(_doc())


# ---------- 1：点名解析 ----------

def test_parse_choice_normalizes_and_fails_fast():
    assert MS.parse_choice(json.dumps({"wanted": ["calls", "alert_rules"]})) == ["alert_rules", "calls"]
    assert MS.parse_choice(json.dumps({"wanted": []})) == []
    for bad in ("not json", '{"wanted": ["sweep", "nope"]}', '{"wanted": ["sweep", "sweep"]}',
                '{"wanted": "sweep"}', '{"ranking": []}', '["sweep"]'):
        with pytest.raises(ValueError):
            MS.parse_choice(bad)


# ---------- 2：装栏 ----------

def test_full_wanted_matches_always_append_byte_for_byte():
    got = MS.append_families_table(_tbl9(), _doc(), wanted=["alert_rules", "sweep", "logs", "calls"],
                                   rule_cells=RULE, sweep_cells=SWEEP, log_cells=LOGS, call_cells=CALLS)
    want = AA_full(_doc(), rule_cells=RULE, sweep_cells=SWEEP, log_cells=LOGS, call_cells=CALLS)
    assert got["text"] == want["text"]                                   # 全四栏：与不分流臂逐字节相同


def test_subset_wanted_renders_only_requested_columns():
    got = MS.append_families_table(_tbl9(), _doc(), wanted=["sweep", "calls"],
                                   rule_cells=RULE, sweep_cells=SWEEP, log_cells=LOGS, call_cells=CALLS)
    rows = [line.split(" | ") for line in got["text"].splitlines()[3:6]]
    assert all(len(r) == 9 + 2 for r in rows)                            # 只装点名的两栏
    assert all(r[9] == SWEEP[r[0]] and r[10] == CALLS[r[0]] for r in rows)
    assert R.SWEEP_HEAD in got["text"].splitlines()[1] and R.RULE_HEAD not in got["text"].splitlines()[1]


def test_empty_wanted_returns_the_bare_table():
    tbl9 = _tbl9()
    got = MS.append_families_table(tbl9, _doc(), wanted=[], rule_cells=RULE)
    assert got["text"] == tbl9["text"]
    with pytest.raises(ValueError, match="数据缺失"):
        MS.append_families_table(_tbl9(), _doc(), wanted=["alert_rules"])   # 没给 rule_cells 还点名了


# ---------- 3：菜单提示词 ----------

def test_menu_prompt_lists_families_and_asks_for_wanted():
    prompt = MS.menu_prompt(_tbl9()["text"])
    assert _tbl9()["text"] in prompt                                     # 裸核表在前
    for fam in MS.FAMILIES:
        assert f"- {fam}:" in prompt
    assert '"wanted"' in prompt and "strict JSON" in prompt
    assert evidence_rules(K) not in prompt and "Evidence-layer verdict" not in prompt


# ---------- 4：静态锁 ----------

def test_module_has_no_float_literals_case_ids_or_eval_side_imports():
    src = Path(MS.__file__).read_text(encoding="utf-8")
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
