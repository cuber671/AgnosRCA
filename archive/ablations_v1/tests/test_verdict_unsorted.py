"""消融臂 w/ Unsorted-Verdict（ablations/verdict_unsorted.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 只多一段、与判决臂同段：事实表部分与 w/ Verdict 逐字节相同；判决段同位置、每行同一个分数（各行内容与判决臂
   的集合相同），只有行的顺序（= 表行序）与段首措辞不同；删掉这段同样是正式提示词（三种追加栏情形都一样）；
   输入的第二层产物不被改动；
2. 不排序：行号 = 表行序；段首不得出现 most suspicious first；不设门槛、不贴标签；
3. order_mismatch_rows（按分数排会换位的行数）与判决臂同一份分数算出的 moved_rows 相同——本臂带着这份顺序信息
   但不用它；
4. 拆不出第 6 列、提示词里找不到判决段、去掉判决段后不是正式提示词，一律报错；
5. 静态锁：零浮点字面量、零案号、不导入评价侧（读 GT）模块。
"""
from __future__ import annotations

import ast
import copy
import io
import re
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

from delta_rca.ablations import frozen_inputs as FI                                            # noqa: E402
from delta_rca.ablations import verdict as V                                                    # noqa: E402
from delta_rca.ablations import verdict_unsorted as VU                                          # noqa: E402
from delta_rca.policy import RESTARTED                                                         # noqa: E402
from delta_rca.stage3_rerank import routing as R                                                 # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                    # noqa: E402
    build_rerank_prompt, build_rerank_table, evidence_rules, reply_tail,
)

K = 5


# ---------- 合成事实（与 test_verdict.py 同一套分数设定）----------

def _metric(sig, base, fault, sd):
    chg = (fault - base) / max(abs(base), sd)                   # z = |fault - base| / sd
    return {"signal": sig, "modality": "metric", "tier": "primary", "unit": "s", "status": "CHANGED",
            "base": base, "fault": fault, "base_std": sd, "fault_max": fault, "fault_min": fault,
            "ratio": round(fault / base, 2), "delta": fault - base, "change": round(chg, 4),
            "magnitude": round(abs(chg), 4)}


def _count(sig, base, fault, z):                                 # 计数事实：泊松 z 是产物里入档的数
    return {"signal": sig, "modality": "log", "tier": "context", "unit": "docs", "status": "CHANGED",
            "base": base, "fault": fault, "ratio": round(fault / base, 2), "delta": fault - base, "z": z,
            "magnitude": round(abs(fault - base) / base, 4), "from_zero": False}


def _agg(sig, base, fault):                                      # 聚合标量：没有分布，没有 z
    return {"signal": sig, "modality": "trace", "tier": "primary", "unit": "ms", "status": "CHANGED",
            "base_ms": base, "fault_ms": fault, "ratio": round(fault / base, 2), "delta_ms": fault - base,
            "change": round((fault - base) / base, 4), "magnitude": round(abs((fault - base) / base), 4)}


def _from_zero(sig, fault):
    return {"signal": sig, "modality": "metric", "tier": "primary", "unit": "count", "status": "CHANGED",
            "from_zero": True, "base": 0.0, "fault": fault, "base_std": None, "fault_max": fault, "fault_min": 0.0,
            "ratio": None, "delta": fault, "change": None, "magnitude": None}


def _zero_dip():
    return {"signal": "sig_up", "tier": "primary", "unit": "bool", "modality": "metric", "status": "ZERO_DIP",
            "base": 1.0, "fault": 0.5, "fault_min": 0.0, "fault_max": 1.0, "ratio": 0.5, "change": -0.5, "magnitude": 1.0}


def _restarted():
    return {"signal": "pod_restarts", "tier": "primary", "unit": "count", "modality": "metric", "status": RESTARTED,
            "base": 0.0, "fault": 1.0, "fault_min": 0.0, "fault_max": 2.0, "ratio": None, "change": None, "magnitude": None}


def _cand(svc, own):
    return {
        "service": svc, "role": "business",
        "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                   "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2, "topo_tag": "origin-like"},
        "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": len(own) + 3,
        "own_deltas": list(own), "magnitudes": {s["signal"]: s.get("magnitude") for s in own},
        "edges_in_new": [], "edges_out_new": [],
    }


def _doc(cands, sid="session-999990"):
    return {
        "session_id": sid,
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": len(cands), "k": len(cands), "stage1_gates": {},
        "stage1_prior_order": [c["service"] for c in cands],
        "pool_services": [c["service"] for c in cands], "added_services": [], "candidates": cands,
        "active_edges": [], "edge_magnitudes": {}, "flat_total": 4, "config": {"guardrails": {"min_points": 2}},
    }


SERVICES = ("svc-a", "svc-b", "svc-c", "svc-d")
CANDS = [      # 分数：svc-a 4.0、svc-b 4.0（同分）、svc-c 10、svc-d 算不出
    _cand("svc-a", [_zero_dip(), _metric("m_hi", 1.0, 1.2, 0.05), _metric("m_lo", 10.0, 10.5, 2.0),
                    _count("warn_logs", 100, 130, 2.97), _agg("dep_trace_p95", 100.0, 150.0), _from_zero("new_err", 5.0)]),
    _cand("svc-b", [_metric("m_tie", 1.0, 1.2, 0.05), _count("error_logs", 100, 101, 0.1)]),
    _cand("svc-c", [_metric("m_hi2", 1.0, 2.0, 0.1)]),
    _cand("svc-d", [_restarted(), _agg("dep_trace_p99", 100.0, 150.0), _from_zero("new_err2", 5.0)]),
]
CELLSETS = {
    None: None,
    "alert_rules": {"enrichment": R.ENRICH_ALERT_RULES, "rule_cells": {s: "HighLatency(x2)" for s in SERVICES}},
    "multimodal": {"enrichment": R.ENRICH_MULTIMODAL,
                   "sweep_cells": {s: "raw_q 1->5 (4x; z3.2)" for s in SERVICES},
                   "log_cells": {s: "none" for s in SERVICES},
                   "call_cells": {s: "none" for s in SERVICES}},
}
BLOCK = [
    VU.HEAD,
    "1. svc-a (z4)",
    "2. svc-b (z4)",
    "3. svc-c (z10)",
    "4. svc-d (no comparable z)",
]


@pytest.fixture()
def doc():
    return _doc(CANDS)


def _formal(doc, cells):
    return build_rerank_prompt(build_rerank_table(doc, branch_cells=cells)["text"], K)


# ---------- 1：只多一段、与判决臂同段 ----------

@pytest.mark.parametrize("kind", list(CELLSETS))
def test_removing_the_block_gives_the_formal_prompt(doc, kind):
    cells = CELLSETS[kind]
    frozen = copy.deepcopy(doc)
    vtext = V.verdict_table(doc, branch_cells=cells)["text"]
    prompt, tbl = VU.verdict_unsorted_prompt(doc, k=K, branch_cells=cells)
    stripped, block = VU.split_block(prompt, k=K)
    assert stripped == _formal(doc, cells)                       # 删掉判决段 = 正式提示词，逐字节
    assert tbl["text"].partition(VU.LEAD)[0] == vtext.partition(V.BLOCK_SEP)[0]   # 表部分与判决臂逐字节相同
    lines = block.split("\n")
    assert lines == BLOCK and "most suspicious" not in block
    vblock = V.split_verdict(V.verdict_prompt(doc, k=K, branch_cells=cells)[0], k=K)[1].split("\n")
    bare = [re.sub(r"^\d+\. ", "", x) for x in lines[1:]]
    vbare = [re.sub(r"^\d+\. ", "", x) for x in vblock[1:]]
    assert sorted(bare) == sorted(vbare)        # 行号 = 位置，两臂的差别只在顺序（行号跟着顺序走，不算内容差异）
    assert prompt.endswith(evidence_rules(K) + reply_tail(K))     # 判读原则与回复格式仍在最后、不动
    assert doc == frozen                                           # 输入的第二层产物不被改动


# ---------- 2：不排序 ----------

def test_block_follows_the_table_order_whatever_it_is():
    d = _doc([_cand("svc-z", [_metric("m", 1.0, 1.2, 0.05)]), _cand("svc-a", [_metric("m", 1.0, 1.2, 0.05)])])
    pool, alpha = VU.verdict_unsorted_table(d), VU.verdict_unsorted_table(d, order="alpha")
    assert pool["text"].split("\n")[-2:] == ["1. svc-z (z4)", "2. svc-a (z4)"]
    assert alpha["text"].split("\n")[-2:] == ["1. svc-a (z4)", "2. svc-z (z4)"]


# ---------- 3：order_mismatch_rows 与判决臂同源 ----------

def test_order_mismatch_rows_is_the_ordering_information_this_arm_does_not_use(doc):
    got, verdict = VU.verdict_unsorted_table(doc), V.verdict_table(doc)
    assert got["order_mismatch_rows"] == verdict["moved_rows"] == 3
    st = {k: got[k] for k in VU.STATS}
    assert st["rows"] == 4 and st["rows_scored"] == 3 and st["rows_no_z"] == 1
    assert st["rows_top_fact_listed"] == 3 and st["block_chars"] == len("\n".join(BLOCK))
    assert got["text"] != verdict["text"]


# ---------- 4：版式不对就报错 ----------

def test_row_that_cannot_be_split_is_rejected():
    d = _doc([_cand("svc | odd", [_metric("m_lo", 10.0, 10.5, 2.0)])])       # 服务名里带列分隔符
    with pytest.raises(ValueError, match="拆不出第 6 列"):
        VU.verdict_unsorted_table(d)


def test_split_fails_fast_when_the_block_is_missing_or_misplaced(doc):
    with pytest.raises(ValueError, match="找不到判决段"):
        VU.split_block(_formal(doc, None), k=K)                  # 正式提示词里没有判决段
    prompt, _ = VU.verdict_unsorted_prompt(doc, k=K)
    moved = prompt.replace(VU.LEAD, "", 1) + VU.LEAD             # 段首挪到了回复格式之后
    with pytest.raises(ValueError, match="找不到判决段"):
        VU.split_block(moved, k=K)


def test_precheck_only_aggregates(doc):
    inputs = SimpleNamespace(
        manifest={"run_config": {"k": K, "variant": "listwise", "table_order": "pool"}},
        session_ids=["session-999990"], stage2_doc=lambda sid: doc, branch_cells=lambda sid: CELLSETS["multimodal"],
    )
    s = VU.precheck(inputs)
    assert set(s) == {"cases", "prompt_chars_formal", "prompt_chars_unsorted", *VU.STATS}
    assert s["cases"] == 1 and s["rows"] == 4 and s["order_mismatch_rows"] == 3
    assert s["prompt_chars_unsorted"] - s["prompt_chars_formal"] == len(V.BLOCK_SEP) + s["block_chars"]


def test_precheck_fails_fast_when_stripping_does_not_give_the_formal_prompt(doc, monkeypatch):
    inputs = SimpleNamespace(
        manifest={"run_config": {"k": K, "variant": "listwise", "table_order": "pool"}},
        session_ids=["session-999990"], stage2_doc=lambda sid: doc, branch_cells=lambda sid: None,
    )
    real = VU.verdict_unsorted_table

    def tampered(d, **kw):                                        # 判决段之外被改了一个字
        got = real(d, **kw)
        return {**got, "text": got["text"].replace("# Facts only", "# Facts ONLY", 1)}

    monkeypatch.setattr(VU, "verdict_unsorted_table", tampered)
    with pytest.raises(ValueError, match="去掉判决段后与正式提示词不同"):
        VU.precheck(inputs)


# ---------- 5：静态锁 ----------

def test_module_has_no_float_literals_case_ids_or_eval_side_imports():
    src = Path(VU.__file__).read_text(encoding="utf-8")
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


# ---------- 固定输入上的对账（本机有归档时才跑）----------

def test_reconciles_with_the_formal_runs_on_frozen_inputs():
    man = ROOT / "delta_rca/ablations/inputs_v8.json"
    if not man.is_file():
        pytest.skip("本机没有固定输入清单")
    try:
        inputs = FI.load_frozen_inputs(man)
    except (FileNotFoundError, ValueError) as e:                      # 源归档不在或已变：这台机器上对不了账
        pytest.skip(f"固定输入不可用：{e}")
    rc = inputs.manifest["run_config"]
    k = int(rc["k"])
    for sid in inputs.session_ids:
        doc, cells = inputs.stage2_doc(sid), inputs.branch_cells(sid)
        base = build_rerank_table(doc, order=rc["table_order"], branch_cells=cells)
        prompt, tbl = VU.verdict_unsorted_prompt(doc, k=k, variant=rc["variant"], order=rc["table_order"], branch_cells=cells)
        stripped, _ = VU.split_block(prompt, k=k)
        assert stripped == build_rerank_prompt(base["text"], k=k, variant=rc["variant"])
        assert (len(stripped), base["chars"]) == inputs.archived_chars(sid)       # 删掉判决段 = 正式运行落盘的字符数
        assert tbl["rows"] == len(doc["candidates"])
        assert tbl["rows_top_fact_listed"] == tbl["rows_scored"]                  # 分数是表里本来就印着的数
