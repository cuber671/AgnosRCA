"""消融臂 w/ Always-Append（ablations/always_append.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 四栏表 = 原 9 列逐字节不动 + 按固定顺序（规则名 | 盲扫 | 日志 | 调用错误）追加四栏；每栏内容与正式分支
   渲染的同一栏逐字节相同；
2. 合并规则：正式路归档栏 + 补采的另一半；两半重叠、或四栏没覆盖候选池全集 → fail-fast；
3. 补采装载：来源指纹（第二层产物 + 归档追加栏摘要）必须与清单一致、案号必须对齐，否则 fail-fast；
4. precheck 逐案核对「正式路本来的栏逐字节不变」，只累加集合级计数；
5. 静态锁：零浮点字面量、零案号、不导入评价侧（读 GT）模块。
"""
from __future__ import annotations

import ast
import io
import json
import re
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

from delta_rca.ablations import frozen_inputs as FI                                            # noqa: E402
from delta_rca.ablations import always_append as AA                                             # noqa: E402
from delta_rca.stage3_rerank import routing as R                                                 # noqa: E402
from delta_rca.stage3_rerank.prompt import build_rerank_prompt, evidence_rules, reply_tail        # noqa: E402

K = 5
POOL = ["svc-a", "svc-b", "svc-c"]
SUPP_DIGEST = "c" * 64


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
            "stage1_k": 3, "k": 3, "stage1_gates": {},
            "stage1_prior_order": POOL, "pool_services": POOL, "added_services": [],
            "candidates": [_cand("svc-a", [_metric("m_hi", 1.0, 1.2, 0.05)]),
                           _cand("svc-b", [_metric("m_lo", 10.0, 10.5, 2.0)]),
                           _cand("svc-c", [_metric("m_hi2", 1.0, 2.0, 0.1)])],
            "active_edges": [], "edge_magnitudes": {}, "flat_total": 4, "config": {"guardrails": {"min_points": 2}}}


RULE = {s: f"UpLatency(x{i + 2})" for i, s in enumerate(POOL)}
SWEEP = {s: f"raw_q 1->{i + 2} (4x; z3.2)" for i, s in enumerate(POOL)}
LOGS = {s: "none" for s in POOL}
CALLS = {s: "err 0->2 (z2.1)" for s in POOL}


def _four():
    return {"rule_cells": dict(RULE), "sweep_cells": dict(SWEEP), "log_cells": dict(LOGS), "call_cells": dict(CALLS)}


def _inputs(enrichment):
    return SimpleNamespace(
        manifest={"run_config": {"k": K, "variant": "listwise", "table_order": "pool"},
                  "digests": {"stage2_docs": "a" * 64, "branch_cells": SUPP_DIGEST}},
        session_ids=["session-999990"],
        stage2_doc=lambda sid: _doc(),
        branch_cells=lambda sid: {**{"enrichment": enrichment},
                                  **({} if enrichment == "multimodal" else {"rule_cells": RULE}),
                                  **({} if enrichment == "alert_rules" else
                                     {"sweep_cells": SWEEP, "log_cells": LOGS, "call_cells": CALLS})},
    )


# ---------- 1：四栏表 ----------

def test_table_appends_all_four_columns_in_a_fixed_order():
    tbl = AA.always_append_table(_doc(), **_four())
    rules_tbl = R.render_alert_rule_table(_doc(), RULE)
    mm_tbl = R.render_routed_table(_doc(), R.ENRICH_MULTIMODAL,
                                   sweep_cells=SWEEP, log_cells=LOGS, call_cells=CALLS)
    base = len(_doc()["candidates"])
    a_rows = [line.split(AA.SEP) for line in tbl["text"].splitlines()[3:3 + base]]
    r_rows = [line.split(AA.SEP) for line in rules_tbl["text"].splitlines()[3:3 + base]]
    m_rows = [line.split(AA.SEP) for line in mm_tbl["text"].splitlines()[3:3 + base]]
    for a, r, m in zip(a_rows, r_rows, m_rows):
        assert len(a) == 13                                          # 9 列 + 4 栏
        assert a[:9] == r[:9]                                        # 原 9 列逐字节不动
        assert a[9] == r[9]                                          # 规则名栏与正式分支逐字节相同
        assert (a[10], a[11], a[12]) == (m[9], m[10], m[11])         # 三模态栏与正式分支逐字节相同（顺序不变）
    assert all(head in tbl["text"].splitlines()[1] for head in
               (R.RULE_HEAD, R.SWEEP_HEAD, R.LOG_SUMMARY_HEAD, R.CALL_HEAD))
    assert tbl["rows_with_rules"] == 3 and tbl["rows_with_logs"] == 0 and tbl["rows_with_calls"] == 3
    prompt = build_rerank_prompt(tbl["text"], K)
    assert prompt.endswith(evidence_rules(K) + reply_tail(K))        # 判读原则与回复格式仍在最后、不动


# ---------- 2：合并规则 ----------

def test_merged_cells_fails_on_overlap_or_missing_coverage():
    inputs = _inputs("alert_rules")                                   # 归档 = 规则名；补采 = 三模态
    supp = {"session-999990": {"enrichment": R.ENRICH_MULTIMODAL,
                               "sweep_cells": SWEEP, "log_cells": LOGS, "call_cells": CALLS}}
    merged = AA.merged_cells(inputs, "session-999990", supp)
    assert set(AA.COLUMNS) <= set(merged)
    bad = {**supp, "session-999990": {**supp["session-999990"], "rule_cells": RULE}}   # 两半重叠
    with pytest.raises(ValueError, match="重叠"):
        AA.merged_cells(inputs, "session-999990", bad)
    short = {"session-999990": {"enrichment": R.ENRICH_MULTIMODAL, "sweep_cells": {"svc-a": "x"},
                                "log_cells": LOGS, "call_cells": CALLS}}   # 没覆盖全集
    with pytest.raises(ValueError, match="候选池全集"):
        AA.merged_cells(inputs, "session-999990", short)


# ---------- 3：补采装载 ----------

def test_load_supplement_fingerprints_and_alignment(tmp_path):
    inputs = _inputs("alert_rules")
    supp = {"schema": FI.SUPPLEMENT_SCHEMA, "source": {k: inputs.manifest["digests"][k]
                                                       for k in FI.SUPPLEMENT_SOURCE_KEYS},
            "n_cases": 1, "cases": {"session-999990": {"enrichment": R.ENRICH_MULTIMODAL,
                                                       "sweep_cells": SWEEP, "log_cells": LOGS,
                                                       "call_cells": CALLS}}}
    p = tmp_path / "supp.json"
    p.write_text(json.dumps(supp), encoding="utf-8")
    assert AA.load_supplement(inputs, str(p), base=tmp_path) == supp["cases"]
    tampered = dict(supp, source={**supp["source"], "branch_cells": "0" * 64})
    p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="指纹与清单不一致"):
        AA.load_supplement(inputs, str(p), base=tmp_path)
    p.write_text(json.dumps({**supp, "cases": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="案号对不上"):
        AA.load_supplement(inputs, str(p), base=tmp_path)


# ---------- 4：precheck ----------

def test_precheck_only_aggregates_and_checks_the_mirror():
    inputs = _inputs("alert_rules")
    supp = {"session-999990": {"enrichment": R.ENRICH_MULTIMODAL,
                               "sweep_cells": SWEEP, "log_cells": LOGS, "call_cells": CALLS}}
    s = AA.precheck(inputs, supp)
    assert set(s) >= {"cases", "formal_chars", "table_chars", "rows", "rows_with_rules"}
    assert s["cases"] == 1 and s["table_chars"] > s["formal_chars"]
    real = AA.always_append_table

    def tampered(doc, **kw):
        got = real(doc, **kw)
        lines = got["text"].splitlines()
        lines[3] = lines[3].replace("UpLatency(x2)", "UpLatency(x9)", 1)   # 动了正式路本来的规则名栏
        return {**got, "text": "\n".join(lines)}

    monkey = pytest.MonkeyPatch()
    monkey.setattr(AA, "always_append_table", tampered)
    try:
        with pytest.raises(ValueError, match="渲染漂了"):
            AA.precheck(inputs, supp)
    finally:
        monkey.undo()


# ---------- 5：静态锁 ----------

def test_module_has_no_float_literals_case_ids_or_eval_side_imports():
    src = Path(AA.__file__).read_text(encoding="utf-8")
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


# ---------- 固定输入上的对账（本机有清单与补采时才跑）----------

def test_reconciles_on_frozen_inputs():
    man = ROOT / "delta_rca/ablations/inputs_v8verdict.json"
    supp_path = ROOT / "delta_rca/outputs/ablation_inputs_v8_supplement.json"
    if not man.is_file() or not supp_path.is_file():
        pytest.skip("本机没有新基线清单或补采栏")
    try:
        inputs = FI.load_frozen_inputs(man)
    except (FileNotFoundError, ValueError) as e:
        pytest.skip(f"固定输入不可用：{e}")
    cases = AA.load_supplement(inputs, str(supp_path))
    s = AA.precheck(inputs, cases)                                    # 逐行镜像核对在内，漂了会抛错
    assert s["cases"] == int(inputs.manifest["n_cases"])
    assert s["table_chars"] > s["formal_chars"]
    assert s["rows"] == 11 * s["cases"]
