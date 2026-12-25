"""消融臂 w/ Re-Read（ablations/reread.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 本臂提示词 = 序言（原样回放第一遍答案）+ 正式提示词（逐字节不动地跟在后面）；
2. 第一遍答案为空、或含候选池外的服务 → fail-fast（报错只出计数不出案号）；
3. precheck 只累加集合级计数，逐案核对「序言之后是正式提示词」；
4. 静态锁：零浮点字面量、零案号、不导入评价侧（读 GT）模块。
"""
from __future__ import annotations

import ast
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
from delta_rca.ablations import reread as RR                                                    # noqa: E402
from delta_rca.stage3_rerank import prompt as P                                                 # noqa: E402

K = 5
POOL = ["svc-a", "svc-b", "svc-c"]


@pytest.fixture()
def doc():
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

    return {
        "session_id": "session-999990",
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": 3, "k": 3, "stage1_gates": {},
        "stage1_prior_order": POOL, "pool_services": POOL, "added_services": [],
        "candidates": [_cand("svc-a", [_metric("m_hi", 1.0, 1.2, 0.05)]),
                       _cand("svc-b", [_metric("m_lo", 10.0, 10.5, 2.0)]),
                       _cand("svc-c", [_metric("m_hi2", 1.0, 2.0, 0.1)])],
        "active_edges": [], "edge_magnitudes": {}, "flat_total": 4, "config": {"guardrails": {"min_points": 2}},
    }


def _formal(doc):
    return P.build_rerank_prompt(P.append_verdict_block(P.build_rerank_table(doc), doc)["text"], K)


# ---------- 1：结构 ----------

def test_prompt_is_preamble_plus_the_formal_prompt(doc):
    formal = _formal(doc)
    prompt = RR.reread_prompt(formal, ["svc-c", "svc-a", "svc-b"], pool=POOL)
    assert prompt.endswith(formal)                                  # 正式提示词逐字节在后
    head = prompt[:len(prompt) - len(formal)]
    assert '"svc-c"' in head and RR.PREAMBLE.format(ranking='["svc-c", "svc-a", "svc-b"]') == head
    assert RR.reread_prompt(formal, ["svc-a"], pool=POOL).endswith(formal)


# ---------- 2：fail-fast ----------

def test_empty_or_off_pool_first_answer_is_rejected(doc):
    formal = _formal(doc)
    with pytest.raises(ValueError, match="第一遍答案为空"):
        RR.reread_prompt(formal, [], pool=POOL)
    with pytest.raises(ValueError, match="候选池外"):
        RR.reread_prompt(formal, ["svc-a", "ghost"], pool=POOL)


# ---------- 3：precheck ----------

def test_precheck_only_aggregates(doc):
    inputs = SimpleNamespace(
        manifest={"run_config": {"k": K, "variant": "listwise", "table_order": "pool"}},
        session_ids=["session-999990"], stage2_doc=lambda sid: doc, branch_cells=lambda sid: None,
    )
    s = RR.precheck(inputs, {"session-999990": ["svc-c", "svc-a", "svc-b"]})
    assert set(s) == {"cases", "formal_chars", "prompt_chars", "echo_chars"}
    assert s["cases"] == 1
    assert s["prompt_chars"] - s["formal_chars"] == s["echo_chars"] + len(RR.PREAMBLE) - len("{ranking}")
    assert s["prompt_chars"] == len(RR.reread_prompt(_formal(doc), ["svc-c", "svc-a", "svc-b"], pool=POOL))


# ---------- 4：静态锁 ----------

def test_module_has_no_float_literals_case_ids_or_eval_side_imports():
    src = Path(RR.__file__).read_text(encoding="utf-8")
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


# ---------- 固定输入上的对账（本机有清单与归档时才跑）----------

def test_reconciles_with_the_new_formal_run_on_frozen_inputs():
    man = ROOT / "delta_rca/ablations/inputs_v8verdict.json"
    run_dir = ROOT / "delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdict_llm_r2"
    if not man.is_file() or not run_dir.is_dir():
        pytest.skip("本机没有新基线清单或第一遍归档")
    try:
        inputs = FI.load_frozen_inputs(man)
    except (FileNotFoundError, ValueError) as e:
        pytest.skip(f"固定输入不可用：{e}")
    from delta_rca.ablations.run_ablation import load_first_pass
    from delta_rca.eval.common import _jsonl

    first_pass = load_first_pass(inputs, str(run_dir))
    rc = inputs.manifest["run_config"]
    k = int(rc["k"])
    assert set(first_pass) == set(inputs.session_ids)
    for sid in inputs.session_ids:
        doc = inputs.stage2_doc(sid)
        formal = P.build_rerank_prompt(
            P.append_verdict_block(P.build_rerank_table(doc, order=rc["table_order"],
                                                        branch_cells=inputs.branch_cells(sid)), doc,
                                   order=rc["table_order"])["text"], k=k, variant=rc["variant"])
        prompt = RR.reread_prompt(formal, first_pass[sid], pool=doc["pool_services"])
        assert prompt.endswith(formal)
        assert all(s in doc["pool_services"] for s in first_pass[sid])
        prompt_chars, _ = inputs.archived_chars(sid)
        assert 0 < len(prompt) - prompt_chars < 500                     # 本臂只多出一段序言
