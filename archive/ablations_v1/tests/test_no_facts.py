"""消融臂 w/o Facts-Table（ablations/no_facts.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 提示词 = 任务说明（表引用换为榜引用）+ 判决榜 + 出榜要求 + 回复格式；判决榜与正式提示词里的判决段逐字节同源
   （单源 verdict_block / split_verdict_block）；提示词里没有任何事实表引用（候选表、判读原则、追加栏）；
2. 正式任务说明措辞变了 → fail-fast，不静默替换；
3. 判决榜覆盖候选池全集；模型在环内只看榜出排名；
4. 静态锁：零浮点字面量、零案号、不导入评价侧模块。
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
from delta_rca.ablations import no_facts as NF                                                 # noqa: E402
from delta_rca.stage3_rerank import prompt as P                                                 # noqa: E402


# ---------- 合成候选（与 test_verdict.py 同一套分数设定）----------

def _metric(sig, base, fault, sd):
    chg = (fault - base) / max(abs(base), sd)
    return {"signal": sig, "modality": "metric", "tier": "primary", "unit": "s", "status": "CHANGED",
            "base": base, "fault": fault, "base_std": sd, "fault_max": fault, "fault_min": fault,
            "ratio": round(fault / base, 2), "delta": fault - base, "change": round(chg, 4),
            "magnitude": round(abs(chg), 4)}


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


CANDS = [_cand("svc-a", [_metric("m_hi", 1.0, 1.2, 0.05)]), _cand("svc-b", [_metric("m_lo", 10.0, 10.5, 2.0)]),
         _cand("svc-c", [_metric("m_hi2", 1.0, 2.0, 0.1)])]
K = 5


@pytest.fixture()
def doc():
    return _doc(CANDS)


def _formal_prompt(doc):
    return P.build_rerank_prompt(
        P.append_verdict_block(P.build_rerank_table(doc), doc)["text"], K)


# ---------- 1：结构与同源 ----------

def test_prompt_is_head_plus_block_plus_rank_rules_plus_tail(doc):
    prompt, blk = NF.no_facts_prompt(doc, k=K)
    formal_block = P.split_verdict_block(_formal_prompt(doc), k=K)[1]
    assert blk["text"] == formal_block                              # 判决榜与正式判决段逐字节同源
    assert prompt == NF._task_head() + "\n\n" + formal_block + NF.RANK_RULES.format(k=K) + P.reply_tail(K)
    assert prompt.count(P.VERDICT_HEAD) == 1
    assert "candidate table" not in prompt and P.evidence_rules(K) not in prompt   # 没有任何事实表引用
    assert prompt.startswith(P.PROMPT_HEAD.replace(NF.OLD_FRAGMENT, NF.NEW_FRAGMENT))
    names = [line.split(". ", 1)[1].split(" (")[0] for line in formal_block.split("\n")[1:]]
    assert sorted(names) == sorted(doc["pool_services"])            # 榜上就是候选池全集
    assert blk["chars"] == len(formal_block)


def test_task_head_fails_fast_when_the_formal_wording_changes(doc, monkeypatch):
    monkeypatch.setattr(P, "PROMPT_HEAD", P.PROMPT_HEAD.replace("dual-window", "two-window"))
    with pytest.raises(ValueError, match="措辞变了"):
        NF._task_head()


def test_precheck_only_aggregates(doc):
    inputs = SimpleNamespace(
        manifest={"run_config": {"k": K, "variant": "listwise", "table_order": "pool"}},
        session_ids=["session-999990"], stage2_doc=lambda sid: doc, branch_cells=lambda sid: None,
    )
    s = NF.precheck(inputs)
    assert set(s) == {"cases", "prompt_chars", "block_chars", "formal_chars"}
    assert s["cases"] == 1 and s["block_chars"] == len(P.split_verdict_block(_formal_prompt(doc), k=K)[1])
    assert s["prompt_chars"] < s["formal_chars"]                    # 事实表占正式提示词的绝大部分


def test_precheck_fails_fast_when_the_block_drifts(doc, monkeypatch):
    inputs = SimpleNamespace(
        manifest={"run_config": {"k": K, "variant": "listwise", "table_order": "pool"}},
        session_ids=["session-999990"], stage2_doc=lambda sid: doc, branch_cells=lambda sid: None,
    )
    real = P.split_verdict_block
    monkeypatch.setattr(P, "split_verdict_block", lambda prompt, k: (prompt, real(prompt, k=k)[1] + "\n5. ghost (z0)"))
    with pytest.raises(ValueError, match="构造漂了"):
        NF.precheck(inputs)


# ---------- 4：静态锁 ----------

def test_module_has_no_float_literals_case_ids_or_eval_side_imports():
    src = Path(NF.__file__).read_text(encoding="utf-8")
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


# ---------- 固定输入上的对账（本机有新清单时才跑）----------

def test_reconciles_with_the_new_formal_runs_on_frozen_inputs():
    man = ROOT / "delta_rca/ablations/inputs_v8verdict.json"
    if not man.is_file():
        pytest.skip("本机没有新基线的固定输入清单")
    try:
        inputs = FI.load_frozen_inputs(man)
    except (FileNotFoundError, ValueError) as e:
        pytest.skip(f"固定输入不可用：{e}")
    rc = inputs.manifest["run_config"]
    k = int(rc["k"])
    for sid in inputs.session_ids:
        doc = inputs.stage2_doc(sid)
        prompt, blk = NF.no_facts_prompt(doc, k=k, variant=rc["variant"], order=rc["table_order"])
        formal = P.build_rerank_prompt(
            P.append_verdict_block(
                P.build_rerank_table(doc, order=rc["table_order"], branch_cells=inputs.branch_cells(sid)),
                doc, order=rc["table_order"],
            )["text"], k=k, variant=rc["variant"])
        assert blk["text"] == P.split_verdict_block(formal, k=k)[1]     # 判决榜与正式判决段逐字节同源
        assert "candidate table" not in prompt
        prompt_chars, _ = inputs.archived_chars(sid)
        assert len(prompt) < prompt_chars / 5                           # 事实表占正式提示词的绝大部分
