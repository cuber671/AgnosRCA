"""消融臂 w/ Raw-Feed（ablations/raw_feed.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 原始序列块 = 逐点原始值（四位有效数字显示格式化）+ 上游事实头（src/role/onset/新增边）+ 快照聚合计数；
   零均值 / 差值 / 比率 / 显著性 / 状态判定，零第二层产物记号（出现即 fail-fast）；候选 = 第 1 步池（补盲不渲染）；
   多实例信号逐条带 #序号；空序列写 no samples；与候选无关的调用边不渲染；
2. 判读原则从正式 evidence_rules 单源出发，只做四处白名单字句替换（规则 2 逐字不动；替换不中即 fail-fast）；
3. 快照绑定：逐案窗口与第二层文档一致、缺文件 / 包裹形状不对 fail-fast；聚合指纹确定且对内容敏感；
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

from delta_rca.ablations import frozen_inputs as FI                                            # noqa: E402
from delta_rca.ablations import raw_feed as RF                                                 # noqa: E402
from delta_rca.stage3_rerank import prompt as PT                                               # noqa: E402

K = 5
POOL = ["svc-a", "svc-b", "svc-c"]
WIN = {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"}
BWIN = {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"}


def _cand(svc):
    return {"service": svc, "role": "business",
            "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                       "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2,
                       "topo_tag": "origin-like"},
            "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": 9,
            "own_deltas": [], "magnitudes": {},
            "edges_in_new": [{"caller": "svc-c", "callee": "svc-b"}] if svc == "svc-b" else [],
            "edges_out_new": [{"caller": "svc-a", "callee": "svc-b"}] if svc == "svc-a" else []}


def _doc(cands=None, stage1_k=None):
    cands = cands or [_cand(s) for s in POOL]
    return {"session_id": "session-999990", "window": WIN, "baseline_window": BWIN,
            "stage1_k": stage1_k if stage1_k is not None else len([c for c in cands if not c["stage2_added"]]),
            "k": len(cands), "stage1_gates": {},
            "stage1_prior_order": [c["service"] for c in cands if not c["stage2_added"]],
            "pool_services": [c["service"] for c in cands], "added_services": [], "candidates": cands,
            "active_edges": [], "edge_magnitudes": {}, "flat_total": 4, "config": {"guardrails": {"min_points": 2}}}


def _cache(**over):
    c = {"window": WIN, "baseline_window": BWIN, "ip_map_size": 0,
         "metrics": {"svc-a": {"http_error_rate": [{"base": [0.01, 0.012], "fault": [0.2, 0.25]}],
                               "pod_restarts": [{"base": [0.0, 0.0, 0.0], "fault": [1.0, 1.0, 2.0]},
                                                {"base": [0.0, 0.0, 0.0], "fault": [0.0, 0.0, 0.0]}],
                               "up_status": [{"base": [], "fault": []}]},
                     "svc-b": {"cpu_ratio": [{"base": [0.5], "fault": [0.9]}]},
                     "svc-c": {"http_request_rate": [{"base": [10.0, 11.0], "fault": [10.0, 11.0]}]}},
         "edge_metrics": {"svc-a->svc-b": [{"signal": "feign_latency_p95_edge", "base": [1.0], "fault": [5.0]}],
                          "other->other2": [{"signal": "x", "base": [1.0], "fault": [2.0]}]},
         "logs": {"svc-a": {"base_warn": 1, "fault_warn": 3, "base_err": 0, "fault_err": 2}},
         "client_edges": {"client->svc-a": {"base": 10, "fault": 4, "src": "client_span"}},
         "dep_traces": {"svc-a": {"base_total": 9, "base_err": 1, "base_p95_ms": 5.2, "base_p99_ms": 6.0,
                                  "base_max_ms": 7.0, "fault_total": 8, "fault_err": 2, "fault_p95_ms": 9.9,
                                  "fault_p99_ms": 10.0, "fault_max_ms": 11.0}},
         "errors": []}
    c.update(over)
    return c


# ---------- 1：原始序列块 ----------

def test_block_renders_raw_points_without_derived_notation():
    blk = RF.render_raw_block(_cache(), _doc())
    lines = blk["text"].splitlines()
    assert lines[0] == f"FAULT {WIN['start']}~{WIN['end']} | BASELINE {BWIN['start']}~{BWIN['end']} | 3 candidates"
    assert "## svc-a (src: A1, role: business, onset 16:17:00(x2), new edges out: svc-a->svc-b)" in lines
    assert "## svc-b (src: A1, role: business, onset 16:17:00(x2), new edges in: svc-c->svc-b)" in lines
    assert "http_error_rate: base[2]= 0.01,0.012 | fault[2]= 0.2,0.25" in lines      # 四位有效数字显示格式化
    assert "pod_restarts#1: base[3]= 0,0,0 | fault[3]= 1,1,2" in lines               # 多实例逐条带 #序号
    assert "pod_restarts#2: base[3]= 0,0,0 | fault[3]= 0,0,0" in lines
    assert "up_status: no samples" in lines                                          # 空序列写 no samples
    assert "logs: warn 1->3, err 0->2" in lines
    i = lines.index("## calls & dependencies (edges touching candidates)")
    assert "svc-a->svc-b feign_latency_p95_edge: base[1]= 1 | fault[1]= 5" in lines[i:]
    assert "calls client->svc-a: 10->4" in lines[i:]
    assert "trace svc-a: total 9->8, err 1->2, p95 5.2->9.9 ms" in lines[i:]
    assert "other->other2" not in blk["text"]                                        # 与候选无关的边不渲染
    assert blk["series"] == 6 and blk["empty"] == 1 and blk["points"] == 24 and blk["nonfinite"] == 0


# ---------- 2：fail-fast（记号 / 形状） ----------

def test_block_fail_fasts_on_derived_markers_or_bad_shapes():
    marker = _cache()
    marker["metrics"]["svc-a"]["sig [reached 0]"] = [{"base": [1.0], "fault": [2.0]}]
    with pytest.raises(ValueError, match="第二层产物记号"):
        RF.render_raw_block(marker, _doc())
    wrong_wrap = _cache()
    wrong_wrap["metrics"]["svc-a"]["m"] = [{"base": [1.0], "fault": [2.0], "extra": 1}]
    with pytest.raises(ValueError, match="包裹形状"):
        RF.render_raw_block(wrong_wrap, _doc())
    bad_arr = _cache()
    bad_arr["metrics"]["svc-a"]["m2"] = [{"base": "1,2", "fault": [2.0]}]
    with pytest.raises(ValueError, match="不是数组"):
        RF.render_raw_block(bad_arr, _doc())
    bad_edge = _cache()
    bad_edge["edge_metrics"]["svc-a->svc-b"] = [{"signal": "s", "base": [1.0], "fault": [2.0], "x": 1}]
    with pytest.raises(ValueError, match="调用边序列"):
        RF.render_raw_block(bad_edge, _doc())
    bad_logs = _cache()
    bad_logs["logs"]["svc-a"]["base_warn"] = "1"
    with pytest.raises(ValueError, match="日志计数"):
        RF.render_raw_block(bad_logs, _doc())
    no_p95 = _cache()
    del no_p95["dep_traces"]["svc-a"]["base_p95_ms"]
    with pytest.raises(ValueError, match="依赖 trace"):
        RF.render_raw_block(no_p95, _doc())


# ---------- 3：第 1 步池（补盲不渲染） ----------

def test_stage1_pool_excludes_promotions_and_fails_fast_on_shape():
    promo = {**_cand("svc-z"), "stage2_added": True, "added_reason": "sweep_z"}
    doc = _doc([_cand(s) for s in POOL] + [promo])
    assert RF.stage1_pool(doc) == POOL
    assert "## svc-z" not in RF.render_raw_block(_cache(), doc)["text"]
    with pytest.raises(ValueError, match="stage1_k"):
        RF.stage1_pool(_doc(stage1_k=5))
    no_k = _doc()
    del no_k["stage1_k"]
    with pytest.raises(ValueError, match="缺 stage1_k"):
        RF.stage1_pool(no_k)


# ---------- 4：判读原则白名单替换 ----------

def test_raw_rules_only_replace_the_whitelisted_phrases():
    formal, raw = PT.evidence_rules(K), RF.raw_rules(K)
    f_lines, r_lines = formal.splitlines(), raw.splitlines()
    assert len(f_lines) == len(r_lines)
    assert sum(a != b for a, b in zip(f_lines, r_lines)) == 4          # 只动四处：引导句、原则 1、原则 3、原则 4
    for old, new in ((RF._RULE_INTRO_OLD, RF._RULE_INTRO_NEW), (RF._RULE_R1_OLD, RF._RULE_R1_NEW),
                     (RF._RULE_R3_OLD, RF._RULE_R3_NEW), (RF._RULE_R4_OLD, RF._RULE_R4_NEW)):
        assert old in formal and old not in raw and new in raw
    assert PT.RULE_PROPAGATION_DIRECTION in raw                        # 原则 2 逐字不动（同一单源）


def test_raw_rules_fail_fast_when_the_formal_text_drifts(monkeypatch):
    monkeypatch.setattr(RF, "evidence_rules", lambda k: "short text without the phrases")
    with pytest.raises(ValueError, match="找不到要替换的字句"):
        RF.raw_rules(K)


# ---------- 5：提示词组装与快照绑定 ----------

class _Inputs:
    def __init__(self, doc):
        self._doc = doc

    def stage2_doc(self, sid):
        return self._doc


def _write_cache(tmp_path, c, sid="session-999990"):
    d = tmp_path / "cache"
    d.mkdir(exist_ok=True)
    (d / f"{sid}.json").write_text(json.dumps(c), encoding="utf-8")
    return d


def test_case_block_composes_prompt_and_binds_the_windows(tmp_path):
    inputs = _Inputs(_doc())
    d = _write_cache(tmp_path, _cache())
    got = RF.case_block(inputs, "session-999990", d, k=K)
    assert got["prompt"].startswith(RF.RAW_PROMPT_HEAD + "\n\n")
    assert got["prompt"].endswith(RF.raw_rules(K) + PT.reply_tail(K))
    assert "## svc-a" in got["prompt"]
    block = got["prompt"][len(RF.RAW_PROMPT_HEAD) + 2: len(got["prompt"]) - len(RF.raw_rules(K) + PT.reply_tail(K))]
    assert all(bad not in block for bad in RF.FORBIDDEN)               # 记号锁只扫块（规则里有 (zero change)）
    assert "[reached 0]" not in got["prompt"]
    assert got["table_chars"] == RF.render_raw_block(_cache(), _doc())["chars"]
    tampered = _cache()
    tampered["window"] = {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:21:00Z"}
    d2 = _write_cache(tmp_path, tampered, sid="session-999991")
    with pytest.raises(ValueError, match="窗口"):
        RF.case_block(inputs, "session-999991", d2, k=K)
    with pytest.raises(ValueError, match="缺本案文件"):
        RF.case_block(inputs, "session-999999", d, k=K)


def test_cache_fingerprint_binds_the_snapshot(tmp_path):
    d = _write_cache(tmp_path, _cache())
    fp = RF.cache_fingerprint(d)
    assert fp == RF.cache_fingerprint(str(d)) and len(fp) == 64
    (d / "session-999991.json").write_text(json.dumps(_cache()), encoding="utf-8")
    assert RF.cache_fingerprint(d) != fp
    with pytest.raises(ValueError, match="不存在"):
        RF.cache_fingerprint(tmp_path / "nope")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="没有 session"):
        RF.cache_fingerprint(empty)


# ---------- 6：静态锁 ----------

def test_module_has_no_float_literals_case_ids_or_eval_side_imports():
    src = Path(RF.__file__).read_text(encoding="utf-8")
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


# ---------- 固定输入上的对账（本机有清单与快照时才跑）----------

def test_reconciles_on_frozen_inputs():
    man = ROOT / "delta_rca/ablations/inputs_v8verdict.json"
    cache_dir = ROOT / "delta_rca/outputs/stage2_telemetry_cache"
    if not man.is_file() or not cache_dir.is_dir():
        pytest.skip("本机没有新基线清单或遥测快照")
    try:
        inputs = FI.load_frozen_inputs(man)
    except (FileNotFoundError, ValueError) as e:
        pytest.skip(f"固定输入不可用：{e}")
    k = int(inputs.manifest["run_config"]["k"])
    tot = {"cases": 0, "table_chars": 0, "series": 0, "points": 0, "empty": 0, "nonfinite": 0}
    worst = 0
    for sid in inputs.session_ids:
        got = RF.case_block(inputs, sid, cache_dir, k=k)
        assert got["prompt"].startswith(RF.RAW_PROMPT_HEAD)
        assert got["prompt"].endswith(RF.raw_rules(k) + PT.reply_tail(k))
        tot["cases"] += 1
        worst = max(worst, got["prompt_chars"])
        for key in ("table_chars", "series", "points", "empty", "nonfinite"):
            tot[key] += got[key]
    assert tot["cases"] == int(inputs.manifest["n_cases"])
    assert tot["nonfinite"] == 0 and tot["series"] > 0
    assert 1_000_000 < tot["table_chars"] < 10_000_000
    assert worst < 200_000
