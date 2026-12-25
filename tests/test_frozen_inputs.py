"""消融固定输入（ablations/frozen_inputs.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 冻结前的核对：两次正式运行送给模型的内容、落盘分流、重建字符数任何一处不一致即报错，报错里不带案号；
2. 清单只记计数与指纹，不带任何逐案内容（案号、服务名）；加载时按清单重算，源文件或运行时代码变了即报错；
3. 加载后的逐案取数与归档相同（追加栏、分流元信息、字符数），消融开关关着时可以拿它对账；
4. 补采：只加告警规则名的案补三模态、只加三模态的案补告警规则名；告警规则名重采必须与归档相同；
   补采文件按指纹与来源认领，被改过或不是对着这份清单采的即报错；
5. 数查询失败的外壳只记数、不改行为；
6. 静态锁：模块里零浮点字面量、零案号；清单只能写进 delta_rca/ablations/。
"""
from __future__ import annotations

import io
import json
import re
import shutil
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

from delta_rca.ablations import frozen_inputs as F                                             # noqa: E402
from delta_rca.adapter import DEFAULT_ADAPTER_PATH, load_adapter                                 # noqa: E402
from delta_rca.stage3_rerank import routing as R                                                 # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                      # noqa: E402
    append_verdict_block, build_rerank_prompt, build_rerank_table,
)

SIDS = ("session-999991", "session-999992", "session-999993")      # 前 2 案有状态事件，末 1 案没有
POLICY = "fixture_structured"                                   # 测试专用策略名：映射同已移出的代码定向策略（见 archive 夹具）


def _cand(svc, own=()):
    return {
        "service": svc, "role": "business",
        "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                   "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2, "topo_tag": "origin-like"},
        "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": 5,
        "own_deltas": list(own), "magnitudes": {}, "edges_in_new": [], "edges_out_new": [],
    }


def _zero_dip():
    return {"signal": "sig_up", "tier": "primary", "unit": "bool", "modality": "metric", "status": "ZERO_DIP",
            "base": 1.0, "fault": 0.5, "fault_min": 0.0, "fault_max": 1.0, "ratio": 0.5, "change": -0.5, "magnitude": 1.0}


def _gradual():
    return {"signal": "sig_lat", "tier": "primary", "unit": "s", "modality": "metric", "status": "CHANGED",
            "base": 0.2, "fault": 1.4, "ratio": 7.0, "change": 6.0, "magnitude": 6.0}


def _doc(sid, cands):
    return {
        "session_id": sid,
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": len(cands), "k": len(cands), "stage1_gates": {},
        "stage1_prior_order": [c["service"] for c in cands],
        "pool_services": [c["service"] for c in cands], "added_services": [], "candidates": cands,
        "active_edges": [], "edge_magnitudes": {}, "flat_total": 0, "config": {"guardrails": {"min_points": 2}},
    }


def _cells(kind, services, cell="none"):
    out = {"enrichment": kind}
    if kind == R.ENRICH_ALERT_RULES:
        out["rule_cells"] = {s: cell for s in services}
    else:
        out.update({"sweep_cells": {s: cell for s in services}, "log_cells": {s: cell for s in services},
                    "call_cells": {s: cell for s in services}})
    return out


def _formal_kind(doc):
    return R.ENRICH_ALERT_RULES if R.classify_structure(doc)["route"] == R.ROUTE_STATE_EVENT else R.ENRICH_MULTIMODAL


def _archived(doc, cells):
    """归档逐案文档：字段同 run_stage3_case 落盘的那几个，字符数按同一套构表 / 构提示词函数算出（判决段并入后含判决段）。"""
    info = R.classify_structure(doc)
    tbl = append_verdict_block(build_rerank_table(doc, branch_cells=cells), doc)
    return {"session_id": doc["session_id"], "k": 5, "variant": "listwise", "table_order": "pool", "status": "OK",
            "route": info["route"], "enrichment": cells["enrichment"],
            "state_event_services": info["state_event_services"], "branch_cells": cells,
            "prompt_chars": len(build_rerank_prompt(tbl["text"], 5)), "table_chars": tbl["chars"]}


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


@pytest.fixture()
def archive(tmp_path, monkeypatch):
    """合成归档：3 案的第二层产物 + 两次配置相同的正式运行 + 告警包 + 一份目录文件（都在临时根目录下）。
    清单按单次调用口径合成：策略名 POLICY 是测试专用的，映射（有事件案 → 告警规则名、无事件案 → 三模态）
    与已移出策略表的代码定向策略相同，用来继续锁冻结 / 补采这套逻辑。"""
    suffix = load_adapter().alerts.bundle_suffix
    monkeypatch.setitem(R.ROUTE_POLICIES, POLICY, {
        R.ROUTE_STATE_EVENT: R.ENRICH_ALERT_RULES, R.ROUTE_NO_STATE_EVENT: R.ENRICH_MULTIMODAL})
    docs = [_doc(sid, [_cand(f"svc-{i}a", [_zero_dip()] if i < 2 else [_gradual()]), _cand(f"svc-{i}b")])
            for i, sid in enumerate(SIDS)]
    for d in docs:
        _write(tmp_path / "delta_rca/outputs/stage2_x" / f"{d['session_id']}.json", d)
    for run in ("run_a", "run_b"):
        rdir = tmp_path / "delta_rca/outputs" / run
        _write(rdir / "config.json", {
            "stage2_dir": "delta_rca/outputs/stage2_x", "mode": "llm", "model": "m", "variant": "listwise",
            "table_order": "pool", "route_policy": POLICY, "sweep_dedup": "catalog", "k": 5,
            "n": 3, "elapsed_s": 1.0,
        })
        for d in docs:
            _write(rdir / f"{d['session_id']}.json", _archived(d, _cells(_formal_kind(d), d["pool_services"])))
    for sid in SIDS:
        _write(tmp_path / "data/sessions" / sid / f"{sid}{suffix}", {"alerts": []})
    adapter = tmp_path / "delta_rca/configs/adapter.yaml"
    adapter.parent.mkdir(parents=True)
    shutil.copy(DEFAULT_ADAPTER_PATH, adapter)
    return SimpleNamespace(base=tmp_path, stage2=tmp_path / "delta_rca/outputs/stage2_x",
                           runs=[tmp_path / "delta_rca/outputs/run_a", tmp_path / "delta_rca/outputs/run_b"],
                           adapter=adapter, sessions=tmp_path / "data/sessions",
                           docs={d["session_id"]: d for d in docs}, manifest=tmp_path / "delta_rca/ablations/inputs.json")


def _facts(ar, **kw):
    return F.collect_facts(ar.stage2, ar.runs, ar.adapter, ar.sessions, base=ar.base, **kw)


def _freeze(ar):
    facts, _ = _facts(ar)
    _write(ar.manifest, {"frozen_at": "2026-01-01", **facts})
    return facts


# ---------- 1、2：冻结前的核对与清单内容 ----------

def test_facts_are_counts_and_fingerprints_only(archive):
    ar = archive
    facts, archived = _facts(ar, expect_n=3)
    assert facts["n_cases"] == 3 and facts["runs"] == ["delta_rca/outputs/run_a", "delta_rca/outputs/run_b"]
    assert facts["split"] == {R.ROUTE_STATE_EVENT: 2, R.ROUTE_NO_STATE_EVENT: 1}
    assert facts["run_config"]["route_policy"] == POLICY and "stage2_dir" not in facts["run_config"]
    assert set(facts["digests"]) == {"stage2_docs", "branch_cells", "alert_bundles", "adapter_yaml", "plumbing_yaml",
                                     "code", "upstream"}
    assert facts["digests"]["upstream"] == {}                       # 合成的第二层目录没带运行配置
    assert set(facts["text_fingerprints"]) == {"rules", "reply_tail", "rule_legend", "multimodal_legend",
                                               "sweep_legend", "log_legend"}
    assert [a.name for a in archived] == facts["runs"] and sorted(archived[0].docs) == list(SIDS)
    text = json.dumps(facts, ensure_ascii=False)
    assert "session-" not in text and "svc-" not in text            # 清单里没有任何逐案内容


def test_expect_n_is_checked(archive):
    with pytest.raises(ValueError, match="案数与预期不符：3（预期 4）"):
        _facts(archive, expect_n=4)


def test_formal_runs_must_send_the_same_things(archive):
    p = archive.runs[1] / f"{SIDS[0]}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["branch_cells"]["rule_cells"] = {s: "SomeRule(x1)" for s in d["branch_cells"]["rule_cells"]}
    _write(p, d)
    with pytest.raises(ValueError) as e:
        _facts(archive)
    assert "送给模型的内容不一致" in str(e.value) and "1 处" in str(e.value)   # 1 案 × branch_cells 这 1 个字段
    assert not any(sid in str(e.value) for sid in SIDS)             # 报错只出计数，不带案号


def test_formal_runs_must_share_config(archive):
    p = archive.runs[1] / "config.json"
    cfg = json.loads(p.read_text(encoding="utf-8"))
    cfg["sweep_dedup"] = "row"
    _write(p, cfg)
    with pytest.raises(ValueError, match="配置不同（\\['sweep_dedup'\\]）"):
        _facts(archive)


def test_archived_route_is_checked(archive):
    for run in archive.runs:                                        # 两次运行一起改：只能是归档本身对不上
        p = run / f"{SIDS[2]}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["route"] = R.ROUTE_STATE_EVENT
        _write(p, d)
    with pytest.raises(ValueError, match="落盘的分流与按第二层产物重算不一致：1 案"):
        _facts(archive)


def test_rebuilt_chars_are_checked(archive):
    for run in archive.runs:
        p = run / f"{SIDS[0]}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["prompt_chars"] += 1
        _write(p, d)
    with pytest.raises(ValueError, match="重建的表 / 提示词与归档字符数不一致：1 案"):
        _facts(archive)


def test_archived_without_branch_cells_is_rejected(archive):
    p = archive.runs[0] / f"{SIDS[0]}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    del d["branch_cells"]
    _write(p, d)
    with pytest.raises(ValueError, match="缺字段 \\['branch_cells'\\]"):
        _facts(archive)


def test_upstream_products_are_pinned_when_declared(archive):
    ar = archive
    _write(ar.stage2 / "config.json", {"stage1_dir": "delta_rca/outputs/stage1_x"})
    _write(ar.base / "delta_rca/outputs/stage1_x" / "session-999991.json", {"a": 1})
    facts, _ = _facts(ar)
    assert set(facts["digests"]["upstream"]) == {"stage1_dir"}
    _write(ar.stage2 / "config.json", {"stage1_dir": "delta_rca/outputs/stage1_x",
                                        "telemetry_cache": "delta_rca/outputs/missing"})
    with pytest.raises(ValueError, match="没有逐案产物"):         # 配置里指了、目录里却没有：报错，不悄悄不钉
        _facts(ar)


# ---------- 2、3：按清单复核与逐案取数 ----------

def test_load_replays_archived_inputs(archive):
    ar = archive
    _freeze(ar)
    inputs = F.load_frozen_inputs(ar.manifest, base=ar.base)
    assert inputs.session_ids == list(SIDS) and inputs.supplement is None
    for sid in SIDS:
        doc, cells = inputs.stage2_doc(sid), inputs.branch_cells(sid)
        assert doc == ar.docs[sid]
        assert cells == {"enrichment": _formal_kind(doc), **{k: v for k, v in cells.items() if k != "enrichment"}}
        info = inputs.route_info(sid)
        assert info["policy"] == POLICY and info["enrichment"] == cells["enrichment"]
        assert info["route"] == R.classify_structure(doc)["route"]
        assert inputs.archived_chars(sid) == (_archived(doc, cells)["prompt_chars"], _archived(doc, cells)["table_chars"])
    with pytest.raises(ValueError, match="清单里没有补采栏"):
        inputs.supplement_cells(SIDS[0])
    with pytest.raises(ValueError, match="先跑 collect-supplement"):
        F.load_frozen_inputs(ar.manifest, need_supplement=True, base=ar.base)


def test_load_detects_changed_sources_and_code(archive, monkeypatch):
    ar = archive
    _freeze(ar)
    d = json.loads((ar.stage2 / f"{SIDS[1]}.json").read_text(encoding="utf-8"))
    d["flat_total"] = 7                                                # 第二层产物被改
    _write(ar.stage2 / f"{SIDS[1]}.json", d)
    with pytest.raises(ValueError, match="digests/stage2_docs"):
        F.load_frozen_inputs(ar.manifest, base=ar.base)
    _freeze(ar)
    (ar.base / "data/sessions" / SIDS[2]).mkdir(parents=True, exist_ok=True)
    (ar.base / "data/sessions" / SIDS[2] / f"{SIDS[2]}{load_adapter().alerts.bundle_suffix}").write_text(
        '{"alerts": [{"rule_id": "x"}]}', encoding="utf-8")          # 告警包被改
    with pytest.raises(ValueError, match="digests/alert_bundles"):
        F.load_frozen_inputs(ar.manifest, base=ar.base)
    _freeze(ar)
    real = F._code_digests
    monkeypatch.setattr(F, "_code_digests", lambda: {**real(), "delta_rca/adapter.py": "0" * 64})
    with pytest.raises(ValueError, match="digests/code/delta_rca/adapter.py"):
        F.load_frozen_inputs(ar.manifest, base=ar.base)
    monkeypatch.setattr(F, "_code_digests", real)
    F.load_frozen_inputs(ar.manifest, base=ar.base)                    # 代码没变就能过


def test_bad_manifest_schema_is_rejected(archive):
    _write(archive.manifest, {"schema": "someone.else@v1"})
    with pytest.raises(ValueError, match="不是固定输入清单"):
        F.load_frozen_inputs(archive.manifest, base=archive.base)


# ---------- 4：补采 ----------

def _fake_collect(*, multimodal_differs=(), rules=None):
    def collect(kind, doc):
        services = doc["pool_services"]
        if kind == R.ENRICH_ALERT_RULES:
            return {"enrichment": kind, "rule_cells": dict(rules) if rules else {s: "none" for s in services}}
        cell = "moved" if doc["session_id"] in multimodal_differs else "none"
        return _cells(kind, services, cell)
    return collect


def _attach_supplement(ar, inputs, result):
    sup = F.build_supplement(inputs, result, sweep_dedup="catalog", queries={"prom_calls": 9, "prom_failed": 0,
                                                                           "es_calls": 5, "es_failed": 0})
    path = ar.base / "delta_rca/outputs/supplement.json"
    _write(path, sup)
    man = json.loads(ar.manifest.read_text(encoding="utf-8"))
    man["supplement"] = {"path": "delta_rca/outputs/supplement.json", "sha256": F._sha(path.read_bytes()),
                         "n_cases": sup["n_cases"], "kinds": sup["kinds"], "queries": sup["queries"],
                         "recheck": sup["recheck"]}
    _write(ar.manifest, man)
    return path


def test_supplement_fills_what_the_formal_run_never_collected(archive):
    ar = archive
    _freeze(ar)
    inputs = F.load_frozen_inputs(ar.manifest, base=ar.base)
    result = F.collect_supplement(inputs, sweep_dedup="catalog", collect=_fake_collect(), workers=2)
    assert result["kinds"] == {R.ENRICH_ALERT_RULES: 1, R.ENRICH_MULTIMODAL: 2}
    for sid in SIDS:                                                 # 补的正是正式运行没加的那一类
        want = R.ENRICH_MULTIMODAL if inputs.branch_cells(sid)["enrichment"] == R.ENRICH_ALERT_RULES else R.ENRICH_ALERT_RULES
        assert result["cases"][sid]["enrichment"] == want
    assert result["recheck"] == {R.ENRICH_ALERT_RULES: {"n": 2, "same": 2}, R.ENRICH_MULTIMODAL: {"n": 1, "same": 1}}
    _attach_supplement(ar, inputs, result)
    loaded = F.load_frozen_inputs(ar.manifest, need_supplement=True, base=ar.base)
    assert loaded.supplement_cells(SIDS[0]) == result["cases"][SIDS[0]]
    assert "session-999991" not in json.dumps(loaded.manifest["supplement"])   # 清单里只有计数与指纹


def test_supplement_drift_is_counted_not_fatal(archive):
    ar = archive
    _freeze(ar)
    inputs = F.load_frozen_inputs(ar.manifest, base=ar.base)
    collect = _fake_collect(multimodal_differs={SIDS[2]})
    result = F.collect_supplement(inputs, sweep_dedup="catalog", collect=collect)
    assert result["recheck"][R.ENRICH_MULTIMODAL] == {"n": 1, "same": 0}
    result = F.collect_supplement(inputs, sweep_dedup="catalog", collect=collect, drift_check=False)
    assert result["recheck"][R.ENRICH_MULTIMODAL] is None and result["recheck"][R.ENRICH_ALERT_RULES] == {"n": 2, "same": 2}
    with pytest.raises(ValueError, match="未知盲扫去重口径"):
        F.collect_supplement(inputs, sweep_dedup="rowwise", collect=collect)


def test_supplement_requires_rule_cells_to_match_the_archive(archive):
    ar = archive
    _freeze(ar)
    inputs = F.load_frozen_inputs(ar.manifest, base=ar.base)
    collect = _fake_collect(rules={"svc-0a": "Other(x1)"})          # 两个有事件案重采的规则名都与归档不同
    with pytest.raises(ValueError, match="告警规则名重采与归档不一致：2 案"):
        F.collect_supplement(inputs, sweep_dedup="catalog", collect=collect)


def test_supplement_rejects_other_formal_enrichments_and_wrong_cells(archive):
    ar = archive
    _freeze(ar)
    inputs = F.load_frozen_inputs(ar.manifest, base=ar.base)
    inputs.archived[0].docs[SIDS[2]]["branch_cells"] = {"enrichment": R.ENRICH_CALL_ERRORS, "call_cells": {}}
    with pytest.raises(ValueError, match="不是现行主方法的两种之一：'call_errors'"):
        F.collect_supplement(inputs, sweep_dedup="catalog", collect=_fake_collect())
    wrong = lambda kind, doc: {"enrichment": R.ENRICH_ALERT_RULES, "rule_cells": {}}
    with pytest.raises(ValueError, match="补采的栏类型不对"):
        F.collect_supplement(F.load_frozen_inputs(ar.manifest, base=ar.base), sweep_dedup="catalog", collect=wrong)


def test_supplement_is_claimed_by_digest_and_source(archive):
    ar = archive
    _freeze(ar)
    inputs = F.load_frozen_inputs(ar.manifest, base=ar.base)
    path = _attach_supplement(ar, inputs, F.collect_supplement(inputs, sweep_dedup="catalog", collect=_fake_collect()))
    F.load_frozen_inputs(ar.manifest, need_supplement=True, base=ar.base)
    sup = json.loads(path.read_text(encoding="utf-8"))
    sup["cases"][SIDS[0]]["sweep_cells"] = {}
    _write(path, sup)
    with pytest.raises(ValueError, match="指纹不符"):
        F.load_frozen_inputs(ar.manifest, base=ar.base)                # 不要求补采栏时也要核：文件在就得对得上
    sup["source"]["branch_cells"] = "0" * 64
    _write(path, sup)
    man = json.loads(ar.manifest.read_text(encoding="utf-8"))
    man["supplement"]["sha256"] = F._sha(path.read_bytes())
    _write(ar.manifest, man)
    with pytest.raises(ValueError, match="不是对着这份清单采的"):
        F.load_frozen_inputs(ar.manifest, base=ar.base)


def test_live_collector_reads_rule_cells_from_alert_pack_only(archive):
    ar = archive
    collect = F.live_collector(ar.adapter, ar.sessions, sweep_dedup="catalog", prom=None, es=None)
    doc = ar.docs[SIDS[0]]
    assert collect(R.ENRICH_ALERT_RULES, doc) == {"enrichment": R.ENRICH_ALERT_RULES,
                                                  "rule_cells": {s: "none" for s in doc["pool_services"]}}


# ---------- 5：数查询失败的外壳 ----------

class _FakeProm:
    step = "15s"

    def __init__(self, fail_on):
        self.fail_on, self.seen = fail_on, []

    def query_range(self, expr, start, end):
        self.seen.append(expr)
        if expr in self.fail_on:
            raise RuntimeError("boom")
        return []


class _FakeEs:
    def __init__(self, code):
        self.code, self.n = code, 0

    def _request(self, method, path, body):
        self.n += 1
        if self.code == "raise":
            raise RuntimeError("boom")
        return (self.code, {}, None)

    def close(self):
        self.closed = True


def test_counted_wrappers_count_without_changing_behaviour():
    inner = _FakeProm(fail_on={"bad"})
    prom = F._CountedProm(inner)
    assert prom.query_range("ok", "a", "b") == [] and prom.step == "15s"
    with pytest.raises(RuntimeError, match="boom"):
        prom.query_range("bad", "a", "b")
    assert (prom.calls, prom.failed, inner.seen) == (2, 1, ["ok", "bad"])
    for code, failed in ((200, 0), (500, 1), ("raise", 1)):
        es = F._CountedEs(_FakeEs(code))
        for _ in range(3):
            try:
                es._request("POST", "/x/_search", {})
            except RuntimeError:
                assert code == "raise"
        assert (es.calls, es.failed) == (3, 3 * failed)
        es.close()
        assert es._inner.closed


# ---------- 6：静态锁与命令行护栏 ----------

def test_module_has_no_float_literals_or_case_ids():
    src = Path(F.__file__).read_text(encoding="utf-8")
    floats = [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
              if t.type == tokenize.NUMBER and re.search(r"[.eE]", t.string)]
    assert not floats, floats
    assert not re.search(r"session-\d", src)


def test_manifest_can_only_be_written_into_ablations_dir():
    with pytest.raises(ValueError, match="清单须写在 delta_rca/ablations/"):
        F.main(["freeze", "--stage2", "delta_rca/outputs/s", "--run", "delta_rca/outputs/r",
                "--out", "delta_rca/outputs/inputs.json"])
