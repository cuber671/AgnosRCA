"""结构分流（方向 E：按表里有没有系统声明的状态事件分流）单元测试（delta_rca；纯合成数据，零 LLM / 零 ES / 零 GT）。

锁语义（批 delta-route-structure；实验开关，默认关 = 主线逐字节不变）：
1. 结构判别器（classify_structure / state_event_services）：
   - 仅看 ZERO_DIP / RESTARTED（对应 [reached 0] / [restarted]），[from 0] 与连续变化不触发 state_event；
   - 与 table.render_table 渲染结果严格等价（有 [reached 0]/[restarted] ⇔ route == state_event）；
   - 旧版第二层产物（缺 guardrails / magnitudes）直接 fail-fast。
2. 路由策略表（ROUTE_POLICIES）：
   - model_select（现行主方法，2026-12-11 起）：两路都把四个附加栏家族一次采齐、缺栏即报错；
     旧主方法 structured_multimodal（代码定向）已移出策略表，按名取用报错；
   - structured（首版策略）：state_event → alert_rules，no_state_event → call_errors；
   - 两条单分支策略（state_alert_only / no_state_call_only）与两条均匀对照（all_alert_rules / all_call_errors）；
   - 未知策略 / 未知路由 fail-fast；policy_needs_alerts / policy_needs_es 精确判断数据源需求。
3. 告警规则名转述栏（alert_rule_cells / render_alert_rule_table）：
   - 严格通过 AlertSchema + stage1_nomination.topological.alert_services 归属候选，不写死任何业务/告警字段名；
   - 同候选内按首发时刻升序、再按次数降序、再按规则名升序；带计数 (xN)；无告警候选写 none；
   - 竖线与换行消毒，纯 ASCII，受 RULE_CAP 预算约束、超出从尾部整体省略并写明条数；
   - 追加为第 10 列，原 9 列逐字节不动；表头 / 图例固定文字指纹冻结；不带判决词。
4. 接入第三层（build_rerank_table / rerank_llm / run_stage3_case / validate_ranking）：
   - rule_cells 进模型提示词，行序 alpha 时跟着行走，判读原则与回复格式指纹不变；
   - 同时传 call_cells 与 rule_cells 直接 fail-fast；非 llm 模式传 rule_cells / route_info 直接 fail-fast；
   - 逐案产物与 _record 准确记录 route / route_policy / enrichment / alert_rules / rule_rows_filled；
   - 不开开关时产物、记录、提示词均与主线逐字节相同；契约校验对非法 route / enrichment fail-fast。
5. 分栏评价工具（stage3_route_eval）：
   - 按「有/无状态事件 × 已读/没读台账」分栏计算 AC@1 / AC@3 / AC@5 / MRR@5 与配对增减，且核验已落盘 route 与表结构一致。
6. 静态锁：routing.py 零浮点字面量、零系统/目录硬编码、不导入台账或 GT。
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.adapter import AlertSchema                                                     # noqa: E402
from delta_rca.stage2_distill.table import render_table                                       # noqa: E402
from delta_rca.stage3_rerank import routing as R                                              # noqa: E402
from delta_rca.stage3_rerank.contract import validate_ranking                                 # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                  # noqa: E402
    build_rerank_prompt, build_rerank_table, evidence_rules, reply_tail,
)
from delta_rca.stage3_rerank.rerank import S3_OK, rerank_llm                                  # noqa: E402
from delta_rca.stage3_rerank import run_stage3                                             # noqa: E402
from delta_rca.stage3_rerank.run_stage3 import _record, run_stage3_case                       # noqa: E402


def _cand(svc, *, own=(), e_in=(), e_out=(), bearing=True, onset="2026-11-10T16:17:00Z", alert_count=2, role="business"):
    return {
        "service": svc, "role": role,
        "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                   "bearing": bearing, "first_onset": onset if bearing else None,
                   "alert_count": alert_count if bearing else 0, "topo_tag": "origin-like"},
        "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": 5,
        "own_deltas": list(own), "magnitudes": {}, "edges_in_new": list(e_in), "edges_out_new": list(e_out),
    }


def _gradual(sig="sig_lat"):
    return {"signal": sig, "tier": "primary", "unit": "s", "modality": "metric",
            "status": "CHANGED", "base": 0.2, "fault": 1.4, "ratio": 7.0, "change": 6.0, "magnitude": 6.0}


def _from_zero(sig="sig_err"):
    return {"signal": sig, "tier": "primary", "unit": "count", "modality": "metric",
            "status": "CHANGED", "from_zero": True, "base": 0.0, "fault": 5.0, "ratio": None, "change": None, "magnitude": None}


def _zero_dip(sig="sig_up"):
    return {"signal": sig, "tier": "primary", "unit": "bool", "modality": "metric",
            "status": "ZERO_DIP", "base": 1.0, "fault": 0.5, "fault_min": 0.0, "fault_max": 1.0, "ratio": 0.5, "change": -0.5, "magnitude": 1.0}


def _restarted(sig="sig_restarts"):
    return {"signal": sig, "tier": "primary", "unit": "count", "modality": "metric",
            "status": "RESTARTED", "base": 0.0, "fault": 1.0, "fault_min": 0.0, "fault_max": 1.0, "ratio": None, "change": None, "magnitude": None}


def _doc(cands, sid="session-999990"):
    return {
        "session_id": sid,
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": len(cands), "k": len(cands), "stage1_gates": {},
        "stage1_prior_order": [c["service"] for c in cands],
        "pool_services": [c["service"] for c in cands], "added_services": [], "candidates": cands,
        "active_edges": [], "edge_magnitudes": {}, "flat_total": 0, "config": {"guardrails": {"min_points": 2}},
    }


def _alert(svc, rule, fired="2026-11-10T16:17:00Z"):
    return {"labels": {"service": f"service-{svc}"}, "rule_id": rule, "fired_at": fired, "severity": "warning"}


def _rows_text(doc: dict) -> str:
    lines = render_table(doc)["text"].splitlines()
    return "\n".join(lines[3:3 + len(doc["candidates"])])


def test_structure_classifier_distinguishes_declared_state_events_from_from_zero_and_gradual():
    # 1. ZERO_DIP → state_event
    d_zd = _doc([_cand("alpha", own=[_gradual()]), _cand("beta", own=[_zero_dip(), _from_zero()])])
    info_zd = R.classify_structure(d_zd)
    assert info_zd["route"] == R.ROUTE_STATE_EVENT and info_zd["has_state_event"] is True
    assert info_zd["state_event_services"] == ["beta"]
    assert info_zd["n_state_event_rows"] == 1 and info_zd["n_from_zero_rows"] == 1
    assert "[reached 0]" in _rows_text(d_zd)

    # 2. RESTARTED → state_event
    d_rs = _doc([_cand("alpha", own=[_restarted()]), _cand("beta", own=[_gradual()])])
    info_rs = R.classify_structure(d_rs)
    assert info_rs["route"] == R.ROUTE_STATE_EVENT and info_rs["state_event_services"] == ["alpha"]
    assert "[restarted]" in _rows_text(d_rs)

    # 3. 只有 [from 0] 与连续变化 → no_state_event（[from 0] 不是系统声明的状态跃变）
    d_fz = _doc([_cand("alpha", own=[_from_zero()]), _cand("beta", own=[_gradual()])])
    info_fz = R.classify_structure(d_fz)
    assert info_fz["route"] == R.ROUTE_NO_STATE_EVENT and info_fz["has_state_event"] is False
    assert info_fz["state_event_services"] == [] and info_fz["n_from_zero_rows"] == 1
    rows_fz = _rows_text(d_fz)
    assert "[from 0]" in rows_fz and "[reached 0]" not in rows_fz and "[restarted]" not in rows_fz

    # 4. 纯连续变化 → no_state_event
    d_gr = _doc([_cand("alpha", own=[_gradual()]), _cand("beta", own=[])])
    info_gr = R.classify_structure(d_gr)
    assert info_gr["route"] == R.ROUTE_NO_STATE_EVENT and info_gr["n_from_zero_rows"] == 0

    # 5. 旧版第二层产物（缺 guardrails）直接 fail-fast
    legacy = {**d_gr, "config": {}}
    with pytest.raises(ValueError, match="旧版"):
        R.classify_structure(legacy)


def test_route_policies_map_branches_and_fail_fast_on_unknown():
    assert R.enrichment_for(R.ROUTE_STATE_EVENT, "structured") == R.ENRICH_ALERT_RULES
    assert R.enrichment_for(R.ROUTE_NO_STATE_EVENT, "structured") == R.ENRICH_CALL_ERRORS
    assert R.enrichment_for(R.ROUTE_STATE_EVENT, "state_alert_only") == R.ENRICH_ALERT_RULES
    assert R.enrichment_for(R.ROUTE_NO_STATE_EVENT, "state_alert_only") == R.ENRICH_NONE
    assert R.enrichment_for(R.ROUTE_STATE_EVENT, "no_state_call_only") == R.ENRICH_NONE
    assert R.enrichment_for(R.ROUTE_NO_STATE_EVENT, "no_state_call_only") == R.ENRICH_CALL_ERRORS
    assert R.enrichment_for(R.ROUTE_STATE_EVENT, "all_alert_rules") == R.ENRICH_ALERT_RULES
    assert R.enrichment_for(R.ROUTE_NO_STATE_EVENT, "all_alert_rules") == R.ENRICH_ALERT_RULES
    assert R.enrichment_for(R.ROUTE_STATE_EVENT, "all_call_errors") == R.ENRICH_CALL_ERRORS
    assert R.enrichment_for(R.ROUTE_NO_STATE_EVENT, "all_call_errors") == R.ENRICH_CALL_ERRORS

    assert R.policy_needs_alerts("structured") and R.policy_needs_es("structured")
    assert R.policy_needs_alerts("state_alert_only") and not R.policy_needs_es("state_alert_only")
    assert not R.policy_needs_alerts("no_state_call_only") and R.policy_needs_es("no_state_call_only")
    assert R.policy_needs_alerts("all_alert_rules") and not R.policy_needs_es("all_alert_rules")
    assert not R.policy_needs_alerts("all_call_errors") and R.policy_needs_es("all_call_errors")

    with pytest.raises(ValueError, match="路由策略"):
        R.enrichment_for(R.ROUTE_STATE_EVENT, "bogus")
    with pytest.raises(ValueError, match="路由"):
        R.enrichment_for("bogus_route", "structured")


def test_the_formal_method_is_the_default_route_policy():
    """现行主方法不再靠开关：--mode llm 不给 --route-policy 即 model_select（两路都走模型自选补栏）；
    其余模式不给 = 不补栏；显式给的值（含空串 = 只有核心 9 列）原样保留，供复现早期归档运行。"""
    assert R.DEFAULT_ROUTE_POLICY == "model_select"
    assert R.enrichment_for(R.ROUTE_STATE_EVENT, R.DEFAULT_ROUTE_POLICY) == R.ENRICH_MODEL_SELECT
    assert R.enrichment_for(R.ROUTE_NO_STATE_EVENT, R.DEFAULT_ROUTE_POLICY) == R.ENRICH_MODEL_SELECT
    assert R.policy_needs_alerts(R.DEFAULT_ROUTE_POLICY)
    assert R.policy_needs_es(R.DEFAULT_ROUTE_POLICY) and R.policy_needs_prom(R.DEFAULT_ROUTE_POLICY)
    resolve = run_stage3.resolve_route_policy
    assert resolve(None, "llm") == "model_select"
    assert resolve(None, "probed_llm") == "" and resolve(None, "menu_llm") == "" and resolve(None, "heuristic") == ""
    assert resolve("", "llm") == "" and resolve("structured", "llm") == "structured"


def test_alert_rule_cells_use_alert_schema_order_earliest_first_and_obey_budget(tmp_path):
    doc = _doc([_cand("alpha", own=[_zero_dip()]), _cand("beta", own=[_gradual()]), _cand("gamma", bearing=False, own=[])])
    members = ["alpha", "beta", "gamma", "outside"]
    alerts = [
        _alert("alpha", "RuleLate", "2026-11-10T16:18:00Z"),
        _alert("alpha", "RuleEarly", "2026-11-10T16:17:00Z"),
        _alert("alpha", "RuleEarly", "2026-11-10T16:17:30Z"),
        _alert("alpha", "RulePipe|Bad\nName", "2026-11-10T16:19:00Z"),
        _alert("beta", "RuleBeta", "2026-11-10T16:17:10Z"),
        _alert("outside", "RuleOutside", "2026-11-10T16:16:00Z"),      # 清单外 / 池外不进池内行
    ]
    cells = R.alert_rule_cells(alerts, doc, members)
    assert set(cells) == {"alpha", "beta", "gamma"}
    assert cells["alpha"] == "RuleEarly(x2); RuleLate(x1); RulePipe/Bad Name(x1)"
    assert cells["beta"] == "RuleBeta(x1)"
    assert cells["gamma"] == "none"
    for v in cells.values():
        assert "|" not in v and "\n" not in v and v.isascii()

    # 预算紧缩：从尾部整体省略并写明条数
    tight = R.alert_rule_cells(alerts, doc, members, cap=42)
    assert tight["alpha"] == "RuleEarly(x2); (+2 more rules not listed)"
    assert len(tight["alpha"]) <= 42

    # 自定义 AlertSchema：算法不写死 gen3 字段名
    custom_schema = AlertSchema(
        bundle_suffix=".ev.json", alerts_field="events", service_fields=("svc",),
        name_prefix="", rule_field="kind", fired_at_field="ts",
    )
    custom_alerts = [{"svc": "beta", "kind": "CustomRule", "ts": "2026-11-10T16:17:05Z"}]
    custom_cells = R.alert_rule_cells(custom_alerts, doc, members, custom_schema)
    assert custom_cells == {"alpha": "none", "beta": "CustomRule(x1)", "gamma": "none"}

    # load_session_alerts：读盘 + 缺文件或坏格式 fail-fast
    sdir = tmp_path / "session-999990"
    sdir.mkdir()
    (sdir / "session-999990.ev.json").write_text(json.dumps({"events": custom_alerts}), encoding="utf-8")
    assert R.load_session_alerts(tmp_path, "session-999990", custom_schema) == custom_alerts
    with pytest.raises(FileNotFoundError):
        R.load_session_alerts(tmp_path, "session-missing", custom_schema)
    (sdir / "session-999990.ev.json").write_text(json.dumps({"events": "not-a-list"}), encoding="utf-8")
    with pytest.raises(ValueError):
        R.load_session_alerts(tmp_path, "session-999990", custom_schema)


def test_alert_rule_table_appends_column_10_untouched_nine_and_frozen_fingerprint():
    doc = _doc([_cand("alpha", own=[_zero_dip()]), _cand("beta", own=[_gradual()])])
    cells = {"alpha": "RuleEarly(x2)", "beta": "none"}
    base = render_table(doc)["text"].splitlines()
    out = R.render_alert_rule_table(doc, cells)
    lines = out["text"].splitlines()
    assert len(lines) == len(base) and lines[0] == base[0] and lines[-1] == base[-1]
    assert lines[1] == base[1][:-1] + f" | {R.RULE_HEAD})"
    assert lines[2].startswith(base[2]) and R.RULE_HEAD in lines[2]
    for i, svc in enumerate(doc["pool_services"]):
        assert lines[3 + i] == base[3 + i] + f" | {cells[svc]}"
    assert out["rows_with_rules"] == 1 and out["base_chars"] == len("\n".join(base))
    assert out["text"].isascii()
    for w in ("NEW", "SURGE", "ZERO_DIP", "VICTIM_ONLY"):
        assert w not in out["text"], w

    # 固定文字与预算指纹锁（改一个字就是新版本，须更新指纹并重立预注册）
    fp = hashlib.sha256((R.RULE_HEAD + R._RULE_LEGEND).encode("utf-8")).hexdigest()[:12]
    assert fp == "7eaa3a9aa488" and R.RULE_LEGEND_FINGERPRINT == "7eaa3a9aa488"
    assert R.RULE_CAP == 240


def test_stage3_routing_integration_preserves_mainline_and_fails_fast_on_conflicts():
    doc = _doc([_cand("beta", own=[_gradual()]), _cand("alpha", own=[_zero_dip()])])
    rule_cells = {"beta": "none", "alpha": "RuleEarly(x2)"}
    call_cells = {"beta": "[edge:beta->alpha] err 0->9", "alpha": "none"}

    # build_rerank_table：行序 alpha 时告警规则栏跟着行走；同时给两个栏报错
    alpha_lines = build_rerank_table(doc, "alpha", rule_cells=rule_cells)["text"].splitlines()
    assert alpha_lines[3].startswith("alpha | ") and alpha_lines[3].endswith(" | RuleEarly(x2)")
    assert alpha_lines[4].startswith("beta | ") and alpha_lines[4].endswith(" | none")
    with pytest.raises(ValueError, match="同时"):
        build_rerank_table(doc, "pool", call_cells=call_cells, rule_cells=rule_cells)

    # rerank_llm：rule_cells 进提示词，判读原则与回复格式字节级不变
    seen: list[str] = []
    def llm(p):
        seen.append(p)
        return '{"ranking": ["alpha", "beta"]}', {"input_tokens": 500, "output_tokens": 20}
    r = rerank_llm(doc, llm, rule_cells=rule_cells)
    assert r["status"] == S3_OK and R.RULE_HEAD in seen[0] and "RuleEarly(x2)" in seen[0]
    assert evidence_rules(5) in seen[0] and seen[0].endswith(reply_tail(5))

    # run_stage3_case：带 route_info + rule_cells 准确入档并过契约
    info = R.classify_structure(doc)
    route_info = {**info, "policy": "structured", "enrichment": R.ENRICH_ALERT_RULES}
    d = run_stage3_case(doc, mode="llm", model="fake", llm_fn=llm, rule_cells=rule_cells, route_info=route_info)
    validate_ranking(d, doc["pool_services"])
    assert d["route"] == R.ROUTE_STATE_EVENT and d["route_policy"] == "structured"
    assert d["enrichment"] == R.ENRICH_ALERT_RULES and d["alert_rules"] is True and d["rule_cells"] == rule_cells
    rec = _record(d)
    assert rec["route"] == R.ROUTE_STATE_EVENT and rec["route_policy"] == "structured"
    assert rec["enrichment"] == R.ENRICH_ALERT_RULES and rec["alert_rules"] is True and rec["rule_rows_filled"] == 1
    assert rec["n_state_event_rows"] == 1

    # 默认不开开关：产物与记录不含任何新键（主线不变）
    d0 = run_stage3_case(doc, mode="llm", model="fake", llm_fn=llm)
    for k in ("route", "route_policy", "enrichment", "alert_rules", "rule_cells"):
        assert k not in d0 and k not in _record(d0)

    # 契约 fail-fast：非法 route / enrichment / 非 llm 模式
    with pytest.raises(ValueError, match="route"):
        validate_ranking({**d, "route": "bad_route"}, doc["pool_services"])
    with pytest.raises(ValueError, match="enrichment"):
        validate_ranking({**d, "enrichment": "bad_enrich"}, doc["pool_services"])
    with pytest.raises(ValueError, match="只支持 mode=llm"):
        run_stage3_case(doc, mode="probed_llm", model="fake", llm_fn=llm, rule_cells=rule_cells)
    with pytest.raises(ValueError, match="只支持 mode=llm"):
        run_stage3_case(doc, mode="probed_llm", model="fake", llm_fn=llm, route_info=route_info)


def test_route_eval_summarizes_by_route_and_ledger_with_paired_diff(tmp_path):
    from delta_rca.eval.stage3_route_eval import evaluate_run

    s2_dir = tmp_path / "s2"
    run_dir = tmp_path / "run"
    base_dir = tmp_path / "base"
    for d in (s2_dir, run_dir, base_dir):
        d.mkdir()

    # 构造 4 个合成案：2 个 state_event（读过 / 没读过各 1），2 个 no_state_event（读过 / 没读过各 1）
    sids = ["session-000001", "session-900001", "session-000002", "session-900002"]
    gt = {sid: "alpha" for sid in sids}
    docs = [
        _doc([_cand("alpha", own=[_zero_dip()]), _cand("beta", own=[_gradual()])], sid=sids[0]),
        _doc([_cand("alpha", own=[_restarted()]), _cand("beta", own=[_gradual()])], sid=sids[1]),
        _doc([_cand("alpha", own=[_from_zero()]), _cand("beta", own=[_gradual()])], sid=sids[2]),
        _doc([_cand("alpha", own=[_gradual()]), _cand("beta", own=[_gradual()])], sid=sids[3]),
    ]
    for d in docs:
        (s2_dir / f"{d['session_id']}.json").write_text(json.dumps(d), encoding="utf-8")

    def write_recs(out_d, rankings, with_route=False):
        lines = []
        for d, rk in zip(docs, rankings):
            rec = {"session_id": d["session_id"], "status": "OK", "pool_services": d["pool_services"],
                   "ranking": rk, "usage": {"in": 1000, "out": 50}, "llm_calls": 1}
            if with_route:
                info = R.classify_structure(d)
                rec["route"] = info["route"]
                rec["route_policy"] = "structured"
                rec["enrichment"] = R.enrichment_for(info["route"], "structured")
            lines.append(json.dumps(rec))
        (out_d / "run_records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_recs(base_dir, [["alpha", "beta"], ["beta", "alpha"], ["beta", "alpha"], ["beta", "alpha"]])
    write_recs(run_dir, [["alpha", "beta"], ["alpha", "beta"], ["alpha", "beta"], ["beta", "alpha"]], with_route=True)

    rep = evaluate_run(run_dir, s2_dir, gt, baseline_dir=base_dir, inspected={"session-000001", "session-000002"})
    assert rep["overall"]["ac@1"] == 3 and rep["overall"]["n"] == 4
    assert rep["by_route"][R.ROUTE_STATE_EVENT]["ac@1"] == 2 and rep["by_route"][R.ROUTE_STATE_EVENT]["n"] == 2
    assert rep["by_route"][R.ROUTE_NO_STATE_EVENT]["ac@1"] == 1 and rep["by_route"][R.ROUTE_NO_STATE_EVENT]["n"] == 2
    assert rep["by_ledger"]["读过"]["ac@1"] == 2 and rep["by_ledger"]["没读过"]["ac@1"] == 1
    assert rep["by_route_ledger"][f"{R.ROUTE_STATE_EVENT}|没读过"]["ac@1"] == 1
    assert rep["by_route_ledger"][f"{R.ROUTE_NO_STATE_EVENT}|读过"]["ac@1"] == 1
    assert rep["paired"]["overall"] == {"both_ok": 1, "only_new": 2, "only_base": 0, "both_wrong": 1}
    assert rep["paired"]["by_route"][R.ROUTE_STATE_EVENT]["only_new"] == 1
    assert rep["paired"]["by_route"][R.ROUTE_NO_STATE_EVENT]["only_new"] == 1
    assert rep["route_integrity_ok"] is True

    # 篡改落盘 route → 评价工具直接 fail-fast，不静默放行
    bad = [json.loads(l) for l in (run_dir / "run_records.jsonl").read_text().splitlines()]
    bad[0]["route"] = R.ROUTE_NO_STATE_EVENT
    (run_dir / "run_records.jsonl").write_text("\n".join(json.dumps(x) for x in bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="route"):
        evaluate_run(run_dir, s2_dir, gt)


def test_route_dryrun_inspect_case_checks_both_branches():
    from delta_rca.eval.route_dryrun import inspect_case

    d_ev = _doc([_cand("alpha", own=[_zero_dip()]), _cand("beta", own=[_gradual()])])
    d_no = _doc([_cand("alpha", own=[_from_zero()]), _cand("beta", own=[_gradual()])])
    alerts = [_alert("alpha", "RuleA", "2026-11-10T16:17:00Z")]
    calls = {"alpha": "[edge:beta->alpha] err 0->9; http=500(0->9)", "beta": "none"}

    r_ev = inspect_case(d_ev, alerts, ["alpha", "beta"], AlertSchema(), call_cells=calls)
    r_no = inspect_case(d_no, alerts, ["alpha", "beta"], AlertSchema(), call_cells=calls)
    assert r_ev["route"] == R.ROUTE_STATE_EVENT and r_ev["structured_enrichment"] == R.ENRICH_ALERT_RULES
    assert r_ev["structured_est_tokens"] == r_ev["rule_est_tokens"]
    assert r_no["route"] == R.ROUTE_NO_STATE_EVENT and r_no["structured_enrichment"] == R.ENRICH_CALL_ERRORS
    assert r_no["structured_est_tokens"] == r_no["call_est_tokens"]
    assert r_ev["rule_untouched"] and r_ev["call_untouched"] and r_ev["rule_ascii"] and r_no["call_ascii"]


def test_multimodal_branch2_policies_and_facts_only_rendering():
    """分支 2 多模态扩展（批 delta-route-multimodal）：盲扫指标栏 / 高密度日志栏 / 三模态合栏。
    锁语义：原 9 列逐字节不动；表头与图例纯事实零判决词且按指纹冻结；行序 alpha 时各栏跟着行走；
    判读原则与回复格式指纹不动；契约接受新 enrichment 取值、拒非法组合。"""
    assert R.enrichment_for(R.ROUTE_STATE_EVENT, "structured_sweep") == R.ENRICH_ALERT_RULES
    assert R.enrichment_for(R.ROUTE_NO_STATE_EVENT, "structured_sweep") == R.ENRICH_METRIC_SWEEP
    assert R.enrichment_for(R.ROUTE_STATE_EVENT, "structured_log") == R.ENRICH_ALERT_RULES
    assert R.enrichment_for(R.ROUTE_NO_STATE_EVENT, "structured_log") == R.ENRICH_LOG_SUMMARY
    assert R.enrichment_for(R.ROUTE_STATE_EVENT, "no_state_multimodal_only") == R.ENRICH_NONE
    assert R.enrichment_for(R.ROUTE_NO_STATE_EVENT, "no_state_multimodal_only") == R.ENRICH_MULTIMODAL

    assert R.policy_needs_prom("structured_sweep") and not R.policy_needs_es("structured_sweep")
    assert R.policy_needs_es("structured_log") and not R.policy_needs_prom("structured_log")
    assert not R.policy_needs_alerts("no_state_multimodal_only") and R.policy_needs_prom("no_state_multimodal_only")

    doc = _doc([_cand("beta", own=[_gradual()]), _cand("alpha", own=[_from_zero()])])
    base = render_table(doc)["text"].splitlines()
    sweep_cells = {"beta": "none", "alpha": "jvm_mem_bytes 100->900 (9x; z40)"}
    log_cells = {"beta": "WARN: slow pool(1->9)", "alpha": "TimeoutException(0->12); from 0 pool exhausted(0->12)"}
    call_cells = {"beta": "[edge:beta->alpha] err 0->12; http=503(0->12)", "alpha": "[edge:beta->alpha] err 0->12; http=503(0->12)"}

    # 1. 单列 metric_sweep
    t_sw = R.render_routed_table(doc, R.ENRICH_METRIC_SWEEP, sweep_cells=sweep_cells)
    ls = t_sw["text"].splitlines()
    assert ls[1] == base[1][:-1] + f" | {R.SWEEP_HEAD})" and ls[3] == base[3] + " | none"
    assert ls[4] == base[4] + f" | {sweep_cells['alpha']}" and t_sw["rows_with_sweep"] == 1

    # 2. 单列 log_summary
    t_lg = R.render_routed_table(doc, R.ENRICH_LOG_SUMMARY, log_cells=log_cells)
    ll = t_lg["text"].splitlines()
    assert ll[1] == base[1][:-1] + f" | {R.LOG_SUMMARY_HEAD})" and ll[3] == base[3] + f" | {log_cells['beta']}"
    assert t_lg["rows_with_logs"] == 2

    # 3. 三模态合栏 multimodal（第 10~12 列：盲扫指标 | 高密度日志 | 调用边错误分组）
    t_mm = R.render_routed_table(doc, R.ENRICH_MULTIMODAL,
                                 sweep_cells=sweep_cells, log_cells=log_cells, call_cells=call_cells)
    lm = t_mm["text"].splitlines()
    assert lm[0] == base[0] and lm[-1] == base[-1]
    assert lm[1] == base[1][:-1] + f" | {R.SWEEP_HEAD} | {R.LOG_SUMMARY_HEAD} | call errors by kind)"
    assert lm[3] == f"{base[3]} | {sweep_cells['beta']} | {log_cells['beta']} | {call_cells['beta']}"
    assert lm[4] == f"{base[4]} | {sweep_cells['alpha']} | {log_cells['alpha']} | {call_cells['alpha']}"
    assert t_mm["text"].isascii()
    for w in ("NEW", "SURGE", "ZERO_DIP", "VICTIM_ONLY", "ANOMALY", "THRESHOLD"):
        assert w not in t_mm["text"], w

    # 4. 接入 build_rerank_table / rerank_llm / run_stage3_case（含 alpha 行序跟随与契约校验）
    branch_cells = {"enrichment": R.ENRICH_MULTIMODAL, "sweep_cells": sweep_cells,
                    "log_cells": log_cells, "call_cells": call_cells}
    alpha_mm = build_rerank_table(doc, "alpha", branch_cells=branch_cells)["text"].splitlines()
    assert alpha_mm[3].startswith("alpha | ") and alpha_mm[3].endswith(f"| {call_cells['alpha']}")
    assert alpha_mm[4].startswith("beta | ") and sweep_cells["beta"] in alpha_mm[4]

    seen: list[str] = []
    def llm(p):
        seen.append(p)
        return '{"ranking": ["alpha", "beta"]}', {"input_tokens": 800, "output_tokens": 20}
    info = R.classify_structure(doc)
    route_info = {**info, "policy": "no_state_multimodal_only", "enrichment": R.ENRICH_MULTIMODAL}
    d = run_stage3_case(doc, mode="llm", model="fake", llm_fn=llm, branch_cells=branch_cells, route_info=route_info)
    validate_ranking(d, doc["pool_services"])
    assert evidence_rules(5) in seen[0] and seen[0].endswith(reply_tail(5))
    assert R.SWEEP_HEAD in seen[0] and R.LOG_SUMMARY_HEAD in seen[0] and "jvm_mem_bytes" in seen[0]
    rec = _record(d)
    assert rec["route"] == R.ROUTE_NO_STATE_EVENT and rec["enrichment"] == R.ENRICH_MULTIMODAL
    assert (rec["sweep_rows_filled"], rec["log_rows_filled"], rec["call_rows_filled"]) == (1, 2, 2)

    # 5. 缺必需栏 / 与旧参数冲突 → fail-fast
    with pytest.raises(ValueError, match="sweep_cells"):
        R.render_routed_table(doc, R.ENRICH_MULTIMODAL, log_cells=log_cells, call_cells=call_cells)
    with pytest.raises(ValueError, match="同时"):
        build_rerank_table(doc, "pool", call_cells=call_cells, branch_cells=branch_cells)

    # 6. 新增图例指纹冻结（字面量硬锁：改一个字即触发单测失败）
    assert R.SWEEP_LEGEND_FINGERPRINT == "b538ece3d470"
    assert hashlib.sha256((R.SWEEP_HEAD + R.sweep_legend(60)).encode("utf-8")).hexdigest()[:12] == "b538ece3d470"
    assert R.LOG_SUMMARY_LEGEND_FINGERPRINT == "75fb67f0fc98"
    assert hashlib.sha256((R.LOG_SUMMARY_HEAD + R._LOG_SUMMARY_LEGEND).encode("utf-8")).hexdigest()[:12] == "75fb67f0fc98"
    assert R.MULTIMODAL_LEGEND_FINGERPRINT == "0cc357e746f2"
    assert hashlib.sha256(R.multimodal_legend(60).encode("utf-8")).hexdigest()[:12] == "0cc357e746f2"
    assert "smoothed 60s rate" in t_mm["text"]                         # 5 分钟对比窗推出的平滑跨度写进图例


def test_model_select_collects_all_four_families_and_the_old_routing_policy_is_retired(tmp_path, monkeypatch):
    """model_select（现行主方法，2026-12-11 采纳）：两路都把四个附加栏家族一次采齐，任一家族没采到即 fail-fast；
    旧主方法 structured_multimodal（代码定向）已移出策略表，按名取用直接报错（留档于归档目录）。"""
    from types import SimpleNamespace
    from delta_rca.stage3_rerank import content_table as C, log_summary as L, metric_sweep as M

    assert "structured_multimodal" not in R.ROUTE_POLICIES
    for route in R.ROUTES:
        with pytest.raises(ValueError, match="未知路由策略"):
            R.enrichment_for(route, "structured_multimodal")
    assert (R.enrichment_for(R.ROUTE_STATE_EVENT, "model_select") == R.ENRICH_MODEL_SELECT
            and R.enrichment_for(R.ROUTE_NO_STATE_EVENT, "model_select") == R.ENRICH_MODEL_SELECT)
    assert (R.policy_needs_alerts("model_select") and R.policy_needs_es("model_select")
            and R.policy_needs_prom("model_select"))                     # 四个家族全采：告警包 / ES / Prom 都要备好

    sid_dir = tmp_path / _doc([_cand("alpha")])["session_id"]
    sid_dir.mkdir()
    (sid_dir / f"{sid_dir.name}.alert-bundle.json").write_text(
        json.dumps({"alerts": [_alert("alpha", "RuleA")]}), encoding="utf-8")
    adp = SimpleNamespace(alerts=AlertSchema())
    monkeypatch.setattr(M, "sweep_service_metrics", lambda *_a, **_kw: {"cell": "raw_m 1->9 (9x; z20)"})
    monkeypatch.setattr(L, "log_summary_cells_for",
                        lambda _ctx, _doc, **_kw: {c["service"]: {"cell": "WARN: slow(1->5)"} for c in _doc["candidates"]})
    monkeypatch.setattr(C, "call_cells_for", lambda _ctx, _doc: {c["service"]: "err 0->2" for c in _doc["candidates"]})
    pctx = SimpleNamespace(prom=object(), b0="2026-11-10T16:12:00Z", t0="2026-11-10T16:16:00Z", t1="2026-11-10T16:20:00Z")

    for alpha_own in ([_zero_dip()], [_gradual()]):                     # 有状态事件案 / 无状态事件案：都是四家族齐备
        doc = _doc([_cand("alpha", own=alpha_own), _cand("beta", own=[_gradual()])])
        got = R.collect_branch_cells(R.ENRICH_MODEL_SELECT, doc, sessions_dir=tmp_path, adapter=adp,
                                     members=["alpha", "beta"], probe_ctx=pctx, excl_raw=set())
        assert got["enrichment"] == R.ENRICH_MODEL_SELECT
        assert set(got) == {"enrichment", "rule_cells", "sweep_cells", "log_cells", "call_cells"}
        assert got["rule_cells"] == {"alpha": "RuleA(x1)", "beta": "none"}
        assert got["call_cells"] == {"alpha": "err 0->2", "beta": "err 0->2"}

    real = R.collect_branch_cells

    def drop_call_cells(enrichment, stage2_doc, **kw):                   # 模拟三模态那半没采到调用边栏
        out = real(enrichment, stage2_doc, **kw)
        return {k: v for k, v in out.items() if k != "call_cells"} if enrichment == R.ENRICH_MULTIMODAL else out

    monkeypatch.setattr(R, "collect_branch_cells", drop_call_cells)
    doc = _doc([_cand("alpha", own=[_zero_dip()]), _cand("beta", own=[_gradual()])])
    with pytest.raises(ValueError, match="取数不全：缺"):
        R.collect_branch_cells(R.ENRICH_MODEL_SELECT, doc, sessions_dir=tmp_path, adapter=adp,
                               members=["alpha", "beta"], probe_ctx=pctx, excl_raw=set())


def test_collect_branch_cells_skips_es_prom_on_state_event_and_uses_every_severity_tier_on_multimodal(tmp_path, monkeypatch):
    """state_event 路（alert_rules）零 ES / Prom 查询；no_state_event 路（multimodal）三模态齐备且日志按全部严重度层取。"""
    from types import SimpleNamespace
    from delta_rca.stage3_rerank import content_table as C, log_summary as L, metric_sweep as M

    doc = _doc([_cand("alpha", own=[_zero_dip()]), _cand("beta", own=[_gradual()])])
    sdir = tmp_path / doc["session_id"]
    sdir.mkdir()
    (sdir / f"{doc['session_id']}.alert-bundle.json").write_text(
        json.dumps({"alerts": [_alert("alpha", "RuleA")]}), encoding="utf-8"
    )
    adp = SimpleNamespace(alerts=AlertSchema())
    # probe_ctx=None：若 state_event 路误触 ES/Prom 会直接抛 AttributeError
    b1 = R.collect_branch_cells(R.ENRICH_ALERT_RULES, doc, sessions_dir=tmp_path, adapter=adp,
                                members=["alpha", "beta"], probe_ctx=None)
    assert b1 == {"enrichment": R.ENRICH_ALERT_RULES, "rule_cells": {"alpha": "RuleA(x1)", "beta": "none"}}

    # multimodal 路：核对三模态均被调用且 log_summary 传的是全部严重度层（有上升条目的最高一层才会被展示）
    seen_fb = []
    monkeypatch.setattr(M, "sweep_service_metrics", lambda *_a, **_kw: {"cell": "raw_m 1->9 (9x; z20)"})
    def fake_logs(_ctx, _doc, **kw):
        seen_fb.append(kw.get("tiers"))
        return {c["service"]: {"cell": "WARN: slow(1->5)"} for c in _doc["candidates"]}
    monkeypatch.setattr(L, "log_summary_cells_for", fake_logs)
    monkeypatch.setattr(C, "call_cells_for", lambda _ctx, _doc: {c["service"]: "none" for c in _doc["candidates"]})
    pctx = SimpleNamespace(prom=object(), b0="2026-11-10T16:12:00Z", t0="2026-11-10T16:16:00Z", t1="2026-11-10T16:20:00Z")
    b2 = R.collect_branch_cells(R.ENRICH_MULTIMODAL, doc, adapter=adp, probe_ctx=pctx, excl_raw=set())
    assert seen_fb == [L.SEVERITY_TIERS] and b2["enrichment"] == R.ENRICH_MULTIMODAL
    assert set(b2) == {"enrichment", "sweep_cells", "log_cells", "call_cells"}


def test_sweep_dedup_defaults_to_catalog_and_row_is_opt_in(monkeypatch):
    """盲扫去重口径做成开关（批 delta-sweep-dedup-switch）：默认 catalog = 目录常驻信号全局排除（已归档的手写多模态两次实测
    所用口径，现行代码的默认路径须能复现它们）；row = 再放回本行第 6 列被截断的信号，须显式开启；未知取值 fail-fast。"""
    import inspect
    from types import SimpleNamespace
    from delta_rca.stage3_rerank import metric_sweep as M
    from delta_rca.stage3_rerank import run_stage3 as RS

    assert M.SWEEP_DEDUP_MODES == ("catalog", "row") and M.DEFAULT_SWEEP_DEDUP == "catalog"
    assert inspect.signature(R.collect_branch_cells).parameters["sweep_dedup"].default == "catalog"
    assert RS.DEFAULT_SWEEP_DEDUP == "catalog"                                  # 驱动与采集入口同一默认

    doc = _doc([_cand("alpha", own=[_from_zero()]), _cand("beta", own=[_gradual()])])
    captured: dict[str, set] = {}

    def fake_sweep(_prom, service, _adp, *, exclude_names, **_kw):
        captured[service] = set(exclude_names)
        return {"cell": "raw_m 1->9 (9x; z20)"}
    monkeypatch.setattr(M, "sweep_service_metrics", fake_sweep)
    monkeypatch.setattr(M, "covered_in_table_raw_metrics", lambda _adp: {"global_a", "global_b"})
    monkeypatch.setattr(M, "covered_raw_metrics_for_candidate",
                        lambda _adp, c: {"global_a"} if c["service"] == "alpha" else {"global_a", "global_b"})
    pctx = SimpleNamespace(prom=object(), b0="2026-11-10T16:12:00Z", t0="2026-11-10T16:16:00Z", t1="2026-11-10T16:20:00Z")

    R.collect_branch_cells(R.ENRICH_METRIC_SWEEP, doc, adapter=object(), probe_ctx=pctx)
    assert captured == {"alpha": {"global_a", "global_b"}, "beta": {"global_a", "global_b"}}   # 默认：全局排除
    captured.clear()
    R.collect_branch_cells(R.ENRICH_METRIC_SWEEP, doc, adapter=object(), probe_ctx=pctx,
                           excl_raw={"given"}, sweep_dedup="catalog")
    assert all(v == {"given"} for v in captured.values())                         # 调用方给了排除集就原样用
    captured.clear()
    R.collect_branch_cells(R.ENRICH_METRIC_SWEEP, doc, adapter=object(), probe_ctx=pctx, sweep_dedup="row")
    assert captured == {"alpha": {"global_a"}, "beta": {"global_a", "global_b"}}  # row：按行放回被截断的信号
    with pytest.raises(ValueError, match="去重口径"):
        R.collect_branch_cells(R.ENRICH_METRIC_SWEEP, doc, adapter=object(), probe_ctx=pctx, sweep_dedup="bogus")


def test_repro_check_compare_case_reports_column_and_prompt_mismatches():
    """复现核对（eval/repro_check.py）的逐案比对：各栏逐字节相同与否、整案是否全同、提示词长度是否相同；缺列不算相同。"""
    from delta_rca.eval.repro_check import compare_case

    stored = {"prompt_chars": 1000, "branch_cells": {"enrichment": "multimodal", "sweep_cells": {"a": "x"},
                                                     "log_cells": {"a": "y"}, "call_cells": {"a": "z"}}}
    same = {"enrichment": "multimodal", "sweep_cells": {"a": "x"}, "log_cells": {"a": "y"}, "call_cells": {"a": "z"}}
    ok = compare_case(stored, same, 1000)
    assert ok["columns"] == {"sweep_cells": True, "log_cells": True, "call_cells": True}
    assert ok["columns_all_same"] is True and ok["prompt_same"] is True
    diff = compare_case(stored, {**same, "sweep_cells": {"a": "other"}}, 1001)
    assert diff["columns"]["sweep_cells"] is False and diff["columns"]["log_cells"] is True
    assert diff["columns_all_same"] is False and diff["prompt_same"] is False
    assert compare_case(stored, None, 1000)["columns_all_same"] is False
    assert compare_case(stored, {k: v for k, v in same.items() if k != "log_cells"}, 1000)["columns_all_same"] is False


def test_routing_module_is_gt_blind_and_zero_float():
    src = (ROOT / "delta_rca/stage3_rerank/routing.py").read_text(encoding="utf-8")
    assert "inspected_cases" not in src and "ground-truth" not in src and "gt_target" not in src
    floats = [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
              if t.type == tokenize.NUMBER and ("." in t.string or "e" in t.string.lower())]
    assert not floats, f"routing.py 不允许浮点字面量：{floats}"
