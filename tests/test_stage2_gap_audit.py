"""第二层机制缺口审计脚本单元测试（delta_rca/eval；全离线，零 LLM / ES / Prom；GT 用合成字典）。"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.eval.stage2_gap_audit import (                                   # noqa: E402
    audit, edge_visible, indirect, left_range, missing_reason, relation, row_facts, series_noise,
)


def _metric(name, base, fault):
    """一条与缓存序列对得上的自身变化（base / fault = 两窗均值；幅度按第二层尺子现算）→ (记录, 该服务的缓存序列)。"""
    bm, fm = statistics.mean(base), statistics.mean(fault)
    chg = (fm - bm) / max(abs(bm), statistics.stdev(base))
    rec = {"signal": name, "modality": "metric", "status": "CHANGED", "base": round(bm, 4), "fault": round(fm, 4),
           "change": round(chg, 4), "magnitude": round(abs(chg), 4)}
    return rec, {name: [{"base": list(base), "fault": list(fault)}]}


def _edge(caller, callee, base=0, fault=5):
    """报错调用边（第二层 count_delta 的键；0→5 = 从零出现）。"""
    return {"caller": caller, "callee": callee, "kind": "error", "base": base, "fault": fault,
            "ratio": None, "delta": fault - base, "z": round((fault - base) / (base + 1) ** 0.5, 2),
            "magnitude": None if base == 0 else round(abs(fault - base) / max(base, (base + 1) ** 0.5), 4),
            "from_zero": base == 0, "status": "CHANGED"}


def _cand(svc, own=(), in_edges=(), out_edges=(), a=None, b=None):
    return {"service": svc, "role": "business", "stage2_added": False, "added_reason": None,
            "stage1": {"rank": {"A": a, "B": b, "C": None}, "bearing": False, "first_onset": None, "alert_count": 0},
            "own_deltas": list(own), "edges_in_new": list(in_edges), "edges_out_new": list(out_edges)}


def _doc(cands):
    """第二层产物里审计用到的键；active_edges = 各候选入向 / 出向变化调用边的并集（与真实产物同构）。"""
    edges = {}
    for c in cands:
        for e in [*c["edges_in_new"], *c["edges_out_new"]]:
            edges.setdefault((e["caller"], e["callee"], e["kind"]), e)
    return {"pool_services": [c["service"] for c in cands], "candidates": cands,
            "active_edges": list(edges.values()), "edge_magnitudes": {}}


def test_left_range_judges_fault_mean_against_values_seen_in_baseline():
    base = [10.0, 10.2] * 10                                   # 基线见过的取值范围 [10, 10.2]
    assert left_range(base, [10.4] * 10) is True               # 故障窗均值落到范围之外
    assert left_range(base, [10.0, 10.2] * 5) is False         # 还在范围之内
    assert left_range([1.0], [2.0, 2.0]) is None               # 基线点数不足：说不清
    assert left_range(base, [None, None]) is None              # 故障窗没有有限值：说不清


def test_row_facts_grades_what_a_row_really_has():
    hard, m_hard = _metric("cpu", [10.0, 10.2] * 10, [10.4] * 10)      # 离开基线范围（幅度很小）
    drift, m_drift = _metric("cpu", [0.0, 2.0] * 10, [1.4] * 10)       # 幅度更大，但没出过基线见过的取值
    row = lambda svc, own: {"service": svc, "own_deltas": list(own)}   # noqa: E731
    a = row_facts(row("svc-a", [hard]), {"svc-a": m_hard})
    assert a["cls"] == "left" and a["n_left"] == 1 and a["max_fin"] == hard["magnitude"]
    b = row_facts(row("svc-b", [drift]), {"svc-b": m_drift})
    assert b["cls"] == "soft" and b["n_within"] == 1 and b["max_fin"] > a["max_fin"]
    # 触 0 → 从零出现 → 离开范围 → 只有非指标的可比变化 → 缓存对不上的 → 什么都没有
    zd = {"signal": "up", "modality": "metric", "status": "ZERO_DIP", "magnitude": 1.0}
    fz = {"signal": "error_logs", "modality": "log", "status": "CHANGED", "from_zero": True, "magnitude": None}
    other = {"signal": "dep_trace_p95", "modality": "trace", "status": "CHANGED", "magnitude": 0.5}
    assert row_facts(row("svc-c", [hard, zd, fz]), {"svc-c": m_hard})["cls"] == "zd"
    assert row_facts(row("svc-c", [drift, fz]), {})["cls"] == "from0"
    assert row_facts(row("svc-d", [other]), {})["cls"] == "other"
    assert row_facts(row("svc-e", [hard]), {})["cls"] == "unknown"
    assert row_facts(row("svc-f", []), {})["cls"] == "none"


def test_relation_indirect_and_visibility():
    e = _edge
    edges = [e("svc-x", "svc-tc")]
    assert relation(edges, "svc-x", "svc-tc") == "ab" and relation(edges, "svc-tc", "svc-x") == "ba"
    assert relation(edges, "svc-x", "svc-y") == "none"
    assert relation(edges + [e("svc-tc", "svc-x")], "svc-x", "svc-tc") == "both"
    assert relation([e("svc-x", "svc-tc", 9, 4)], "svc-x", "svc-tc") == "none"          # 报错边只看升高
    lat = [{"caller": "svc-x", "callee": "svc-tc", "kind": "latency_p95", "base": 1.0, "fault": 0.5, "magnitude": 0.5}]
    assert relation(lat, "svc-x", "svc-tc") == "ab"                                       # 延迟边降下来也算相连
    assert indirect([e("svc-x", "svc-m"), e("svc-m", "svc-tc")], "svc-x", "svc-tc") == "two_hop"
    assert indirect([e("svc-x", "svc-m"), e("svc-tc", "svc-m")], "svc-x", "svc-tc") == "shared_callee"
    assert indirect([e("svc-m", "svc-x"), e("svc-m", "svc-tc")], "svc-x", "svc-tc") == "shared_caller"
    assert indirect([], "svc-x", "svc-tc") == "unrelated"
    doc = _doc([_cand("svc-tc", in_edges=edges), _cand("svc-x", out_edges=edges)])
    assert edge_visible(doc, "svc-x", "svc-tc") is True           # 真因行的 calls in 里写着 svc-x->
    assert edge_visible(doc, "svc-tc", "svc-x") is False          # 没有这条边
    crowded = [e(f"svc-caller-{i:02d}-with-a-long-name", "svc-tc") for i in range(12)] + edges   # svc-x 这条排在最后
    callers = [_cand(f"svc-caller-{i:02d}-with-a-long-name") for i in range(12)]                      # 都在候选池里，名字不匿名
    doc2 = _doc([_cand("svc-tc", in_edges=crowded), _cand("svc-x"), *callers])
    assert edge_visible(doc2, "svc-x", "svc-tc") is False         # 被调用边字符预算从尾部截掉了


def test_audit_sorts_errors_by_what_the_table_has(monkeypatch):
    import delta_rca.eval.stage2_gap_audit as m
    monkeypatch.setattr(m, "inspected_as_of", lambda *a, **k: frozenset({"session-000002"}))
    gt_rec, gt_m = _metric("cpu", [10.0, 10.2] * 10, [10.4] * 10)             # 真因：离开基线范围，幅度小
    drift_rec, drift_m = _metric("cpu", [0.0, 2.0] * 10, [1.4] * 10)          # 干扰行：幅度更大，没出过基线范围
    edges = [_edge("svc-x", "svc-tc")]
    tc = _cand("svc-tc", own=[gt_rec], in_edges=edges, a=2)
    x = _cand("svc-x", own=[drift_rec], out_edges=edges, a=1)
    zd = _cand("svc-zd", own=[{"signal": "up", "modality": "metric", "status": "ZERO_DIP", "magnitude": 1.0}])
    y = _cand("svc-y", own=[{"signal": "error_logs", "modality": "log", "status": "CHANGED", "from_zero": True,
                             "magnitude": None}])

    def case(sid, cands, ranking, metrics):
        return {"session_id": sid, "stage2": _doc(cands), "metrics": metrics, "ranking": ranking}

    soft_tc = _cand("svc-tc", own=[drift_rec], a=1)
    x2 = _cand("svc-x2", own=[gt_rec], a=3)
    cases = [
        case("session-000001", [tc, x], ["svc-x", "svc-tc", "svc-zd"], {"svc-tc": gt_m, "svc-x": drift_m}),  # 排错：方向证据在表里
        case("session-000002", [zd, y], ["svc-zd", "svc-y", "svc-x"], {}),                                   # 排对（读过的案）
        case("session-000003", [x], ["svc-x"], {"svc-x": drift_m}),                                          # 真因不在表里
        case("session-000004", [x2, soft_tc], ["svc-x2", "svc-tc"], {"svc-tc": drift_m, "svc-x2": gt_m}),     # 真因行没有硬事实
    ]
    gt = {"session-000001": "svc-tc", "session-000002": "svc-zd", "session-000003": "svc-tc", "session-000004": "svc-tc"}
    res = audit(cases, gt)
    err, right = res["error"]["没读过"], res["right"]["读过"]
    assert (err["gap:D_direction_visible"], err["gap:B_no_hard_fact"], err["gap:A_not_in_table"]) == (1, 1, 1)
    assert (err["gt_cls:left"], err["gt_cls:soft"], err["other_cls:soft"], err["other_cls:left"]) == (1, 1, 1, 1)
    assert (err["rel:ab"], err["visible:yes"], err["mag:other_bigger"], err["mag:gt_bigger"]) == (1, 1, 1, 1)
    assert (err["gt_mag_rank:2"], err["gt_mag_rank:1"], err["largest_selected:yes"], err["largest_selected:no"]) == (1, 1, 1, 1)
    assert err["s1:other_better"] == 1 and err["s1:gt_better"] == 1 and err["top5:in"] == 2
    assert (right["gt_cls:zd"], right["other_cls:from0"], right["rel:none"], right["indirect:unrelated"]) == (1, 1, 1, 1)
    assert (right["mag:equal"], right["gap:C_direction_missing"], right["largest_selected:n/a"]) == (1, 1, 1)  # 两行都没有可比幅度
    assert (res["rows"]["left"], res["rows"]["soft"], res["rows"]["zd"], res["rows"]["from0"]) == (2, 3, 1, 1)
    assert res["rows_src"]["stage1"]["left"] == 2 and res["unmatched"]["comparable_metric"] == 5
    assert (res["pos"]["error"]["没读过"]["gt_row:1"], res["pos"]["error"]["没读过"]["gt_row:2"]) == (1, 1)
    assert (res["pos"]["error"]["没读过"]["other_row:2"], res["pos"]["error"]["没读过"]["other_row:1"]) == (1, 1)
    assert res["pos"]["error"]["读过"] == {} and sum(res["error"]["读过"].values()) == 0


def test_missing_reason_reuses_stage2_code_without_touching_outputs():
    from delta_rca.adapter import load_adapter

    adp = load_adapter(None)
    members, roles, flags, _ = adp.load_inventory()
    s1 = {"session_id": "session-900001", "gates": {}, "prior_order": [],
          "pool": [{"service": members[0], "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": 1.0,
                    "bearing": False, "first_onset": None, "alert_count": 0, "topo_tag": "isolated"}]}
    tel = {"window": {"start": "2026-11-10T16:27:35Z", "end": "2026-11-10T16:31:24Z"},
           "baseline_window": {"start": "2026-11-10T16:23:46Z", "end": "2026-11-10T16:27:35Z"}, "errors": []}
    kw = dict(members=members, roles=roles, cand_flags=flags, k_max=11, adapter=adp)
    non_cand = next(mname for mname in members if not flags[mname])
    other, third = [mname for mname in members if mname != members[0] and flags[mname]][:2]
    assert missing_reason(s1, tel, non_cand, **kw) == "not_candidate"
    assert missing_reason(s1, tel, other, **kw) == "no_fact"
    sig = next(n for n, spec in adp.spec_by_name.items() if not spec.on_demand)
    moved = {**tel, "metrics": {other: {sig: [{"base": [1.0] * 4, "fault": [1.5] * 4}]},                        # 渐变型
                                third: {sig: [{"base": [0.0] * 4, "fault": [1.0] * 4}]}}}                      # 事件型：排在前面
    assert missing_reason(s1, moved, other, **{**kw, "k_max": 2}) == "below_cut"     # 有资格，但排不进只有 1 个名额的预算


def test_series_noise_measures_change_against_own_background():
    """变化 ÷ 基线标准差（显著性）与「出没出基线见过的取值范围」是两件独立的事；基线完全平稳时说不出几倍波动。"""
    base = [10.0, 10.2] * 10
    nz = series_noise(base, [10.4] * 10)
    assert nz["left"] is True and nz["level"] == 10.1
    assert abs(nz["std"] - 0.1026) < 1e-3 and abs(nz["z_std"] - 2.924) < 1e-2
    inside = series_noise(base, [10.1] * 10)
    assert inside["left"] is False and inside["z_std"] == 0.0
    flat = series_noise([5.0] * 10, [5.0, 9.0])
    assert flat["z_std"] is None and flat["cv"] == 0.0            # 基线完全平稳：背景为 0，说不出「几倍波动」
    assert series_noise([1.0], [2.0, 2.0]) is None                # 基线点数不足
    assert series_noise(base, [None, None]) is None               # 故障窗没有有限值
