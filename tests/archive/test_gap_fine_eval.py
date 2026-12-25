"""先出榜后补缺口精排评价（archive/gap_fine_eval.py）单元测试（delta_rca；离线；零 LLM；合成产物）。

锁语义：
- 初榜 / 终榜各量一遍精排口径；三段分解只数、不判：终榜 vs 初榜的守住 / 挽回 / 误杀 / 进出前三，补查后换位的案数；
- 台账分栏两栏不交；挽回 / 误杀的案里读过的数得出来；
- 过程账本不读 GT：缺口、补查、取数状态与内容、丢弃、第 2 步、对位，以及「事实全取不到却写 settled=yes」的案；
- 工具账本读 GT：用到各工具的案里真因的位次、补查点没点到真因；
- 按故障族拆取自 data/ground-truth 的目录名；不是 gap_fine 产物的目录直接报错。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.archive import gap_fine_eval as G                                               # noqa: E402
from delta_rca.archive.gap_fine_eval import (                                                  # noqa: E402
    by_family, decompose, initial_recs, process_ledger, tool_outcomes,
)
from delta_rca.archive import gap_fine                                                # noqa: E402
from delta_rca.stage3_rerank.rerank import S3_OK                                               # noqa: E402

SL = ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"]

def _fact(tool, status="ok", **meta):
    args = {"src": "svc-a", "dst": "svc-b"} if tool == "edge" else {"service": "svc-b"}
    return {"tool": tool, "args": args, "gap": 0, "status": status, "text": "t", "meta": meta}


def _doc(sid, initial, final, *, gaps=None, reqs=None, facts=None, checks=None, supplemented=True, status=S3_OK):
    d = {"session_id": sid, "status": status, "shortlist": SL, "initial_ranking": initial, "ranking": final,
         "gaps": gaps or [], "requests": reqs or [], "rejected_requests": [], "facts": facts or [], "checks": checks or [],
         "supplemented": supplemented, "step2_status": "OK" if supplemented else "NOT_NEEDED"}
    return d


def _rec(d):
    return {"session_id": d["session_id"], "status": d["status"], "shortlist": d["shortlist"], "ranking": d["ranking"],
            "initial_ranking": d["initial_ranking"], "supplemented": d["supplemented"], "usage": {}}


def test_initial_recs_and_decompose_count_rescued_killed_and_changed_orders():
    gt = {"session-000001": "svc-a", "session-000002": "svc-b", "session-000003": "svc-c", "session-000004": "svc-z",
          "session-000005": "svc-a", "session-000006": "svc-a"}
    docs = [
        _doc("session-000001", ["svc-b", "svc-a", "svc-c", "svc-d", "svc-e"], ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"]),  # 挽回
        _doc("session-000002", ["svc-b", "svc-a", "svc-c", "svc-d", "svc-e"], ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"]),  # 误杀
        _doc("session-000003", ["svc-c", "svc-a", "svc-b", "svc-d", "svc-e"], ["svc-c", "svc-a", "svc-b", "svc-d", "svc-e"]),  # 守住
        _doc("session-000004", ["svc-b", "svc-a", "svc-c", "svc-d", "svc-e"], ["svc-b", "svc-a", "svc-c", "svc-d", "svc-e"]),  # 真因不在名单
        _doc("session-000005", ["svc-e", "svc-b", "svc-c", "svc-d", "svc-a"], ["svc-e", "svc-b", "svc-a", "svc-d", "svc-c"], supplemented=False),  # 没补查
        _doc("session-000006", ["svc-b", "svc-c", "svc-a", "svc-d", "svc-e"], ["svc-b", "svc-a", "svc-c", "svc-d", "svc-e"]),  # 都没排第 1，进前三
    ]
    recs = [_rec(d) for d in docs]
    assert [r["ranking"] for r in initial_recs(recs)] == [d["initial_ranking"] for d in docs]
    assert recs[0]["ranking"] == docs[0]["ranking"]                            # 原记录不动
    dec = decompose(recs, gt, k=5)
    assert dec["n"] == 5 and dec["initial_top1"] == 2 and dec["final_top1"] == 2
    assert (dec["kept_top1"], dec["rescued"], dec["killed"], dec["neither_top1"]) == (1, 1, 1, 2)
    assert dec["net_top1"] == 0 and dec["into_top3"] == 1 and dec["out_of_top3"] == 0
    assert dec["ids"]["rescued"] == ["session-000001"] and dec["ids"]["killed"] == ["session-000002"]
    assert dec["supplemented"] == 5 and dec["supplemented_changed"] == 3 and dec["unsupplemented_changed"] == 1
    assert sorted(dec["ids"]["changed"]) == ["session-000001", "session-000002", "session-000005", "session-000006"]
    assert G.count_inspected(dec["ids"]["killed"]) == (1, 1)                   # session-000002 在台账里
    sides = G.by_split(recs, gt, k=5)
    assert sides["inspected"]["n"] + sides["never_inspected"]["n"] == 6


def test_process_ledger_needs_no_gt_and_flags_settled_without_facts():
    gap = [{"between": ["svc-b", "svc-a"], "undecided": "d", "settling": "s"}]
    reqs = [{"tool": "logs", "args": {"service": "svc-b"}, "gap": 0},
            {"tool": "edge", "args": {"src": "svc-a", "dst": "svc-b"}, "gap": 0}]
    docs = [
        _doc("session-000001", SL, SL, gaps=gap, reqs=reqs, checks=[{"gap": 0, "settled": "yes", "reading": "r"}],
             facts=[_fact("logs", changed_templates=2), _fact("edge", spans=[10, 12])]),
        _doc("session-000002", SL, SL, gaps=gap, reqs=reqs[:1], checks=[{"gap": 0, "settled": "yes", "reading": "r"}],
             facts=[_fact("logs", "unavailable")]),                                   # 事实取不到却说定了
        _doc("session-000003", SL, SL, gaps=gap, reqs=reqs[:1], checks=[{"gap": 0, "settled": "no", "reading": ""}],
             facts=[_fact("logs", changed_templates=0)]),
        _doc("session-000004", SL, SL, gaps=gap, reqs=reqs[1:], checks=[], supplemented=True),  # 第 2 步失败沿用初榜
        _doc("session-000005", SL, SL, supplemented=False),                          # 没有缺口：不做第 2 步
        _doc("session-000006", SL, SL, status="S3_CALL_FAILED", supplemented=False),
    ]
    docs[3]["step2_status"] = "S3_PARSE_FAILED"
    docs[3]["facts"] = [_fact("edge", "unavailable", spans=[0, 0])]
    docs[3]["rejected_requests"] = [{"kind": "gap", "item": {}, "reason": "between"},
                                    {"kind": "request", "item": {}, "reason": "cap"}]
    led = process_ledger(docs)
    assert led["n_ok"] == 5 and led["with_gap"] == 4 and led["with_request"] == 4
    assert led["gaps_per_case"] == {0: 1, 1: 4} and led["gap_with_own_top1"] == 4
    assert led["tools"] == {"logs": 3, "edge": 2}
    assert led["fact_status"] == {"ok": 3, "unavailable": 2}
    assert led["fact_content"] == {"logs_with_changed_templates": 1, "logs_nothing_changed": 1, "edge_with_spans": 1,
                                   "unavailable": 2}
    assert led["rejected"] == {"gap:between": 1, "request:cap": 1}
    assert led["step2_status"] == {"OK": 3, "S3_PARSE_FAILED": 1, "NOT_NEEDED": 1}
    assert led["settled"] == {"yes": 2, "no": 1} and led["settled_without_facts"] == ["session-000002"]
    assert led["n_settled_without_facts"] == 1


def test_tool_outcomes_and_by_family_read_gt_only_on_the_evaluation_side(monkeypatch, tmp_path):
    for name in ("session-000001__clock_skew", "session-000002__http_response_delay", "session-000003__clock_skew"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(G, "GT_DIR", tmp_path)
    reqs = [{"tool": "logs", "args": {"service": "svc-a"}, "gap": 0}]
    gap = [{"between": ["svc-a", "svc-b"], "undecided": "", "settling": ""}]
    docs = [
        _doc("session-000001", ["svc-b", "svc-a", "svc-c", "svc-d", "svc-e"], ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"],
             gaps=gap, reqs=reqs, facts=[_fact("logs")], checks=[{"gap": 0, "settled": "yes", "reading": ""}]),
        _doc("session-000002", ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"], ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"],
             gaps=gap, reqs=reqs, facts=[_fact("logs")], checks=[{"gap": 0, "settled": "no", "reading": ""}]),
    ]
    for d in docs:
        d["facts"][0]["args"] = {"service": "svc-a"}
    gt = {"session-000001": "svc-a", "session-000002": "svc-a", "session-000003": "svc-b"}
    out = tool_outcomes(docs, gt, k=5)
    assert out["per_tool"]["logs"] == {"cases": 2, "order_changed": 1, "n": 2, "initial_top1": 1, "final_top1": 2}
    assert out["requests"] == {"requested_tc": 2, "did_not_request_tc": 0, "tc_requested_initial_top1": 1,
                               "tc_requested_final_top1": 2, "tc_not_requested_initial_top1": 0, "tc_not_requested_final_top1": 0}
    fam = by_family([_rec(d) for d in docs], gt, k=5)
    assert fam == {"clock_skew": {"final@1": 1, "initial@1": 0, "n": 1}, "http_response_delay": {"final@1": 1, "initial@1": 1, "n": 1}}
    # 运行时模块不读 GT、不读故障族目录
    src = Path(gap_fine.__file__).read_text(encoding="utf-8")
    assert "ground-truth" not in src and "gt_target" not in src


def test_gap_fine_eval_main_refuses_other_modes(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"mode": "fine"}), encoding="utf-8")
    with pytest.raises(ValueError, match="不是先出榜后补缺口"):
        G.main(["--run", str(tmp_path)])
