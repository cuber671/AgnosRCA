"""菜单点名补查评价器的单元测试（delta_rca/eval/menu_eval.py；纯合成数据，零 LLM/GT 文件）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.eval.menu_eval import compare_runs, request_stats      # noqa: E402

GT = {"s1": "a", "s2": "b", "s3": "c", "s4": "a"}


def _rec(sid, ranking, status="OK"):
    return {"session_id": sid, "status": status, "ranking": ranking}


def test_compare_runs_pairs_each_case_and_counts_net_gain():
    base = [_rec("s1", ["a"]), _rec("s2", ["x"]), _rec("s3", ["c"]), _rec("s4", ["a"])]
    menu = [_rec("s1", ["a"]), _rec("s2", ["b"]), _rec("s3", ["x"]), _rec("s4", ["x"], "S3_PARSE_FAILED"), _rec("s5", ["a"])]
    assert compare_runs(menu, base, GT) == {
        "n": 4, "kept": ["s1"], "gained": ["s2"], "lost": ["s3", "s4"], "neither": [], "net": -1}   # 失败案 = 没排第 1


def test_request_stats_splits_cases_by_whether_the_true_cause_was_requested():
    def doc(sid, reqs, ranking, rejected=()):
        return {"session_id": sid, "status": "OK", "ranking": ranking,
                "requests": [{"service": s} for s in reqs], "rejected_requests": [{"reason": r} for r in rejected]}
    docs = [doc("s1", ["a", "x"], ["a"]), doc("s2", ["x"], ["b"], ["cap"]), doc("s3", [], ["c"]),
            doc("s4", ["x", "y", "z", "w"], ["x"])]
    rs = request_stats(docs, GT, max_requests=4)
    assert rs["n"] == 4 and rs["cases_with_requests"] == 3
    assert rs["per_case"] == {0: 1, 1: 1, 2: 1, 4: 1} and rs["at_cap"] == 1 and rs["dropped"] == {"cap": 1}
    assert rs["groups"] == {"hit_tc": {"n": 1, "top1": 1}, "miss_tc": {"n": 2, "top1": 1}, "none": {"n": 1, "top1": 1}}
