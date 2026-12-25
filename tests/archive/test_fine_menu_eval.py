"""两步主线评价器单元测试（delta_rca/archive/fine_menu_eval.py；纯合成数据，零 LLM/GT 文件）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.archive.fine_menu_eval import shortlist_recall     # noqa: E402


def _doc(sid, shortlist, pool):
    return {"session_id": sid, "shortlist": shortlist, "pool_services": pool}


def test_shortlist_recall_counts_against_the_pool():
    docs = [
        _doc("s1", ["a", "b"], ["a", "b", "c"]),      # 真因 a 在池也在名单
        _doc("s2", ["x", "y"], ["b", "x", "y"]),      # 真因 b 在池但被粗选漏掉
        _doc("s3", ["a"], ["a", "z"]),                # 真因 c 不在池（无从谈起）
    ]
    gt = {"s1": "a", "s2": "b", "s3": "c"}
    assert shortlist_recall(docs, gt) == {"n": 3, "in_pool": 2, "in_shortlist": 1, "recall_given_pool": 0.5}


def test_shortlist_recall_handles_empty_pool():
    assert shortlist_recall([_doc("s1", [], [])], {"s1": "a"})["recall_given_pool"] is None
