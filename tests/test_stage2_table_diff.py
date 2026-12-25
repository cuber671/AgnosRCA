"""第二层表面对比工具的单元测试（delta_rca/eval/stage2_table_diff.py；纯合成数据，零 Prom/ES/LLM）。

锁语义：
- 可见 / 被截：own_deltas 里的事实，名字出现在该候选 own 列文本里的算可见，否则算被字符预算截掉；
- 触 0 与从零出现各按事实条数计（不管是否可见）；
- 池对比：池召回（真因在池里）与池组成有变化的案。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.eval.stage2_table_diff import pool_diff, row_facts, table_stats       # noqa: E402
from delta_rca.stage2_distill import table as T                                     # noqa: E402
from delta_rca.stage2_distill.run_stage2 import run_stage2_case                      # noqa: E402

MEMBERS = ["api-gateway", "auth-service", "mysql"]
ROLES = {"api-gateway": "business", "auth-service": "business", "mysql": "platform"}
FLAGS = {m: True for m in MEMBERS}


def _s1_doc():
    pool = [{"service": "api-gateway", "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
             "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 3, "topo_tag": "victim-like"}]
    return {"session_id": "session-999999", "model": "fake", "k": 1, "pool": pool, "prior_order": ["api-gateway"],
            "gates": {"agree_top1": False, "n_paths_top1": 1}, "topo": {"tags": {s: "isolated" for s in MEMBERS}}}


def _telemetry(*, cpu_ratio=True, threads=True):
    tel = {"window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
           "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
           "metrics": {}, "edge_metrics": {}, "logs": {}, "client_edges": {}, "dep_traces": {}, "errors": []}
    svc = {"up_status": [{"base": [1, 1, 1, 1], "fault": [1, 1, 1, 1, 0]}],                  # 触 0
           "cpu_throttling": [{"base": [0, 0, 0, 0], "fault": [0, 0.001, 0.001, 0]}]}        # 从零出现
    if cpu_ratio:
        svc["cpu_ratio"] = [{"base": [0.1, 0.1, 0.1], "fault": [0.9, 0.9, 0.9]}]             # 可比变化
    tel["metrics"]["api-gateway"] = svc
    if threads:
        tel["metrics"]["mysql"] = {"mysql_threads_running": [{"base": [10, 10, 10], "fault": [100, 100, 100]}]}
    return tel


def _doc(**kw):
    return run_stage2_case(_s1_doc(), _telemetry(**kw), members=MEMBERS, roles=ROLES, candidate_flags=FLAGS)


def _api(doc):
    return {c["service"]: c for c in doc["candidates"]}["api-gateway"]


def test_row_facts_split_visible_from_budget_cut(monkeypatch):
    api = _api(_doc())
    assert row_facts(api) == {"visible": {"up_status", "cpu_throttling", "cpu_ratio"}, "hidden": set(),
                              "from0": 1, "reached0": 1, "truncated": 0}
    monkeypatch.setattr(T, "OWN_CHARS", 20)                       # 可比信号装不下：cpu_ratio 被截，触 0 与从零出现照旧
    assert row_facts(api) == {"visible": {"up_status", "cpu_throttling"}, "hidden": {"cpu_ratio"},
                              "from0": 1, "reached0": 1, "truncated": 1}


def test_table_stats_and_pool_diff():
    old, new = _doc(cpu_ratio=False), _doc()
    st_old, st_new = table_stats([old]), table_stats([new])
    assert st_old["n"] == 1 and st_old["reached0"] == 1 and st_old["from0_mean"] == 1 and st_old["truncated_mean"] == 0
    assert st_new["visible"]["cpu_ratio"] == 1 and "cpu_ratio" not in st_old["visible"]
    assert st_new["tok_mean"] > 0 and st_new["visible"]["up_status"] == 1
    o = {"session_id": "s1", "pool_services": ["a", "b"]}
    n = {"session_id": "s1", "pool_services": ["a", "c"]}
    assert pool_diff([o], [n], {"s1": "b"}) == {
        "n": 1, "recall_old": 1, "recall_new": 0, "lost": ["s1"], "gained": [],
        "changed": [{"session_id": "s1", "added": ["c"], "dropped": ["b"]}]}
    assert pool_diff([o], [n], {"s1": "c"})["gained"] == ["s1"]
    assert pool_diff([o], [o], {"s1": "a"})["changed"] == []
    with pytest.raises(ValueError, match="案号不一致"):
        pool_diff([o], [], {"s1": "a"})                           # 两边案号对不上：报错，不静默比子集
