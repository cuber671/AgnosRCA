"""已读案台账（eval/inspected_cases.py）单元测试（delta_rca；离线；不读模型、不读 ES / Prom）。

锁语义：
- 台账里的每个案号都是数据集里真实存在的案，首次逐案读的日期是 ISO 格式、不晚于台账的更新日；
- 切分按日期：as_of 之前读过的算「读过」，其余算「没读过」，两边不交、并集 = 输入；
- 台账覆盖已知逐案读过的那几批（因果假设精排设计所依据的 16 个误杀案必须全在里面）；
- by_split 只数不判：两栏各给案数、真因进名单数、AC@1 / AC@3；
- 运行时代码不得导入台账（台账带案号，只在评价侧读）。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.eval.inspected_cases import (                                 # noqa: E402
    LAST_UPDATED, SET_LEVEL_AUDITS, by_split, inspected_as_of, pair_by_split, split_as_of,
)

HYPO_DESIGN_16 = (
    "session-000002", "session-000022", "session-000050", "session-000055", "session-000113", "session-000130",
    "session-000015", "session-000016", "session-000037", "session-000039", "session-000058", "session-000100",
    "session-000119", "session-000026", "session-000042", "session-000052",
)


def test_ledger_ids_are_real_cases_with_iso_dates():
    real = {p.name for p in (ROOT / "data/sessions").glob("session-*")}
    ledger = inspected_as_of(LAST_UPDATED)
    assert ledger and ledger <= real
    assert all(re.fullmatch(r"session-\d{6}", s) for s in ledger)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", LAST_UPDATED)
    assert set(SET_LEVEL_AUDITS)                      # 集合级分析有披露（非空）


def test_split_as_of_is_disjoint_complete_and_dated():
    real = sorted(p.name for p in (ROOT / "data/sessions").glob("session-*"))
    dev, hold = split_as_of(real, LAST_UPDATED)
    assert not set(dev) & set(hold) and sorted(dev + hold) == real
    assert set(dev) == set(inspected_as_of(LAST_UPDATED))
    assert hold, "没读过的案不能为空，否则通用性无从检验"
    # 更早的时点读过的案只会更少（按日期单调）
    earlier = inspected_as_of("2026-12-04")
    assert earlier <= set(dev)
    assert inspected_as_of("2026-12-01") == frozenset()


def test_ledger_covers_the_cases_named_by_earlier_design_autopsies():
    ledger = inspected_as_of(LAST_UPDATED)
    assert set(HYPO_DESIGN_16) <= ledger                        # 因果假设精排机制所依据的 16 案
    # 两步主线 v1 验尸的 21 个丢掉案、v2 新做错的 4 案
    for sid in ("session-000012", "session-000032", "session-000146", "session-000003", "session-000018",
                "session-000033", "session-000122", "session-000106"):
        assert sid in ledger, sid


def test_terminal_exposure_of_model_output_enters_the_ledger():
    """终端输出逐案带出了模型输出（首 3 名）的案，按首次逐案读的日期入账，更早时点的切分不变；
    只带出第二层候选名单的不入账，在集合级披露里交代（先例：12-07 入账、12-08 披露）。"""
    seen_in_log = {"session-000169", "session-000170"}
    assert seen_in_log <= inspected_as_of(LAST_UPDATED)
    assert not seen_in_log & inspected_as_of("2026-12-09")
    assert any(a.startswith("2026-12-10 披露") and "第二层补盲名单行" in a for a in SET_LEVEL_AUDITS)


def test_by_split_counts_only():
    gt = {f"session-{i:06d}": "svc-a" for i in range(1, 7)}
    dev, _ = split_as_of(list(gt), LAST_UPDATED)
    assert dev, "合成案号要落在台账内才能检验分栏"
    recs = [
        {"session_id": s, "status": "OK", "shortlist": ["svc-a", "svc-b"], "ranking": ["svc-a", "svc-b"]}
        for s in list(gt)[:3]
    ] + [
        {"session_id": s, "status": "OK", "shortlist": ["svc-a", "svc-b"], "ranking": ["svc-b", "svc-a"]}
        for s in list(gt)[3:5]
    ]
    out = by_split(recs, gt, k=5, as_of=LAST_UPDATED)
    assert set(out) == {"inspected", "never_inspected"}
    tot = out["inspected"]["n"] + out["never_inspected"]["n"]
    assert tot == len(recs)
    for side in out.values():
        assert set(side) == {"n", "n_in_shortlist", "ac@1", "ac@3"}
        assert side["ac@1"] <= side["n_in_shortlist"] <= side["n"]


def test_in_list_means_the_whole_list_not_only_its_first_k():
    """「真因进名单」按整份名单算：只排序、不淘汰的名单可以长于 k，真因排在初步顺位第 k 位之后也算进了名单
    （旧存档的名单不超过 k 人，口径不变）。只数、不判。"""
    gt = {"session-900001": "svc-g", "session-900002": "svc-h"}
    whole = ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e", "svc-f", "svc-g", "svc-h"]
    recs = [
        {"session_id": "session-900001", "status": "OK", "shortlist": whole, "ranking": ["svc-g", *whole[:5], "svc-f", "svc-h"]},
        {"session_id": "session-900002", "status": "OK", "shortlist": whole, "ranking": [*whole[:5], "svc-h", "svc-f", "svc-g"]},
    ]
    sides = by_split(recs, gt, k=5, as_of=LAST_UPDATED)
    assert [sum(s[key] for s in sides.values()) for key in ("n_in_shortlist", "ac@1", "ac@3")] == [2, 1, 1]
    base = {r["session_id"]: {**r, "ranking": list(whole)} for r in recs}
    pair = pair_by_split(recs, base, gt, k=5, as_of=LAST_UPDATED)
    assert [sum(s[key] for s in pair.values()) for key in ("n", "gained", "lost")] == [2, 1, 0]
    cut = [{**r, "shortlist": r["shortlist"][:5]} for r in recs]                    # 旧口径：名单不超过 k 人 → 真因不在名单里
    assert sum(s["n_in_shortlist"] for s in by_split(cut, gt, k=5, as_of=LAST_UPDATED).values()) == 0


def test_runtime_code_never_imports_the_ledger():
    algo = [ROOT / "delta_rca/policy.py", ROOT / "delta_rca/adapter.py"]
    for sub in ("stage1_nomination", "stage2_distill", "stage3_rerank"):
        algo += sorted((ROOT / "delta_rca" / sub).glob("*.py"))
    assert algo
    offenders = [p.name for p in algo if "inspected_cases" in p.read_text(encoding="utf-8")]
    assert offenders == []
