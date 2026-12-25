"""第四层判分单元测试（delta_rca/eval；合成记录 + 合成 GT；只有「冒烟抽样」一例读 GT 目录与台账，
GT 目录缺席时跳过）。

锁语义：
- 三档：裁判标签 = 真因类型 → exact；落在真因类型的易混组 → confusable；其余（含 NONE、裁判失败）→ wrong
- 「都对才算对」由代码合：第 1 名服务对（字符串比对）∧ 类型档；合成规则确定，不交给裁判
- 带类型的排序命中 typed AC@k：前 k 名里有一名「服务对 ∧ 类型档」；同表并报不带类型的服务命中作参照
- 四种读法都报：majority（多数遍同一个标签才算，平票算错）、run1（第一遍）、strict（各遍都成立才算）、
  lenient（任一遍成立就算）；真实水平夹在两界之间
- 下限同表并报：服务先验、类型先验、联合先验（都取最高频的那个）与随机期望
- 另报：裁判各遍一致率（逐名）、不可用的说法数、按真因大类、按台账两栏（读过 / 没读过）、混淆对（只出计数）
- 冒烟抽样只从已读过的案里抽、按大类轮转、结果确定（不消耗没读过的案）
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.eval.inspected_cases import inspected_as_of                      # noqa: E402
from delta_rca.archive.stage4_eval import (                                     # noqa: E402
    NONE_LABEL, majority_label, score, smoke_sessions, tier,
)

CONF = {"oom_quota": frozenset({"mem_pressure"}), "mem_pressure": frozenset({"oom_quota"}),
        "cpu_cap": frozenset({"cpu_full"}), "cpu_full": frozenset({"cpu_cap"}), "net_loss": frozenset()}
SEEN = sorted(inspected_as_of())[0]                    # 台账里真实读过的一个案号


def _gt():
    return {
        SEEN: {"service": "svc-a", "type": "oom_quota", "family": "R"},
        "session-999998": {"service": "svc-b", "type": "cpu_cap", "family": "R"},
        "session-999997": {"service": "svc-c", "type": "net_loss", "family": "N"},
        "session-999996": {"service": "svc-a", "type": "oom_quota", "family": "R"},
    }


def _rec(sid, *items):
    """items：(服务, 各遍标签, skipped[, 第 1 名单独判的各遍标签])。"""
    return {"session_id": sid,
            "items": [{"service": s, "fault": "x", "labels": list(labels), "skipped": sk,
                       **({"labels_alone": list(rest[0])} if rest else {})}
                      for s, labels, sk, *rest in items]}


RECS = [
    _rec(SEEN, ("svc-a", ["oom_quota", "oom_quota"], None, ["oom_quota", "oom_quota"]),
         ("svc-b", [NONE_LABEL, NONE_LABEL], None)),
    _rec("session-999998", ("svc-b", ["cpu_full", "cpu_cap", "cpu_cap"], None), ("svc-a", ["net_loss", NONE_LABEL], None)),
    _rec("session-999997", ("svc-x", [NONE_LABEL, "net_loss"], None), ("svc-c", ["net_loss", "net_loss"], None)),
    _rec("session-999996", ("svc-b", [NONE_LABEL], "undetermined")),
]


def test_tier_exact_confusable_wrong():
    assert tier("oom_quota", "oom_quota", CONF) == "exact"
    assert tier("mem_pressure", "oom_quota", CONF) == "confusable"        # 易混组按对称闭包
    assert tier("oom_quota", "mem_pressure", CONF) == "confusable"
    assert tier("net_loss", "oom_quota", CONF) == "wrong"
    assert tier(NONE_LABEL, "oom_quota", CONF) == "wrong"


def test_majority_label_needs_strict_majority():
    assert majority_label(["a", "b", "a"]) == "a"                          # 三遍取多数
    assert majority_label(["a", "a"]) == "a" and majority_label(["a"]) == "a"
    assert majority_label(["a", "b"]) is None and majority_label(["a", "b", "c"]) is None   # 平票 = 没有多数
    assert majority_label([]) == NONE_LABEL


def test_score_three_readings_typed_hits_and_floors():
    res = score(RECS, _gt(), CONF)
    r = res["readings"]
    assert res["n"] == 4 and res["service_ok"] == 2                         # 第 1 名服务对：只取决于排序，不随读法变
    assert (res["service_ac@3"], res["service_ac@5"]) == (3, 3)             # 参照：不带类型的排序命中（第 3 案真因在第 2 名）
    # run1：第 1 案精确；第 2 案第一遍落在易混组；第 3、4 案第一遍是 NONE
    assert (r["run1"]["type_exact"], r["run1"]["type_confusable"], r["run1"]["type_wrong"]) == (1, 1, 2)
    assert (r["run1"]["joint_exact"], r["run1"]["joint_exact_conf"]) == (1, 2)    # 服务对 ∧ 类型档，由代码合
    assert r["run1"]["n_service_ok"] == 2 and r["run1"]["type_exact_given_service"] == 1
    assert (r["run1"]["typed_ac@1_exact"], r["run1"]["typed_ac@1_exact_conf"]) == (1, 2)
    assert (r["run1"]["typed_ac@3_exact"], r["run1"]["typed_ac@3_exact_conf"]) == (2, 3)   # 第 3 案真因在第 2 名、类型精确
    assert (r["run1"]["typed_ac@5_exact"], r["run1"]["typed_ac@5_exact_conf"]) == (2, 3)
    # strict：第 2 案两遍分别是易混 / 精确 → 只算易混；第 3 案第 2 名两遍都精确
    assert (r["strict"]["type_exact"], r["strict"]["type_confusable"], r["strict"]["joint_exact"],
            r["strict"]["joint_exact_conf"]) == (1, 1, 1, 2)
    assert (r["strict"]["typed_ac@1_exact"], r["strict"]["typed_ac@5_exact"],
            r["strict"]["typed_ac@5_exact_conf"]) == (1, 2, 3)
    # lenient：第 2 案有一遍精确 → 算精确；第 3 案真因在第 2 名也算进带类型的命中，但第 1 名服务错、不进联合
    assert (r["lenient"]["type_exact"], r["lenient"]["joint_exact"], r["lenient"]["joint_exact_conf"]) == (3, 2, 2)
    assert (r["lenient"]["typed_ac@1_exact"], r["lenient"]["typed_ac@5_exact"]) == (2, 3)
    # majority：第 2 案三遍里两遍归对 → 算精确；平票的说法（第 2 案第 2 名、第 3 案第 1 名）算错
    m = r["majority"]
    assert (m["type_exact"], m["type_confusable"], m["type_wrong"], m["joint_exact"], m["joint_exact_conf"]) == (2, 0, 2, 2, 2)
    assert (m["n_service_ok"], m["type_exact_given_service"]) == (2, 2)
    assert (m["typed_ac@1_exact"], m["typed_ac@1_exact_conf"], m["typed_ac@3_exact"], m["typed_ac@5_exact"],
            m["typed_ac@5_exact_conf"]) == (2, 2, 3, 3, 3)
    assert res["agreement"] == {"judged": 6, "agree": 3}                  # 逐名算：6 条说法调了裁判，3 条各遍一致
    assert res["top1_alone"] == {"n": 1, "same": 1}                      # 只有第 1 案开了第 1 名单独判，且各遍同标
    assert res["skipped"] == {"undetermined": 1, "no_fault": 0}
    assert res["floors"] == {"n": 4, "service_prior": 2, "type_prior": 2, "joint_prior": 2,
                             "joint_random_expected": pytest.approx(4 / 3), "type_random_expected": pytest.approx(4 / 3)}
    assert res["by_family"]["R"] == {"n": 3, "joint_exact_run1": 1, "joint_exact_conf_run1": 2}
    assert res["by_family"]["N"] == {"n": 1, "joint_exact_run1": 0, "joint_exact_conf_run1": 0}
    assert res["split"]["inspected"] == {"n": 1, "joint_exact_run1": 1, "joint_exact_strict": 1}
    assert res["split"]["never_inspected"] == {"n": 3, "joint_exact_run1": 0, "joint_exact_strict": 0}
    assert res["confusion_top"] == {"cpu_cap -> cpu_full": 1, "net_loss -> NONE": 1, "oom_quota -> NONE": 1}


def test_score_empty_and_unknown_session():
    assert score([], _gt(), CONF)["n"] == 0
    assert score([_rec("session-not-in-gt", ("svc-a", ["oom_quota"], None))], _gt(), CONF)["n"] == 0   # 不在 GT 里的案不评
    nofault = score([_rec(SEEN, ("svc-a", [NONE_LABEL, NONE_LABEL], "no_fault"))], _gt(), CONF)
    assert nofault["skipped"] == {"undetermined": 0, "no_fault": 1} and nofault["readings"]["run1"]["joint_exact"] == 0


def test_smoke_sessions_only_from_inspected_and_deterministic():
    from delta_rca.eval.fault_types import GT_DIR, load_catalog
    if not GT_DIR.exists():
        pytest.skip("GT 目录缺席")
    cat = load_catalog()
    seen = inspected_as_of()
    a, b = smoke_sessions(20, cat), smoke_sessions(20, cat)
    assert a == b and 0 < len(a) <= 20
    assert set(a) <= seen and len(set(a)) == len(a)                     # 只抽读过的案，不重复
    assert len({cat["sessions"][s]["family"] for s in a}) >= 2          # 按大类轮转，不只落在一个大类
    assert set(cat["sessions"]) == {p.name.split("__")[0] for p in GT_DIR.iterdir() if "__" in p.name}
