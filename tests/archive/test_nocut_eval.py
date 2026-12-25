"""「粗选只排序、不淘汰」评价（archive/nocut_eval.py）单元测试（delta_rca；全离线，不读真实 GT）。

锁语义：
- 带偏账本把本次运行按「真因在不基线名单（旧 5 行粗选名单）里」分成两栏：
  · 原先在名单里：守住 / 丢掉 / 新得第 1、守住 / 掉出前 k；丢掉第 1 的再分三笔——被基线名单外的候选顶替（新面孔带偏）、
    名单内重排顶替、调用 / 解析失败；掉出前 k 的再分两笔——新前 k 里有新面孔、没有新面孔；
  · 原先被砍掉：够得着（真因进了本次名单）/ 够不着、捞回第 1 / 前 3 / 前 k、仍在榜外；
- 每个计数零初始化（没有的键不缺席）；按已读案台账分栏；没有基线记录的案单列不进账本。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.archive.nocut_eval import hits, ledger, nets                              # noqa: E402

POOL = ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e", "svc-f", "svc-g"]
OLD = POOL[:5]                       # 旧粗选名单（砍到 5 行）
NEW = ["svc-f", "svc-g", *OLD]       # 新初排名单（不淘汰）
OLD_TOP1 = ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"]


def _rec(sid, sl, rk, status="OK"):
    return {"session_id": sid, "status": status, "shortlist": sl, "ranking": rk, "pool_services": POOL, "usage": {}}


def _data():
    gt = {"s1": "svc-a", "s2": "svc-b", "s3": "svc-c", "s4": "svc-d", "s5": "svc-e", "s6": "svc-f", "s7": "svc-g",
          "s8": "svc-zz", "s9": "svc-a", "s10": "svc-b"}
    base = {                                                        # 基线 = 旧版精排（名单砍到 5 行）
        "s1": _rec("s1", OLD, OLD_TOP1),                            # 旧第 1
        "s2": _rec("s2", OLD, OLD_TOP1),                            # 旧第 2
        "s3": _rec("s3", OLD, ["svc-c", *OLD[:3], "svc-e"]),        # 旧第 1
        "s4": _rec("s4", OLD, ["svc-d", "svc-a", "svc-b", "svc-c", "svc-e"]),   # 旧第 1
        "s5": _rec("s5", OLD, ["svc-a", "svc-b", "svc-c", "svc-e", "svc-d"]),   # 旧第 4
        "s6": _rec("s6", OLD, OLD_TOP1),                            # 真因被砍掉
        "s7": _rec("s7", OLD, OLD_TOP1),                            # 真因被砍掉
        "s8": _rec("s8", OLD, OLD_TOP1),                            # 真因没有表行
        "s9": _rec("s9", OLD, OLD_TOP1),                            # 旧第 1
    }
    tail = ["svc-d", "svc-e"]
    new = [
        _rec("s1", NEW, ["svc-a", "svc-f", "svc-g", "svc-b", "svc-c", *tail]),        # 守住第 1
        _rec("s2", NEW, ["svc-b", "svc-a", "svc-f", "svc-g", "svc-c", *tail]),        # 新得第 1
        _rec("s3", NEW, ["svc-f", "svc-c", "svc-g", "svc-a", "svc-b", *tail]),        # 丢掉第 1：被名单外的新面孔顶替
        _rec("s4", NEW, ["svc-a", "svc-d", "svc-f", "svc-g", "svc-b", "svc-c", "svc-e"]),   # 丢掉第 1：名单内重排顶替
        _rec("s5", NEW, ["svc-f", "svc-g", "svc-a", "svc-b", "svc-c", "svc-e", "svc-d"]),  # 掉出前 5：新前 5 里有两个新面孔
        _rec("s6", NEW, ["svc-f", "svc-a", "svc-b", "svc-c", "svc-d", "svc-e", "svc-g"]),  # 捞回到第 1
        _rec("s7", NEW, [*OLD, "svc-f", "svc-g"]),                                        # 够着了但仍在榜外
        _rec("s8", NEW, [*OLD, "svc-f", "svc-g"]),                                        # 够不着：真因没有表行
        _rec("s9", NEW, [], "S3_PARSE_FAILED"),                                           # 调用 / 解析失败：旧第 1 丢掉、掉出前 5
        _rec("s10", NEW, ["svc-b", "svc-a", "svc-f", "svc-g", "svc-c", *tail]),         # 没有基线配对：不进账本
    ]
    return gt, base, new


def test_hits_counts_top_k_on_the_final_order():
    gt, _, new = _data()
    h = hits(new, gt, k=5)
    assert (h["n"], h["ok"], h["ac@1"], h["ac@3"], h["ac@5"]) == (10, 9, 4, 6, 6)


def test_ledger_splits_gains_and_losses_by_whether_the_true_cause_was_formerly_cut():
    gt, base, new = _data()
    out = ledger(new, base, gt, k=5)
    assert out["no_base"] == 1
    fin, cut = out["formerly_in"], out["formerly_cut"]
    assert (fin["n"], fin["ok"], fin["tc_in_list"]) == (6, 5, 6)      # 失败案的名单仍在，榜为空
    assert (fin["base_top1"], fin["base_topk"]) == (4, 6)
    assert (fin["top1"], fin["top3"], fin["topk"]) == (2, 4, 4)
    assert (fin["top1_kept"], fin["top1_lost"], fin["top1_gained"]) == (1, 3, 1)
    assert (fin["lost_to_newcomer"], fin["lost_to_insider"], fin["lost_failed"]) == (1, 1, 1)
    assert (fin["topk_kept"], fin["dropped_topk"]) == (4, 2)
    assert (fin["dropped_with_newcomer"], fin["dropped_insiders_only"], fin["dropped_failed"]) == (1, 0, 1)
    assert (cut["n"], cut["reached"], cut["unreachable"]) == (3, 2, 1)
    assert (cut["into_top1"], cut["into_top3"], cut["into_topk"], cut["still_out"]) == (1, 1, 1, 1)
    # 没读过的案一栏 = 全部（合成案号不在台账里）；读过的一栏全零且键齐全
    assert out["by_split"]["never_inspected"] == {"formerly_in": fin, "formerly_cut": cut}
    blank = out["by_split"]["inspected"]
    assert set(blank["formerly_in"]) == set(fin) and not any(blank["formerly_in"].values()) and not any(blank["formerly_cut"].values())


def test_nets_sum_the_two_sides():
    gt, base, new = _data()
    out = ledger(new, base, gt, k=5)
    # 第 1：名单内净 −2（新得 1、丢掉 3）、原先被砍的捞回 +1；前 5：原先被砍的捞回 +1、名单内掉出 2
    assert nets(out["formerly_in"], out["formerly_cut"]) == {"net_top1": -1, "net_topk": -1}
