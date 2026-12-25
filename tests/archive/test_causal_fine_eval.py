"""因果对位精排评价脚本单元测试（delta_rca/eval；全离线，零 LLM；GT 用合成字典，不读真实真因）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.archive.causal_fine_eval import (                                         # noqa: E402
    UNLABELLED, overreach_ledger, relation_stats, restraint, unsettled_path,
)
from delta_rca.archive.fine_eval import compare_baseline, score_fine                      # noqa: E402
from delta_rca.archive.gap_fine_eval import decompose, initial_recs                       # noqa: E402
from delta_rca.archive.causal_fine import RELATIONS                              # noqa: E402


def _note(svc, relation):
    return {"service": svc, "relation": relation, "basis": ""}


def test_in_list_is_the_whole_list_so_a_true_cause_beyond_the_preliminary_top_k_is_still_counted():
    """只排序、不淘汰的名单比 k 长：「真因进名单」按整份名单算，两份榜的位次也按整份榜取。
    首次实测的评价把初步顺位排在第 5 位之后的真因当成「不在名单」漏数，三段账本都少算。"""
    gt = {"session-900001": "svc-g", "session-900002": "svc-h"}
    whole = ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e", "svc-f", "svc-g", "svc-h"]
    rec = lambda sid, final: {  # noqa: E731
        "session_id": sid, "status": "OK", "shortlist": whole, "ranking": final, "initial_ranking": whole,
        "supplemented": True, "causal": [_note("svc-g", "self_change")], "causal_expected": 5, "n_dropped": 0}
    recs = [rec("session-900001", ["svc-g", *whole[:5], "svc-f", "svc-h"]),          # 初步第 7 → 终榜第 1：挽回
            rec("session-900002", [*whole[:5], "svc-h", "svc-f", "svc-g"])]          # 初步第 8 → 终榜第 6
    s = score_fine(recs, gt, k=5)
    assert (s["given_shortlist"]["n"], s["ac@1"], s["paired"]["to_top1"], s["paired"]["unchanged"]) == (2, 1, 1, 0)
    same = [rec("session-900003", list(whole[:5]) + whole[5:])]                       # 终榜前 5 位与初步顺位前 5 位相同
    assert score_fine(same, {**gt, "session-900003": "svc-c"}, k=5)["paired"]["unchanged"] == 1
    base = {r["session_id"]: {**r, "ranking": list(whole)} for r in recs}
    cmp = compare_baseline(recs, base, gt, k=5)
    assert (cmp["n"], cmp["fine_ac@1"], cmp["base_ac@1"], len(cmp["fine_only_top1"])) == (2, 1, 0, 1)
    dec = decompose(recs, gt, k=5)
    assert (dec["n"], dec["rescued"], dec["killed"], dec["neither_top1"], dec["into_top3"]) == (2, 1, 0, 1, 1)
    assert relation_stats(recs, gt)["rescued"]["n"] == 1


def test_restraint_counts_changed_positions_and_flipped_pairs():
    rec = lambda sid, sl, init, fin: {"session_id": sid, "status": "OK", "shortlist": sl, "initial_ranking": init, "ranking": fin}  # noqa: E731
    recs = [
        rec("session-900001", ["a", "b", "c", "d"], ["a", "b", "c", "d"], ["a", "b", "c", "d"]),   # 原样不动
        rec("session-900002", ["a", "b", "c", "d"], ["b", "a", "c", "d"], ["b", "a", "c", "d"]),   # 相邻两个人对换
        rec("session-900003", ["a", "b", "c", "d"], ["d", "a", "b", "c"], ["d", "a", "b", "c"]),   # 第 4 提到第 1：4 个位置、3 对翻转
        {**rec("session-900004", ["a", "b"], ["a", "b"], ["a", "b"]), "status": "S3_PARSE_FAILED"},  # 失败案不进账
    ]
    r = restraint(recs)
    assert (r["n"], r["unchanged"], r["top1_changed"], r["positions_total"], r["flips_total"], r["adjacent_swap"]) == (3, 1, 2, 6, 4, 1)
    assert r["positions_per_case"] == {"0": 1, "2": 1, "4": 1} and r["flips_per_case"] == {"0": 1, "1": 1, "3": 1}
    fin = restraint(recs, before="initial_ranking", after="ranking")
    assert (fin["n"], fin["unchanged"], fin["top1_changed"], fin["flips_total"]) == (3, 3, 0, 0)
    assert restraint([])["n"] == 0 and restraint([{"session_id": "x", "status": "OK", "shortlist": ["a"], "ranking": []}])["n"] == 0


def test_relation_stats_label_the_top1_and_the_true_cause():
    gt = {"session-900001": "a", "session-900002": "b", "session-900003": "c", "session-900004": "a", "session-000001": "a"}
    rec = lambda sid, sl, rk, notes, dropped=0: {  # noqa: E731
        "session_id": sid, "status": "OK", "shortlist": sl, "ranking": rk, "causal": notes,
        "initial_ranking": rk, "initial_causal": notes, "causal_expected": 3, "n_dropped": dropped}
    recs = [
        rec("session-900001", ["a", "b", "c"], ["a", "b", "c"], [_note("a", "self_change"), _note("b", "dragged")], dropped=1),
        rec("session-900002", ["a", "b", "c"], ["a", "b", "c"], [_note("a", "self_change"), _note("b", "unsettled")]),
        rec("session-900003", ["c", "a", "b"], ["a", "b", "c"], [_note("c", "dragged")]),       # 误杀：真因 c 从初步第 1 掉到第 3
        rec("session-900004", ["b", "a", "c"], ["a", "b", "c"], [_note("a", "self_change")]),   # 挽回：真因 a 从初步第 2 升到第 1
        rec("session-000001", ["a", "b", "c"], ["a", "b", "c"], [_note("b", "unsettled")]),     # 读过的案：真因 a 排第 1、没写定位
        {**rec("session-900005", ["a", "b", "c"], [], []), "status": "S3_PARSE_FAILED"},
    ]
    rs = relation_stats(recs, gt)
    assert list(rs["top1"]) == [*RELATIONS, UNLABELLED]                       # 键齐全：没出现的关系也在表里、计 0
    assert (rs["n_ok"], rs["notes"], rs["expected"], rs["dropped"], rs["cases_with_unsettled"], rs["tc_in_top_unlabelled"]) == (5, 7, 15, 1, 2, 1)
    assert rs["assigned"] == {"self_change": 3, "dragged": 2, "unsettled": 2}
    assert rs["top1"] == {**dict.fromkeys(RELATIONS, {"n": 0, "correct": 0}),
                          "self_change": {"n": 3, "correct": 2}, UNLABELLED: {"n": 2, "correct": 1}}
    assert rs["tc"] == {**dict.fromkeys(RELATIONS, {"n": 0, "top1": 0, "top3": 0}),
                        "self_change": {"n": 2, "top1": 2, "top3": 2}, "dragged": {"n": 1, "top1": 0, "top3": 1},
                        "unsettled": {"n": 1, "top1": 0, "top3": 1}, UNLABELLED: {"n": 0, "top1": 0, "top3": 0}}
    assert rs["killed"] == {"n": 1, "tc_relation": {"dragged": 1}, "winner_relation": {UNLABELLED: 1}}
    assert rs["rescued"] == {"n": 1, "tc_relation": {"self_change": 1}, "displaced_relation": {UNLABELLED: 1}}
    never, insp = rs["by_split"]["never_inspected"], rs["by_split"]["inspected"]
    assert never["top1"]["self_change"] == {"n": 3, "correct": 2} and never["top1"][UNLABELLED] == {"n": 1, "correct": 0}
    assert never["tc"]["self_change"] == {"n": 2, "top1": 2, "top3": 2} and never["tc"]["unsettled"] == {"n": 1, "top1": 0, "top3": 1}
    assert insp["top1"][UNLABELLED] == {"n": 1, "correct": 1} and insp["tc"]["self_change"] == {"n": 0, "top1": 0, "top3": 0}
    # 同一份记录按「只凭表的定位」读：夹具里两份相同，结果相同
    assert relation_stats(recs, gt, key="initial_causal", rank_key="initial_ranking") == rs


def test_unsettled_path_follows_true_causes_first_marked_unsettled():
    gt = {"session-900001": "a", "session-900002": "a", "session-900003": "a", "session-900004": "a"}
    base = {"status": "OK", "initial_causal": [_note("a", "unsettled")], "initial_ranking": ["b", "a", "c"], "ranking": ["b", "a", "c"]}
    gap = [{"between": ["b", "a"], "undecided": "", "settling": ""}]
    recs = [
        {**base, "session_id": "session-900001", "ranking": ["a", "b", "c"], "gaps": gap, "supplemented": True,   # 点到真因、升到第 1
         "facts": [{"tool": "logs", "args": {"service": "a"}, "gap": 0, "status": "ok"}], "step2_status": "OK"},
        {**base, "session_id": "session-900002", "gaps": gap, "supplemented": True,                              # 写进缺口却没点到它；越界被拒
         "facts": [{"tool": "logs", "args": {"service": "b"}, "gap": 0, "status": "ok"}], "step2_status": "S3_OVERREACH"},
        {**base, "session_id": "session-900003", "initial_ranking": ["a", "b", "c"], "ranking": ["a", "b", "c"],  # 没写缺口、没补查
         "gaps": [], "supplemented": False, "facts": [], "step2_status": "NOT_NEEDED"},
        {**base, "session_id": "session-900004", "initial_causal": [_note("a", "self_change")]},                  # 没被标 unsettled：不进账
    ]
    up = unsettled_path(recs, gt)
    assert up["n"] == 3 and (up["in_gap"], up["not_in_gap"], up["requested"], up["in_gap_not_requested"]) == (2, 1, 1, 1)
    assert (up["step2:OK"], up["step2:S3_OVERREACH"], up["step2:NOT_NEEDED"]) == (1, 1, 1)
    assert (up["up"], up["down"], up["same"], up["into_top1"], up["off_top1"]) == (1, 0, 2, 1, 0)
    assert up["ids"] == {"up": ["session-900001"]}
    assert unsettled_path([recs[3]], gt) == {"ids": {}}


def test_overreach_ledger_classifies_rejected_steps_and_scores_the_counterfactual():
    gt = {"session-900001": "a", "session-900002": "a", "session-900003": "b"}
    gap = [{"between": ["a", "b"], "undecided": "", "settling": ""}]
    docs = [
        # 核对 no 却换了缺口那一对：只凭表的榜里真因 a 就是第 1，被拒那份榜会把它丢掉
        {"session_id": "session-900001", "step2_status": "S3_OVERREACH", "initial_ranking": ["a", "b", "c"], "gaps": gap,
         "facts": [{"gap": 0, "status": "ok"}],
         "step2_rejected": {"ranking": ["b", "a", "c"], "causal": [], "checks": [{"gap": 0, "settled": "no", "reading": ""}]}},
        # 核对 yes 但事实没取到（不算实锤）：换了那一对；被拒那份榜会把真因 a 提到第 1
        {"session_id": "session-900002", "step2_status": "S3_OVERREACH", "initial_ranking": ["b", "a", "c"], "gaps": gap,
         "facts": [{"gap": 0, "status": "unavailable"}],
         "step2_rejected": {"ranking": ["a", "b", "c"], "causal": [], "checks": [{"gap": 0, "settled": "yes", "reading": ""}]}},
        # 缺口那一对有实锤、也换了，但顺手动了缺口以外的人
        {"session_id": "session-900003", "step2_status": "S3_OVERREACH", "initial_ranking": ["b", "a", "c"], "gaps": gap,
         "facts": [{"gap": 0, "status": "ok"}],
         "step2_rejected": {"ranking": ["a", "c", "b"], "causal": [], "checks": [{"gap": 0, "settled": "yes", "reading": ""}]}},
        # 没越界的案不进账
        {"session_id": "session-900004", "step2_status": "OK", "initial_ranking": ["a", "b", "c"], "gaps": [], "facts": []},
    ]
    ov = overreach_ledger(docs, gt)
    assert ov["n"] == 3
    assert ov["swapped_a_gap_without_hard_evidence"] == 2 and ov["touched_candidates_outside_gaps"] == 1
    assert (ov["adopted_top1"], ov["rejected_top1"], ov["gained_if_adopted"], ov["lost_if_adopted"]) == (2, 1, 1, 2)
    assert overreach_ledger([docs[3]], gt) == {}


def test_gap_fine_eval_pieces_accept_causal_shaped_records():
    """过程账本 / 三段拆解用的是同一套字段（initial_ranking、gaps、requests、facts、checks、step2_status），直接复用。"""
    r = {"session_id": "session-900001", "status": "OK", "supplemented": True, "initial_ranking": ["b", "a"], "ranking": ["a", "b"]}
    assert initial_recs([r])[0]["ranking"] == ["b", "a"] and r["ranking"] == ["a", "b"]
