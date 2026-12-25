"""C 路拓扑提名单测（delta_rca 第一层；合成图，零 GT、零归档）。

锁语义：确定性（同输入同输出、告警顺序无关）/ 签名 GT 盲 / C1 静默回溯只收
一跳无告警邻居且按最早首发排 / C2 扇出源头 / C3 受害-源头标签 / 缺 fired_at
fail-fast / 融合三规则确定性。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.eval.three_path_coverage import (  # noqa: E402
    alert_services, bearing_profile, fuse, topological_nominate)

# 合成调用图：edge → api → auth → db；edge → api → cache
MEMBERS = ["edge", "api", "auth", "db", "cache", "lonely"]
EDGES = [("edge", "api"), ("api", "auth"), ("auth", "db"), ("api", "cache")]
T1, T2, T3 = "2026-01-01T00:01:00Z", "2026-01-01T00:02:00Z", "2026-01-01T00:03:00Z"


def _alert(svc, fired):
    return {"alert_id": f"ALT-{svc}-{fired}", "fired_at": fired, "rule_id": "R",
            "entities": [{"service": f"service-{svc}"}], "labels": {"service": svc}}


def test_alert_services_prefix_and_non_member():
    a = {"entities": [{"name": "service-api"}], "labels": {"service": "not-in-inventory"}}
    assert alert_services(a, MEMBERS) == {"api"}
    assert alert_services({"entities": ["auth"]}, MEMBERS) == {"auth"}


def test_bearing_profile_order_count_and_fail_fast():
    prof = bearing_profile([_alert("edge", T2), _alert("api", T1),
                            _alert("api", "2026-01-01T00:01:30Z")], MEMBERS)
    assert list(prof) == ["api", "edge"]                        # 首发早者先
    assert prof["api"] == {"first": T1, "count": 2}
    with pytest.raises(ValueError):
        bearing_profile([{"alert_id": "X"}], MEMBERS)           # 缺 fired_at


def test_deterministic_and_input_untouched():
    alerts = [_alert("edge", T2), _alert("api", T1)]
    snapshot = [dict(a) for a in alerts]
    a = topological_nominate(alerts, MEMBERS, EDGES)
    assert a == topological_nominate(list(reversed(alerts)), MEMBERS, EDGES)
    assert alerts == snapshot                                  # 不改输入


def test_c1_only_one_hop_unalerted_neighbours():
    # api 首发 T1、edge T2 带警：静默邻居只有 api 的被调方 auth/cache
    # （db 是 auth 的被调方、两跳，不入榜；lonely 无边无告警不入榜）
    silent = topological_nominate([_alert("edge", T2), _alert("api", T1)],
                                  MEMBERS, EDGES)["silent"]
    assert silent == [("auth", "silent-callee"), ("cache", "silent-callee")]


def test_c1_callee_and_caller_tags_merge():
    # api 带警：其被调方 auth/cache 静默；edge（api 的调用方）也静默
    out = topological_nominate([_alert("api", T1)], MEMBERS, EDGES)
    tags = dict(out["silent"])
    assert tags == {"auth": "silent-callee", "cache": "silent-callee",
                    "edge": "silent-caller"}
    assert [n for n, _ in out["silent"]] == ["auth", "cache", "edge"]  # 同首发同度 → 名序


def test_c2_c3_origin_and_victim_tags():
    # edge T1 首发 → api T2 → auth T3 依次报警
    out = topological_nominate([_alert("edge", T1), _alert("api", T2), _alert("auth", T3)],
                               MEMBERS, EDGES)
    assert out["bearing_order"] == ["edge", "api", "auth"]     # 扇出源头分 1/0/−1
    assert out["tags"] == {"edge": "origin-like", "api": "mixed", "auth": "victim-like"}
    assert out["silent"] == [("cache", "silent-callee"), ("db", "silent-callee")]


def test_fuse_rules_deterministic_and_capped():
    A, B, C = ["a", "b", "c"], ["b", "d"], ["e"]
    # b 双路置顶；a/e 同为单路第 1 名 → 平分按名序 a 先
    assert fuse([A, B, C], "rrf", 3) == ["b", "a", "e"]
    assert fuse([A, B, C], "quota", 3, quota=(1, 1, 1)) == ["a", "b", "e"]
    assert fuse([A, B, C], "interleave", 4) == ["a", "b", "e", "d"]
    assert len(fuse([A, B, C], "rrf", 10)) == 5
    with pytest.raises(ValueError):
        fuse([A, B, C], "bogus", 5)


def test_fuse_a_first_rules_keep_a_order_and_append_extras():
    A, B, C = ["a", "b", "c", "f", "g"], ["b", "d"], ["e"]
    # a_first：A 榜原序，B/C 只追加榜外候选（d、e）→ K=5 截断后不含追加项
    assert fuse([A, B, C], "a_first", 5) == ["a", "b", "c", "f", "g"]
    assert fuse([A, B, C], "a_first", 7) == ["a", "b", "c", "f", "g", "d", "e"]
    # a_first_q：A 前 3 → 榜外前 2 → A 第 4~5
    assert fuse([A, B, C], "a_first_q", 5) == ["a", "b", "c", "d", "e"]
    assert fuse([A, B, C], "a_first_q", 7) == ["a", "b", "c", "d", "e", "f", "g"]
