"""第三层初排（coarse；只排序、不淘汰）单元测试（delta_rca；全离线，零 LLM / ES / Prom / GT）。

锁语义：
- 粗选只排序、不淘汰：提示词要求给表内每一个候选一个初步顺位（most likely root cause first, leave none out）；
  判读原则只有与一次过堂 / 精排字节级相同的前两条，粗选自己不带任何一条选人规则（上一版对着 12 个漏选案写的四条已删，
  原文搬去 fine_menu 保住它历史跑批的提示词）；顺位在前、每个候选一句事实在后；纯 ASCII、零判决词、零门槛；
  模型可见文字（表除外）按指纹冻结——改一个字就是 v2，须如实标注；
- 解析与补位：名称规范化；表外名字与重复留痕；模型漏排的由代码按表内行序补在末尾（「不淘汰」是代码保证的事实，
  不靠模型自觉）；没有合法 order 列表 = 解析失败如实入档；
- 契约 shortlist@v2：status=OK 时名单必须是表内全部候选的完整排列，appended 是补在末尾的那几个；
  精排类模式读存档前先验契约——旧版 v1 存档（砍到 k 行的粗选）直接拒绝；精排的名单与榜可以长于 k（交卷取前 k）；
- 评测口径：名单覆盖（真因在名单里）、初步顺位前 1 / 前 3 / 前 k 覆盖、真因位次。
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.archive.coarse_eval import compare_baseline, score_shortlist                       # noqa: E402
from delta_rca.archive.coarse import (                                          # noqa: E402
    COARSE_HEAD, build_coarse_prompt, complete_order, parse_order, require_preorder, select_coarse_llm,
)
from delta_rca.stage3_rerank.contract import (                                        # noqa: E402
    CAUSAL_FINE_MODES,
    FINE_MENU_MODES, FINE_MODES, GAP_FINE_MODES, HYPO_FINE_MODES, RANKING_MODES, SHORTLIST_MODES, SHORTLIST_SCHEMA,
    VALID_MODES, validate_fine, validate_ranking, validate_shortlist,
)
from delta_rca.archive.causal_fine import CAUSAL_FINE_MODE                             # noqa: E402
from delta_rca.archive.gap_fine import GAP_FINE_MODE                                 # noqa: E402
from delta_rca.archive.hypo_fine import HYPO_FINE_MODE                               # noqa: E402
from delta_rca.archive.legacy_rules import RULE_CHANGE_VS_BACKGROUND, RULE_PROPAGATION_DIRECTION  # noqa: E402
from delta_rca.stage3_rerank.prompt import build_rerank_table  # noqa: E402
from delta_rca.stage3_rerank.rerank import S3_OK, S3_PARSE_FAILED                     # noqa: E402
from delta_rca.archive.run_stage3_legacy import run_stage3_case                        # noqa: E402

VERDICT_WORDS = ("NEW", "SURGE", "ZERO_DIP", "SATURATION", "DROP", "CHRONIC", "QUIET", "NO_DATA", "FLAT",
                 "STRONG_DELTA", "MODERATE_DELTA", "VICTIM_ONLY", "pre-existing", "mild-rise",
                 "rate-insignificant", "no-baseline", "in_err", "out_err", "own_NEW", "UP", "DOWN")

# 批 delta-coarse-nocut 的 v1 模型可见文字（表除外）指纹：在任何一次实测之前定稿（README 同步入档）
FROZEN_PROMPT_SHA16 = "6504523e1ae9f8b5"


def _cand(svc, own=()):
    return {
        "service": svc, "role": "business",
        "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                   "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2, "topo_tag": "origin-like"},
        "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": 4,
        "own_deltas": list(own), "magnitudes": {}, "edges_in_new": [], "edges_out_new": [],
    }


def _s2_doc(svcs=("svc-a", "svc-b", "svc-c", "svc-d", "svc-e", "svc-f", "svc-g")):
    cands = [_cand(svc) for svc in svcs]
    return {
        "session_id": "session-777777",
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": len(cands), "k": len(cands),
        "stage1_gates": {"agree_top1": False, "n_paths_top1": 1},
        "stage1_prior_order": [c["service"] for c in cands],
        "pool_services": [c["service"] for c in cands],
        "added_services": [], "candidates": cands,
        "active_edges": [], "edge_magnitudes": {}, "flat_total": 0,
        "config": {"guardrails": {"min_points": 2}},
    }


# 模型给的顺位故意与表内行序不同，并且漏了 svc-c / svc-f、把 svc-g 写了两遍、还写了一个表外名字
MODEL_ORDER = ["svc-g", "svc-b", "svc-a", "svc-e", "svc-d"]
REPLY = json.dumps({"order": [*MODEL_ORDER, "ghost", "svc-g"],
                    "reasons": {"svc-a": "no change of its own listed", "svc-b": "up_status reached 0"}})


def _fake(order, usage=None):
    usage = {"input_tokens": 800, "output_tokens": 60} if usage is None else usage
    return lambda p: (json.dumps({"order": list(order)}), usage)


# ---- 1. 提示词 ----

def test_coarse_prompt_orders_every_candidate_with_the_two_shared_rules_only():
    tbl = build_rerank_table(_s2_doc())["text"]
    p = build_coarse_prompt(tbl, n=7)
    assert all(ord(ch) < 128 for ch in p)
    assert p.startswith(COARSE_HEAD) and tbl in p                      # 全表原样给模型，不做局部截断
    assert RULE_CHANGE_VS_BACKGROUND in p and RULE_PROPAGATION_DIRECTION in p   # 共用原文，字节级相同
    own = build_coarse_prompt("TABLE", n=7)                             # 只看粗选自己的说明文字（表例不在此列）
    low = own.lower()
    assert "Order all 7 candidates of the table, most likely root cause first, following two evidence rules:" in own
    for must in ("leave none out", "every service in the first column of the table exactly once", "one or two short sentences"):
        assert must in low, must
    for gone in ("most suspicious", "high-recall", "shortlist", "select the", "do not choose by onset", "larger numbers",
                 "calls from other candidates into it", "silent or alerted later",
                 "calibrated top-", "against", "threshold", "rebuttal", "argue candidates out"):
        assert gone not in low, gone                                   # 没有选人规则、不比可疑程度、不带门槛
    assert "chronic" not in low
    for w in VERDICT_WORDS:                                            # 判决词 / 档位标签不进提示词
        assert w not in own, w
    assert own.index('"order"') < own.index('"reasons"')               # 顺位在前、事实在后
    assert '"<service7>"' in own and '"<service8>"' not in own
    p3 = build_coarse_prompt("TABLE", n=3)
    assert "Order all 3 candidates" in p3 and '"<service3>"' in p3 and '"<service4>"' not in p3
    with pytest.raises(ValueError):
        build_coarse_prompt("TABLE", n=0)


def test_coarse_prompt_text_is_frozen():
    """模型可见文字（表除外）按指纹冻结：批 delta-coarse-nocut 的 v1，在任何一次实测之前定稿。"""
    assert hashlib.sha256(build_coarse_prompt("TABLE", 11).encode("utf-8")).hexdigest()[:16] == FROZEN_PROMPT_SHA16


def test_coarse_module_carries_no_selection_rule():
    """上一版对着 12 个漏选案写的四条选人规则不得回潮（它们只许活在 fine_menu 的历史提示词里）。"""
    src = (ROOT / "delta_rca/archive/coarse.py").read_text(encoding="utf-8")
    code = " ".join(t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
                    if t.type not in (tokenize.COMMENT, tokenize.STRING))
    for gone in ("RULE_READ_EVERY_ROW", "RULE_KEEP_OWN_CHANGE", "RULE_KEEP_CALL_CHAIN", "RULE_ONSET_IS_NOT_CHANGE",
                 "parse_shortlist", "calibrated_list_rule"):
        assert gone not in code, gone


# ---- 2. 解析与补位 ----

def test_parse_order_normalizes_names_and_records_what_the_model_got_wrong():
    table = _s2_doc()["pool_services"]
    txt = ('```json\n{"order": ["svc-g", "service-Svc_B", "svc-a", "svc-a", "ghost"], '
           '"reasons": {"svc-g": " up_status reached 0 "}}\n```')
    order, reasons, repair = parse_order(txt, table)
    assert order == ["svc-g", "svc-b", "svc-a"] and reasons == {"svc-g": "up_status reached 0"}
    assert repair == {"unknown": ["ghost"], "duplicates": 1}
    with pytest.raises(ValueError):
        parse_order('{"ranking": ["svc-a"]}', table)                    # 终榜格式不能冒充初排
    with pytest.raises(ValueError):
        parse_order('{"order": []}', table)
    with pytest.raises(ValueError):
        parse_order('{"order": ["ghost"]}', table)
    with pytest.raises(ValueError):
        parse_order("no json", table)
    _, long, _ = parse_order(json.dumps({"order": ["svc-a", "svc-b"], "reasons": {"svc-a": "x" * 500, "ghost": "y", "svc-b": 7}}),
                             table)
    assert long == {"svc-a": "x" * 300}                                # 理由截断入档；表外 / 非文本的理由不收
    assert parse_order('note {"x": 1}\n{"order": ["svc-a"], "reasons": {}}', table)[0] == ["svc-a"]
    assert parse_order('{"order": ["ghost"]}\n{"order": ["svc-e"]}', table)[0] == ["svc-e"]   # 取末尾合法对象


def test_complete_order_appends_missing_candidates_in_table_order():
    table = _s2_doc()["pool_services"]
    assert complete_order(table, ["svc-g", "svc-b", "svc-a"]) == ["svc-c", "svc-d", "svc-e", "svc-f"]
    assert complete_order(table, list(reversed(table))) == []


# ---- 3. 端到端 + 契约 ----

def test_run_stage3_case_coarse_keeps_every_candidate_and_contract_holds():
    doc = _s2_doc()
    seen: list[str] = []

    def llm(p):
        seen.append(p)
        return REPLY, {"input_tokens": 800, "output_tokens": 60}
    d = run_stage3_case(doc, mode="coarse", model="fake", llm_fn=llm, k=5)
    assert d["schema"] == SHORTLIST_SCHEMA == "delta_rca.stage3.shortlist@v2" and d["mode"] == "coarse" and d["status"] == S3_OK
    assert d["table_services"] == doc["pool_services"]
    assert d["shortlist"] == [*MODEL_ORDER, "svc-c", "svc-f"]          # 漏排的按表内行序补在末尾：没有谁被淘汰
    assert d["appended"] == ["svc-c", "svc-f"] and d["repair"] == {"unknown": ["ghost"], "duplicates": 1}
    assert len(d["shortlist"]) == 7 and d["k"] == 5                    # 名单可以长于 k：k 只是交卷时的截断长度
    assert d["reasons"] == {"svc-a": "no change of its own listed", "svc-b": "up_status reached 0"}
    assert "ranking" not in d and d["table_view"] == "facts" and d["pool_services"] == doc["pool_services"]
    assert d["prompt_chars"] == len(seen[0]) and all(ord(ch) < 128 for ch in seen[0]) and seen[0].startswith(COARSE_HEAD)
    validate_shortlist(d, doc["pool_services"])
    require_preorder(d)
    rev = list(reversed(doc["pool_services"]))
    full = run_stage3_case(doc, mode="coarse", model="fake", llm_fn=_fake(rev), k=5)
    assert full["shortlist"] == rev and full["appended"] == [] and full["repair"] == {"unknown": [], "duplicates": 0}
    # 契约的否定面
    for bad in ({"shortlist": ["svc-a"] * 7},                             # 不是完整排列
                {"shortlist": d["shortlist"][:5], "appended": []},        # 淘汰了两个
                {"shortlist": [*d["shortlist"], "svc-g"]},                # 多一个
                {"appended": ["svc-g"]},                                  # 补位的必须是名单尾部
                {"appended": ["svc-f", "svc-c"]},                         # 必须按表内行序
                {"appended": "svc-c"}, {"table_services": ["ghost"]}, {"table_services": ["svc-a", "svc-a"]},
                {"table_services": []}, {"schema": "bogus"}):
        with pytest.raises(ValueError):
            validate_shortlist({**d, **bad}, doc["pool_services"])
    with pytest.raises(ValueError, match="完整排列"):
        require_preorder({**d, "shortlist": d["shortlist"][:5], "appended": []})
    with pytest.raises(ValueError, match="shortlist@v2"):
        require_preorder({**d, "schema": "delta_rca.stage3.shortlist@v1"})   # 砍到 k 行的旧版存档直接拒绝
    # 模型回了个终榜格式 → 解析失败如实入档（不兜底成名单）；表内有谁照实入档、名单为空
    bad = run_stage3_case(doc, mode="coarse", model="fake",
                          llm_fn=lambda p: ('{"ranking": ["svc-a"]}', {"input_tokens": 5}), k=5)
    assert bad["status"] == S3_PARSE_FAILED and bad["shortlist"] == [] and bad["appended"] == [] and bad["reasons"] == {}
    assert bad["table_services"] == doc["pool_services"] and "raw_head" in bad and bad["usage"] == {"in": 5, "out": 0}
    validate_shortlist(bad, doc["pool_services"])
    require_preorder(bad)
    with pytest.raises(ValueError):
        validate_shortlist({**bad, "shortlist": ["svc-a"]}, doc["pool_services"])
    with pytest.raises(ValueError):
        validate_shortlist({**bad, "appended": ["svc-a"]}, doc["pool_services"])

    # 传输异常不崩
    def boom(p):
        raise RuntimeError("timeout")
    fail = select_coarse_llm(doc, boom)
    assert fail["status"] == "S3_CALL_FAILED" and "timeout" in fail["error"] and fail["shortlist"] == []
    # 初排产物与终榜产物互相不可冒充
    assert (VALID_MODES == RANKING_MODES | SHORTLIST_MODES | FINE_MODES | FINE_MENU_MODES | HYPO_FINE_MODES | GAP_FINE_MODES | CAUSAL_FINE_MODES
            and SHORTLIST_MODES == frozenset({"coarse"}))
    with pytest.raises(ValueError, match="schema 不符"):
        validate_ranking(d, doc["pool_services"])
    with pytest.raises(ValueError, match="非法 mode"):
        validate_ranking({**d, "schema": "delta_rca.stage3.ranking@v1", "model": "x", "ranking": d["shortlist"]},
                         doc["pool_services"])
    one = run_stage3_case(doc, mode="llm", model="fake", llm_fn=lambda p: (json.dumps({"ranking": MODEL_ORDER}), {}), k=5)
    with pytest.raises(ValueError):
        validate_shortlist(one, doc["pool_services"])


def test_reader_modes_refuse_cut_archives_and_rank_the_whole_list():
    """精排在完整名单上定名次：榜的长度 = 名单人数（可以长于 k），全部候选的行都进了提示词；
    三个读名单的模式遇到旧版（砍到 k 行）存档一律 fail-fast。"""
    doc = _s2_doc()
    pre = run_stage3_case(doc, mode="coarse", model="fake", llm_fn=_fake(MODEL_ORDER), k=5)
    assert pre["appended"] == ["svc-c", "svc-f"] and pre["shortlist"][:5] == MODEL_ORDER
    seen: list[str] = []

    def llm(p):
        seen.append(p)
        return json.dumps({"ranking": list(reversed(pre["shortlist"])), "changes": "unchanged"}), {"input_tokens": 9, "output_tokens": 9}
    d = run_stage3_case(doc, mode="fine", model="fake", coarse_doc=pre, llm_fn=llm)
    assert d["status"] == S3_OK and d["shortlist"] == pre["shortlist"]
    assert d["ranking"] == list(reversed(pre["shortlist"])) and len(d["ranking"]) == 7 and d["k"] == 5
    assert all(f"\n{s} | " in seen[0] for s in pre["shortlist"])
    validate_fine(d, doc["pool_services"])
    old = {**pre, "schema": "delta_rca.stage3.shortlist@v1"}
    for mode in ("fine", HYPO_FINE_MODE, GAP_FINE_MODE, CAUSAL_FINE_MODE):
        with pytest.raises(ValueError, match="shortlist@v2"):
            run_stage3_case(doc, mode=mode, model="fake", coarse_doc=old, llm_fn=llm)


# ---- 4. 评测口径 ----

def test_coarse_eval_scores_list_coverage_and_preliminary_order():
    gt = {"session-1": "svc-a", "session-2": "svc-b", "session-3": "svc-d", "session-4": "svc-c", "session-5": "svc-a"}
    rec = lambda sid, sl, pool: {"session_id": sid, "status": "OK" if sl else "S3_PARSE_FAILED", "shortlist": sl,  # noqa: E731
                                 "pool_services": pool, "usage": {"in": 10, "out": 1}, "prompt_chars": 40}
    full = ["svc-a", "svc-b", "svc-d", "svc-e", "svc-f", "svc-g"]
    recs = [
        rec("session-1", ["svc-a", "svc-e", "svc-f", "svc-g", "svc-b"], full),   # 真因第 1
        rec("session-2", ["svc-e", "svc-f", "svc-b", "svc-g", "svc-a"], full),   # 真因第 3
        rec("session-3", ["svc-e", "svc-f", "svc-g", "svc-a", "svc-b"], full),   # 真因在池里但不在前 k
        rec("session-4", [], ["svc-e", "svc-f", "svc-g"]),                       # 真因不在池里
        rec("session-5", ["svc-e", "svc-f", "svc-g", "svc-a", "svc-b", "svc-d"], full),   # 长名单：真因在名单里（第 4），不在前 3
    ]
    r = score_shortlist(recs, gt, k=5)
    assert r["n"] == 5 and r["pool_hits"] == 4
    assert r["in_list"] == 3 and r["recall"] == 3                           # 名单覆盖 3；长名单里真因排第 4，也算进前 5
    assert r["recall_given_pool"] == pytest.approx(3 / 4)
    assert r["cover@1"] == 1 and r["cover@3"] == 2
    assert r["position"] == {1: 1, 3: 1, 4: 1}
    assert r["miss_in_pool"] == ["session-3"] and r["miss_not_in_pool"] == ["session-4"]
    assert r["status"] == {"OK": 4, "S3_PARSE_FAILED": 1} and r["tokens"] == {"in": 50, "out": 5}
    # 与基线配对：基线是终榜（ranking）或另一份粗选名单（shortlist）都行
    base = {"session-1": {"ranking": ["svc-e", "svc-f", "svc-g", "svc-b", "svc-c"], "shortlist": ["svc-e", "svc-f", "svc-g", "svc-b", "svc-c"]},
            "session-2": {"ranking": ["svc-b", "svc-e"], "shortlist": ["svc-e", "svc-f"]},
            "session-3": {"shortlist": ["svc-d", "svc-e"]}}
    cmp_ = compare_baseline(recs, base, gt, k=5)
    assert cmp_ == {"both": ["session-2"], "gained": ["session-1"], "lost": [], "neither": ["session-3"]}
    cmp_coarse = compare_baseline(recs[:3], base, gt, k=5, base_key="shortlist")
    assert cmp_coarse == {"both": [], "gained": ["session-1", "session-2"], "lost": ["session-3"], "neither": []}
