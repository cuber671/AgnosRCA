"""第三层精排（fine）单元测试（delta_rca；全离线，零 LLM / ES / Prom / GT）。

锁语义：
- 精排只在粗选名单内定名次：输入 = 粗选存档的有序名单（初步顺位）+ 入选理由 + 这几行在全表里的原文行
  （逐字节相同、按初步顺排列）；名单外的行不进提示词；不换人、不补人；
- 提示词立场 = 纠偏而非重洗（榜首先位的候选，行里没有破绽就保留；初步名次靠后本身不是压住它的理由）；
  判读原则与一次过堂共用前两条（字节级相同），第三条改为「名单内每个候选恰好列一次」；
  不强迫给每个候选写反对理由（M3 实测：105 → 83）；回复先出榜、后写改动说明；纯 ASCII、零判决词、零门槛；
- 解析与契约：终榜必须是名单的完整排列（无缺漏 / 无编造 / 无重复），否则 fail-visible，代码不兜底排序；
  粗选失败案不调模型、如实记 S3_NO_SHORTLIST；精排产物与粗选 / 终榜产物互相不可冒充；
- 评测口径：AC@1 / AC@3 / AC@5 / MRR@5（另给「真因进了名单」的条件分母）+ 逐案配对
  （升到第 1 = 挽回、掉出第 1 = 误杀、进出前三、原样不动）+ 与任一终榜运行同口径对照。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.archive.fine_eval import autopsy, compare_baseline, score_fine                 # noqa: E402
from delta_rca.policy import ZERO_DIP                                                        # noqa: E402
from delta_rca.stage2_distill import table as T                                              # noqa: E402
from delta_rca.archive.coarse import shortlist_doc                                     # noqa: E402
from delta_rca.stage3_rerank.contract import (                                               # noqa: E402
    CAUSAL_FINE_MODES,
    FINE_MENU_MODES, FINE_MODES, FINE_SCHEMA, GAP_FINE_MODES, HYPO_FINE_MODES, RANKING_MODES, SHORTLIST_MODES, VALID_MODES,
    validate_fine,
    validate_ranking, validate_shortlist,
)
from delta_rca.archive.fine import (                                                   # noqa: E402
    CHANGES_CHARS, DIRECTNESS_NOTE, FINE_HEAD, build_fine_prompt, build_fine_table, correction_rule, fine_rule,
    parse_fine, rerank_fine_llm,
)
from delta_rca.archive.legacy_rules import RULE_CHANGE_VS_BACKGROUND, RULE_PROPAGATION_DIRECTION  # noqa: E402
from delta_rca.stage3_rerank.prompt import build_rerank_table                              # noqa: E402
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED           # noqa: E402
from delta_rca.archive.run_stage3_legacy import run_stage3_case                               # noqa: E402

VERDICT_WORDS = ("NEW", "SURGE", "ZERO_DIP", "SATURATION", "DROP", "CHRONIC", "QUIET", "NO_DATA", "FLAT",
                 "STRONG_DELTA", "MODERATE_DELTA", "VICTIM_ONLY", "pre-existing", "mild-rise",
                 "rate-insignificant", "no-baseline", "in_err", "out_err", "own_NEW", "UP", "DOWN")


def _verdict_hits(text: str) -> list[str]:
    hits = [w for w in VERDICT_WORDS if re.search(rf"(?<![A-Za-z_]){re.escape(w)}(?![A-Za-z_])", text)]
    return hits + (["chronic"] if "chronic" in text.lower() else [])


def _met(sig, base, fault, change, **extra):
    d = {"signal": sig, "unit": "", "modality": "metric", "status": "CHANGED", "base": base, "fault": fault,
         "ratio": fault / base if base else None, "change": change, "from_zero": False}
    d.update(extra)
    return d


def _dip(sig="up_status"):
    return {"signal": sig, "unit": "bool", "modality": "metric", "status": ZERO_DIP, "base": 1.0, "fault": 0.0,
            "fault_min": 0.0, "fault_max": 0.0, "ratio": 0.0, "change": -1.0, "from_zero": False}


def _edge(caller, callee, base=100, fault=500, change=4.0, **extra):
    e = {"caller": caller, "callee": callee, "kind": "latency", "unit": "ms", "status": "CHANGED",
         "base": base, "fault": fault, "ratio": fault / base, "change": change, "from_zero": False}
    e.update(extra)
    return e


def _cand(svc, own=(), e_in=(), e_out=()):
    return {
        "service": svc, "role": "business",
        "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                   "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2, "topo_tag": "origin-like"},
        "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": 4 + len(own),
        "own_deltas": list(own), "magnitudes": {s["signal"]: s["change"] for s in own},
        "edges_in_new": list(e_in), "edges_out_new": list(e_out),
    }


def _s2_doc():
    cands = [
        _cand("svc-a", own=[_met("http_latency_p95", 0.5, 4.7, 8.1)], e_out=[_edge("svc-a", "svc-c", change=12.0)]),
        _cand("svc-b", own=[_dip()], e_in=[_edge("svc-a", "svc-b", kind="error")]),
        _cand("svc-c", own=[_met("threads_running", 10.0, 30.0, 2.0)], e_in=[_edge("svc-a", "svc-c", change=12.0)]),
        _cand("svc-d"),
        _cand("svc-e", own=[_met("cpu_throttling", 0.0, 0.06, 0.06, from_zero=True)]),
        _cand("svc-f", own=[_met("http_error_rate", 0.01, 0.05, 4.3)], e_out=[_edge("svc-f", "svc-a")]),
        _cand("svc-g"),
    ]
    return {
        "session_id": "session-888888",
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": 6, "k": len(cands),
        "stage1_gates": {"agree_top1": False, "n_paths_top1": 1},
        "stage1_prior_order": [c["service"] for c in cands],
        "pool_services": [c["service"] for c in cands],
        "added_services": [], "candidates": cands,
        "active_edges": [], "edge_magnitudes": {}, "flat_total": 0,
        "config": {"guardrails": {"min_points": 2}},
    }


# 初步顺位故意与池序不同：svc-f 不在名单里
SHORTLIST = ["svc-a", "svc-d", "svc-g", "svc-b", "svc-e"]
FINAL = ["svc-b", "svc-a", "svc-e", "svc-g", "svc-d"]
REASONS = {"svc-a": "http_latency_p95 rose 8.1x scale", "svc-b": "up_status reached 0",
           "svc-e": "cpu_throttling appeared from 0"}
_ROW = re.compile(r"^svc-[a-z] \| ")


def _coarse(doc, **over):
    # 初排存档按 shortlist@v2 造：名单 = 表内全部候选（夹具里把 SHORTLIST 当作「表内有谁」）；精排函数只吃名单，不看表的大小
    res = {"table_order": "pool", "table_view": "facts", "prompt_chars": 10, "table_chars": 10,
           "status": S3_OK, "table_services": SHORTLIST, "shortlist": SHORTLIST, "appended": [],
           "repair": {"unknown": [], "duplicates": 0}, "reasons": REASONS, "usage": {}}
    res.update(over)
    return shortlist_doc(doc, res, model="fake", k=5)


# ---- 1. 提示词 ----

def test_fine_prompt_shows_only_shortlisted_rows_verbatim_in_preliminary_order():
    doc = _s2_doc()
    full_lines = build_rerank_table(doc)["text"].splitlines()
    ft = build_fine_table(doc, SHORTLIST)
    p = build_fine_prompt(ft["text"], SHORTLIST, REASONS)
    assert all(ord(ch) < 128 for ch in p) and p.startswith(FINE_HEAD) and ft["chars"] == len(ft["text"])
    fine_rows = [l for l in ft["text"].splitlines() if _ROW.match(l)]
    assert [r.split(" | ")[0] for r in fine_rows] == SHORTLIST           # 按初步顺排列，不是池序
    by_svc = {l.split(" | ")[0]: l for l in full_lines if _ROW.match(l)}
    assert all(r == by_svc[r.split(" | ")[0]] for r in fine_rows)         # 行文与全表逐字节相同（含第 9 列小注）
    assert not any(l.startswith("svc-f | ") for l in ft["text"].splitlines())   # 名单外的行不进提示词
    assert T.TABLE_HEADER in ft["text"] and T.TABLE_LEGEND in ft["text"]  # 表头 + 图例照搬，列可读
    t = ft["text"]
    assert t.index("Fault window ") == 0 and t.index(T.TABLE_HEADER) < t.index(T.TABLE_LEGEND) < t.index(fine_rows[0])
    for bad in (["svc-a", "ghost"], ["svc-a", "svc-a"], []):
        with pytest.raises(ValueError):
            build_fine_table(doc, bad)


def test_fine_prompt_corrects_the_preliminary_order_without_forcing_counter_arguments():
    p = build_fine_prompt("TABLE", SHORTLIST, REASONS)
    low = p.lower()
    # 初步顺位 + 粗选给出的入选事实，逐条可对上
    assert "\n1. svc-a: http_latency_p95 rose 8.1x scale" in p and "\n5. svc-e: cpu_throttling appeared from 0" in p
    bare = build_fine_prompt("TABLE", ["svc-a"], {})
    assert "\n1. svc-a\n" in bare                                     # 没有理由时只列名字
    # 粗选理由是模型写的：排版符号换成 ASCII 写法、换不掉的去掉、换行压平——提示词保持纯 ASCII
    typed = build_fine_prompt("TABLE", ["svc-a"], {"svc-a": "a→b – c’s\n中文", "svc-f": "ZEBRA"})
    assert "\n1. svc-a: a->b - c's\n" in typed and all(ord(ch) < 128 for ch in typed) and "ZEBRA" not in typed
    # 判读原则前两条与一次过堂字节级相同；第三条是精排自己的立场
    assert RULE_CHANGE_VS_BACKGROUND in p and RULE_PROPAGATION_DIRECTION in p
    assert p.index(RULE_CHANGE_VS_BACKGROUND) < p.index(RULE_PROPAGATION_DIRECTION) < low.index("3. correct the preliminary order")
    for must in ("correct that order", "not to reshuffle", "correct the preliminary order, do not reshuffle it",
                 "keep a candidate where the first pass put it unless", "no reason to keep a candidate down",
                 "all 5 listed candidates, each exactly once", "most likely root cause first",
                 # 直接性由调用方向与事件事实决定，不由连续量的幅度决定（fine_menu 验尸 21 案的教训，批 delta-fine-menu-v2）
                 "directness is decided by the direction of changed calls",
                 "never by the size of continuous numbers",
                 "a larger figure alone is no reason to swap them"):
        assert must in low, must
    for gone in ("against", "rebuttal", "contenders", "ruled_out", "threshold", "listwise"):
        assert gone not in low, gone                                  # 不强迫写反对理由、不带门槛、不借旧变体
    assert _verdict_hits(p) == []
    # 回复格式：榜在前（不受已生成文本影响），改动说明在后
    assert p.index('"ranking"') < p.index('"changes"') and '"<service5>"' in p and '"<service6>"' not in p
    assert "put unchanged if you kept the preliminary order" in low
    p3 = build_fine_prompt("TABLE", SHORTLIST[:3], {})
    assert "all 3 listed candidates" in p3 and '"<service3>"' in p3 and '"<service4>"' not in p3


# ---- 2. 解析 ----

def test_parse_fine_requires_a_full_permutation_of_the_shortlist():
    txt = ('```json\n{"ranking": ["service-Svc_B", "svc-e", "svc-a", "svc-g", "svc-d"], '
           '"changes": " svc-b to the top: up_status reached 0 "}\n```')
    rk, ch = parse_fine(txt, SHORTLIST)
    assert rk == ["svc-b", "svc-e", "svc-a", "svc-g", "svc-d"] and ch == "svc-b to the top: up_status reached 0"
    for bad in ('{"ranking": ["svc-a", "svc-d", "svc-g", "svc-b"]}',                     # 缺一个
                '{"ranking": ["svc-a", "svc-d", "svc-g", "svc-b", "svc-e", "svc-f"]}',    # 编造名单外的
                '{"ranking": ["svc-a", "svc-d", "svc-g", "svc-b", "svc-b"]}',             # 重复即缺漏
                '{"ranking": ["svc-a", "svc-d", "svc-g", "svc-b", "ghost"]}',
                '{"shortlist": ["svc-a", "svc-d", "svc-g", "svc-b", "svc-e"]}',          # 粗选格式不能冒充终榜
                '{"ranking": []}', "no json"):
        with pytest.raises(ValueError):
            parse_fine(bad, SHORTLIST)
    chatty = 'note {"x": 1}\n{"ranking": ["svc-a", "svc-d", "svc-g", "svc-b", "svc-e"]}'
    assert parse_fine(chatty, SHORTLIST) == (SHORTLIST, "")            # 前文夹带片段仍取末尾合法对象；没写说明即为空
    _, long = parse_fine(json.dumps({"ranking": SHORTLIST, "changes": "x" * (CHANGES_CHARS + 300)}), SHORTLIST)
    assert long == "x" * CHANGES_CHARS


# ---- 3. 端到端 + 契约 ----

def test_run_stage3_case_fine_end_to_end_and_contracts_separate_fine_from_shortlist_and_ranking():
    doc = _s2_doc()
    coarse = _coarse(doc)
    seen: list[str] = []

    def llm(p):
        seen.append(p)
        return json.dumps({"ranking": FINAL, "changes": "svc-b to the top: up_status reached 0"}), {
            "input_tokens": 700, "output_tokens": 90}

    d = run_stage3_case(doc, mode="fine", model="fake", llm_fn=llm, coarse_doc=coarse)
    assert d["schema"] == FINE_SCHEMA and d["mode"] == "fine" and d["status"] == S3_OK and d["model"] == "fake"
    assert d["shortlist"] == SHORTLIST and d["ranking"] == FINAL                # 名单原样保留 = 初步顺位
    assert d["changes"] == "svc-b to the top: up_status reached 0"
    assert d["pool_services"] == doc["pool_services"] and d["k"] == 5 and d["coarse_status"] == S3_OK
    assert d["llm_calls"] == 1 and d["usage"] == {"in": 700, "out": 90} and d["table_view"] == "facts"
    assert d["prompt_chars"] == len(seen[0]) and d["table_chars"] == len(build_fine_table(doc, SHORTLIST)["text"])
    assert all(ord(ch) < 128 for ch in seen[0]) and seen[0].startswith(FINE_HEAD)
    assert "svc-f | " not in seen[0]
    # 主线纯精排发出去的第三条原则 = 首版原文（批 delta-coarse-nocut 订正）：对着 21 个错案加的「事件 > 幅度」一句不带进来，
    # 与存档 94 那次、因果假设精排、先出榜后补缺口逐字节相同——名单变长是相对 94 那次唯一的改动；那句只留在两步主线
    assert DIRECTNESS_NOTE not in seen[0] and correction_rule(len(SHORTLIST), directness=False) in seen[0]
    assert seen[0] == build_fine_prompt(build_fine_table(doc, SHORTLIST)["text"], SHORTLIST, REASONS, directness=False)
    assert DIRECTNESS_NOTE in build_fine_prompt("TABLE", SHORTLIST, REASONS)       # 默认带那句 = 两步主线第 2 步的原文不动
    validate_fine(d, doc["pool_services"])
    # 三份产物互相不可冒充
    assert (VALID_MODES == RANKING_MODES | SHORTLIST_MODES | FINE_MODES | FINE_MENU_MODES | HYPO_FINE_MODES | GAP_FINE_MODES | CAUSAL_FINE_MODES
            and FINE_MODES == frozenset({"fine"}))
    with pytest.raises(ValueError, match="schema 不符"):
        validate_shortlist(d, doc["pool_services"])
    with pytest.raises(ValueError, match="schema 不符"):
        validate_ranking(d, doc["pool_services"])
    with pytest.raises(ValueError, match="非法 mode"):
        validate_fine({**d, "mode": "coarse"})
    with pytest.raises(ValueError, match="非法 status"):
        validate_fine({**d, "status": "S3_GATED"})
    # 终榜必须是名单的完整排列；名单仍须是池内、不重复
    for bad in (FINAL[:4], FINAL + ["svc-f"], FINAL[:4] + [FINAL[0]], ["ghost"] * 5, "svc-b"):
        with pytest.raises(ValueError):
            validate_fine({**d, "ranking": bad}, doc["pool_services"])
    for bad_sl in (["ghost"], ["svc-a", "svc-a"], SHORTLIST + ["svc-f"]):
        with pytest.raises(ValueError):
            validate_fine({**d, "shortlist": bad_sl, "ranking": []}, doc["pool_services"])
    with pytest.raises(ValueError, match="但 ranking 非空"):
        validate_fine({**d, "status": S3_PARSE_FAILED}, doc["pool_services"])     # 失败态不许带着榜
    # 模型漏了一个 → 解析失败如实入档，不由代码照初步顺位补位
    miss = run_stage3_case(doc, mode="fine", model="fake", coarse_doc=coarse,
                           llm_fn=lambda p: ('{"ranking": ["svc-a", "svc-d", "svc-g", "svc-b"]}', {"input_tokens": 5}))
    assert miss["status"] == S3_PARSE_FAILED and miss["ranking"] == [] and "changes" not in miss
    assert miss["usage"] == {"in": 5, "out": 0} and "raw_head" in miss and "完整排列" in miss["error"]
    validate_fine(miss, doc["pool_services"])
    # 粗选失败案：没有名单可排，不调模型
    empty = _coarse(doc, status=S3_PARSE_FAILED, shortlist=[], reasons={}, usage={"in": 5, "out": 0})

    def never(p):
        raise AssertionError("粗选失败案不应调用模型")

    nod = run_stage3_case(doc, mode="fine", model="fake", llm_fn=never, coarse_doc=empty)
    assert nod["status"] == "S3_NO_SHORTLIST" and nod["ranking"] == [] and nod["shortlist"] == []
    assert nod["llm_calls"] == 0 and nod["usage"] == {} and nod["prompt_chars"] == 0
    validate_fine(nod, doc["pool_services"])
    # 入参不对直接报错；传输异常不崩
    with pytest.raises(ValueError, match="coarse_doc"):
        run_stage3_case(doc, mode="fine", model="fake", llm_fn=never)
    with pytest.raises(ValueError, match="session"):
        rerank_fine_llm(doc, {**coarse, "session_id": "session-000000"}, never)
    with pytest.raises(ValueError, match="候选池外|完整排列"):
        rerank_fine_llm(doc, {**coarse, "shortlist": ["ghost"]}, never)

    def boom(p):
        raise RuntimeError("timeout")

    fail = rerank_fine_llm(doc, coarse, boom)
    assert fail["status"] == S3_CALL_FAILED and fail["ranking"] == [] and "timeout" in fail["error"]
    # 一次过堂 / 粗选产物都不能顶着精排契约过关
    ok = run_stage3_case(doc, mode="llm", model="fake",
                         llm_fn=lambda p: (json.dumps({"ranking": SHORTLIST}), {}), k=5)
    with pytest.raises(ValueError):
        validate_fine(ok, doc["pool_services"])
    with pytest.raises(ValueError):
        validate_fine(coarse, doc["pool_services"])


# ---- 4. 评测口径 ----

def _rec(sid, sl, rk, gt_svc_pool=("svc-a", "svc-b", "svc-c", "svc-d", "svc-e", "svc-f", "svc-g"), status=None):
    return {"session_id": sid, "status": status or ("OK" if rk else S3_PARSE_FAILED), "shortlist": sl, "ranking": rk,
            "pool_services": list(gt_svc_pool), "usage": {"in": 10, "out": 2}, "prompt_chars": 40}


def test_fine_eval_scores_ac_mrr_and_paired_moves_against_the_preliminary_order():
    gt = {"session-1": "svc-a", "session-2": "svc-b", "session-3": "svc-d", "session-4": "svc-c", "session-5": "svc-a",
          "session-6": "svc-f", "session-7": "svc-b", "session-8": "svc-d", "session-9": "svc-c"}
    recs = [
        _rec("session-1", ["svc-a", "svc-b", "svc-c"], ["svc-a", "svc-b", "svc-c"]),                  # 守住第 1，原样不动
        _rec("session-2", ["svc-a", "svc-b", "svc-c", "svc-d"], ["svc-b", "svc-a", "svc-d", "svc-c"]),  # 第 2 → 第 1
        _rec("session-3", ["svc-a", "svc-b", "svc-c", "svc-d"], ["svc-a", "svc-b", "svc-c", "svc-d"]),  # 第 4 没动
        _rec("session-4", ["svc-c", "svc-a", "svc-b"], ["svc-a", "svc-b", "svc-c"]),                  # 第 1 → 第 3
        _rec("session-5", ["svc-a", "svc-b", "svc-c"], ["svc-b", "svc-c", "svc-a"]),                  # 第 1 → 第 3
        _rec("session-6", ["svc-a", "svc-b", "svc-c"], ["svc-a", "svc-b", "svc-c"]),                  # 真因不在名单
        _rec("session-7", ["svc-a", "svc-b", "svc-c"], []),                                            # 精排解析失败
        _rec("session-8", ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"], ["svc-d", "svc-a", "svc-b", "svc-c", "svc-e"]),
        _rec("session-9", ["svc-c", "svc-a", "svc-b", "svc-d", "svc-e"], ["svc-a", "svc-b", "svc-d", "svc-c", "svc-e"]),
    ]
    r = score_fine(recs, gt, k=5)
    assert r["n"] == 9 and r["status"] == {"OK": 8, S3_PARSE_FAILED: 1}
    # AC@5 = 真因进了名单且精排没失败的案（精排只换顺序，进名单即在前 5）
    assert (r["ac@1"], r["ac@3"], r["ac@5"]) == (3, 5, 7)
    assert r["mrr@5"] == round((1 + 1 + 1 / 4 + 1 / 3 + 1 / 3 + 1 + 1 / 4) / 9, 4)
    assert r["given_shortlist"]["n"] == 8 and r["given_shortlist"]["ac@5"] == 7
    assert r["given_shortlist"]["ac@1"] == 3 and r["given_shortlist"]["ac@3"] == 5
    assert r["prelim_position"] == {1: 4, 2: 2, 4: 2} and r["position"] == {1: 3, 3: 2, 4: 2}
    p = r["paired"]
    assert (p["kept_top1"], p["to_top1"], p["off_top1"], p["net_top1"]) == (1, 2, 3, -1)
    assert (p["into_top3"], p["out_of_top3"], p["unchanged"]) == (1, 1, 2)
    assert r["ids"]["to_top1"] == ["session-2", "session-8"] and r["ids"]["off_top1"] == ["session-4", "session-5", "session-9"]
    assert r["ids"]["out_of_top3"] == ["session-9"] and r["ids"]["kept_top1"] == ["session-1"]
    assert r["ids"]["not_in_shortlist"] == ["session-6"] and r["ids"]["failed"] == ["session-7"]
    assert r["tokens"] == {"in": 90, "out": 18} and r["prompt_chars"] == 360
    # 与任一终榜运行同口径对照：只比「真因进了名单、且基线也有该案」的案
    base = {"session-1": {"ranking": ["svc-a", "svc-b", "svc-c"]},            # 两边都对
            "session-2": {"ranking": ["svc-a", "svc-b", "svc-c", "svc-d"]},   # 精排对、一次过堂错
            "session-3": {"ranking": ["svc-d", "svc-a", "svc-b", "svc-c"]},   # 一次过堂对、精排错
            "session-4": {"ranking": ["svc-a", "svc-b", "svc-c"]},            # 两边都错
            "session-5": {"ranking": ["svc-a", "svc-b", "svc-c"]},            # 一次过堂对、精排错
            "session-6": {"ranking": ["svc-f", "svc-a", "svc-b"]},            # 真因不在精排名单，不比
            "session-7": {"ranking": ["svc-a", "svc-b", "svc-c"]},            # 精排失败：一次过堂对、精排错
            "session-8": {"ranking": ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"]},   # 精排对、一次过堂错
            "session-9": {"ranking": ["svc-c", "svc-a", "svc-b", "svc-d", "svc-e"]},   # 一次过堂对、精排错
            "session-99": {"ranking": ["svc-a"]}}                             # 精排没有的案，不比
    c = compare_baseline(recs, base, gt, k=5)
    assert c["n"] == 8 and (c["fine_ac@1"], c["base_ac@1"], c["fine_ac@3"], c["base_ac@3"]) == (3, 4, 5, 7)
    assert c["fine_only_top1"] == ["session-2", "session-8"] and c["base_only_top1"] == ["session-3", "session-5", "session-9"]


def test_fine_eval_autopsy_states_facts_of_mis_killed_cases(capsys, tmp_path):
    doc = _s2_doc()
    doc["session_id"] = "session-000004"
    (tmp_path / "session-000004.json").write_text(json.dumps(doc), encoding="utf-8")
    fine = _rec("session-000004", ["svc-a", "svc-d", "svc-g", "svc-b", "svc-e"], ["svc-a", "svc-b", "svc-e", "svc-g", "svc-d"])
    fine["changes"] = "no position changed"
    coarse = {"session-000004": {"shortlist": fine["shortlist"], "reasons": {"svc-b": "up_status reached 0"}}}
    autopsy(["session-000004"], tmp_path, {"session-000004": fine}, coarse, {"session-000004": "svc-b"})
    out = capsys.readouterr().out
    assert "初步第 4 → 最终第 2" in out and "健康量表触 0" in out and "排在真因前面的：svc-a" in out
    assert "svc-a -> svc-b" in out and "no position changed" in out and "up_status reached 0" in out
