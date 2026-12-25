"""消融臂 w/ Sig-Filter（ablations/sig_filter.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 开关关着（min_z=None）：表与提示词和正式路径 build_rerank_table / build_rerank_prompt 逐字节相同，
   不带追加栏、带告警规则栏、带三模态栏三种情形都一样；
2. 开着：只有第 6 列的可比段变——显著性不到门槛的可比事实不列、条数并进尾注；状态事件、从零出现、算不出显著性的
   事实照列；第 5 列计数、其余各列、表头图例、追加栏逐字节不动；输入的第二层产物不被改动；
3. 装填顺序不变：被筛掉的只会是排在后面的事实，腾出的空间只让「算不出显著性」的那类多露面；
4. 门槛没有默认值，只能由驱动传入；行的版式拆不出第 6 列、或没筛却与正式路径不同，一律报错；
5. 静态锁：模块零浮点字面量、零案号。
"""
from __future__ import annotations

import copy
import io
import re
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

from delta_rca.ablations import frozen_inputs as FI                                            # noqa: E402
from delta_rca.ablations import sig_filter as S                                                 # noqa: E402
from delta_rca.stage2_distill import table as T                                                 # noqa: E402
from delta_rca.stage3_rerank import routing as R                                                 # noqa: E402
from delta_rca.stage3_rerank.prompt import build_rerank_prompt, build_rerank_table                 # noqa: E402

T_MIN = 1.5          # 与 DecompRCA 式「1.5σ」同值的门槛；只出现在测试里，模块自己不带默认值


# ---------- 合成事实 ----------

def _metric(sig, base, fault, sd):
    chg = (fault - base) / max(abs(base), sd)                   # z = |fault - base| / sd
    return {"signal": sig, "modality": "metric", "tier": "primary", "unit": "s", "status": "CHANGED",
            "base": base, "fault": fault, "base_std": sd, "fault_max": fault, "fault_min": fault,
            "ratio": round(fault / base, 2), "delta": fault - base, "change": round(chg, 4),
            "magnitude": round(abs(chg), 4)}


def _metric_no_sd(sig, base, fault):                             # 没有基线离散度：算不出显著性
    return {"signal": sig, "modality": "metric", "tier": "primary", "unit": "s", "status": "CHANGED",
            "base": base, "fault": fault, "base_std": None, "fault_max": fault, "fault_min": fault,
            "ratio": round(fault / base, 2), "delta": fault - base, "change": round((fault - base) / base, 4),
            "magnitude": round((fault - base) / base, 4)}


def _count(sig, base, fault, z):                                 # 计数事实：泊松 z 是产物里入档的数
    return {"signal": sig, "modality": "log", "tier": "context", "unit": "docs", "status": "CHANGED",
            "base": base, "fault": fault, "ratio": round(fault / base, 2), "delta": fault - base, "z": z,
            "magnitude": round(abs(fault - base) / base, 4), "from_zero": False}


def _agg(sig, base, fault):                                      # 聚合标量：没有分布，没有 z
    return {"signal": sig, "modality": "trace", "tier": "primary", "unit": "ms", "status": "CHANGED",
            "base_ms": base, "fault_ms": fault, "ratio": round(fault / base, 2), "delta_ms": fault - base,
            "change": round((fault - base) / base, 4), "magnitude": round(abs((fault - base) / base), 4)}


def _from_zero(sig, fault):
    return {"signal": sig, "modality": "metric", "tier": "primary", "unit": "count", "status": "CHANGED",
            "from_zero": True, "base": 0.0, "fault": fault, "base_std": None, "fault_max": fault, "fault_min": fault,
            "ratio": None, "delta": fault, "change": None, "magnitude": None}


def _zero_dip():
    return {"signal": "sig_up", "tier": "primary", "unit": "bool", "modality": "metric", "status": "ZERO_DIP",
            "base": 1.0, "fault": 0.5, "fault_min": 0.0, "fault_max": 1.0, "ratio": 0.5, "change": -0.5, "magnitude": 1.0}


def _cand(svc, own):
    return {
        "service": svc, "role": "business",
        "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                   "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2, "topo_tag": "origin-like"},
        "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": len(own) + 3,
        "own_deltas": list(own), "magnitudes": {s["signal"]: s.get("magnitude") for s in own},
        "edges_in_new": [], "edges_out_new": [],
    }


def _doc(cands, sid="session-999990"):
    return {
        "session_id": sid,
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": len(cands), "k": len(cands), "stage1_gates": {},
        "stage1_prior_order": [c["service"] for c in cands],
        "pool_services": [c["service"] for c in cands], "added_services": [], "candidates": cands,
        "active_edges": [], "edge_magnitudes": {}, "flat_total": 4, "config": {"guardrails": {"min_points": 2}},
    }


RICH = [                                        # 显著性：m_hi 4.0、m_edge 恰好 1.5、warn_logs 2.97、m_lo 0.25、error_logs 0.1
    _zero_dip(), _metric("m_hi", 1.0, 1.2, 0.05), _metric("m_edge", 1.0, 1.75, 0.5), _metric("m_lo", 10.0, 10.5, 2.0),
    _count("error_logs", 100, 101, 0.1), _count("warn_logs", 100, 130, 2.97), _agg("dep_trace_p95", 100.0, 150.0),
    _metric_no_sd("m_nosd", 2.0, 2.5), _from_zero("new_err", 5.0),
]
CELLSETS = {
    None: None,
    "alert_rules": {"enrichment": R.ENRICH_ALERT_RULES, "rule_cells": {s: "HighLatency(x2)" for s in ("svc-a", "svc-b", "svc-c")}},
    "multimodal": {"enrichment": R.ENRICH_MULTIMODAL,
                   "sweep_cells": {s: "raw_q 1->5 (4x; z3.2)" for s in ("svc-a", "svc-b", "svc-c")},
                   "log_cells": {s: "none" for s in ("svc-a", "svc-b", "svc-c")},
                   "call_cells": {s: "none" for s in ("svc-a", "svc-b", "svc-c")}},
}


@pytest.fixture()
def doc():
    return _doc([_cand("svc-a", RICH),
                 _cand("svc-b", [_metric("m_lo2", 1.0, 1.1, 1.0), _count("error_logs", 100, 101, 0.1)]),
                 _cand("svc-c", [_metric("m_hi2", 1.0, 2.0, 0.1)])])


def _rows(text):
    lines = text.split("\n")
    return lines[:3], lines[3:-1], lines[-1]


# ---------- 1：开关关着逐字节相同 ----------

@pytest.mark.parametrize("kind", list(CELLSETS))
def test_switch_off_is_byte_identical(doc, kind):
    cells = CELLSETS[kind]
    base = build_rerank_table(doc, branch_cells=cells)
    got = S.sig_filter_table(doc, min_z=None, branch_cells=cells)
    assert (got["text"], got["chars"], got["est_tokens"]) == (base["text"], base["chars"], base["est_tokens"])
    prompt, tbl = S.sig_filter_prompt(doc, min_z=None, k=5, branch_cells=cells)
    assert prompt == build_rerank_prompt(base["text"], 5) and tbl["text"] == base["text"]
    assert got["n_filtered"] == 0 and got["rows_filtered"] == 0


# ---------- 2：开着只动第 6 列的可比段 ----------

@pytest.mark.parametrize("kind", list(CELLSETS))
def test_switch_on_changes_only_the_comparable_part_of_column_6(doc, kind):
    cells = CELLSETS[kind]
    frozen = copy.deepcopy(doc)
    base_head, base_rows, base_tail = _rows(build_rerank_table(doc, branch_cells=cells)["text"])
    got = S.sig_filter_table(doc, min_z=T_MIN, branch_cells=cells)
    head, rows, tail = _rows(got["text"])
    assert head == base_head and tail == base_tail                  # 窗口行、表头、图例、平线计数不动
    assert doc == frozen                                            # 输入的第二层产物不被改动
    for b, g in zip(base_rows, rows):
        b, g = b.split(" | "), g.split(" | ")
        assert len(b) == len(g) == 9 + (0 if cells is None else (1 if kind == "alert_rules" else 3))
        assert [x for i, x in enumerate(b) if i != 5] == [x for i, x in enumerate(g) if i != 5]   # 除第 6 列外逐字节相同
    a, b, c = (r.split(" | ")[5] for r in rows)
    # svc-a：不到门槛的 m_lo / error_logs 不列，条数并进尾注；其余照列，顺序与正式路径同一套
    assert "[reached 0] sig_up" in a and "m_hi 1->1.2s" in a and "m_edge 1->1.75s" in a and "warn_logs" in a
    assert "dep_trace_p95" in a and "m_nosd" in a and "[from 0] new_err 0->5count" in a
    assert not re.search(r"\bm_lo ", a) and "error_logs" not in a
    assert not a.endswith("(+2 less significant not listed)")        # 尾注跟在可比段后面，从零出现仍排在最后
    assert "(+2 less significant not listed); [from 0] new_err" in a
    # svc-b：可比事实全不到门槛 → 只剩尾注；svc-c：没有可筛的 → 与正式路径逐字相同
    assert b == "(+2 less significant not listed)"
    assert c == T._own_cell(doc["candidates"][2])
    st = {k: got[k] for k in S.ROW_STATS}
    assert st["n_comparable"] == 10 and st["n_no_z"] == 2 and st["n_filtered"] == 4
    assert st["rows"] == 3 and st["rows_filtered"] == 2 and st["rows_without_comparable"] == 1
    assert st["n_filtered_visible"] == 4                             # 这一行的可比事实本来都列得下
    assert st["n_listed_before"] == 10 and st["n_listed_after"] == 6 and st["n_no_z_listed_change"] == 0
    assert st["rows_truncated_before"] == st["rows_truncated_after"] == 0
    assert R.classify_structure(doc)["route"] == R.ROUTE_STATE_EVENT  # 状态事件都留着，分流不变


def test_threshold_decides_what_is_listed(doc):
    got = S.sig_filter_table(doc, min_z=3.0)                          # m_hi 4.0 留下；m_edge 1.5、warn_logs 2.97 被筛
    a = got["text"].split("\n")[3].split(" | ")[5]
    assert "m_hi 1->1.2s" in a and "m_edge" not in a and "warn_logs" not in a
    assert "(+4 less significant not listed); [from 0] new_err" in a
    assert got["n_filtered"] == 4 + 2 and got["rows_without_comparable"] == 1
    at_edge = S.sig_filter_table(doc, min_z=T_MIN)                    # 恰好等于门槛的留下
    assert "m_edge 1->1.75s" in at_edge["text"].split("\n")[3].split(" | ")[5]


def test_threshold_has_no_default(doc):
    with pytest.raises(TypeError):
        S.sig_filter_table(doc)


# ---------- 3：装填顺序不变，腾出的空间只让算不出显著性的多露面 ----------

def test_freed_budget_only_shows_more_no_z_facts():
    own = ([_metric(f"lo_name_{i}", 10.0, 10.5, 2.0) for i in range(6)]        # z 都是 0.25，文本较长
           + [_agg(f"dep_trace_p9{i}_longname", 100.0, 150.0) for i in range(3)])   # 算不出显著性，排在最后
    d = _doc([_cand("svc-a", own)])
    before = T._own_cell(d["candidates"][0])
    assert "(+2 less significant not listed)" in before                 # 正式路径：预算截掉 2 条聚合标量
    got = S.sig_filter_table(d, min_z=T_MIN)
    after = got["text"].split("\n")[3].split(" | ")[5]
    assert all(f"dep_trace_p9{i}_longname" in after for i in range(3))   # 低显著的不占位后三条都露面
    assert "lo_name_" not in after and "(+6 less significant not listed)" in after
    assert got["n_filtered_visible"] == 6 and got["n_no_z_listed_change"] == 2
    assert (got["rows_truncated_before"], got["rows_truncated_after"]) == (1, 0)
    assert got["n_listed_before"] == 7 and got["n_listed_after"] == 3


# ---------- 4：版式不对就报错 ----------

def test_row_that_cannot_be_split_is_rejected():
    d = _doc([_cand("svc | odd", [_metric("m_lo", 10.0, 10.5, 2.0)])])       # 服务名里带列分隔符
    with pytest.raises(ValueError, match="拆不出第 6 列"):
        S.sig_filter_table(d, min_z=T_MIN)
    assert S.sig_filter_table(d, min_z=None)["text"] == build_rerank_table(d)["text"]   # 开关关着不受影响


def test_mirror_of_the_main_cell_is_checked_on_every_unfiltered_row(doc, monkeypatch):
    real = S._own_cell
    monkeypatch.setattr(S, "_own_cell", lambda cand, t: (real(cand, t)[0] + " ", real(cand, t)[1]))
    with pytest.raises(ValueError, match="未筛却与正式路径不同"):         # 没筛的那一行必须与正式路径逐字相同
        S.sig_filter_table(doc, min_z=T_MIN)


# ---------- 体检入口 ----------

def test_precheck_only_aggregates(doc):
    inputs = SimpleNamespace(
        manifest={"run_config": {"k": 5, "variant": "listwise", "table_order": "pool"}},
        session_ids=["session-999990"],
        stage2_doc=lambda sid: doc, branch_cells=lambda sid: CELLSETS["multimodal"],
        route_info=lambda sid: {"route": R.ROUTE_STATE_EVENT},
    )
    (t, s), = S.precheck(inputs, [T_MIN])
    full_prompt = len(build_rerank_prompt(build_rerank_table(doc, branch_cells=CELLSETS["multimodal"])["text"], 5))
    assert t == T_MIN and s["cases"] == 1 and s["cases_changed"] == 1 and s["n_filtered"] == 4
    assert s["by_route"][R.ROUTE_STATE_EVENT]["cases"] == 1 and s["by_route"][R.ROUTE_NO_STATE_EVENT]["cases"] == 0
    assert s["prompt_chars_after"] < full_prompt                     # 筛过之后提示词变短


# ---------- 5：静态锁 ----------

def test_module_has_no_float_literals_or_case_ids():
    src = Path(S.__file__).read_text(encoding="utf-8")
    floats = [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
              if t.type == tokenize.NUMBER and re.search(r"[.eE]", t.string)]
    assert not floats, floats
    assert not re.search(r"session-\d", src)


# ---------- 固定输入上的对账（本机有归档时才跑）----------

def test_switch_off_replays_frozen_inputs():
    man = ROOT / "delta_rca/ablations/inputs_v8.json"
    if not man.is_file():
        pytest.skip("本机没有固定输入清单")
    try:
        inputs = FI.load_frozen_inputs(man)
    except (FileNotFoundError, ValueError) as e:                      # 源归档不在或已变：这台机器上对不了账
        pytest.skip(f"固定输入不可用：{e}")
    rc = inputs.manifest["run_config"]
    for sid in inputs.session_ids:
        doc, cells = inputs.stage2_doc(sid), inputs.branch_cells(sid)
        base = build_rerank_table(doc, order=rc["table_order"], branch_cells=cells)
        off = S.sig_filter_table(doc, min_z=None, order=rc["table_order"], branch_cells=cells)
        prompt_chars, table_chars = inputs.archived_chars(sid)
        assert off["text"] == base["text"]                            # 与现行主线代码逐字节相同
        assert (len(build_rerank_prompt(off["text"], k=int(rc["k"]), variant=rc["variant"])), off["chars"]) \
            == (prompt_chars, table_chars)                            # 与正式运行落盘的字符数逐案相同
        on = S.sig_filter_table(doc, min_z=1.5, order=rc["table_order"], branch_cells=cells)
        assert (on["text"] != base["text"]) == (on["n_filtered"] > 0)        # 没有事实被筛掉的案，表一个字不变
        assert on["n_listed_after"] == on["n_listed_before"] - on["n_filtered_visible"] + on["n_no_z_listed_change"]
