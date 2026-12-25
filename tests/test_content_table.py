"""带内容栏的事实表单元测试（delta_rca；纯合成数据，零 LLM / 零 ES / 零 GT）。

锁语义（批 delta-content-table；实验变体，主方法不读它）：
- 原 9 列逐字节不动：内容栏只追加在每行末尾，各用各的字符预算，不挤占原有列
- 内容来自探针的纯压缩小抄（digest.render_logs / render_edge），这里只压成一行；小抄怎么排、怎么省略仍由小抄决定
- 日志栏：没有日志源时如实写 unavailable；没有变化的模板时保留小抄自己的 no template changed
- 调用边栏：只列错误数上升的池内调用边（入向 + 出向），涨得多的在前，至多 MAX_ERROR_EDGES 条；取不到明细的边不列；
  装不下的从尾部整条省略并写明条数
- 全表：候选行数与顺序同原表，表头 / 图例各补一句说明；纯 ASCII、单行单元格、不带判决词
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.stage3_rerank import content_table as C                                  # noqa: E402
from delta_rca.stage2_distill.table import render_table                                  # noqa: E402


def _cand(svc, *, e_in=(), e_out=(), own=None):
    own = own or [{"signal": "http_latency_p95", "tier": "primary", "unit": "s", "modality": "metric",
                   "status": "CHANGED", "base": 0.2, "fault": 1.4, "ratio": 7.0, "change": 6.0, "magnitude": 6.0}]
    return {
        "service": svc, "role": "business",
        "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                   "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2, "topo_tag": "x"},
        "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": 5,
        "own_deltas": list(own), "magnitudes": {}, "edges_in_new": list(e_in), "edges_out_new": list(e_out),
    }


def _edge(caller, callee, base, fault, kind="error"):
    return {"caller": caller, "callee": callee, "kind": kind, "unit": "spans", "status": "CHANGED",
            "base": base, "fault": fault, "ratio": None, "z": float(fault), "magnitude": float(fault)}


def _doc():
    edge = _edge("api-gateway", "auth-service", 2, 40)
    cands = [
        _cand("api-gateway", e_out=[edge, _edge("api-gateway", "credit-service", 0, 7)]),
        _cand("auth-service", e_in=[edge]),
        _cand("credit-service", e_in=[_edge("api-gateway", "credit-service", 0, 7)]),
    ]
    return {
        "session_id": "session-999997",
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": 3, "k": 3, "stage1_gates": {}, "stage1_prior_order": ["api-gateway", "auth-service", "credit-service"],
        "pool_services": [c["service"] for c in cands], "added_services": [], "candidates": cands,
        "active_edges": [], "edge_magnitudes": {}, "flat_total": 0, "config": {"guardrails": {}},
    }


def _stats(base_err, fault_err, groups):
    mk = lambda err, g: {"total": 100, "err": err, "p50": 1.0, "p95": 2.0, "p99": 3.0, "max": 4.0, "first": None,  # noqa: E731
                         "by": {"http": g, "type": {}}}
    return {"base": mk(base_err, {}), "fault": mk(fault_err, groups)}


SUMMARY = (
    "[logs:auth-service] templates 6 -> 19; rows 54 -> 95\n"
    "  - ERR from 0 (0->7, z7) first +10.8s: exception_type=java.lang.IllegalArgumentException | [SVC_ERR]\n"
    "  - WARN (4->8, z1.4) first +1.2s: slow call\n"
    "(1 templates unchanged; +17 more changed templates (max increase 2))"
)


def test_log_cell_is_the_digest_flattened_to_one_line():
    cell = C.render_log_cell({"mode": "own", "summary": SUMMARY})
    assert "\n" not in cell and all(ord(ch) < 128 for ch in cell)
    assert "|" not in cell                                                   # 竖线只作表的列分隔符：小抄内部的竖线换成分号
    assert cell.startswith("[logs:auth-service] templates 6 -> 19; rows 54 -> 95")
    assert "ERR from 0 (0->7, z7) first +10.8s: exception_type=java.lang.IllegalArgumentException; [SVC_ERR]" in cell
    assert cell.endswith("(1 templates unchanged; +17 more changed templates (max increase 2))")   # 省略行由小抄自己写
    assert C.render_log_cell({"mode": "unavailable", "summary": "[logs:x] logs unavailable (no log store)"}) == "unavailable"
    quiet = C.render_log_cell({"mode": "own", "summary": "[logs:x] templates 3 -> 3\n(no template changed)"})
    assert "no template changed" in quiet


def test_error_edges_are_increased_pool_errors_largest_first():
    cand = _cand("api-gateway", e_in=[_edge("ext-caller", "api-gateway", 0, 50),          # 池外对端：不列
                                      _edge("auth-service", "api-gateway", 9, 3)],       # 错误数下降：不列
                 e_out=[_edge("api-gateway", "credit-service", 0, 7),
                        _edge("api-gateway", "auth-service", 2, 40),
                        _edge("api-gateway", "mysql", 0, 99),                             # 不在池内：不列
                        _edge("api-gateway", "auth-service", 2, 40, kind="latency_p95")])  # 不是错误边：不列
    assert C.error_edges(cand, {"api-gateway", "auth-service", "credit-service"}) == [
        ("api-gateway", "auth-service"), ("api-gateway", "credit-service")]
    assert C.error_edges(cand, {"api-gateway", "auth-service", "credit-service"}, max_edges=1) == [
        ("api-gateway", "auth-service")]


def test_call_cell_lists_error_groups_and_omits_whole_edges_from_the_tail():
    pairs = [("api-gateway", "auth-service"), ("api-gateway", "credit-service")]
    stats = {("api-gateway", "auth-service"): _stats(2, 113, {"409": 7}),
             ("api-gateway", "credit-service"): _stats(0, 18, {"500": 18})}
    cell = C.render_call_cell(pairs, stats, 0.0, 1000.0, cap=C.CALL_CAP, edge_cap=C.EDGE_CAP)
    assert "\n" not in cell and all(ord(ch) < 128 for ch in cell) and len(cell) <= C.CALL_CAP
    assert "|" not in cell                                                      # 竖线只作表的列分隔符
    assert cell.startswith("[edge:api-gateway->auth-service]") and cell.index("auth-service]") < cell.index("credit-service]")
    assert "http=409(0->7)" in cell and "http=500(0->18)" in cell               # 错误分组（状态码）进栏
    # 预算只装得下一条：从尾部整条省略并写明条数；取不到明细的边不占位
    tight = C.render_call_cell(pairs, stats, 0.0, 1000.0, cap=C.EDGE_CAP + 24, edge_cap=C.EDGE_CAP)
    assert "credit-service" not in tight and tight.endswith("(+1 more edges)")
    assert C.render_call_cell(pairs, {pairs[0]: None}, 0.0, 1000.0, cap=C.CALL_CAP, edge_cap=C.EDGE_CAP) == "none"
    assert C.render_call_cell([], {}, 0.0, 1000.0, cap=C.CALL_CAP, edge_cap=C.EDGE_CAP) == "none"


def test_content_table_appends_two_columns_and_leaves_the_nine_untouched():
    doc = _doc()
    base = render_table(doc)["text"].splitlines()
    cells = {
        "api-gateway": (C.render_log_cell({"mode": "own", "summary": SUMMARY}), "none"),
        "auth-service": ("unavailable", "[edge:api-gateway->auth-service] err 2->113; http=409(0->7)"),
        "credit-service": (C.render_log_cell({"mode": "own", "summary": "[logs:c] templates 3 -> 3\n(no template changed)"}),
                           "[edge:api-gateway->credit-service] err 0->18; http=500(0->18)"),
    }
    out = C.render_content_table(doc, cells)
    lines = out["text"].splitlines()
    assert len(lines) == len(base)                                          # 行数不变：每候选仍是一行
    assert lines[0] == base[0] and lines[-1] == base[-1]                    # 窗口行与平线计数行不动
    assert lines[1] == base[1][:-1] + f" | {C.LOG_HEAD} | {C.CALL_HEAD})"   # 表头补两栏
    assert lines[2].startswith(base[2]) and C.LOG_HEAD in lines[2] and C.CALL_HEAD in lines[2]   # 图例补说明
    for i, svc in enumerate(doc["pool_services"]):                          # 原 9 列逐字节在前，内容栏追加在后
        assert lines[3 + i] == base[3 + i] + f" | {cells[svc][0]} | {cells[svc][1]}"
        assert all(ord(ch) < 128 for ch in lines[3 + i])
    assert out["chars"] == len(out["text"]) and out["est_tokens"] == max(1, round(len(out["text"]) / 4))
    assert out["base_chars"] == len("\n".join(base))
    assert (out["rows_with_logs"], out["rows_with_calls"]) == (2, 2)       # unavailable / none 不算有内容
    for w in ("NEW", "SURGE", "ZERO_DIP", "VICTIM_ONLY"):
        assert w not in out["text"], w


def test_call_error_table_appends_only_the_call_column():
    """只追加调用边栏的表（第三层 --call-errors 实验变体所用的那种）：表头 / 图例只补这一栏，原 9 列逐字节在前。"""
    doc = _doc()
    base = render_table(doc)["text"].splitlines()
    cells = {"api-gateway": "none", "auth-service": "[edge:api-gateway->auth-service] err 2->113; http=409(0->7)",
             "credit-service": "[edge:api-gateway->credit-service] err 0->18; http=500(0->18)"}
    out = C.render_call_error_table(doc, cells)
    lines = out["text"].splitlines()
    assert len(lines) == len(base) and lines[0] == base[0] and lines[-1] == base[-1]
    assert lines[1] == base[1][:-1] + f" | {C.CALL_HEAD})" and C.LOG_HEAD not in lines[1]
    assert lines[2].startswith(base[2]) and C.CALL_HEAD in lines[2] and C.LOG_HEAD not in lines[2]
    for i, svc in enumerate(doc["pool_services"]):
        assert lines[3 + i] == base[3 + i] + f" | {cells[svc]}"
    assert (out["rows_with_calls"], out["rows"]) == (2, 3) and out["base_chars"] == len("\n".join(base))


def test_call_cells_for_reads_every_candidate_live(monkeypatch):
    """跑批时逐候选实时取调用边明细：只对「错误上升的池内调用边」取（池外的边不去取），取不到明细的边不占位，
    一条都没有为 none。"""
    from types import SimpleNamespace
    doc = _doc()
    doc["candidates"][0]["edges_out_new"].append(_edge("api-gateway", "outside", 0, 99))      # 池外对端
    ctx = SimpleNamespace(t0_epoch=0.0, schema=SimpleNamespace(duration_divisor_to_ms=1000.0))
    asked: list[tuple[str, str]] = []

    def fake_stats(_ctx, src, dst):
        asked.append((src, dst))
        return None if dst == "credit-service" else _stats(2, 113, {"409": 7})
    monkeypatch.setattr(C, "_edge_stats", fake_stats)
    cells = C.call_cells_for(ctx, doc)
    assert sorted(asked) == [("api-gateway", "auth-service"), ("api-gateway", "credit-service")]
    assert "http=409(0->7)" in cells["api-gateway"] and cells["auth-service"] == cells["api-gateway"]
    assert cells["credit-service"] == "none" and set(cells) == set(doc["pool_services"])
