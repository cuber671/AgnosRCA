"""探针「纯压缩」小抄单测（delta_rca；零阈值、纯合成数据、零 Prom/ES/LLM/GT）。

探针实现只有小抄一种（无开关、无门槛），且只补第二层表格里没有的事实（指标探针已删除）：
1. 预算填充：表头与省略行必留；正文按优先级装，装不下从尾部起整体截断，省略行如实写明。
2. 日志：零门槛，只要折算计数有变化就按 ERROR > 新发 > 折算增量降序入预算；抽样不足标 PARTIAL 并按抽样暴露比例
   算条件二项 z；保留原始中文正文；截断回收异常类名 / 状态码；完全未变模板只计数。
3. 调用链：写明调用方观测视角；错误分组跨字段去重；预算紧张时在上限内尽量列前几组。
4. 无开关：execute_probe 只有纯压缩小抄一条路径；数据源不可用如实写 unavailable；零浮点、零判决词。
5. 只补表里没有的：工具只剩日志与调用边；指标探针入口报错；日志小抄不再夹带指标行（平台件无自身日志时只列
   调用方提到它的日志行）；两类小抄里不出现指标尺子读数与服务级错误 span 计数。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.stage3_rerank.digest import (                                # noqa: E402
    Item, MAX_SLICE_CHARS, cut, pack, recover_codes, render_edge, render_logs,
)
from delta_rca.stage3_rerank.probes import (                                 # noqa: E402
    PROBE_TOOLS, PROBE_VIEW, ProbeContext, execute_probe, normalize_log_template,
)
from delta_rca.stage3_rerank.probed_rerank import build_probe_or_rank_prompt  # noqa: E402

T0 = "2026-11-10T16:16:00Z"
T0_EPOCH = 1794327360.0


def _ctx(**kw):
    base = dict(session_id="session-999997", window={"start": T0, "end": "2026-11-10T16:20:00Z"},
                baseline_window={"start": "2026-11-10T16:12:00Z", "end": T0},
                pool_services=["svc-a", "svc-b"], members=["svc-a", "svc-b"],
                roles={"svc-a": "business", "svc-b": "business"}, dependencies=[])
    base.update(kw)
    return ProbeContext(**base)


# ---- 1. 预算填充 ----

def test_pack_keeps_mandatory_parts_and_states_omissions():
    def trailer(shown):
        return f"(+{3 - shown} omitted)"

    text = pack("H", [Item(0, "a"), Item(1, "b"), Item(2, "c")], trailer, cap=16)
    assert text == "H\na\n(+2 omitted)" and len(text) <= 16
    assert pack("H", [Item(0, "a")], lambda n: "", cap=100) == "H\na"
    body = [Item(0, "x" * 20), Item(1, "y")]
    assert pack("H", body, lambda n: f"(+{2 - n} omitted)", cap=36) == "H\nxxxxxxxxxxxxxxxxxxxx\n(+1 omitted)"


# ---- 2. 日志 ----

def _row(tpl, sev, ts):
    return {"tpl": tpl, "sev": sev, "ts": ts}


def test_render_logs_orders_error_new_increase_and_marks_sampling():
    base = ([_row("warn geofence", 13, "2026-11-10T16:12:00Z")] * 18 + [_row("ERR invalid arg", 17, "2026-11-10T16:12:00Z")] * 7
            + [_row("gone", 17, "2026-11-10T16:12:00Z")] * 3 + [_row("single", 17, "2026-11-10T16:12:00Z")])
    fault = ([_row("warn geofence", 13, "2026-11-10T16:13:00Z")] * 40 + [_row("ERR invalid arg", 17, "2026-11-10T16:16:07.9Z")] * 15
             + [_row("ERR brand new", 17, "2026-11-10T16:16:09.0Z")] * 2 + [_row("single", 17, "2026-11-10T16:16:01.0Z")] * 2)
    text = render_logs("svc-a", base, fault, len(base), 118, t0_epoch=T0_EPOCH)
    lines = text.splitlines()
    assert lines[0] == "[logs:svc-a] templates 4 -> 4; PARTIAL sampled 29/29 -> 59/118"
    body = lines[1:-1]
    assert [l.startswith("  - ERR ") for l in body] == [True, True, True, True, False]
    assert body[4].startswith("  - WARN ")
    assert "ERR brand new" in body[0] and "from 0 " in body[0]
    assert "ERR invalid arg" in body[1] and "single" in body[2] and "gone" in body[3] and "warn geofence" in body[4]
    assert "(~0->~4, z2)" in body[0] and "first +9.0s" in body[0]
    assert "(~7->~30, z3.47)" in body[1]
    assert "(~1->~4, z1.22)" in body[2]
    assert lines[-1] == "(0 templates unchanged)"
    # 双窗都打满抽样上限（基线 400/800，故障 400/8000）：暴露归一 z 仍检出真实 10 倍增长
    sat_b = [_row("ERR flooded", 17, "2026-11-10T16:12:00Z")] * 400
    sat_f = [_row("ERR flooded", 17, "2026-11-10T16:16:05Z")] * 400
    sat_txt = render_logs("svc-a", sat_b, sat_f, 800, 8000, t0_epoch=T0_EPOCH)
    assert "ERR flooded" in sat_txt and "(~800->~8000, z40.2)" in sat_txt
    # 全量取到：零门槛，只要计数变了（含 1->2）就列，完全未变（7->7）才计入 unchanged
    b7 = [_row("ERR steady", 17, "2026-11-10T16:12:00Z")] * 7 + [_row("ERR invalid arg", 17, "2026-11-10T16:12:00Z")] * 7 + [_row("single", 17, "2026-11-10T16:12:00Z")]
    f15 = [_row("ERR steady", 17, "2026-11-10T16:16:01Z")] * 7 + [_row("ERR invalid arg", 17, "2026-11-10T16:16:07.9Z")] * 15 + [_row("single", 17, "2026-11-10T16:16:01Z")] * 2
    full = render_logs("svc-a", b7, f15, len(b7), len(f15), t0_epoch=T0_EPOCH)
    assert "PARTIAL" not in full and "~" not in full and "(7->15, z2.83)" in full and "(1->2, z0.707)" in full
    assert "ERR steady" not in full and "(1 templates unchanged)" in full
    quiet = render_logs("svc-a", base[:7], base[:7], 7, 7, t0_epoch=T0_EPOCH)
    assert quiet.splitlines()[0].startswith("[logs:svc-a] templates 1 -> 1; rows 7 -> 7") and "no template changed" in quiet


def test_log_text_keeps_original_chinese_and_recovers_codes_when_cut():
    raw = "仓库回执上链失败 receiptId=R123 cause=java.lang.NullPointerException at com.example.WarehouseService.issue"
    kept = normalize_log_template(raw)
    assert "仓库回执上链失败" in kept and "receiptId=<*>" in kept
    assert cut("a" * 10 + " " + "b" * 10, 12) == "a" * 10 + "..."
    assert cut("short", 92) == "short"
    shown = cut(kept, 20)
    assert recover_codes(kept, shown) == " key codes: java.lang.NullPointerException"
    assert recover_codes("no codes here at all and nothing to recover", "no codes") == ""


def test_render_logs_for_platform_without_own_logs_lists_caller_lines_only():
    """平台件无自身日志：只列调用方提到它的日志行，不再夹带指标行（指标事实已在第二层表格该行里）。"""
    proxy_rows = [_row("downstream call failed target=dep-x", 17, "2026-11-10T16:16:05.0Z")] * 3
    text = render_logs("dep-x", [], proxy_rows, None, None, t0_epoch=T0_EPOCH, proxy="svc-a, svc-b")
    lines = text.splitlines()
    assert lines[0] == "[logs:dep-x] (no own logs; lines in callers svc-a, svc-b mentioning it) templates 0 -> 1; rows 0 -> 3 from callers"
    assert lines[1] == "  - ERR from 0 (0->3, z3) first +5.0s: downstream call failed target=dep-x"
    assert lines[-1] == "(0 templates unchanged)"
    assert "own metric" not in text and "scale" not in text
    with pytest.raises(TypeError):
        render_logs("dep-x", [], proxy_rows, None, None, t0_epoch=T0_EPOCH, proxy="svc-a", own_metrics=[])
    many = [_row(f"ERR tpl {i}", 17, "2026-11-10T16:16:05.0Z") for i in range(12) for _ in range(3)]
    text = render_logs("dep-x", [], many, None, None, t0_epoch=T0_EPOCH, proxy="svc-a", cap=520)
    body = [l for l in text.splitlines()[1:-1]]
    assert len(text) <= 520 and len(body) < 12 and all(l.startswith("  - ERR from 0 ") for l in body)
    vanished = render_logs("svc-a", [_row("heartbeat", 13, "2026-11-10T16:12:00Z")] * 4 + [_row("steady", 13, "2026-11-10T16:12:00Z")] * 6,
                           [_row("steady", 13, "2026-11-10T16:16:01.0Z")] * 6, 10, 6, t0_epoch=T0_EPOCH)
    assert "heartbeat" in vanished and "(1 templates unchanged)" in vanished


# ---- 3. 调用链 ----

def test_render_edge_states_observer_and_dual_window_breakdown():
    st = {
        "base": {"total": 461, "err": 4, "p50": 372000, "p95": 1326000, "p99": 3612000, "max": 8552000, "first": None,
                 "by": {"span": {"POST": 4}, "http_status": {"500": 2},
                        "error_type": {"java.net.HttpRetryException": 4, "500": 2}}},
        "fault": {"total": 323, "err": 63, "p50": 460000, "p95": 30030000, "p99": 30032000, "max": 42749000,
                  "first": "2026-11-10T16:17:01.2Z",
                  "by": {"span": {"POST": 63}, "http_status": {"500": 15, "400": 3},
                         "error_type": {"java.net.SocketTimeoutException": 45, "500": 15, "400": 3}}},
    }
    text = render_edge("warehouse", "gateway", st, t0_epoch=T0_EPOCH, duration_divisor_to_ms=1000.0)
    lines = text.splitlines()
    assert lines[0] == ("[edge:warehouse->gateway] observed by warehouse (caller side) | spans 461->323 | "
                        "err 4(0.9%)->63(19.5%) first +61.2s")
    assert lines[1].startswith("  lat p50 372ms->460ms, p95 1326ms->30030ms, p99 3612ms->30032ms, max 8552ms->42749ms")
    assert lines[2] == ("  err by: span=POST(4->63), type=java.net.SocketTimeoutException(0->45), http=500(2->15), "
                        "http=400(0->3), type=java.net.HttpRetryException(4->0)")
    assert text.count("500") == 1
    tight = render_edge("warehouse", "gateway", st, t0_epoch=T0_EPOCH, duration_divisor_to_ms=1000.0, cap=290)
    assert len(tight) <= 290 and "err by: span=POST(4->63)" in tight and "more" in tight
    empty = {"base": {"total": 0, "err": 0, "p50": None, "p95": None, "p99": None, "max": None, "first": None, "by": {}},
             "fault": {"total": 0, "err": 0, "p50": None, "p95": None, "p99": None, "max": None, "first": None, "by": {}}}
    assert render_edge("a", "b", empty, t0_epoch=T0_EPOCH, duration_divisor_to_ms=1000.0) == "[edge:a->b] no direct spans (observed by a, caller side)"


# ---- 4. 无开关 + 只补表里没有的 ----

def test_probe_is_digest_only_with_no_switch():
    assert PROBE_VIEW == "digest"
    with pytest.raises(TypeError):
        _ctx(probe_view="legacy")
    for mod in ("probes", "probed_rerank", "run_stage3", "digest"):
        src = (ROOT / f"delta_rca/stage3_rerank/{mod}.py").read_text(encoding="utf-8")
        assert "probe_view=" not in src and "PROBE_VIEWS" not in src and "DEFAULT_PROBE_VIEW" not in src, mod
        assert "--probe-view" not in src, mod
    for mod in ("probes", "probed_rerank", "digest"):
        assert "legacy" not in (ROOT / f"delta_rca/stage3_rerank/{mod}.py").read_text(encoding="utf-8").lower(), mod
    ctx = _ctx()
    assert ctx.es is None and ctx.prom is None
    assert "unavailable" in execute_probe(ctx, "probe_new_logs", {"service": "svc-a"})["summary"]
    assert "unavailable" in execute_probe(ctx, "probe_edge_detail", {"src": "svc-a", "dst": "svc-b"})["summary"]
    with pytest.raises(ValueError):
        execute_probe(ctx, "probe_new_logs", {"service": "ghost"})


def test_probes_only_cover_facts_the_table_cannot_hold():
    """补查只补表里没有的事实：工具只剩日志与调用边；指标事实已在第二层表格里，指标探针入口一律报错；
    留下的两类小抄里不出现指标尺子读数（Nx scale）与服务级错误 span 计数（err spans）。"""
    assert PROBE_TOOLS == ("probe_new_logs", "probe_edge_detail")
    ctx = _ctx()
    with pytest.raises(ValueError, match="Unknown probe tool"):
        execute_probe(ctx, "probe_metrics_burst", {"services": ["svc-a"]})
    class FakeProm:                                        # 探针不再按信号名拉指标序列：给了 Prometheus 也不会被用到
        def query_range(self, expr, start, end):
            raise AssertionError("probe must not query metric series")
    with pytest.raises(ValueError, match="Unknown probe tool"):
        execute_probe(_ctx(prom=FakeProm()), "probe_metrics_burst", {"services": ["svc-a"]})
    assert not hasattr(ctx, "query_prom")
    # 两类小抄（合成数据）不含指标尺子读数与服务级错误 span 计数
    edge = render_edge("svc-a", "svc-b", {
        "base": {"total": 10, "err": 0, "p50": 1000, "p95": 2000, "p99": 3000, "max": 4000, "first": None, "by": {}},
        "fault": {"total": 8, "err": 5, "p50": 1000, "p95": 2000, "p99": 3000, "max": 4000, "first": None,
                  "by": {"error_type": {"java.net.ConnectException": 5}}},
    }, t0_epoch=T0_EPOCH, duration_divisor_to_ms=1000.0)
    logs = render_logs("svc-a", [], [_row("boom", 17, "2026-11-10T16:16:05.0Z")] * 2, 0, 2, t0_epoch=T0_EPOCH)
    for text in (edge, logs):
        assert "x scale" not in text and "err spans" not in text and "own metric" not in text, text


def test_tool_descriptions_state_what_the_digest_contains():
    text = build_probe_or_rank_prompt("TABLE", k=5)
    assert "per-template counts" in text and "error breakdown" in text
    assert "baseline-subtracted top-2 NEW" not in text
    assert "probe_metrics_burst" not in text and "metrics" not in text.lower()
    with pytest.raises(TypeError):
        build_probe_or_rank_prompt("TABLE", k=5, probe_view="legacy")


# ---- 5. 共享取数助手 ----


# ---- 6. 共享取数助手 ----

def test_normalize_log_template_strips_dynamic_tokens_keeps_text():
    b1 = "[REQ_OUT] traceId=9422478670c9227b02dccdc133f7f82e status=500 costMs=92 clientIp=10.244.0.42 userId=2073696053672808449"
    b2 = "[REQ_OUT] traceId=1c7ed4f7c0fbc378421924dd3f1c0e4b status=500 costMs=10 clientIp=10.244.0.99 userId=1000000000000000001"
    assert normalize_log_template(b1) == normalize_log_template(b2)
    assert "9422478670" not in normalize_log_template(b1) and "10.244.0.42" not in normalize_log_template(b1)
