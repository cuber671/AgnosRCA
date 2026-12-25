"""分支 2（无状态事件）三模态补齐：日志结构化高密度摘要 + 指标现场盲扫 / 内部指标释放 单元测试（delta_rca；零 LLM / 零 ES / 零 Prom / 零 GT）。

锁语义（批 delta-branch2-multimodal-precheck）：
1. 日志结构化高密度摘要（stage3_rerank/log_summary.py）：
   - 只留故障窗计数上升的 ERROR 级日志，丢弃平线 / 下降项；
   - 异常长类名压成短名（java.sql.SQLTransientConnectionException → SQLTransientConnectionException），IP 不误截，HTTP 状态压成 http=503；
   - 排序：from 0（基线 0）最前，其次按增量降序；
   - 预算装填：总长不超过 LOG_SUMMARY_CAP，超出从尾部整体省略并写明条数；单行、零竖线；
   - 平台代理行显式带 `in callers:` 前缀（客观归属、不下判定）；无上升 ERROR 写 `none`；无日志源写 `unavailable`。
2. 指标现场盲扫与内部指标释放（stage3_rerank/metric_sweep.py）：
   - 归属选择器与已进表原始指标排除全由 SystemAdapter 派生（零系统 / 服务名硬编码）；
   - 计数器识别（_total / _count / _sum）+ 窗口内 4 步平滑速率（基线窗与故障窗分开算，零跨窗渗漏；遇到计数器复位不产生负速率）；
   - 排除 *_bucket / *_info / *_created 与核心表已覆盖的原始指标；
   - 同一指标多标签只保留异动最强的一条序列（防止高基数指标占满 Top-K 工程展示预算）；
   - 按核心表同一把无阈值显著性尺子（_std_z，无分布则按 magnitude）排序，受 METRIC_SWEEP_TOP_K / METRIC_SWEEP_CAP 工程预算约束；
   - on_demand_metric_cells 零查询释放第二层缓存里已算好的 on_demand_facts（只留发生变化的信号，同尺子排序）。
3. 静态锁：两个新模块零浮点字面量、零系统/目录硬编码、不导入台账或 GT。
"""
from __future__ import annotations

import io
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.adapter import MetricSpec, SystemAdapter, TelemetrySchema                      # noqa: E402
from delta_rca.stage3_rerank import log_summary as L                                          # noqa: E402
from delta_rca.stage3_rerank import metric_sweep as M                                         # noqa: E402


def _lrow(body: str, tags=(), sev=17, ts="2026-11-10T16:17:00Z", target=None):
    return {"ts": ts, "sev": sev, "body_tpl": body, "tags": list(tags), "target": target}


def test_log_summary_extracts_short_tags_and_compact_skeletons_new_first():
    sch = TelemetrySchema()
    assert L.extract_tags_from_attrs({"exception_type": "java.sql.SQLTransientConnectionException", "http_status": 503}, sch) == [
        "SQLTransientConnectionException", "http=503",
    ]
    assert L.extract_tags_from_attrs({"http_status": 200, "error_code": "ERR_POOL"}, sch) == ["ERR_POOL"]
    assert L.extract_tags_from_attrs({"error_type": "10.0.0.1"}, sch) == ["10.0.0.1"]        # IP 不误截断

    base = [
        _lrow("chronic retry timeout", tags=["TimeoutException"]),
        _lrow("chronic retry timeout", tags=["TimeoutException"]),
        _lrow("dropped error line", tags=["OldErr"]),
        _lrow("dropped error line", tags=["OldErr"]),
    ]
    fault = [
        _lrow("chronic retry timeout", tags=["TimeoutException"]),
        _lrow("chronic retry timeout", tags=["TimeoutException"]),
        _lrow("chronic retry timeout", tags=["TimeoutException"]),
        _lrow("chronic retry timeout", tags=["TimeoutException"]),
        _lrow("dropped error line", tags=["OldErr"]),                                        # 下降：不列
        _lrow("Connection is not available | pool exhausted", tags=["SQLTransientConnectionException", "http=503"]),
        _lrow("Connection is not available | pool exhausted", tags=["SQLTransientConnectionException", "http=503"]),
        _lrow("Connection is not available | pool exhausted", tags=["SQLTransientConnectionException", "http=503"]),
    ]
    res = L.summarize_error_logs(base, fault)
    cell = res["cell"]
    assert "\n" not in cell and "|" not in cell and len(cell) <= L.LOG_SUMMARY_CAP
    # from 0 的标签与骨架排在已有增长之前
    assert "SQLTransientConnectionException(0->3)" in cell and "http=503(0->3)" in cell
    assert "OldErr" not in cell and "dropped error line" not in cell
    assert cell.index("SQLTransientConnectionException(0->3)") < cell.index("TimeoutException(2->4)")
    assert "from 0 Connection is not available / pool exhausted(0->3)" in cell
    assert res["n_tags_rising"] == 3 and res["n_msgs_rising"] == 2 and res["n_new_msgs_rising"] == 1


def test_log_summary_handles_proxy_none_unavailable_and_budget_truncation():
    # 平台代理行显式标 in callers:
    proxy_res = L.summarize_error_logs([], [_lrow("downstream refused", tags=["ConnectException"])] * 4, proxy=True)
    assert proxy_res["cell"].startswith("in callers: ") and "ConnectException(0->4)" in proxy_res["cell"]
    assert proxy_res["proxy"] is True

    # 无上升 ERROR → none
    quiet = L.summarize_error_logs([_lrow("same", tags=["E1"])], [_lrow("same", tags=["E1"])])
    assert quiet["cell"] == "none" and quiet["n_tags_rising"] == 0 and quiet["n_msgs_rising"] == 0

    # 紧预算：尾部整体省略并写明条数，且绝不超 cap
    many = [_lrow(f"distinct error skeleton number {i} with details", tags=[f"CustomErr{i}Exception"]) for i in range(12)]
    tight = L.summarize_error_logs([], many, cap=140)
    assert len(tight["cell"]) <= 140 and "more)" in tight["cell"] and "|" not in tight["cell"]

    # 展示的是 WARN 层时显式带 WARN: 前缀
    wfb = L.summarize_error_logs([_lrow("slow pool acquire", sev=13)], [_lrow("slow pool acquire", sev=13)] * 5, warn_tier=True)
    assert wfb["cell"].startswith("WARN: ") and wfb["warn_tier"] is True


def test_log_summary_shows_the_highest_severity_tier_that_has_rising_entries(monkeypatch):
    """严重度层从高到低（ERROR 及以上、WARN）：每行只展示「有上升条目的最高一层」。
    有 ERROR 上升就只列 ERROR、不去查 WARN；没有才列 WARN 并加 `WARN: ` 前缀；两层都没有上升写 none。
    tiers 只给 ERROR 时不去查 WARN（单层口径）；空或从低到高的 tiers 报错；没有日志源写 unavailable。"""
    from types import SimpleNamespace
    ctx = SimpleNamespace(es=object(), b0="2026-11-10T16:12:00Z", t0="2026-11-10T16:16:00Z", t1="2026-11-10T16:20:00Z",
                          roles={}, dependencies=(), pool_services=[],
                          adapter=SimpleNamespace(platform_log_stems={}))
    asked: list[int] = []
    scenario = {"err": (0, 3), "warn": (1, 4)}

    def fake_fetch(_ctx, _service, start, end, *, min_severity):
        asked.append(min_severity)
        tier = "err" if min_severity >= L.ERR_SEVERITY else "warn"
        n = scenario[tier]                                              # (基线条数, 故障窗条数)
        base = [_lrow(f"{tier} line", tags=[f"{tier.upper()}1"])] * n[0]
        fault = [_lrow(f"{tier} line", tags=[f"{tier.upper()}1"])] * n[1]
        return (base, n[0]) if start == ctx.b0 else (fault, n[1])

    monkeypatch.setattr(L, "_fetch_window", fake_fetch)

    # 有 ERROR 上升：只展示 ERROR 层，根本不去查 WARN
    res = L.log_summary_for_service(ctx, "svc-a")
    assert list(dict.fromkeys(asked)) == [L.ERR_SEVERITY] and res["cell"] == "ERR1(0->3); from 0 err line(0->3)"
    assert res["warn_tier"] is False and not res["cell"].startswith("WARN: ")

    # 没有 ERROR 上升（ERROR 在降）、WARN 上升：才看 WARN 层，并标明层级
    asked.clear()
    scenario.update(err=(2, 1))
    res = L.log_summary_for_service(ctx, "svc-a")
    assert list(dict.fromkeys(asked)) == [L.ERR_SEVERITY, L.WARN_SEVERITY]
    assert res["cell"] == "WARN: WARN1(1->4); warn line(1->4)" and res["warn_tier"] is True

    # 单层口径（只给 ERROR）：没有上升就是 none，不去查 WARN
    asked.clear()
    res = L.log_summary_for_service(ctx, "svc-a", tiers=(L.ERR_SEVERITY,))
    assert list(dict.fromkeys(asked)) == [L.ERR_SEVERITY] and res["cell"] == "none" and res["warn_tier"] is False

    # 两层都没有上升：none
    asked.clear()
    scenario.update(warn=(3, 3))
    res = L.log_summary_for_service(ctx, "svc-a")
    assert list(dict.fromkeys(asked)) == [L.ERR_SEVERITY, L.WARN_SEVERITY] and res["cell"] == "none"

    # 层级表必须是「从高到低」：空表、乱序都报错
    with pytest.raises(ValueError):
        L.log_summary_for_service(ctx, "svc-a", tiers=())
    with pytest.raises(ValueError):
        L.log_summary_for_service(ctx, "svc-a", tiers=(L.WARN_SEVERITY, L.ERR_SEVERITY))

    # 没有日志源
    assert L.log_summary_for_service(SimpleNamespace(es=None), "svc-a")["cell"] == "unavailable"
    assert L.SEVERITY_TIERS == (L.ERR_SEVERITY, L.WARN_SEVERITY)


def test_counter_rate_smoothing_avoids_jitter_and_handles_resets():
    # 15s 步长，16 个点（4 分钟）；每秒涨 2（每步 +30），stride=4（60s）下全部平滑为 2.0
    pairs = [(1000 + 15 * i, 100 + 30 * i) for i in range(16)]
    rates = M.counter_rate_values(pairs, stride=4)
    assert len(rates) == 12 and all(v == pytest.approx(2.0) for v in rates)

    # 含一次进程重启计数器归零：复位点丢弃，不产生负速率
    with_reset = [(1000 + 15 * i, (100 + 30 * i) if i < 8 else (10 + 30 * (i - 8))) for i in range(16)]
    r2 = M.counter_rate_values(with_reset, stride=4)
    assert r2 and all(v >= 0 for v in r2)

    # 识别 Prometheus 计数器后缀
    assert M.is_counter_name("http_requests_total") and M.is_counter_name("gc_pause_seconds_sum")
    assert M.is_counter_name("rpc_calls_count") and not M.is_counter_name("jvm_memory_used_bytes")


def test_selectors_and_covered_metrics_derive_solely_from_adapter():
    adp = SystemAdapter(
        system_name="demo-sys",
        inventory_path=Path("nonexistent.yaml"),
        prom_endpoint="http://localhost:9090",
        pod_info_query='kube_pod_info{namespace="demo-ns"}',
        job_aliases={"cache-exp": "cache-svc"},
        logs_index="logs-*",
        traces_index="traces-*",
        telemetry_schema=TelemetrySchema(),
        dep_traces=(),
        platform_log_stems={},
        metrics=(
            MetricSpec(signal="s_err", expr='sum by (application) (rate(demo_req_err_total[1m]))', owner_mode="application",
                       profile="rate_count", group="g", desc="d", on_demand=False),
            MetricSpec(signal="s_db", expr='demo_db_up{job="db-exp"}', owner_mode="fixed:db-svc",
                       profile="bool_up", group="g", desc="d", on_demand=False),
            MetricSpec(signal="s_od", expr='demo_internal_gauge', owner_mode="application",
                       profile="ratio_res", group="g", desc="d", on_demand=True),
        ),
        metric_groups={"g": "q"},
    )
    covered = M.covered_in_table_raw_metrics(adp)
    assert "demo_req_err_total" in covered and "demo_db_up" in covered
    assert "demo_internal_gauge" not in covered                                              # on_demand 不算已进核心表

    sels_app = M.selectors_for_service("svc-a", adp)
    assert any('application="svc-a"' in s for s in sels_app)
    assert any('namespace="demo-ns"' in s and 'pod=~"svc-a(?:-.*)?"' in s for s in sels_app)
    assert all('__name__!~".*_(bucket|info|created)"' in s for s in sels_app)

    sels_db = M.selectors_for_service("db-svc", adp)
    assert any("db-exp" in s for s in sels_db)                                               # 从 fixed:db-svc 自动推出 job
    sels_cache = M.selectors_for_service("cache-svc", adp)
    assert any("cache-exp" in s for s in sels_cache)                                         # 从 job_aliases 自动推出 job
    sels_ip = M.selectors_for_service("10.0.0.1:9100", adp)
    assert any(r'10\\.0\\.0\\.1:9100' in s for s in sels_ip)                                 # 点号按 PromQL 双引号规则转义


def test_blind_sweep_dedups_by_metric_excludes_covered_and_ranks_by_significance():
    t0 = 2000
    def mk_series(name, base_vals, fault_vals, extra_lbl=None):
        vals = [(t0 - 15 * (len(base_vals) - i), str(v)) for i, v in enumerate(base_vals)]
        vals += [(t0 + 15 * i, str(v)) for i, v in enumerate(fault_vals)]
        return {"metric": {"__name__": name, **(extra_lbl or {})}, "values": vals}

    raw_series = [
        # 已在核心表里（及其同族 _max 兄弟后缀）：应被排除
        mk_series("already_in_table_gauge", [10, 11, 10, 11], [90, 91, 90, 91]),
        mk_series("demo_lat_seconds_max", [1, 2, 1, 2], [99, 98, 99, 98]),
        # 记录规则（含冒号）、bucket：应被排除；时钟序列（值 ≈ 采样时刻）按数值认定后排除
        mk_series("svc:latency:p99", [1, 2, 1, 2], [99, 98, 99, 98]),
        mk_series("container_last_seen", [1940, 1955, 1970, 1985], [2000, 2015, 2030, 2045]),
        mk_series("lat_bucket", [1, 1, 1, 1], [99, 99, 99, 99]),
        # 平线：不进结果
        mk_series("flat_gauge", [5, 5, 5, 5], [5, 5, 5, 5]),
        # 高显著性 gauge（基线微抖 std≈0.5，故障暴涨 +50 → z≈100）
        mk_series("unseen_pool_wait", [10, 11, 10, 11, 10, 11], [60, 61, 60, 61, 60, 61], {"pool": "p1"}),
        # 同一指标的另一条弱序列：去重后只保留更强的一条
        mk_series("unseen_pool_wait", [10, 11, 10, 11, 10, 11], [12, 13, 12, 13, 12, 13], {"pool": "p2"}),
        # 中等显著性计数器（基线每 15s +15 = 1/s，故障每 15s +150 = 10/s）
        mk_series("unseen_slow_ops_total", [100 + 15 * i + (i % 2) for i in range(10)],
                  [400 + 150 * i for i in range(10)]),
        # from 0 指标：排在有显著性的可比指标之后
        mk_series("unseen_oom_events", [0, 0, 0, 0], [3, 3, 3, 3]),
    ]
    res = M.summarize_raw_series(raw_series, t0_epoch=t0, stride=4, step_s=15,
                                 exclude_names={"already_in_table_gauge", "demo_lat_seconds"}, top_k=3, cap=320)
    names = [it["metric"] for it in res["items"]]
    for dropped in ("already_in_table_gauge", "demo_lat_seconds_max", "svc:latency:p99",
                    "container_last_seen", "lat_bucket", "flat_gauge"):
        assert dropped not in names, dropped
    assert names[0] == "unseen_pool_wait"                                                    # 最高 z 排第一
    assert names.count("unseen_pool_wait") == 1                                              # 同指标多标签去重
    assert "unseen_slow_ops_total" in names and "unseen_oom_events" in names
    assert len(res["cell"]) <= 320 and "|" not in res["cell"] and res["cell"].isascii()


def test_on_demand_metric_cells_releases_moved_cached_signals_zero_queries():
    stage2_doc = {
        "candidates": [
            {
                "service": "svc-a",
                "on_demand_facts": [
                    {"signal": "od_flat", "status": "FLAT", "modality": "metric", "unit": "ratio", "base": 1, "fault": 1},
                    {"signal": "od_big", "status": "CHANGED", "modality": "metric", "unit": "ratio",
                     "base": 10, "fault": 80, "base_std": 1, "ratio": 8, "change": 7, "magnitude": 7},
                    {"signal": "od_fz", "status": "CHANGED", "modality": "metric", "unit": "count",
                     "from_zero": True, "base": 0, "fault": 5, "ratio": None, "change": None, "magnitude": None},
                ],
            },
            {"service": "svc-b", "on_demand_facts": []},
        ]
    }
    out = M.on_demand_metric_cells(stage2_doc)
    assert "od_flat" not in out["svc-a"]["cell"]
    assert "od_big" in out["svc-a"]["cell"] and "od_fz" in out["svc-a"]["cell"]
    assert out["svc-a"]["cell"].index("od_big") < out["svc-a"]["cell"].index("od_fz")
    assert out["svc-b"]["cell"] == "none"


def test_per_row_visible_dedup_rescues_truncated_signals_while_excluding_shown_and_flat():
    """盲扫按行去重：第 6 列实际显示的信号与平线继续排除；被 400 字符截断没露面的信号放回第 10 列，堵死两头落空。"""
    adp = SystemAdapter(
        system_name="demo-sys",
        inventory_path=Path("nonexistent.yaml"),
        prom_endpoint="http://localhost:9090",
        pod_info_query='kube_pod_info{namespace="demo-ns"}',
        job_aliases={}, logs_index="logs-*", traces_index="traces-*",
        telemetry_schema=TelemetrySchema(), dep_traces=(), platform_log_stems={},
        metrics=(
            MetricSpec(signal="sig_shown", expr='sum by (application) (raw_shown_total)', owner_mode="application",
                       profile="rate_count", group="g", desc="d", on_demand=False),
            MetricSpec(signal="sig_flat", expr='sum by (application) (raw_flat_seconds_bucket)', owner_mode="application",
                       profile="latency", group="g", desc="d", on_demand=False),
            MetricSpec(signal="sig_trunc", expr='sum by (application) (raw_trunc_bytes)', owner_mode="application",
                       profile="ratio_res", group="g", desc="d", on_demand=False),
            MetricSpec(signal="sig_od", expr='sum by (application) (raw_od_bytes)', owner_mode="application",
                       profile="ratio_res", group="g", desc="d", on_demand=True),
        ),
        metric_groups={"g": "q"},
    )
    # 造一个足够长的 own_deltas，把 sig_trunc 挤出 OWN_CHARS=400 预算之外
    filler = [
        {"signal": f"sig_fill_{i:02d}", "tier": "primary", "unit": "s", "modality": "metric",
         "status": "CHANGED", "base": 1, "fault": 100 - i, "base_std": 1, "ratio": 50, "change": 50, "magnitude": 50}
        for i in range(15)
    ]
    cand = {
        "service": "svc-a",
        "own_deltas": [
            {"signal": "sig_shown", "tier": "primary", "unit": "s", "modality": "metric",
             "status": "CHANGED", "base": 1, "fault": 200, "base_std": 1, "ratio": 200, "change": 199, "magnitude": 199},
            *filler,
            {"signal": "sig_trunc", "tier": "primary", "unit": "ratio", "modality": "metric",
             "status": "CHANGED", "base": 1, "fault": 2, "base_std": 1, "ratio": 2, "change": 1, "magnitude": 1},
        ],
        "magnitudes": {},
    }
    vis = M.visible_own_signals(cand)
    trunc = M.truncated_own_signals(cand)
    assert "sig_shown" in vis and "sig_trunc" in trunc and "sig_shown" not in trunc

    excl = M.covered_raw_metrics_for_candidate(adp, cand)
    assert "raw_shown_total" in excl                                     # 第 6 列已显示 → 排除
    assert "raw_flat_seconds" in excl and "raw_flat_seconds_bucket" in excl  # 第 6 列平线 → 同族继续排除
    assert "raw_trunc_bytes" not in excl                                 # 第 6 列被截断 → 放回盲扫！
    assert "raw_od_bytes" not in excl                                    # on_demand → 放回盲扫！


def test_branch2_modules_are_gt_blind_and_zero_float():
    for fname in ("log_summary.py", "metric_sweep.py"):
        src = (ROOT / "delta_rca/stage3_rerank" / fname).read_text(encoding="utf-8")
        assert "inspected_cases" not in src and "ground-truth" not in src and "gt_target" not in src
        floats = [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
                  if t.type == tokenize.NUMBER and ("." in t.string or "e" in t.string.lower())]
        assert not floats, f"{fname} 不允许浮点字面量：{floats}"
