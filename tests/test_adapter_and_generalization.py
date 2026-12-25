"""适配器解耦 + 零系统硬编码静态门禁 + 零阈值连续变化回归锁（delta_rca；零 LLM / 零 GT）。

锁语义：
1. 静态扫描 delta_rca/stage1_nomination/、stage2_distill/、stage3_rerank/ 与 policy.py 全部源码的
   字符串字面量，锁死零出现 gen3 系统名、索引名、服务名或依赖前缀；
2. 全仓零统计阈值：policy.py（Guardrails）只含整数工程护栏（零浮点字面量），算法层浮点字面量只剩
   数学单位元（0.0 / 1.0 / 1e-12）；已删的统计门槛（z_thr / rel_floor / changed_sigma）、倍率、绝对刻度、
   样本支持规则、常驻饱和塌缩门槛、手调权重、分档与门控（按标识符名）不得回潮；
3. 适配器目录只许布尔型语义开关，拒收任何数字型覆盖，不再持有 threshold_scale；
4. 泊松 count_delta 与连续变化 series_delta（|delta| / max(|base|, base_std)）完全零参数无量纲；
5. probes.py：任意未知业务系统的动态键值都能被通用后缀正则归一化，边查询带 SPAN_KIND_CLIENT 约束；
6. 目录自描述：每条信号都属于 metric_groups 里的一个类别、带一句话说明（第三层据此交代「还能补查什么」），
   类别悬空、说明缺失、有类别没信号、说明非 ASCII 都报错；目录里的信号名不得出现在算法代码的字符串字面量里；
7. 服务运行时自身状态按侧面声明（JVM 内存与 GC / JVM 线程 / 进程 / Pod 生命周期 / 工作线程池 / 数据库连接池 / 熔断器）；
8. 平台服务内部状态（mysql / redis / 宿主机 exporter 的服务端视角）按类别声明且全部按需补查，归属用 fixed: 固定候选名。
"""
from __future__ import annotations

import io
import math
import sys
import tokenize
from collections import defaultdict
from dataclasses import fields
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.adapter import PROFILE_RULES, RULE_OVERRIDE_KEYS, _build_metric_rule, load_adapter   # noqa: E402
from delta_rca.policy import DEFAULT_GUARDRAILS, Guardrails                                          # noqa: E402
from delta_rca.stage2_distill.delta import CHANGED, FLAT, count_delta, series_delta                  # noqa: E402
from delta_rca.stage3_rerank.probes import ProbeContext, _edge_query_filter                          # noqa: E402

FORBIDDEN_GEN3_TOKENS = (
    "supply-chain-finance",
    "fisco-logs",
    "fisco-traces",
    "fisco-bcos",
    "fisco-node",
    "bc.contract",
    "mysqld-exporter",
    "mysql",
    "redis",
    "nacos",
    "coredns",
    "cluster-dns",
    "otel-collector",
    "blockchain-gateway",
    "finance-service",
    "auth-service",
    "credit-service",
    "warehouse-service",
    "enterprise-service",
    "logistics-service",
    "api-gateway",
    "172.18.0.2",
    "loanno",
    "receiptid",
    "receivableid",
    "stockorderid",
    "entid",
    "revert_reason",
    "otel_error_type",
    "targetservice",
)


# 算法层与 policy.py 允许出现的浮点字面量（逐文件白名单；未列出的文件必须一个都没有）
ALLOWED_FLOAT_LITERALS = {
    # 数学单位元：零值 0.0、恒等元 1.0（泊松平滑 +1.0 / 比例 1.0）、浮点下溢判定 1e-12
    "stage2_distill/delta.py": {"0.0", "1.0", "1e-12"},
    "stage2_distill/distill.py": {"0.0"},
    # policy.py、stage1_nomination/、stage2_distill/run_stage2.py、table.py、stage3_rerank/ 全部零浮点字面量
}

# 已删除的统计门槛 / 倍率 / 写死兜底规则 / 分档 / 门控（按标识符名禁入；注释与字符串不扫）
DELETED_THRESHOLD_NAMES = (
    "rate_floor", "rate_ok",
    "min_ms", "min_diff_ms",
    "chronic_floor_ms",
    "default_edge_rule",
    "http_request_rate", "pod_restarts",
    "rise_r", "rise_eps", "k_sigma", "surge_ratio", "chronic_floor", "sat_thr", "sat_eps", "fall_r", "fall_base",
    "min_fault", "series_support", "zero_base_ok", "spike_ok", "allow_drop", "_UNIT_NOISE_FLOOR", "_unit_noise_floor",
    "metric_delta", "latency_delta", "HeuristicWeights", "heuristic_rerank", "chronic_pen",
    "delta_class", "_classify_candidate", "VALID_CLASSES", "STRONG_DELTA", "MODERATE_DELTA", "VICTIM_ONLY",
    "delta_tier", "_CLASS_RANK", "should_probe", "contention_candidates", "describe_gate_reasons", "force_gate",
    # 零阈值批：最后三个固定统计参数与过线切分彻底删除
    "z_thr", "z_floor", "rel_floor", "changed_sigma", "threshold_scale",
    "beyond_own_jitter", "promotion_rule", "PROMOTION_RULES", "DeltaPolicy",
    # 补查只补表里没有的事实：指标探针连同其小抄实现、按信号名拉指标序列的取数路径一并删除
    "probe_metrics_burst", "render_metrics", "metric_signals", "_service_trace", "_signal_text", "series_change",
    "_pod_better", "own_metrics", "_min_points_from_ctx", "query_prom", "_prom_cache",
)


def _float_literals(py_path: Path) -> set[str]:
    out = set()
    for tok in tokenize.generate_tokens(io.StringIO(py_path.read_text(encoding="utf-8")).readline):
        if tok.type == tokenize.NUMBER and ("." in tok.string or "e" in tok.string.lower()):
            out.add(tok.string.lower())
    return out


def test_no_undeclared_float_literals_in_algorithm_code():
    """policy.py 与三层算法代码零统计阈值：只允许极少数数学单位元，policy.py 本身零浮点。"""
    files = [(ROOT / "delta_rca/policy.py", "policy.py")]
    for sub in ("delta_rca/stage1_nomination", "delta_rca/stage2_distill", "delta_rca/stage3_rerank"):
        for py_path in sorted((ROOT / sub).glob("*.py")):
            files.append((py_path, f"{sub.split('/')[-1]}/{py_path.name}"))
    for py_path, key in files:
        found = _float_literals(py_path)
        allowed = ALLOWED_FLOAT_LITERALS.get(key, set())
        extra = found - allowed
        assert not extra, f"{key} 出现未声明浮点字面量：{sorted(extra)}"
        stale = allowed - found
        assert not stale, f"{key} 白名单已过期（字面量已不存在，请收紧）：{sorted(stale)}"


def test_guardrails_contain_only_integer_engineering_budgets():
    """policy.py 只含工程护栏（全部为正整数），不含任何统计门槛。"""
    gr = DEFAULT_GUARDRAILS
    names = {f.name for f in fields(Guardrails)}
    assert names == {
        "min_points", "k_max", "own_chars", "event_chars", "from_zero_chars",
        "edge_chars", "note_chars", "max_slice_chars", "max_probes", "max_requests", "top_k",
    }
    for f in fields(Guardrails):
        v = getattr(gr, f.name)
        assert isinstance(v, int) and not isinstance(v, bool) and v > 0
    assert (gr.min_points, gr.k_max, gr.max_probes, gr.max_requests, gr.top_k) == (2, 10, 2, 4, 5)   # 曲线 8/9/10/11/12 → 128/136/139/139/140：10 与 11 同召回（2026-12-12 定 10）
    assert gr.event_chars == 240        # 装得下同一事件的三种写法（抓取存活 / 进程重启 / Pod 就绪，实测最长 198 字符）


def test_deleted_absolute_thresholds_cannot_return():
    """已删的统计门槛（z=3/10%/changed_sigma）、倍率、绝对刻度、样本支持规则、手调权重、分档与门控不得回潮。"""
    files = [ROOT / "delta_rca/policy.py"]
    for sub in ("delta_rca/stage2_distill", "delta_rca/stage3_rerank"):
        files.extend(sorted((ROOT / sub).glob("*.py")))
    for py_path in files:
        code_toks = [t.string for t in tokenize.generate_tokens(
            io.StringIO(py_path.read_text(encoding="utf-8")).readline)
            if t.type not in (tokenize.COMMENT, tokenize.STRING)]
        text = " ".join(code_toks)
        for bad in DELETED_THRESHOLD_NAMES:
            assert bad not in text, f"{py_path.name}: 已删门槛/参数/分档/门控 {bad!r} 回潮"
        if py_path.name == "distill.py":
            assert "1.25" not in text, "distill.py: 告警日志显著性私乘 1.25 回潮"


def test_adapter_catalog_carries_only_boolean_semantic_switches():
    """适配器目录只许布尔型语义开关：没有任何数字门槛，也不接受数字型覆盖或 threshold_scale。"""
    for rule in PROFILE_RULES.values():
        assert all(isinstance(v, bool) for v in rule.values())
    assert RULE_OVERRIDE_KEYS == ("clean_base",)
    adp = load_adapter()
    assert all(set(m.rule) <= {"zero_dip", "clean_base", "restart_rise", "uptime_reset"} for m in adp.metrics)
    flagged = {m.signal: m.rule for m in adp.metrics if m.rule}
    assert set(flagged) == {"up_status", "mysql_up", "nacos_registry_dip", "process_stable", "pod_ready", "pod_running",
                            "pod_restarts", "otelcol_process_uptime"}
    assert flagged["nacos_registry_dip"]["clean_base"] is False
    assert not hasattr(adp, "threshold_scale")
    with pytest.raises(TypeError):
        load_adapter(threshold_scale=0.7)
    with pytest.raises(ValueError, match="rise_r"):
        _build_metric_rule({"signal": "x", "profile": "latency", "rise_r": 2.0})
    with pytest.raises(ValueError, match="zero_base_ok"):
        _build_metric_rule({"signal": "x", "profile": "latency", "zero_base_ok": True})
    with pytest.raises(ValueError):
        _build_metric_rule({"profile": "no_such_profile"})


# 最小适配器（临时文件用）：只写加载器必填的键，类别与说明各一条
_MIN_ADAPTER = """\
schema: delta_rca.adapter@v2
system_name: tmp-system
inventory_path: configs/inventories/nonexistent.yaml
prometheus:
  pod_info_query: 'kube_pod_info'
elasticsearch:
  logs_index: "logs-*"
  traces_index: "traces-*"
metric_groups:
  runtime: "Is the process itself healthy?"
metrics:
  - signal: uptime_ok
    expr: 'up'
    owner_mode: job
    profile: bool_up
    group: runtime
    desc: "1 while the target answers its metrics endpoint"
"""


def _write_adapter(tmp_path, text: str) -> Path:
    p = tmp_path / "adapter.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_catalog_is_self_describing_by_group():
    """目录自描述：每条信号都属于一个类别、带一句话说明；类别回答一个问题且至少有一条信号。
    第三层据此向模型交代「还能补查什么」，不在代码里另写菜单；说明是给模型看的，必须纯 ASCII。"""
    adp = load_adapter()
    groups = adp.metric_groups
    assert groups and all(isinstance(v, str) and v.strip() for v in groups.values())
    for m in adp.metrics:
        assert m.group in groups, f"{m.signal} 的类别 {m.group!r} 不在 metric_groups 里"
        assert m.desc.strip(), f"{m.signal} 缺一句话说明"
        assert m.desc.isascii() and m.group.isascii(), f"{m.signal} 的类别名或说明不是纯 ASCII"
    assert all(v.isascii() for v in groups.values()), "类别说明不是纯 ASCII"
    assert {m.group for m in adp.metrics} == set(groups), "有类别没有任何信号"
    assert len({m.signal for m in adp.metrics}) == len(adp.metrics), "信号名重复"
    spec = adp.spec_by_name
    assert all(spec[s].group and spec[s].desc for s in spec)


def test_catalog_groups_fail_fast(tmp_path):
    """类别悬空、说明缺失、有类别没信号、未知字段：加载即报错，不静默忽略。"""
    good = _write_adapter(tmp_path, _MIN_ADAPTER)
    adp = load_adapter(good)
    assert adp.metric_groups == {"runtime": "Is the process itself healthy?"}
    assert adp.metrics[0].group == "runtime" and adp.metrics[0].desc.startswith("1 while")
    no_desc = _MIN_ADAPTER.replace('    desc: "1 while the target answers its metrics endpoint"\n', "")
    with pytest.raises(ValueError, match="desc"):
        load_adapter(_write_adapter(tmp_path, no_desc))
    dangling = _MIN_ADAPTER.replace("    group: runtime\n", "    group: nowhere\n")
    with pytest.raises(ValueError, match="metric_groups"):
        load_adapter(_write_adapter(tmp_path, dangling))
    empty_desc = _MIN_ADAPTER.replace('    desc: "1 while the target answers its metrics endpoint"',
                                      '    desc: "   "')
    with pytest.raises(ValueError, match="desc"):
        load_adapter(_write_adapter(tmp_path, empty_desc))
    unused = _MIN_ADAPTER.replace('  runtime: "Is the process itself healthy?"\n',
                                  '  runtime: "Is the process itself healthy?"\n  orphan: "?"\n')
    with pytest.raises(ValueError, match="orphan"):
        load_adapter(_write_adapter(tmp_path, unused))
    no_groups = _MIN_ADAPTER.replace("metric_groups:\n  runtime: \"Is the process itself healthy?\"\n", "")
    with pytest.raises(ValueError, match="metric_groups"):
        load_adapter(_write_adapter(tmp_path, no_groups))
    bare = _MIN_ADAPTER.split("metric_groups:")[0]
    assert load_adapter(_write_adapter(tmp_path, bare)).metric_groups == {}      # 只映射告警格式、不接指标：没有类别表
    v1 = _MIN_ADAPTER.replace("schema: delta_rca.adapter@v2", "schema: delta_rca.adapter@v1")
    with pytest.raises(ValueError, match="v1 指标目录不带类别"):
        load_adapter(_write_adapter(tmp_path, v1))
    non_ascii = _MIN_ADAPTER.replace("answers its metrics endpoint", "answers its metrics endpoint（英文载体）")
    with pytest.raises(ValueError, match="ASCII"):
        load_adapter(_write_adapter(tmp_path, non_ascii))
    unknown = _MIN_ADAPTER.replace("    profile: bool_up\n", "    profile: bool_up\n    threshold: 3\n")
    with pytest.raises(ValueError, match="未知字段"):
        load_adapter(_write_adapter(tmp_path, unknown))
    not_bool = _MIN_ADAPTER.replace("    profile: bool_up\n", "    profile: bool_up\n    on_demand: 1\n")
    with pytest.raises(ValueError, match="on_demand"):
        load_adapter(_write_adapter(tmp_path, not_bool))
    assert _adapter_with(tmp_path, "    on_demand: true\n").metrics[0].on_demand is True


def _adapter_with(tmp_path, extra: str):
    return load_adapter(_write_adapter(tmp_path, _MIN_ADAPTER.replace("    profile: bool_up\n", "    profile: bool_up\n" + extra)))


# 服务运行时自身状态：按侧面声明，每面挑的是「不同的事实」而不是把原始指标全搬进来
RUNTIME_STATE_GROUPS = {
    "jvm_memory": {"jvm_gc_pause", "jvm_gc_pause_max", "jvm_heap_after_gc", "jvm_heap_used", "jvm_gc_promoted"},
    "jvm_threads": {"jvm_threads_live", "jvm_threads_runnable", "jvm_threads_blocked"},
    "process": {"process_stable", "process_cpu", "process_files_open"},
    "pod": {"pod_restarts", "pod_ready", "pod_running", "pod_oom_killed"},
    "worker_pools": {"executor_active", "executor_queued", "tomcat_threads_busy", "tomcat_sessions_active"},
    "db_pool": {"db_pool_pending", "db_pool_active", "db_pool_usage", "db_pool_acquire", "db_pool_hold",
                "db_pool_timeouts"},
    "circuit_breaker": {"circuit_breaker_open", "circuit_breaker_rejected"},
}


# 平台服务内部状态（服务端视角）：mysql / redis / 宿主机的 exporter 数据，按类别声明、全部按需补查；
# fixed: 后缀与候选池里这些服务的名字一致（mysql / redis / 172.18.0.2:9100），是本系统的环境事实。
# 区块链节点（fisco）与压测器（workload-runner）不上报任何指标，目录里没有它们的数据——如实缺席。
PLATFORM_ON_DEMAND_GROUPS = {
    "mysql": {"mysql_threads_connected", "mysql_aborted_connects", "mysql_connection_errors",
              "mysql_row_lock_current_waits", "mysql_buffer_pool_wait_free", "mysql_tmp_disk_tables",
              "mysql_open_files", "mysql_command_rate"},
    "redis": {"redis_rejected_connections", "redis_evicted_keys", "redis_keyspace_misses",
              "redis_slowlog_length", "redis_memory_used", "redis_commands_failed"},
    "node": {"node_cpu_usage", "node_mem_used_ratio", "node_disk_io_busy", "node_disk_free_ratio",
             "node_load5", "node_tcp_established"},
}
PLATFORM_ON_DEMAND = set().union(*PLATFORM_ON_DEMAND_GROUPS.values())
PLATFORM_FIXED_OWNER = {"mysql": "fixed:mysql", "redis": "fixed:redis", "node": "fixed:172.18.0.2:9100"}


# 按需补查信号（on_demand）：连续型运行时量，每一窗都在起伏。进常驻表只会稀释预算、重排行首（实测：559/1272 条
# 非真因行与 76/138 条真因行被它夺走「行内最大自身变化」），所以只取数入缓存、留给模型按需补查
ON_DEMAND_SIGNALS = {
    "jvm_gc_pause", "jvm_gc_pause_max", "jvm_heap_after_gc", "jvm_heap_used", "jvm_gc_promoted",
    "jvm_threads_live", "jvm_threads_runnable", "process_cpu", "process_files_open", "disk_free",
    "executor_active", "executor_queued", "tomcat_threads_busy", "tomcat_sessions_active",
    "db_pool_active", "db_pool_usage", "db_pool_acquire", "db_pool_hold",
} | PLATFORM_ON_DEMAND


def test_on_demand_signals_are_exactly_the_continuous_runtime_quantities():
    """按需补查 = 运行时状态里的连续量 + 平台服务内部状态；状态 / 事件型信号与全部旧信号照常进表。"""
    adp = load_adapter()
    spec = adp.spec_by_name
    assert {s for s in spec if spec[s].on_demand} == ON_DEMAND_SIGNALS
    runtime = {s for sigs in RUNTIME_STATE_GROUPS.values() for s in sigs}
    assert ON_DEMAND_SIGNALS - {"disk_free"} - PLATFORM_ON_DEMAND <= runtime and spec["disk_free"].group == "container"
    assert runtime - ON_DEMAND_SIGNALS == {"pod_restarts", "pod_ready", "pod_running", "pod_oom_killed",
                                           "process_stable", "jvm_threads_blocked", "db_pool_pending",
                                           "db_pool_timeouts", "circuit_breaker_open", "circuit_breaker_rejected"}


def test_platform_supplement_signals_declared_by_facet():
    """平台服务内部状态按类别声明：全部 on_demand（进补查缓存与菜单、不进表），归属用 fixed: 固定候选名；
    资源占比类走 ratio_res；说明纯 ASCII 给模型看。"""
    adp = load_adapter()
    spec = adp.spec_by_name
    by_group = defaultdict(set)
    for m in adp.metrics:
        by_group[m.group].add(m.signal)
    # 组的全集 = 表内旧信号 + 平台补查信号；表内旧成员保持原样不被动
    in_table = {
        "mysql": {"mysql_up", "mysql_threads_running", "mysql_row_lock_waits", "mysql_slow_queries"},
        "redis": {"redis_latency_p99", "redis_blocked_clients", "redis_connections"},
        "node": {"node_fs_readonly", "tcp_retransmit_rate"},
    }
    for group, signals in PLATFORM_ON_DEMAND_GROUPS.items():
        assert by_group[group] == in_table[group] | signals, f"{group}: {sorted(by_group[group])}"
        for s in signals:
            assert spec[s].on_demand is True, s
            assert spec[s].owner_mode == PLATFORM_FIXED_OWNER[group], s
            assert spec[s].desc.isascii() and spec[s].group.isascii(), s
    for s in ("node_cpu_usage", "node_mem_used_ratio", "node_disk_free_ratio"):
        assert spec[s].profile == "ratio_res", s
    # 平台补查信号不带任何语义开关（布尔触 0 语义只属于健康量表，服务端计数/量表一律如实呈现）
    for s in PLATFORM_ON_DEMAND:
        assert spec[s].rule == {}, s
        assert spec[s].tier == "primary" or spec[s].tier == "context"


def test_runtime_state_groups_declared_by_facet():
    """服务运行时自身状态按侧面声明；常态为正的健康量表（进程一分钟内没重启过、Pod 就绪、Pod 运行中）
    走「触 0」语义；常态为 0 的事件型信号（被 OOM 杀过）挂主层。"""
    adp = load_adapter()
    by_group = defaultdict(set)
    for m in adp.metrics:
        by_group[m.group].add(m.signal)
    for group, signals in RUNTIME_STATE_GROUPS.items():
        assert by_group[group] == signals, f"{group}: {sorted(by_group[group])}"
    spec = adp.spec_by_name
    assert {s for s in spec if spec[s].tag} == {"pod_restarts"} and spec["pod_restarts"].tag == "restart"
    assert spec["process_stable"].rule == {"zero_dip": True, "clean_base": True}
    assert spec["pod_ready"].rule == spec["pod_running"].rule == {"zero_dip": True, "clean_base": True}
    assert spec["pod_oom_killed"].tier == "primary" and spec["pod_oom_killed"].rule == {}
    # JVM / 进程 / Tomcat 这几族 nacos 也在上报但不带 application 标签：统一用 K8s service 标签定归属（纯 PromQL）
    for s in ("jvm_gc_pause", "jvm_gc_pause_max", "jvm_heap_used", "process_stable", "process_cpu",
              "tomcat_threads_busy"):
        assert spec[s].owner_mode == "application" and 'label_replace(' in spec[s].expr and '"service"' in spec[s].expr


def test_catalog_names_never_appear_in_algorithm_code():
    """目录里的信号名不得出现在算法代码的字符串字面量里：算法层只消费目录对象，不认具体信号。
    （类别名是 pod / process 这类通用词，算法代码的注释里合法会出现，不在此锁。）"""
    adp = load_adapter()
    names = [m.signal for m in adp.metrics]
    files = [ROOT / "delta_rca/policy.py"]
    for sub in ("delta_rca/stage1_nomination", "delta_rca/stage2_distill", "delta_rca/stage3_rerank"):
        files.extend(sorted((ROOT / sub).glob("*.py")))
    violations = []
    for py_path in files:
        for tok in tokenize.generate_tokens(io.StringIO(py_path.read_text(encoding="utf-8")).readline):
            if tok.type != tokenize.STRING:
                continue
            for name in names:
                if name in tok.string:
                    violations.append(f"{py_path.name}:{tok.start[0]} contains {name!r}")
    assert not violations, "算法源码里出现了目录信号名 / 类别名：\n" + "\n".join(violations)


def test_zero_system_hardcoding_in_algorithm_code():
    """核心算法目录与 policy.py 全部源码字符串字面量零 gen3/业务/采集栈硬编码。"""
    violations = []
    files = [ROOT / "delta_rca/policy.py"]
    for sub in ("delta_rca/stage1_nomination", "delta_rca/stage2_distill", "delta_rca/stage3_rerank"):
        files.extend(sorted((ROOT / sub).glob("*.py")))
    for py_path in files:
        src = py_path.read_text(encoding="utf-8")
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type != tokenize.STRING:
                continue
            low = tok.string.lower()
            for bad in FORBIDDEN_GEN3_TOKENS:
                if bad in low:
                    violations.append(f"{py_path.name}:{tok.start[0]} contains {bad!r}")
    assert not violations, "Found hardcoded gen3/domain identifiers in algorithm source:\n" + "\n".join(violations)


def test_gating_independent_of_any_scorer():
    src = (ROOT / "delta_rca/stage3_rerank/probed_rerank.py").read_text(encoding="utf-8")
    assert "heuristic" not in src.lower()


def test_generic_log_normalizer_in_probes():
    from delta_rca.stage3_rerank.probes import normalize_log_template

    a = normalize_log_template("checkout failed orderNo=ORD99881 customerId=100234 costMs=88 ip=10.1.2.3")
    b = normalize_log_template("checkout failed orderNo=ORD11223 customerId=998877 costMs=12 ip=10.9.8.7")
    assert a == b and "ORD99881" not in a and "100234" not in a


def test_adapter_loads_inventory():
    adp = load_adapter()
    assert adp.system_name == "gen3-supply-chain-finance"
    assert len(adp.metrics) >= 30
    assert "fisco-bcos" in adp.dep_trace_by_service
    members, roles, cand_flags, deps = adp.load_inventory()
    assert len(members) >= 15 and deps


def test_continuous_change_has_no_thresholds_and_scales_naturally():
    # 计数：零门槛，只要计数变了就保留连续泊松 z；没变才记 FLAT
    assert count_delta(0, 2)["status"] == CHANGED and count_delta(0, 2)["z"] == 2.0
    assert count_delta(1000, 1100)["z"] > count_delta(1000, 1030)["z"] > 0
    assert count_delta(7, 7)["status"] == FLAT
    # 连续序列：change = delta / max(|base_mean|, base_std)；小漂移数值自然很小，大幅变化自然排前
    tiny = series_delta([0.6447, 0.6447, 0.6448], [0.6449, 0.6449, 0.6450])
    big = series_delta([0.2, 0.2, 0.2], [1.4, 1.4, 1.4])
    assert tiny["status"] == CHANGED and big["status"] == CHANGED
    assert tiny["magnitude"] < 0.001 and big["magnitude"] == pytest.approx(6.0)
    # 剧烈抖动基线（std > |mean|）：以 base_std 为尺，自动压低假大变化
    noisy = series_delta([0.0, 0.0, 10.0, 0.0], [5.0, 5.0, 5.0, 5.0])
    assert noisy["status"] == CHANGED and noisy["magnitude"] < 1.0
    assert series_delta([10, 10, 10], [10, 10, 10])["status"] == FLAT


def test_probes_client_edge_direction_constraint():
    ctx = ProbeContext(
        session_id="s-1",
        window={"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        baseline_window={"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        pool_services=["svc-a", "svc-b"], members=["svc-a", "svc-b"],
        roles={"svc-a": "business", "svc-b": "business"}, dependencies=[("svc-a", "svc-b")],
    )
    q = _edge_query_filter(ctx, "svc-a", "svc-b")
    should = q["bool"]["should"]
    assert any(
        isinstance(x, dict) and "bool" in x
        and {"term": {"Kind.keyword": "SPAN_KIND_CLIENT"}} in x["bool"]["filter"]
        for x in should
    )
    assert math.isfinite(count_delta(0, 3)["z"])
