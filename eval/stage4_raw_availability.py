"""四类故障「原始数据里到底有没有痕迹」核对（delta_rca/eval；零 LLM；只读 Prometheus / ES；读 GT 与台账）。

问的问题：某几类故障第四层判不出来，是数据集里根本没采到能区分的量，还是采了只是没配进目录？
对台账里读过的案，按真因服务取三类原始数据，双窗对比：
  - Prometheus 全量指标名（不做目录过滤）：按指标名聚合，列出故障窗相对基线窗变化最大的几条；
    另看宿主机（node-exporter）全量指标名——平台件没有自己的 pod 指标时只能看宿主机；
  - ES 日志全部级别（现行小抄只取 WARN 及以上）：各级别条数、异常类型分组、故障窗新增或涨得最多的模板；
  - 日志时间分布（按分钟计数，从基线窗起点到故障窗结束后 12 分钟）：时钟被拨快的案，日志时间戳可能落窗外。
只抽台账里读过的案（内容与 GT 会逐案打印）；没读过的案不碰。

用法：.venv/bin/python delta_rca/eval/stage4_raw_availability.py --types disk_io_stress,memory_stress
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from datetime import timedelta
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                              # noqa: E402
from delta_rca.eval.common import BARO_RECORDS, _jsonl                                   # noqa: E402
from delta_rca.eval.fault_types import GT_DIR, load_catalog                               # noqa: E402
from delta_rca.eval.inspected_cases import LAST_UPDATED, inspected_as_of                  # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, _es_search, _iso_z, _parse_iso, build_es_client  # noqa: E402
from delta_rca.stage3_rerank.digest import cut                                            # noqa: E402
from delta_rca.stage3_rerank.probes import _extract_doc_attrs, normalize_log_template       # noqa: E402

SAMPLES_PER_WINDOW = 4
TOP_NAMES = 10
LOG_ROWS = 80
WARN_ROWS = 2000
TAIL_MIN = 12


def _instant(endpoint: str, selector: str, at: str) -> list[dict]:
    q = urllib.parse.urlencode({"query": selector, "time": at})
    req = urllib.request.Request(f"{endpoint.rstrip('/')}/api/v1/query?{q}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("status") != "success":
        raise RuntimeError(f"Prometheus instant query failed: {data.get('error')}")
    return data["data"]["result"]


def _times(win: dict) -> list[str]:
    s, e = _parse_iso(win["start"]), _parse_iso(win["end"])
    step = (e - s) / SAMPLES_PER_WINDOW
    return [_iso_z(s + step * (i + 0.5)) for i in range(SAMPLES_PER_WINDOW)]


def _scan_selector(endpoint: str, selector: str, base_win: dict, fault_win: dict) -> dict[str, dict]:
    """按指标名聚合：各采样点全部序列的取值 → 基线 / 故障的均值与最大值、序列条数。"""
    acc: dict[str, dict] = {}
    for wkey, win in (("base", base_win), ("fault", fault_win)):
        for at in _times(win):
            for s in _instant(endpoint, selector, at):
                try:
                    v = float(s["value"][1])
                except (KeyError, TypeError, ValueError):
                    continue
                a = acc.setdefault(s["metric"].get("__name__", "?"), {"base": [], "fault": [], "n": 0})
                a[wkey].append(v)
                a["n"] += 1
    out = {}
    for name, a in acc.items():
        b = sum(a["base"]) / len(a["base"]) if a["base"] else 0.0
        f = sum(a["fault"]) / len(a["fault"]) if a["fault"] else 0.0
        rel = abs(f - b) / max(abs(b), abs(f), 1e-9)
        out[name] = {"base": b, "fault": f, "base_max": max(a["base"], default=0.0),
                     "fault_max": max(a["fault"], default=0.0), "rel": rel, "n": a["n"]}
    return out


def _fmt_top(scanned: dict[str, dict]) -> list[str]:
    moved = [v | {"name": k} for k, v in scanned.items() if v["n"] >= 2 * SAMPLES_PER_WINDOW and v["rel"] > 0]
    moved.sort(key=lambda v: -v["rel"])
    lines = [f"  {v['name']}: mean {_g(v['base'])} -> {_g(v['fault'])}, max {_g(v['base_max'])} -> "
             f"{_g(v['fault_max'])} (rel {v['rel']:.2f})" for v in moved[:TOP_NAMES]]
    return [f"  metric names seen: {len(scanned)}; names with any change: {len(moved)}"] + lines


def _g(v: float) -> str:
    return f"{v:.4g}"


def _log_rows(es, index: str, service_field: str, service: str, start: str, end: str, sch) -> tuple[dict, list[dict]]:
    src_fields = ["@timestamp", "SeverityNumber", "Body"] + [f"Attributes.{k}" for k in sch.log_error_attrs]
    body = {
        "size": LOG_ROWS, "sort": [{"@timestamp": "asc"}], "_source": src_fields,
        "query": {"bool": {"filter": [
            {"term": {service_field: service}},
            {"range": {"@timestamp": {"gte": start, "lte": end}}}]}},
        "aggs": {"sev": {"terms": {"field": "SeverityNumber", "size": 30}}},
        "track_total_hits": True,
    }
    p, err = _es_search(es, index, body)
    if err or not p:
        raise RuntimeError(f"日志查询失败：{err}")
    sev = {int(b["key"]): int(b["doc_count"]) for b in p["aggregations"]["sev"]["buckets"]}
    rows = []
    for h in p["hits"]["hits"]:
        src = h.get("_source") or {}
        rows.append({"ts": src.get("@timestamp"), "sev": int(src.get("SeverityNumber") or 0),
                     "tpl": normalize_log_template(src.get("Body") or "", _extract_doc_attrs(src), sch)})
    return {"total": int(p["hits"]["total"]["value"]), "sev": sev}, rows


def _histogram(es, index: str, service_field: str, service: str, start: str, end: str) -> list[int]:
    body = {"size": 0, "query": {"bool": {"filter": [
        {"term": {service_field: service}}, {"range": {"@timestamp": {"gte": start, "lte": end}}}]}},
        "aggs": {"m": {"date_histogram": {"field": "@timestamp", "fixed_interval": "1m"}}}}
    p, err = _es_search(es, index, body)
    if err or not p:
        return []
    return [int(b["doc_count"]) for b in p["aggregations"]["m"]["buckets"]]


def _named(scanned: dict[str, dict], names: tuple, label: str) -> list[str]:
    """点名指标的双窗取值（基线均值 -> 故障均值 / 最大值）；没采到就如实说没有。"""
    rows = [f"    {n}: mean {_g(v['base'])} -> {_g(v['fault'])}, max {_g(v['base_max'])} -> {_g(v['fault_max'])}"
            for n in names if (v := scanned.get(n))]
    return [f"  [prom: {label}] " + (f"{len(rows)}/{len(names)} names present" if rows else "none of the names present")] + rows


def _latency_max(scanned: dict[str, dict]) -> list[str]:
    """耗时类「最大值」量表（指标名含 seconds 且以 max 结尾）：故障窗最大值涨得最多的几条。"""
    rows = [(v["fault_max"], n, v) for n, v in scanned.items() if "seconds" in n and n.endswith("_max")]
    rows.sort(key=lambda r: -r[0])
    return [f"  [prom: longest-duration gauges] {len(rows)} names"] + [
        f"    {n}: max {_g(v['base_max'])} -> {_g(v['fault_max'])}" for _, n, v in rows[:6]]


NET_COUNTERS = ("container_network_transmit_bytes_total", "container_network_receive_bytes_total",
                "container_network_transmit_packets_dropped_total", "container_network_receive_packets_dropped_total")


def _net_rates(endpoint: str, pod: str, base_win: dict, fault_win: dict) -> list[str]:
    """pod 网卡收发速率（每秒，窗内平均 / 窗内最大）；数据集里没有这几条就如实说没有。"""
    rows = []
    step = PromClient(endpoint).step                      # 取数步长：与第二层同一个来源（由对比窗声明推出）
    for name in NET_COUNTERS:
        vals = {}
        for wkey, win in (("base", base_win), ("fault", fault_win)):
            q = urllib.parse.urlencode({"query": f'sum(rate({name}{{pod="{pod}"}}[1m]))', "start": win["start"],
                                        "end": win["end"], "step": step})
            with urllib.request.urlopen(f"{endpoint.rstrip('/')}/api/v1/query_range?{q}", timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            res = (data.get("data") or {}).get("result") or []
            xs = []
            for r in res:
                xs += [float(v[1]) for v in r.get("values") or []]
            vals[wkey] = (sum(xs) / len(xs), max(xs)) if xs else None
        b, f = vals["base"], vals["fault"]
        if b is None and f is None:
            rows.append(f"    {name}: not scraped")
        else:
            bm = f"mean {_g(b[0])}, max {_g(b[1])}" if b else "no data"
            fm = f"mean {_g(f[0])}, max {_g(f[1])}" if f else "no data"
            rows.append(f"    {name}: {bm} -> {fm}")
    return ["  [prom: pod network rates per second]"] + rows


def _warn_templates(es, index: str, service: str, start: str, end: str) -> tuple[int, list]:
    """某时间范围内该服务 WARN 及以上的模板计数（全部取回，不抽样；异常类型已由模板归一带在模板头部）。"""
    sch = load_adapter().telemetry_schema
    body = {"size": WARN_ROWS, "sort": [{"@timestamp": "asc"}], "track_total_hits": True,
            "_source": ["@timestamp", "SeverityNumber", "Body"] + [f"Attributes.{k}" for k in sch.log_error_attrs],
            "query": {"bool": {"filter": [
                {"term": {sch.service_field: service}}, {"range": {"SeverityNumber": {"gte": 13}}},
                {"range": {"@timestamp": {"gte": start, "lte": end}}}]}},
            "aggs": {"ex": {"terms": {"field": sch.trace_error_fields["exception_type"], "size": 8}}}}
    p, err = _es_search(es, index, body)
    if err or not p:
        raise RuntimeError(f"日志查询失败：{err}")
    cnt: Counter = Counter()
    for h in p["hits"]["hits"]:
        src = h.get("_source") or {}
        cnt[normalize_log_template(src.get("Body") or "", _extract_doc_attrs(src), sch)] += 1
    ex = {b["key"]: int(b["doc_count"]) for b in p["aggregations"]["ex"]["buckets"]}
    return int(p["hits"]["total"]["value"]), cnt.most_common(8), ex


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--types", default="disk_io_stress,memory_stress,network_bandwidth_limit,clock_skew")
    ap.add_argument("--stage2", default="delta_rca/outputs/stage2_m3_gen_v8")
    ap.add_argument("--node-job", default="", help="宿主机 node-exporter 的 instance（空 = 适配器里 node-exporter 的别名值）")
    ap.add_argument("--out", default="delta_rca/outputs/stage4_raw_availability.txt")
    a = ap.parse_args(argv)

    seen_all = inspected_as_of(LAST_UPDATED)
    catalog = load_catalog()
    gt_service = {r["session_id"]: r for r in _jsonl(BARO_RECORDS)}
    adp = load_adapter()
    sch = adp.telemetry_schema
    endpoint = adp.prom_endpoint
    es = build_es_client()
    node_selector = f'{{instance="{a.node_job or [v for v in adp.job_aliases.values() if ":" in v][0]}"}}'
    store_selector = '{__name__=~"mysql_.*"}'

    out: list[str] = []
    for ftype in [t.strip() for t in a.types.split(",") if t.strip()]:
        sids = sorted(s for s, v in catalog["sessions"].items() if v["type"] == ftype and s in seen_all)
        out.append(f"################ {ftype}: inspected {len(sids)} case(s)")
        for sid in sids:
            doc = json.loads((ROOT / a.stage2 / f"{sid}.json").read_text(encoding="utf-8"))
            g = gt_service[sid]
            gt_dir = [p for p in GT_DIR.iterdir() if p.name.startswith(sid + "__")][0]
            gt = json.loads((gt_dir / "ground_truth.json").read_text(encoding="utf-8"))
            svc, pod = gt["fault"]["target"], (gt.get("timeline") or {}).get("target_pod")
            bw, fw = doc["baseline_window"], doc["window"]
            out.append(f"===== {sid} | target {svc} | pod {pod} | mechanism {gt['fault'].get('mechanism')}")
            try:
                if pod:
                    pod_scan = _scan_selector(endpoint, f'{{pod="{pod}"}}', bw, fw)
                    out.append("  [prom: pod, all metric names]")
                    out += _fmt_top(pod_scan)
                    out += _named(pod_scan, ("container_memory_working_set_bytes", "container_memory_usage_bytes",
                                             "container_memory_max_usage_bytes", "jvm_memory_used_bytes"), "pod memory")
                    out += _latency_max(pod_scan)
                    out += _net_rates(endpoint, pod, bw, fw)
                else:
                    store_scan = _scan_selector(endpoint, store_selector, bw, fw)
                    out.append("  [prom: database exporter, all metric names]")
                    out += _fmt_top(store_scan)
                node_scan = _scan_selector(endpoint, node_selector, bw, fw)
                out.append(f"  [prom: host node, all metric names] {node_selector}")
                out += _fmt_top(node_scan)
                out += _named(node_scan, ("node_disk_io_time_seconds_total", "node_disk_read_time_seconds_total",
                                          "node_disk_write_time_seconds_total", "node_pressure_io_waiting_seconds_total",
                                          "node_disk_io_time_weighted_seconds_total"), "host disk io")
                b, b_rows = _log_rows(es, adp.logs_index, sch.service_field, svc, bw["start"], bw["end"], sch)
                f, f_rows = _log_rows(es, adp.logs_index, sch.service_field, svc, fw["start"], fw["end"], sch)
                out.append(f"  [logs: all levels] total {b['total']} -> {f['total']}; by severity "
                           f"{b['sev']} -> {f['sev']}")
                bc, fc, fsev = Counter(r["tpl"] for r in b_rows), Counter(r["tpl"] for r in f_rows), {}
                for r in b_rows + f_rows:
                    fsev[r["tpl"]] = max(fsev.get(r["tpl"], 0), r["sev"])
                inc = sorted(((fc[t] - bc.get(t, 0), t) for t in fc), key=lambda x: (-x[0], x[1]))[:6]
                for d, t in inc:
                    if d <= 0:
                        break
                    out.append(f"    +{d} sev{fsev[t]} ({bc.get(t, 0)}->{fc[t]}): {cut(t, 150)}")
                end_ext = _iso_z(_parse_iso(fw["end"]) + timedelta(minutes=TAIL_MIN))
                out.append("  [logs: docs per minute from baseline start to fault end + "
                           f"{TAIL_MIN} min] {_histogram(es, adp.logs_index, sch.service_field, svc, bw['start'], end_ext)}")
                for label, x0, x1 in (("fault window", fw["start"], fw["end"]), (f"tail window (fault end..+{TAIL_MIN} min)", fw["end"], end_ext)):
                    total, top, ex = _warn_templates(es, adp.logs_index, svc, x0, x1)
                    out.append(f"  [logs: WARN+ templates in {label}] total {total}; exception types {ex}; top "
                               + " || ".join(f"{cut(k, 120)} x{v}" for k, v in top[:5]))
            except Exception as ex:      # 如实记错，不静默
                out.append(f"  !! failed: {ex!r}")
            out.append("")
            print(f"{sid} done", flush=True)
    (ROOT / a.out).write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main()
