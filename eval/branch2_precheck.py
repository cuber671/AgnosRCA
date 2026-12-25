"""分支 2（无状态事件）零 LLM 体检：日志高密度摘要 & WARN 盲区 + 指标现场盲扫 vs on_demand 对比（delta_rca/eval）。

只针对 classify_structure(doc)["route"] == "no_state_event" 的案子（完整遥测 61 案 / 合成目录 59 案），
只读查 ES 与 Prometheus，不调用任何 LLM，不打印逐案案号、真因或日志原文。
可选 --gt-audit：按集合级计数对比真因与 M3 错选对象的覆盖与相对偏离（登记 SET_LEVEL_AUDITS）。

用法：
  .venv/bin/python delta_rca/eval/branch2_precheck.py \
      --stage2 delta_rca/outputs/stage2_m3_gen_fulltel \
      --out delta_rca/outputs/branch2_precheck_fulltel \
      [--baseline-run delta_rca/outputs/stage3_m3_fulltel_v9_llm] [--gt-audit] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                                    # noqa: E402
from delta_rca.eval.common import BARO_RECORDS, _jsonl                                        # noqa: E402
from delta_rca.stage1_nomination.statistical import _guard_out                                # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, build_es_client                        # noqa: E402
from delta_rca.stage2_distill.table import _std_z, render_table                               # noqa: E402
from delta_rca.stage3_rerank import log_summary as L                                          # noqa: E402
from delta_rca.stage3_rerank import metric_sweep as M                                         # noqa: E402
from delta_rca.stage3_rerank.probes import ProbeContext                                       # noqa: E402
from delta_rca.stage3_rerank.routing import ROUTE_NO_STATE_EVENT, classify_structure          # noqa: E402


def _max_z(items: list[dict]) -> float:
    zs = [z for it in items if (z := _std_z(it)) is not None]
    return max(zs) if zs else 0.0


def _has_from_zero(items: list[dict]) -> bool:
    return any(bool(it.get("from_zero")) for it in items)


def run_case(doc: dict, ctx: ProbeContext, excl_raw: set[str], *, reuse_log_doc: dict | None = None, skip_logs: bool = False) -> dict:
    """单案（无状态事件）零 LLM 体检：ERROR 高密度日志摘要、WARN+ERROR 盲区核对、原始指标盲扫、缓存 on_demand 释放。"""
    t0 = time.time()
    base_tbl = render_table(doc)
    if skip_logs:
        err_logs = {c["service"]: {"cell": "none", "n_tags_rising": 0, "n_tags_shown": 0, "n_msgs_rising": 0,
                                   "n_msgs_shown": 0, "n_new_msgs_rising": 0, "n_new_msgs_shown": 0,
                                   "proxy": False, "sampled": False} for c in doc["candidates"]}
        warn_logs = {c["service"]: {"cell_nonempty": False, "n_msgs_rising": 0, "n_new_msgs_rising": 0}
                     for c in doc["candidates"]}
        log_s = 0.0
    elif reuse_log_doc is not None:
        err_logs = reuse_log_doc["err_logs"]
        warn_logs = reuse_log_doc["warn_logs"]
        log_s = reuse_log_doc["log_s"]
    else:
        t_log0 = time.time()
        err_logs = L.log_summary_cells_for(ctx, doc, tiers=(L.ERR_SEVERITY,))
        warn_logs = {svc: {"cell_nonempty": v["cell"] != "none", "n_msgs_rising": v["n_msgs_rising"],
                           "n_new_msgs_rising": v["n_new_msgs_rising"]}
                     for svc, v in L.log_summary_cells_for(ctx, doc, tiers=(L.WARN_SEVERITY,)).items()}
        log_s = round(time.time() - t_log0, 2)

    t_sw0 = time.time()
    sweep = {}
    for c in doc["candidates"]:
        svc = c["service"]
        sweep[svc] = M.sweep_service_metrics(
            ctx.prom, svc, ctx.adapter,
            b0=ctx.b0, t0=ctx.t0, t1=ctx.t1, exclude_names=excl_raw,
        )
    sweep_s = round(time.time() - t_sw0, 2)

    on_demand = M.on_demand_metric_cells(doc)

    # 剥离大数据只存结构化汇总字段（不落盘原始大序列）
    def _compact_metrics(d: dict[str, dict], key_field: str) -> dict[str, dict]:
        out = {}
        for svc, v in d.items():
            out[svc] = {
                "cell": v["cell"],
                "chars": len(v["cell"]),
                "n_moved": v["n_moved_metrics"],
                "n_series_eval": v.get("n_series_eval", 0),
                "top_names": [it[key_field] for it in v["items"]],
                "max_z": round(_max_z(v["items"]), 3),
                "has_from_zero": _has_from_zero(v["items"]),
            }
        return out

    return {
        "session_id": doc["session_id"],
        "n_rows": len(doc["candidates"]),
        "pool_services": list(doc["pool_services"]),
        "base_chars": base_tbl["chars"],
        "base_est_tokens": base_tbl["est_tokens"],
        "elapsed_s": round(time.time() - t0, 2),
        "log_s": log_s,
        "sweep_s": sweep_s,
        "err_logs": err_logs,
        "warn_logs": warn_logs,
        "sweep": _compact_metrics(sweep, "metric"),
        "on_demand": _compact_metrics(on_demand, "signal"),
    }


def _summarize(recs: list[dict], *, gt: dict[str, str] | None = None, base_top1: dict[str, str] | None = None) -> dict:
    n = len(recs)
    n_rows = sum(r["n_rows"] for r in recs)

    # 1. 日志高密度摘要 & WARN 盲区
    err_filled = err_proxy = warn_only_rows = 0
    tags_tot = tags_sh = msgs_tot = msgs_sh = new_tot = new_sh = 0
    err_chars_cases = []
    for r in recs:
        case_chars = 0
        for svc, v in r["err_logs"].items():
            has_err = v["cell"] not in ("none", "unavailable")
            has_warn = r["warn_logs"][svc]["cell_nonempty"]
            err_filled += int(has_err)
            err_proxy += int(has_err and v["proxy"])
            warn_only_rows += int((not has_err) and has_warn)
            tags_tot += v["n_tags_rising"]
            tags_sh += v["n_tags_shown"]
            msgs_tot += v["n_msgs_rising"]
            msgs_sh += v["n_msgs_shown"]
            new_tot += v["n_new_msgs_rising"]
            new_sh += v["n_new_msgs_shown"]
            case_chars += len(" | ") + len(v["cell"])
        err_chars_cases.append(case_chars)

    # 2. 指标盲扫 vs on_demand
    sw_filled = od_filled = sw_when_od_none = 0
    sw_chars_cases, od_chars_cases = [], []
    sw_name_freq: Counter = Counter()
    od_name_freq: Counter = Counter()
    sw_moved_sum = od_moved_sum = sw_series_sum = 0
    for r in recs:
        sc = oc = 0
        for svc in r["pool_services"]:
            sv, ov = r["sweep"][svc], r["on_demand"][svc]
            has_sw, has_od = sv["cell"] != "none", ov["cell"] != "none"
            sw_filled += int(has_sw)
            od_filled += int(has_od)
            sw_when_od_none += int(has_sw and not has_od)
            sw_moved_sum += sv["n_moved"]
            od_moved_sum += ov["n_moved"]
            sw_series_sum += sv["n_series_eval"]
            sw_name_freq.update(sv["top_names"])
            od_name_freq.update(ov["top_names"])
            sc += len(" | ") + sv["chars"]
            oc += len(" | ") + ov["chars"]
        sw_chars_cases.append(sc)
        od_chars_cases.append(oc)

    base_tok_avg = sum(r["base_est_tokens"] for r in recs) / n
    summary: dict = {
        "n_cases": n, "n_rows": n_rows,
        "base_est_tokens_avg": round(base_tok_avg, 1),
        "timing_avg_s": {
            "log": round(sum(r["log_s"] for r in recs) / n, 2),
            "sweep": round(sum(r["sweep_s"] for r in recs) / n, 2),
        },
        "log_summary": {
            "rows_with_rising_err": err_filled,
            "rows_with_proxy_err": err_proxy,
            "rows_warn_only_no_err": warn_only_rows,
            "tags_shown_of_rising": f"{tags_sh}/{tags_tot}",
            "msgs_shown_of_rising": f"{msgs_sh}/{msgs_tot}",
            "new_msgs_shown_of_rising": f"{new_sh}/{new_tot}",
            "avg_items_shown_per_filled_row": round((tags_sh + msgs_sh) / max(1, err_filled), 2),
            "extra_est_tokens_avg": round(sum(err_chars_cases) / n / 4, 1),
        },
        "metric_sweep": {
            "rows_filled": sw_filled,
            "rows_filled_when_on_demand_none": sw_when_od_none,
            "avg_unseen_moved_metrics_per_row": round(sw_moved_sum / n_rows, 1),
            "avg_series_eval_per_row": round(sw_series_sum / n_rows, 1),
            "extra_est_tokens_avg": round(sum(sw_chars_cases) / n / 4, 1),
            "top15_frequent_metrics": sw_name_freq.most_common(15),
        },
        "on_demand": {
            "rows_filled": od_filled,
            "avg_moved_metrics_per_row": round(od_moved_sum / n_rows, 1),
            "extra_est_tokens_avg": round(sum(od_chars_cases) / n / 4, 1),
            "top15_frequent_signals": od_name_freq.most_common(15),
        },
    }

    if gt is not None:
        ga = Counter()
        miss = Counter()
        for r in recs:
            sid = r["session_id"]
            g = gt.get(sid)
            if not g or g not in r["pool_services"]:
                ga["gt_not_in_pool"] += 1
                continue
            ga["gt_in_pool"] += 1
            gt_err = r["err_logs"][g]["cell"] not in ("none", "unavailable")
            gt_new_err = r["err_logs"][g]["n_new_msgs_rising"] > 0
            gt_warn = r["warn_logs"][g]["cell_nonempty"]
            ga["gt_has_rising_err"] += int(gt_err)
            ga["gt_has_new_err"] += int(gt_new_err)
            ga["gt_warn_only_no_err"] += int((not gt_err) and gt_warn)
            ga["gt_no_log_at_all"] += int((not gt_err) and (not gt_warn))
            ga["gt_has_sweep"] += int(r["sweep"][g]["cell"] != "none")
            ga["gt_has_on_demand"] += int(r["on_demand"][g]["cell"] != "none")
            ga["gt_sweep_top1_z_is_max_in_pool"] += int(
                r["sweep"][g]["max_z"] > 0
                and r["sweep"][g]["max_z"] >= max(v["max_z"] for v in r["sweep"].values())
            )
            ga["gt_od_top1_z_is_max_in_pool"] += int(
                r["on_demand"][g]["max_z"] > 0
                and r["on_demand"][g]["max_z"] >= max(v["max_z"] for v in r["on_demand"].values())
            )

            if base_top1 and sid in base_top1 and base_top1[sid] != g and base_top1[sid] in r["pool_services"]:
                sel = base_top1[sid]
                miss["n"] += 1
                sel_err = r["err_logs"][sel]["cell"] not in ("none", "unavailable")
                sel_new = r["err_logs"][sel]["n_new_msgs_rising"] > 0
                miss["gt_err"] += int(gt_err)
                miss["sel_err"] += int(sel_err)
                miss["only_gt_err"] += int(gt_err and not sel_err)
                miss["only_sel_err"] += int(sel_err and not gt_err)
                miss["only_gt_new_err"] += int(gt_new_err and not sel_new)
                miss["only_sel_new_err"] += int(sel_new and not gt_new_err)
                miss["gt_warn_only"] += int((not gt_err) and gt_warn)
                miss["gt_higher_sweep_z"] += int(r["sweep"][g]["max_z"] > r["sweep"][sel]["max_z"])
                miss["sel_higher_sweep_z"] += int(r["sweep"][sel]["max_z"] > r["sweep"][g]["max_z"])
                miss["gt_higher_od_z"] += int(r["on_demand"][g]["max_z"] > r["on_demand"][sel]["max_z"])
                miss["sel_higher_od_z"] += int(r["on_demand"][sel]["max_z"] > r["on_demand"][g]["max_z"])
                miss["gt_od_only_has_data"] += int(r["on_demand"][g]["cell"] != "none" and r["on_demand"][sel]["cell"] == "none")
                miss["sel_od_only_has_data"] += int(r["on_demand"][sel]["cell"] != "none" and r["on_demand"][g]["cell"] == "none")
        summary["gt_set_level"] = dict(ga)
        if miss:
            summary["m3_miss_set_level"] = dict(miss)
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage2", default="delta_rca/outputs/stage2_m3_gen_fulltel")
    ap.add_argument("--out", default="delta_rca/outputs/branch2_precheck_fulltel")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--baseline-run", default="delta_rca/outputs/stage3_m3_fulltel_v9_llm")
    ap.add_argument("--reuse-logs", default="", help="复用已有体检目录的日志摘要，只重跑指标盲扫")
    ap.add_argument("--skip-logs", action="store_true", help="跳过 ES 日志查询，只跑指标盲扫")
    ap.add_argument("--gt-audit", action="store_true", help="附加集合级 GT 对比（不打印案号与原文；须登记台账）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    out_dir = _guard_out(ROOT / a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse_dir = (ROOT / a.reuse_logs) if a.reuse_logs else None
    adp = load_adapter(a.adapter or None)
    members, roles, _, deps = adp.load_inventory()
    excl_raw = M.covered_in_table_raw_metrics(adp)

    # 只选无状态事件（no_state_event）的案子
    target_files = []
    for p in sorted((ROOT / a.stage2).glob("session-*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        if classify_structure(doc)["route"] == ROUTE_NO_STATE_EVENT:
            target_files.append(p)
    if a.limit:
        target_files = target_files[:a.limit]
    if not target_files:
        raise ValueError(f"{a.stage2} 下无 no_state_event 案")

    prom = PromClient(adp.prom_endpoint)
    es = None if (reuse_dir or a.skip_logs) else build_es_client()
    todo = [p for p in target_files if not (a.resume and (out_dir / p.name).exists())]
    t0 = time.time()

    def work(p: Path) -> None:
        doc = json.loads(p.read_text(encoding="utf-8"))
        ctx = ProbeContext(
            session_id=doc["session_id"], window=doc["window"], baseline_window=doc["baseline_window"],
            pool_services=doc["pool_services"], members=members, roles=roles, dependencies=deps,
            prom=prom, es=es, stage2_doc=doc, adapter=adp,
        )
        rlog = json.loads((reuse_dir / p.name).read_text(encoding="utf-8")) if reuse_dir else None
        res = run_case(doc, ctx, excl_raw, reuse_log_doc=rlog, skip_logs=a.skip_logs)
        (out_dir / p.name).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    try:
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            for i, fut in enumerate(as_completed([ex.submit(work, p) for p in todo]), 1):
                fut.result()
                if i % 10 == 0 or i == len(todo):
                    print(f"[branch2-precheck] {i}/{len(todo)}", flush=True)
    finally:
        if es is not None:
            es.close()

    allowed = {p.name for p in target_files}
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("session-*.json")) if p.name in allowed]
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)} if a.gt_audit else None
    base_top1 = None
    if a.gt_audit and a.baseline_run:
        bp = ROOT / a.baseline_run / "run_records.jsonl"
        if bp.exists():
            base_top1 = {r["session_id"]: (r.get("ranking") or [None])[0]
                         for r in _jsonl(bp) if r.get("status") == "OK"}

    summary = _summarize(recs, gt=gt, base_top1=base_top1)
    summary["stage2"] = a.stage2
    summary["elapsed_total_s"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    ls, sw, od = summary["log_summary"], summary["metric_sweep"], summary["on_demand"]
    print(f"\n===== 分支 2 零 LLM 体检：{a.stage2}（{summary['n_cases']} 无事件案 / {summary['n_rows']} 行，用时 {summary['elapsed_total_s']}s）=====")
    print(f"单案均耗时：日志 {summary['timing_avg_s']['log']}s | 指标盲扫 {summary['timing_avg_s']['sweep']}s；原核心表均 {summary['base_est_tokens_avg']} tok")
    print(f"[日志高密度 ERROR 摘要] 有内容行 {ls['rows_with_rising_err']}/{summary['n_rows']}（含平台代理 {ls['rows_with_proxy_err']}）；"
          f"仅 WARN 上升无 ERROR 行 {ls['rows_warn_only_no_err']}/{summary['n_rows']}")
    print(f"   标签列出 {ls['tags_shown_of_rising']} | 骨架列出 {ls['msgs_shown_of_rising']}（新发 {ls['new_msgs_shown_of_rising']}）| "
          f"有内容行均列 {ls['avg_items_shown_per_filled_row']} 项 | 均增 +{ls['extra_est_tokens_avg']} tok/案")
    print(f"[指标现场盲扫] 有内容行 {sw['rows_filled']}/{summary['n_rows']}（on_demand 为空时补出 {sw['rows_filled_when_on_demand_none']} 行），"
          f"每行均扫 {sw['avg_series_eval_per_row']} 条序列 / 异动 {sw['avg_unseen_moved_metrics_per_row']} 个指标 | 均增 +{sw['extra_est_tokens_avg']} tok/案")
    print(f"   高频 Top-8 盲扫指标：{sw['top15_frequent_metrics'][:8]}")
    print(f"[缓存 on_demand 释放] 有内容行 {od['rows_filled']}/{summary['n_rows']}，每行均异动 {od['avg_moved_metrics_per_row']} 个信号 | 均增 +{od['extra_est_tokens_avg']} tok/案")
    print(f"   高频 Top-8 on_demand：{od['top15_frequent_signals'][:8]}")
    if "gt_set_level" in summary:
        print(f"[集合级 GT 核对（无事件全集）] {summary['gt_set_level']}")
    if "m3_miss_set_level" in summary:
        print(f"[集合级 GT 核对（M3 无事件错案）] {summary['m3_miss_set_level']}")


if __name__ == "__main__":
    main()
