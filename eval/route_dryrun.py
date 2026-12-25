"""结构分流（方向 E）零 LLM / 零 GT 离线体检（delta_rca/eval）。

核对内容（全量 142 案，零 LLM、不读 GT、不打印案号与原文）：
  1. 结构分流人数与比例（state_event vs no_state_event），并逐案验明 classify_structure 与渲染表里
     [reached 0] / [restarted] 的出现 100% 一致；
  2. 告警规则栏（alert_rules）：覆盖行数、每带警行规则条数、字符长度、预算截断数、纯 ASCII 与零竖线、
     原 9 列逐行逐字节未被挤占；
  3. 调用边错误分组栏（call_errors）：支持实时只读查 ES（--live-es）或只读复用 --call-cache（如
     content_table_dryrun/ 或前一次体检缓存），对比「均匀加调用边」与「只在无状态事件路加调用边」的
     ES 查询边数节省与 token 体量；
  4. 五种口径（核心 9 列 / all_alert_rules / all_call_errors / structured）的逐案估算 token 均值与最大值，
     以及判读原则 / 回复格式 / 栏图例指纹核验。

用法：
  .venv/bin/python delta_rca/eval/route_dryrun.py \
      --stage2 delta_rca/outputs/stage2_m3_gen_fulltel \
      --out delta_rca/outputs/route_dryrun_fulltel [--live-es] [--workers 4]
"""
from __future__ import annotations

import argparse
import hashlib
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
from delta_rca.stage1_nomination.statistical import _guard_out                                # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, build_es_client                        # noqa: E402
from delta_rca.stage2_distill.table import render_table                                       # noqa: E402
from delta_rca.stage3_rerank import content_table as C                                        # noqa: E402
from delta_rca.stage3_rerank import routing as R                                              # noqa: E402
from delta_rca.stage3_rerank.probes import ProbeContext                                       # noqa: E402
from delta_rca.stage3_rerank.prompt import build_rerank_table, evidence_rules, reply_tail     # noqa: E402


def _fp(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def inspect_case(
    doc: dict,
    alerts: list[dict],
    members: list[str],
    schema,
    *,
    call_cells: dict[str, str] | None = None,
) -> dict:
    """单案零 LLM / 零 GT 体检：结构一致性、告警规则栏、调用边栏（若提供）与分流表。"""
    base = render_table(doc)
    base_lines = base["text"].splitlines()
    n = len(doc["candidates"])
    info = R.classify_structure(doc)
    # 核对：表正文里出现 [reached 0] 或 [restarted] ⇔ route == state_event
    rows_txt = base_lines[3:3 + n]
    rendered_ev = any(("[reached 0]" in row or "[restarted]" in row) for row in rows_txt)
    if rendered_ev != info["has_state_event"]:
        raise ValueError(f"结构判别与渲染表不一致：{doc['session_id']} rendered={rendered_ev} cls={info}")

    # 告警规则栏（所有案都测一次，既支持 structured 的 state_event 路，也支持 all_alert_rules 均匀对照）
    rule_cells = R.alert_rule_cells(alerts, doc, members, schema)
    rule_tbl = build_rerank_table(doc, rule_cells=rule_cells)
    rule_lines = rule_tbl["text"].splitlines()
    rule_untouched = all(rule_lines[3 + i].startswith(base_lines[3 + i] + " | ") for i in range(n))
    rule_ascii = rule_tbl["text"].isascii()
    rule_no_pipe = all("|" not in v and "\n" not in v for v in rule_cells.values())
    rule_truncated = sum(1 for v in rule_cells.values() if "more rules not listed)" in v)
    bearing_lens = [len(v) for v in rule_cells.values() if v != "none"]
    pool = set(doc["pool_services"])
    unique_err_edges = {pair for c in doc["candidates"] for pair in C.error_edges(c, pool)}

    out = {
        "session_id": doc["session_id"],
        "route": info["route"],
        "n_rows": n,
        "n_state_event_rows": info["n_state_event_rows"],
        "n_from_zero_rows": info["n_from_zero_rows"],
        "base_est_tokens": base["est_tokens"],
        "base_chars": base["chars"],
        "rule_est_tokens": rule_tbl["est_tokens"],
        "rule_chars": rule_tbl["chars"],
        "rule_rows_filled": rule_tbl["rows_with_rules"],
        "rule_truncated_rows": rule_truncated,
        "rule_max_cell_chars": max(bearing_lens) if bearing_lens else 0,
        "rule_untouched": rule_untouched,
        "rule_ascii": rule_ascii,
        "rule_no_pipe": rule_no_pipe,
        "n_unique_error_edges": len(unique_err_edges),
    }

    if call_cells is not None:
        call_tbl = build_rerank_table(doc, call_cells=call_cells)
        call_lines = call_tbl["text"].splitlines()
        call_untouched = all(call_lines[3 + i].startswith(base_lines[3 + i] + " | ") for i in range(n))
        out.update({
            "call_est_tokens": call_tbl["est_tokens"],
            "call_chars": call_tbl["chars"],
            "call_rows_filled": call_tbl["rows_with_calls"],
            "call_untouched": call_untouched,
            "call_ascii": call_tbl["text"].isascii(),
            "structured_est_tokens": rule_tbl["est_tokens"] if info["has_state_event"] else call_tbl["est_tokens"],
            "structured_enrichment": R.enrichment_for(info["route"], "structured"),
        })
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage2", default="delta_rca/outputs/stage2_m3_gen_fulltel")
    ap.add_argument("--out", default="delta_rca/outputs/route_dryrun_fulltel")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--sessions-dir", default="data/sessions")
    ap.add_argument("--live-es", action="store_true", help="实时只读查 ES 算调用边栏（否则只算结构与告警规则栏）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    out_dir = _guard_out(ROOT / a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    adp = load_adapter(a.adapter or None)
    members, roles, _, deps = adp.load_inventory()
    sessions_dir = ROOT / a.sessions_dir
    files = sorted((ROOT / a.stage2).glob("session-*.json"))[:a.limit or None]
    if not files:
        raise ValueError(f"{a.stage2} 下无 session-*.json")

    prom = PromClient(adp.prom_endpoint) if a.live_es else None
    es = build_es_client() if a.live_es else None
    todo = [p for p in files if not (a.resume and (out_dir / p.name).exists())]
    t0 = time.time()

    def work(p: Path) -> dict:
        doc = json.loads(p.read_text(encoding="utf-8"))
        alerts = R.load_session_alerts(sessions_dir, doc["session_id"], adp.alerts)
        call_cells = None
        if a.live_es:
            ctx = ProbeContext(
                session_id=doc["session_id"], window=doc["window"], baseline_window=doc["baseline_window"],
                pool_services=doc["pool_services"], members=members, roles=roles, dependencies=deps,
                prom=prom, es=es, stage2_doc=doc, adapter=adp,
            )
            call_cells = C.call_cells_for(ctx, doc)
        rec = inspect_case(doc, alerts, members, adp.alerts, call_cells=call_cells)
        (out_dir / p.name).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        return rec

    try:
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            for i, fut in enumerate(as_completed([ex.submit(work, p) for p in todo]), 1):
                fut.result()
                if i % 20 == 0 or i == len(todo):
                    print(f"[route-dryrun] {i}/{len(todo)}", flush=True)
    finally:
        if es is not None:
            es.close()

    allowed = {p.name for p in files}
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("session-*.json")) if p.name in allowed]
    n = len(recs)
    by_rt = {rt: [r for r in recs if r["route"] == rt] for rt in R.ROUTES}
    ev_r, noev_r = by_rt[R.ROUTE_STATE_EVENT], by_rt[R.ROUTE_NO_STATE_EVENT]

    n_rows = sum(r["n_rows"] for r in recs)
    base_avg = sum(r["base_est_tokens"] for r in recs) / n
    rule_avg = sum(r["rule_est_tokens"] for r in recs) / n
    ev_edges = sum(r["n_unique_error_edges"] for r in ev_r)
    noev_edges = sum(r["n_unique_error_edges"] for r in noev_r)
    tot_edges = ev_edges + noev_edges

    summary = {
        "stage2": a.stage2, "n": n, "elapsed_s": round(time.time() - t0, 1),
        "live_es": a.live_es,
        "routes": {rt: len(by_rt[rt]) for rt in R.ROUTES},
        "fingerprints": {
            "evidence_rules": _fp(evidence_rules(5)),
            "reply_tail": _fp(reply_tail(5)),
            "alert_rule_legend": _fp(R.RULE_HEAD + R._RULE_LEGEND),
            "call_error_legend": _fp(C.CALL_HEAD + C._CALL_LEGEND),
        },
        "tokens_avg": {
            "base": round(base_avg, 1),
            "all_alert_rules": round(rule_avg, 1),
            "state_event_base": round(sum(r["base_est_tokens"] for r in ev_r) / max(1, len(ev_r)), 1),
            "state_event_alert_rules": round(sum(r["rule_est_tokens"] for r in ev_r) / max(1, len(ev_r)), 1),
            "no_state_event_base": round(sum(r["base_est_tokens"] for r in noev_r) / max(1, len(noev_r)), 1),
        },
        "alert_rules_checks": {
            "rows_filled": sum(r["rule_rows_filled"] for r in recs),
            "total_rows": n_rows,
            "truncated_rows": sum(r["rule_truncated_rows"] for r in recs),
            "max_cell_chars": max(r["rule_max_cell_chars"] for r in recs),
            "all_untouched": all(r["rule_untouched"] for r in recs),
            "all_ascii": all(r["rule_ascii"] for r in recs),
            "all_no_pipe": all(r["rule_no_pipe"] for r in recs),
        },
        "es_unique_error_edges": {
            "all": tot_edges, "state_event_skipped": ev_edges, "no_state_event_queried": noev_edges,
            "saved_ratio": round(ev_edges / max(1, tot_edges), 4),
        },
    }
    if all("call_est_tokens" in r for r in recs):
        call_avg = sum(r["call_est_tokens"] for r in recs) / n
        struct_avg = sum(r["structured_est_tokens"] for r in recs) / n
        noev_call_avg = sum(r["call_est_tokens"] for r in noev_r) / max(1, len(noev_r))
        summary["tokens_avg"].update({
            "all_call_errors": round(call_avg, 1),
            "no_state_event_call_errors": round(noev_call_avg, 1),
            "structured": round(struct_avg, 1),
            "structured_max": max(r["structured_est_tokens"] for r in recs),
        })
        summary["call_errors_checks"] = {
            "rows_filled_all": sum(r["call_rows_filled"] for r in recs),
            "rows_filled_no_state_event": sum(r["call_rows_filled"] for r in noev_r),
            "total_rows_no_state_event": sum(r["n_rows"] for r in noev_r),
            "all_untouched": all(r["call_untouched"] for r in recs),
            "all_ascii": all(r["call_ascii"] for r in recs),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n===== 结构分流零 LLM 体检：{a.stage2}（{n} 案，用时 {summary['elapsed_s']}s）=====")
    print(f"分流：state_event {len(ev_r)} 案（{100*len(ev_r)/n:.1f}%）| no_state_event {len(noev_r)} 案（{100*len(noev_r)/n:.1f}%）；结构与渲染表 100% 一致")
    ac = summary["alert_rules_checks"]
    print(f"告警规则栏：有内容行 {ac['rows_filled']}/{ac['total_rows']}，截断行 {ac['truncated_rows']}，最长单元格 {ac['max_cell_chars']} 字符，"
          f"原 9 列不动={ac['all_untouched']} / ASCII={ac['all_ascii']} / 零竖线={ac['all_no_pipe']}")
    ee = summary["es_unique_error_edges"]
    print(f"ES 唯一错误边查询：全量 {ee['all']} 条 → structured 只查无事件路 {ee['no_state_event_queried']} 条（省去 {ee['state_event_skipped']} 条 = {100*ee['saved_ratio']:.1f}%）")
    ta = summary["tokens_avg"]
    line = (f"估算表 token 均值：核心 9 列 {ta['base']:.0f} | 全量告警规则 {ta['all_alert_rules']:.0f} "
            f"(+{100*(ta['all_alert_rules']-ta['base'])/ta['base']:.1f}%)")
    if "structured" in ta:
        line += (f" | 全量调用边 {ta['all_call_errors']:.0f} (+{100*(ta['all_call_errors']-ta['base'])/ta['base']:.1f}%)"
                 f" | structured 分流 {ta['structured']:.0f} (+{100*(ta['structured']-ta['base'])/ta['base']:.1f}%，最大 {ta['structured_max']})")
    print(line)
    print(f"指纹核验：{summary['fingerprints']}")


if __name__ == "__main__":
    main()
