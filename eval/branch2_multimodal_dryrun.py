"""结构分流 + 分支 2 三模态端到端零 LLM 联调体检（delta_rca/eval；只读 ES / Prometheus，零 LLM 调用）。

走的是旧主方法 structured_multimodal 的取数、构表与提示词构造代码路径（该策略 2026-12-12 起被 model_select 取代、
移出策略表，留档于 delta_rca/archive/legacy_route_policy.py；本脚本保留作该口径的离线体检）：
  - state_event 路：仅读告警包（零 ES、零 Prom 查询），渲染第 10 列 alert rules；
  - no_state_event 路：只读拉取盲扫指标（Metric）+ 高密度日志（Log，含 0-ERROR 回退 WARN）+ 调用边错误分组（Trace），
    渲染第 10~12 列。

核对两项重点（不打印逐案案号、真因或日志原文）：
  1. 零回归与不变量：142/142 案原 9 列逐字节不动、判读原则与回复格式指纹不动、零判决词、零竖线/换行、
     state_event 路零 ES/Prom 调用、预算无越界；
  2. 原对案 vs 原错案证据扎实度（--gt-audit，集合级计数，登记 SET_LEVEL_AUDITS）：
     分别统计 no_state_event 里「原对案」与「原错案」（按读过/没读过）在三模态新列上的真因覆盖、WARN 回退命中、
     以及盲扫 z / 日志 / 调用边对真因的印证情况。

用法：
  .venv/bin/python delta_rca/eval/branch2_multimodal_dryrun.py \
      --stage2 delta_rca/outputs/stage2_m3_gen_fulltel \
      --out delta_rca/outputs/route_multimodal_dryrun_fulltel \
      --baseline-run delta_rca/outputs/stage3_m3_fulltel_v9_llm --gt-audit --workers 4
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
from delta_rca.eval.common import BARO_RECORDS, _jsonl                                        # noqa: E402
from delta_rca.eval.inspected_cases import LAST_UPDATED, inspected_as_of                      # noqa: E402
from delta_rca.stage1_nomination.statistical import _guard_out                                # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, build_es_client                        # noqa: E402
from delta_rca.stage2_distill.table import _std_z, render_table                               # noqa: E402
from delta_rca.stage3_rerank import content_table as C                                        # noqa: E402
from delta_rca.stage3_rerank import log_summary as L                                          # noqa: E402
from delta_rca.stage3_rerank import metric_sweep as M                                         # noqa: E402
from delta_rca.stage3_rerank import routing as R                                              # noqa: E402
from delta_rca.stage3_rerank.probes import ProbeContext                                       # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                  # noqa: E402
    build_rerank_prompt, build_rerank_table, evidence_rules, reply_tail,
)

FORBIDDEN_VERDICTS = ("NEW", "SURGE", "ZERO_DIP", "VICTIM_ONLY", "CHRONIC", "NO_DATA")


def _fp(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _max_z(items: list[dict]) -> float:
    zs = [z for it in items if (z := _std_z(it)) is not None]
    return max(zs) if zs else 0.0


def run_one_case(
    doc: dict,
    *,
    sessions_dir: Path,
    adp,
    members: list[str],
    roles: dict[str, str],
    deps: list[tuple[str, str]],
    prom: PromClient,
    es,
    excl_raw: set[str],
    sweep_dedup: str = "catalog",
) -> dict:
    if sweep_dedup not in M.SWEEP_DEDUP_MODES:
        raise ValueError(f"未知盲扫去重口径：{sweep_dedup!r}（可选 {M.SWEEP_DEDUP_MODES}）")
    t0 = time.time()
    base_tbl = render_table(doc)
    base_lines = base_tbl["text"].splitlines()
    n = len(doc["candidates"])
    info = R.classify_structure(doc)
    route = info["route"]
    # 旧主方法 structured_multimodal 的路由映射（该策略已移出 ROUTE_POLICIES，这里就地写出）
    enrich = R.ENRICH_ALERT_RULES if route == R.ROUTE_STATE_EVENT else R.ENRICH_MULTIMODAL

    # 核验结构判别与渲染表严格一致
    rendered_ev = any(("[reached 0]" in row or "[restarted]" in row) for row in base_lines[3:3 + n])
    if rendered_ev != info["has_state_event"]:
        raise ValueError(f"结构判别与渲染表不一致：{doc['session_id']}")

    meta_extra: dict = {}
    if route == R.ROUTE_STATE_EVENT:
        # 严守 state_event 路零 ES / Prom 查询：probe_ctx 显式传 None
        branch_cells = R.collect_branch_cells(
            enrich, doc, sessions_dir=sessions_dir, adapter=adp, members=members, probe_ctx=None,
        )
        tbl = build_rerank_table(doc, branch_cells=branch_cells)
        prompt = build_rerank_prompt(tbl["text"], k=5)
        lines = tbl["text"].splitlines()
        untouched = all(lines[3 + i].startswith(base_lines[3 + i] + " | ") for i in range(n))
        no_pipe_nl = all(("|" not in v and "\n" not in v) for v in branch_cells["rule_cells"].values())
        truncated = sum(1 for v in branch_cells["rule_cells"].values() if "more rules not listed)" in v)
        verdict_clean = all(w not in tbl["text"] for w in FORBIDDEN_VERDICTS)
        return {
            "session_id": doc["session_id"], "route": route, "enrichment": enrich, "n_rows": n,
            "pool_services": list(doc["pool_services"]),
            "base_est_tokens": base_tbl["est_tokens"], "routed_est_tokens": tbl["est_tokens"],
            "prompt_chars": len(prompt), "elapsed_s": round(time.time() - t0, 2),
            "untouched": untouched, "no_pipe_nl": no_pipe_nl, "verdict_clean": verdict_clean,
            "ascii": tbl["text"].isascii(),
            "rule_rows_filled": tbl["rows_with_rules"], "rule_truncated_rows": truncated,
            "es_prom_called": False,
        }

    # no_state_event 路：三模态采集（盲扫指标 + 高密度日志含 WARN 回退 + 调用边错误分组）
    ctx = ProbeContext(
        session_id=doc["session_id"], window=doc["window"], baseline_window=doc["baseline_window"],
        pool_services=doc["pool_services"], members=members, roles=roles, dependencies=deps,
        prom=prom, es=es, stage2_doc=doc, adapter=adp,
    )
    sweep_raw = {
        c["service"]: M.sweep_service_metrics(
            prom, c["service"], adp, b0=ctx.b0, t0=ctx.t0, t1=ctx.t1,
            exclude_names=(excl_raw if sweep_dedup == "catalog" else M.covered_raw_metrics_for_candidate(adp, c)),
        )
        for c in doc["candidates"]
    }
    log_raw = L.log_summary_cells_for(ctx, doc, tiers=L.SEVERITY_TIERS)
    call_cells = C.call_cells_for(ctx, doc)

    sweep_cells = {svc: v["cell"] for svc, v in sweep_raw.items()}
    log_cells = {svc: v["cell"] for svc, v in log_raw.items()}
    branch_cells = {"enrichment": enrich, "sweep_cells": sweep_cells, "log_cells": log_cells, "call_cells": call_cells}

    # 同步测单列变体 token 体量，便于全口径比较
    t_mm = build_rerank_table(doc, branch_cells=branch_cells)
    t_sw = build_rerank_table(doc, branch_cells={"enrichment": R.ENRICH_METRIC_SWEEP, "sweep_cells": sweep_cells})
    t_lg = build_rerank_table(doc, branch_cells={"enrichment": R.ENRICH_LOG_SUMMARY, "log_cells": log_cells})
    t_cl = build_rerank_table(doc, branch_cells={"enrichment": R.ENRICH_CALL_ERRORS, "call_cells": call_cells})
    prompt = build_rerank_prompt(t_mm["text"], k=5)

    lines = t_mm["text"].splitlines()
    untouched = all(lines[3 + i].startswith(base_lines[3 + i] + " | ") for i in range(n))
    all_cells = [*sweep_cells.values(), *log_cells.values(), *call_cells.values()]
    no_pipe_nl = all(("|" not in v and "\n" not in v) for v in all_cells)
    # 日志正文可能含真实中文业务日志（合法不翻）；只检查表框架 + 指标栏 + 调用边栏的纯净度与零判决词
    verdict_clean = all(w not in t_mm["text"] for w in FORBIDDEN_VERDICTS)
    sweep_ascii = all(v.isascii() for v in sweep_cells.values())
    call_ascii = all(v.isascii() for v in call_cells.values())

    per_svc = {}
    for svc in doc["pool_services"]:
        lr = log_raw[svc]
        per_svc[svc] = {
            "has_sweep": sweep_cells[svc] != "none",
            "sweep_max_z": round(_max_z(sweep_raw[svc]["items"]), 3),
            "has_log": log_cells[svc] not in ("none", "unavailable"),
            "log_is_err": log_cells[svc] not in ("none", "unavailable") and not lr["warn_tier"],
            "log_is_warn_fb": bool(lr["warn_tier"]),
            "log_is_proxy": bool(lr["proxy"]),
            "has_call": call_cells[svc] != "none",
        }

    return {
        "session_id": doc["session_id"], "route": route, "enrichment": enrich, "n_rows": n, "sweep_dedup": sweep_dedup,
        "pool_services": list(doc["pool_services"]),
        "base_est_tokens": base_tbl["est_tokens"],
        "routed_est_tokens": t_mm["est_tokens"],
        "sweep_only_est_tokens": t_sw["est_tokens"],
        "log_only_est_tokens": t_lg["est_tokens"],
        "call_only_est_tokens": t_cl["est_tokens"],
        "prompt_chars": len(prompt), "elapsed_s": round(time.time() - t0, 2),
        "untouched": untouched, "no_pipe_nl": no_pipe_nl, "verdict_clean": verdict_clean,
        "sweep_ascii": sweep_ascii, "call_ascii": call_ascii,
        "sweep_rows_filled": t_mm["rows_with_sweep"],
        "log_rows_filled": t_mm["rows_with_logs"],
        "call_rows_filled": t_mm["rows_with_calls"],
        "log_warn_fb_rows": sum(1 for v in per_svc.values() if v["log_is_warn_fb"]),
        "log_proxy_rows": sum(1 for v in per_svc.values() if v["has_log"] and v["log_is_proxy"]),
        "es_prom_called": True,
        "per_svc": per_svc,
    }


def _gt_group_stats(sub: list[dict], gt: dict[str, str], base_top1: dict[str, str]) -> dict:
    c = Counter()
    for r in sub:
        sid = r["session_id"]
        g = gt[sid]
        ps = r["per_svc"]
        if g not in ps:
            c["gt_not_in_pool"] += 1
            continue
        c["n"] += 1
        gs = ps[g]
        n_mod = int(gs["has_sweep"]) + int(gs["has_log"]) + int(gs["has_call"])
        c["gt_has_sweep"] += int(gs["has_sweep"])
        c["gt_has_log"] += int(gs["has_log"])
        c["gt_has_log_err"] += int(gs["log_is_err"])
        c["gt_has_log_warn_fb"] += int(gs["log_is_warn_fb"])
        c["gt_has_call"] += int(gs["has_call"])
        c["gt_ge1_mod"] += int(n_mod >= 1)
        c["gt_ge2_mod"] += int(n_mod >= 2)
        c["gt_all3_mod"] += int(n_mod == 3)
        max_pool_z = max(v["sweep_max_z"] for v in ps.values())
        c["gt_sweep_is_pool_max_z"] += int(gs["sweep_max_z"] > 0 and gs["sweep_max_z"] >= max_pool_z)

        sel = base_top1.get(sid)
        if sel and sel != g and sel in ps:
            ss = ps[sel]
            c["gt_higher_sweep_z"] += int(gs["sweep_max_z"] > ss["sweep_max_z"])
            c["sel_higher_sweep_z"] += int(ss["sweep_max_z"] > gs["sweep_max_z"])
            c["only_gt_log"] += int(gs["has_log"] and not ss["has_log"])
            c["only_sel_log"] += int(ss["has_log"] and not gs["has_log"])
            c["only_gt_call"] += int(gs["has_call"] and not ss["has_call"])
            c["only_sel_call"] += int(ss["has_call"] and not gs["has_call"])
            gt_adv = (gs["sweep_max_z"] > ss["sweep_max_z"]) or (gs["has_log"] and not ss["has_log"]) or (gs["has_call"] and not ss["has_call"])
            c["gt_has_any_modality_adv"] += int(gt_adv)
    return dict(c)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage2", default="delta_rca/outputs/stage2_m3_gen_fulltel")
    ap.add_argument("--out", default="delta_rca/outputs/route_multimodal_dryrun_fulltel")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--sessions-dir", default="data/sessions")
    ap.add_argument("--baseline-run", default="delta_rca/outputs/stage3_m3_fulltel_v9_llm")
    ap.add_argument("--gt-audit", action="store_true")
    ap.add_argument("--sweep-dedup", default=M.DEFAULT_SWEEP_DEDUP, choices=M.SWEEP_DEDUP_MODES,
                    help="盲扫去重口径：catalog=目录常驻信号全局排除（默认）；row=再放回本行第 6 列被截断的信号")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)

    out_dir = _guard_out(ROOT / a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    adp = load_adapter(a.adapter or None)
    members, roles, _, deps = adp.load_inventory()
    excl_raw = M.covered_in_table_raw_metrics(adp)
    sessions_dir = ROOT / a.sessions_dir
    files = sorted((ROOT / a.stage2).glob("session-*.json"))
    if not files:
        raise ValueError(f"{a.stage2} 下无 session-*.json")

    prom = PromClient(adp.prom_endpoint)
    es = build_es_client()
    todo = [p for p in files if not (a.resume and (out_dir / p.name).exists())]
    t0 = time.time()

    def work(p: Path) -> None:
        doc = json.loads(p.read_text(encoding="utf-8"))
        res = run_one_case(doc, sessions_dir=sessions_dir, adp=adp, members=members,
                           roles=roles, deps=deps, prom=prom, es=es, excl_raw=excl_raw, sweep_dedup=a.sweep_dedup)
        (out_dir / p.name).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    try:
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            for i, fut in enumerate(as_completed([ex.submit(work, p) for p in todo]), 1):
                fut.result()
                if i % 20 == 0 or i == len(todo):
                    print(f"[multimodal-dryrun] {i}/{len(todo)}", flush=True)
    finally:
        es.close()

    allowed = {p.name for p in files}
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("session-*.json")) if p.name in allowed]
    ev = [r for r in recs if r["route"] == R.ROUTE_STATE_EVENT]
    noev = [r for r in recs if r["route"] == R.ROUTE_NO_STATE_EVENT]
    n = len(recs)
    base_avg = sum(r["base_est_tokens"] for r in recs) / n
    mm_avg = sum(r["routed_est_tokens"] for r in recs) / n
    sw_avg = (sum(r["routed_est_tokens"] for r in ev) + sum(r["sweep_only_est_tokens"] for r in noev)) / n
    lg_avg = (sum(r["routed_est_tokens"] for r in ev) + sum(r["log_only_est_tokens"] for r in noev)) / n
    cl_avg = (sum(r["routed_est_tokens"] for r in ev) + sum(r["call_only_est_tokens"] for r in noev)) / n

    summary: dict = {
        "stage2": a.stage2, "n": n, "sweep_dedup": a.sweep_dedup, "elapsed_s": round(time.time() - t0, 1),
        "routes": {"state_event": len(ev), "no_state_event": len(noev)},
        "invariants": {
            "all_untouched": all(r["untouched"] for r in recs),
            "all_no_pipe_nl": all(r["no_pipe_nl"] for r in recs),
            "all_verdict_clean": all(r["verdict_clean"] for r in recs),
            "state_event_zero_es_prom": all(not r["es_prom_called"] for r in ev),
            "state_event_rule_truncated": sum(r["rule_truncated_rows"] for r in ev),
            "no_state_sweep_call_ascii": all(r["sweep_ascii"] and r["call_ascii"] for r in noev),
        },
        "fingerprints": {
            "evidence_rules": _fp(evidence_rules(5)),
            "reply_tail": _fp(reply_tail(5)),
            "alert_rule_legend": R.RULE_LEGEND_FINGERPRINT,
            "sweep_legend": R.SWEEP_LEGEND_FINGERPRINT,
            "log_summary_legend": R.LOG_SUMMARY_LEGEND_FINGERPRINT,
            "multimodal_legend": R.MULTIMODAL_LEGEND_FINGERPRINT,
        },
        "tokens_avg_142": {
            "base_9col": round(base_avg, 1),
            "structured_call": round(cl_avg, 1),
            "structured_log": round(lg_avg, 1),
            "structured_sweep": round(sw_avg, 1),
            "structured_multimodal": round(mm_avg, 1),
            "structured_multimodal_max": max(r["routed_est_tokens"] for r in recs),
            "no_state_event_base_avg": round(sum(r["base_est_tokens"] for r in noev) / len(noev), 1),
            "no_state_event_multimodal_avg": round(sum(r["routed_est_tokens"] for r in noev) / len(noev), 1),
            "est_full_142_input_M": round(sum(r["prompt_chars"] for r in recs) / 3.3 / 1e6, 3),
        },
        "branch2_fill": {
            "rows": sum(r["n_rows"] for r in noev),
            "sweep_rows": sum(r["sweep_rows_filled"] for r in noev),
            "log_rows": sum(r["log_rows_filled"] for r in noev),
            "log_warn_fb_rows": sum(r["log_warn_fb_rows"] for r in noev),
            "log_proxy_rows": sum(r["log_proxy_rows"] for r in noev),
            "call_rows": sum(r["call_rows_filled"] for r in noev),
        },
    }

    if a.gt_audit:
        gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
        base_top1 = {r["session_id"]: (r.get("ranking") or [None])[0]
                     for r in _jsonl(ROOT / a.baseline_run / "run_records.jsonl") if r.get("status") == "OK"}
        seen = inspected_as_of(LAST_UPDATED)
        prev_ok = [r for r in noev if base_top1.get(r["session_id"]) == gt[r["session_id"]]]
        prev_miss = [r for r in noev if base_top1.get(r["session_id"]) != gt[r["session_id"]]]
        summary["branch2_gt_audit"] = {
            "prev_correct_all": _gt_group_stats(prev_ok, gt, base_top1),
            "prev_correct_unseen": _gt_group_stats([r for r in prev_ok if r["session_id"] not in seen], gt, base_top1),
            "prev_miss_all": _gt_group_stats(prev_miss, gt, base_top1),
            "prev_miss_inspected": _gt_group_stats([r for r in prev_miss if r["session_id"] in seen], gt, base_top1),
            "prev_miss_unseen": _gt_group_stats([r for r in prev_miss if r["session_id"] not in seen], gt, base_top1),
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    inv, ta, bf = summary["invariants"], summary["tokens_avg_142"], summary["branch2_fill"]
    print(f"\n===== 方向 E 多模态联调体检：{a.stage2}（{n} 案，用时 {summary['elapsed_s']}s）=====")
    print(f"分流：state_event {len(ev)} / no_state_event {len(noev)}；不变量全过={inv}")
    print(f"142 案均表 token：核心9列 {ta['base_9col']} | +调用边 {ta['structured_call']} | +日志 {ta['structured_log']} | "
          f"+盲扫 {ta['structured_sweep']} | 三模态全开 {ta['structured_multimodal']} (最大 {ta['structured_multimodal_max']}；"
          f"估 142 案总输入 ~{ta['est_full_142_input_M']}M)")
    print(f"分支 2（{len(noev)} 案 / {bf['rows']} 行）填充：盲扫 {bf['sweep_rows']} | 日志 {bf['log_rows']}（含 WARN回退 {bf['log_warn_fb_rows']}、代理 {bf['log_proxy_rows']}）| 调用边 {bf['call_rows']}")
    if "branch2_gt_audit" in summary:
        for k, v in summary["branch2_gt_audit"].items():
            print(f"  [{k}] {v}")


if __name__ == "__main__":
    main()
