"""已归档第三层运行的复现核对（delta_rca/eval；零 LLM、零 GT；只读告警包 / ES / Prometheus）。

用现行代码把某次已归档运行里每个案的分支扩展列（告警规则 / 盲扫指标 / 高密度日志 / 调用边错误分组）重新采集一遍，
按该次运行落盘的行序、回复格式与 k 重建整份提示词，与归档逐字节比对。只输出集合级计数，不打印案号、服务名与原文；
不一致的案号只写进 --out 指定的 JSON，供事后排查。
用途：代码改动之后，确认默认路径仍能逐字节复现某次实测的模型可见输入。

用法：
  .venv/bin/python delta_rca/eval/repro_check.py --run delta_rca/outputs/<已归档运行> \
      --stage2 delta_rca/outputs/<该次运行的第二层目录> --out delta_rca/outputs/<核对结果>.json \
      [--adapter <该次运行用的目录>] [--sweep-dedup catalog] [--also-row] [--workers 4]

--also-row：再按 row 口径采一遍盲扫列，统计它与 catalog 口径不同的案数与行数（只量开关的影响面，不做判定）。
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
from delta_rca.stage1_nomination.statistical import _guard_out                                # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, build_es_client                        # noqa: E402
from delta_rca.stage3_rerank import metric_sweep as M                                         # noqa: E402
from delta_rca.stage3_rerank import routing as R                                              # noqa: E402
from delta_rca.stage3_rerank.probes import ProbeContext                                       # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                  # noqa: E402
    DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, build_rerank_prompt, build_rerank_table,
)

COLUMN_KEYS = ("rule_cells", "sweep_cells", "log_cells", "call_cells")


def compare_case(stored: dict, cells: dict | None, prompt_len: int) -> dict:
    """逐案比对：归档里有哪几栏就比哪几栏（逐字节），整案是否全同（键集合也要一致），提示词长度是否相同。"""
    sbc = stored.get("branch_cells") or {}
    got = cells or {}
    same = {k: (bool(sbc) and sbc.get(k) == got.get(k)) for k in COLUMN_KEYS if k in sbc}
    return {
        "columns": same,
        "columns_all_same": bool(same) and all(same.values()) and set(got) == set(sbc),
        "prompt_same": int(stored.get("prompt_chars") or -1) == prompt_len,
    }


def rebuild_cells(
    doc: dict,
    enrichment: str,
    *,
    sessions_dir: Path,
    adp,
    members,
    roles,
    deps,
    prom,
    es,
    excl_raw,
    sweep_dedup: str,
) -> dict | None:
    """按归档运行的分支扩展类型，用现行代码重新采集该案的分支列（与驱动同一入口 collect_branch_cells）。"""
    needs_ctx = enrichment not in ("none", R.ENRICH_ALERT_RULES)
    ctx = ProbeContext(
        session_id=doc["session_id"], window=doc["window"], baseline_window=doc["baseline_window"],
        pool_services=doc["pool_services"], members=members, roles=roles, dependencies=deps,
        prom=prom, es=es, stage2_doc=doc, adapter=adp,
    ) if needs_ctx else None
    return R.collect_branch_cells(enrichment, doc, sessions_dir=sessions_dir, adapter=adp, members=members,
                                  probe_ctx=ctx, excl_raw=excl_raw, sweep_dedup=sweep_dedup)


def prompt_len_for(doc: dict, stored: dict, cells: dict | None) -> int:
    """按归档运行的行序 / 回复格式 / k 重建整份提示词，返回字符数（与归档的 prompt_chars 同口径）。"""
    tbl = build_rerank_table(doc, order=stored.get("table_order") or DEFAULT_TABLE_ORDER, branch_cells=cells)
    return len(build_rerank_prompt(tbl["text"], k=int(stored["k"]), variant=stored.get("variant") or DEFAULT_PROMPT_VARIANT))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="已归档的第三层运行目录（须带 --route-policy 与 branch_cells）")
    ap.add_argument("--stage2", required=True, help="该次运行所用的第二层目录")
    ap.add_argument("--adapter", default="", help="该次运行所用的目录（空=默认手写目录）")
    ap.add_argument("--sessions-dir", default="data/sessions")
    ap.add_argument("--sweep-dedup", default=M.DEFAULT_SWEEP_DEDUP, choices=M.SWEEP_DEDUP_MODES)
    ap.add_argument("--also-row", action="store_true", help="再按 row 口径采一遍盲扫列，统计与当前口径不同的案数与行数")
    ap.add_argument("--out", default="", help="核对结果 JSON（含不一致案号；不打印到终端），须在 delta_rca/outputs/ 下")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    run_dir = ROOT / a.run
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"不是一次完整的第三层运行（缺 config.json）：{run_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not cfg.get("route_policy"):
        raise ValueError(f"复现核对只适用于带 --route-policy 的运行：{a.run}")
    archived_mode = cfg.get("sweep_dedup") or "catalog"       # 开关加入之前的归档运行都是全局排除
    s2_dir = ROOT / a.stage2
    adp = load_adapter(a.adapter or None)
    members, roles, _, deps = adp.load_inventory()
    sessions_dir = ROOT / a.sessions_dir
    excl_raw = M.covered_in_table_raw_metrics(adp)
    files = sorted(p for p in run_dir.glob("session-*.json") if (s2_dir / p.name).is_file())
    if not files:
        raise ValueError(f"{a.run} 下没有能在 {a.stage2} 找到第二层产物的案")
    es_enrich = (R.ENRICH_CALL_ERRORS, R.ENRICH_LOG_SUMMARY, R.ENRICH_MULTIMODAL)
    prom_enrich = (R.ENRICH_CALL_ERRORS, R.ENRICH_METRIC_SWEEP, R.ENRICH_MULTIMODAL)
    archived = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if any(("enrichment" not in d or "branch_cells" not in d) for d in archived):
        raise ValueError("归档逐案文档缺 enrichment / branch_cells（只适用于带 --route-policy 的运行）")
    need_es = any(d["enrichment"] in es_enrich for d in archived)
    need_prom = any(d["enrichment"] in prom_enrich for d in archived)

    prom = PromClient(adp.prom_endpoint) if need_prom else None
    es = build_es_client() if need_es else None
    t0 = time.time()

    def work(p: Path) -> dict:
        stored = json.loads(p.read_text(encoding="utf-8"))
        doc = json.loads((s2_dir / p.name).read_text(encoding="utf-8"))
        enrichment = stored.get("enrichment")
        cells = rebuild_cells(doc, enrichment, sessions_dir=sessions_dir, adp=adp, members=members, roles=roles,
                              deps=deps, prom=prom, es=es, excl_raw=excl_raw, sweep_dedup=a.sweep_dedup)
        res = compare_case(stored, cells, prompt_len_for(doc, stored, cells))
        out = {"session_id": p.stem, "enrichment": enrichment, **res}
        if a.also_row and enrichment in (R.ENRICH_METRIC_SWEEP, R.ENRICH_MULTIMODAL):
            row = rebuild_cells(doc, enrichment, sessions_dir=sessions_dir, adp=adp, members=members, roles=roles,
                                deps=deps, prom=prom, es=es, excl_raw=excl_raw, sweep_dedup="row")
            base_sw, row_sw = (cells or {}).get("sweep_cells") or {}, (row or {}).get("sweep_cells") or {}
            out["row_sweep_diff_rows"] = sum(1 for s in base_sw if base_sw[s] != row_sw.get(s))
            out["row_prompt_diff"] = prompt_len_for(doc, stored, row) != prompt_len_for(doc, stored, cells)
        return out

    results: list[dict] = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            futs = [ex.submit(work, p) for p in files]
            for i, fut in enumerate(as_completed(futs), 1):
                results.append(fut.result())
                if i % 20 == 0 or i == len(futs):
                    print(f"[repro-check] {i}/{len(futs)}", flush=True)
    finally:
        if es is not None:
            es.close()

    n = len(results)
    by_enrich = Counter(r["enrichment"] for r in results)
    col_stat = {}
    for k in COLUMN_KEYS:
        sub = [r for r in results if k in r["columns"]]
        col_stat[k] = {"same": sum(1 for r in sub if r["columns"][k]), "n": len(sub)}
    all_same = [r for r in results if r["columns_all_same"]]
    prompt_same = sum(1 for r in results if r["prompt_same"])
    row_cases = [r for r in results if "row_sweep_diff_rows" in r]
    summary = {
        "run": a.run, "stage2": a.stage2, "sweep_dedup": a.sweep_dedup, "archived_sweep_dedup": archived_mode,
        "n": n, "by_enrichment": dict(by_enrich), "columns": col_stat,
        "cases_all_columns_same": len(all_same), "cases_prompt_same": prompt_same,
        "mismatch_sessions": sorted(r["session_id"] for r in results if not (r["columns_all_same"] and r["prompt_same"])),
        "row_mode_vs_current": {
            "n_cases": len(row_cases),
            "cases_sweep_differs": sum(1 for r in row_cases if r["row_sweep_diff_rows"] > 0),
            "rows_sweep_differs": sum(r["row_sweep_diff_rows"] for r in row_cases),
            "cases_prompt_differs": sum(1 for r in row_cases if r["row_prompt_diff"]),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    print(f"\n===== 复现核对：{a.run}（{n} 案，用时 {summary['elapsed_s']}s）=====")
    print(f"口径：本次按 {a.sweep_dedup} 采集；归档运行为 {archived_mode}；分支扩展 {dict(by_enrich)}")
    print("各栏逐字节相同：" + "；".join(f"{k} {v['same']}/{v['n']}" for k, v in col_stat.items()))
    print(f"整案全同（各栏 + 键集合）：{len(all_same)}/{n}；提示词长度相同：{prompt_same}/{n}")
    rm = summary["row_mode_vs_current"]
    if rm["n_cases"]:
        print(f"row 口径对当前口径（{rm['n_cases']} 个带盲扫的案）：盲扫列不同的案 {rm['cases_sweep_differs']}，"
              f"不同的行 {rm['rows_sweep_differs']}，整份提示词因此不同的案 {rm['cases_prompt_differs']}")
    if a.out:
        out_p = _guard_out(ROOT / a.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({**summary, "cases": sorted(results, key=lambda r: r["session_id"])},
                                    ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
