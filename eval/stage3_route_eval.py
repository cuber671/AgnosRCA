"""第三层分栏离线评价器（读 GT；不打印逐案案号与真因，只出集合级汇总）。

按两个正交维度报 AC@1 / AC@3 / AC@5 / MRR@5 与配对增减（对可选基线）：
  1. 结构分流两栏（由 stage2_doc 实时判定，不看 GT、不打分）：
       state_event（有系统声明的状态事件：[reached 0] / [restarted]） vs no_state_event（无状态事件）
  2. 已读案台账两栏（inspected_cases.py）：
       读过（68 案） vs 没读过（74 案）
  3. 2×2 交叉（结构 × 台账）：核对每条分支在干净（没读过）案上的表现。

若待评运行带 route 字段，先逐案核对落盘 route 与 classify_structure(stage2_doc) 一致（不符即 fail-fast）。

用法：
  .venv/bin/python delta_rca/eval/stage3_route_eval.py \
      --run delta_rca/outputs/<待评目录> --stage2 delta_rca/outputs/<第二层目录> \
      [--baseline delta_rca/outputs/<对照目录>] [--out delta_rca/outputs/<写JSON>]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.eval.common import BARO_RECORDS, _jsonl                                        # noqa: E402
from delta_rca.eval.inspected_cases import LAST_UPDATED, inspected_as_of                      # noqa: E402
from delta_rca.stage3_rerank.routing import (                                                 # noqa: E402
    ROUTE_NO_STATE_EVENT, ROUTE_STATE_EVENT, ROUTES, classify_structure,
)


def _score(recs: list[dict], gt: dict[str, str]) -> dict:
    n = len(recs)
    if not n:
        return {"n": 0, "pool_hits": 0, "ac@1": 0, "ac@3": 0, "ac@5": 0, "mrr@5": 0.0}
    a1 = a3 = a5 = pool_hits = 0
    mrr = 0.0
    for r in recs:
        g = gt[r["session_id"]]
        rk = r.get("ranking") or []
        pool = r.get("pool_services") or []
        pool_hits += int(g in pool)
        if g in rk[:1]:
            a1 += 1
        if g in rk[:3]:
            a3 += 1
        if g in rk[:5]:
            a5 += 1
            mrr += 1.0 / (rk[:5].index(g) + 1)
    return {
        "n": n, "pool_hits": pool_hits,
        "ac@1": a1, "ac@3": a3, "ac@5": a5,
        "ac@1_rate": round(a1 / n, 4), "ac@3_rate": round(a3 / n, 4),
        "ac@5_rate": round(a5 / n, 4), "mrr@5": round(mrr / n, 4),
    }


def _pair(new_recs: list[dict], base_map: dict[str, dict], gt: dict[str, str]) -> dict:
    both_ok = only_new = only_base = both_wrong = 0
    for r in new_recs:
        sid = r["session_id"]
        if sid not in base_map:
            continue
        g = gt[sid]
        a = bool((r.get("ranking") or [])[:1] == [g])
        b = bool((base_map[sid].get("ranking") or [])[:1] == [g])
        if a and b:
            both_ok += 1
        elif a:
            only_new += 1
        elif b:
            only_base += 1
        else:
            both_wrong += 1
    return {"both_ok": both_ok, "only_new": only_new, "only_base": only_base, "both_wrong": both_wrong}


def score_slices(recs: list[dict], routes: dict[str, str], gt: dict[str, str], seen: set[str]) -> dict:
    """全量 / 结构两栏 / 台账两栏 / 2×2 交叉的 AC@1/3/5 与 MRR@5（单源：本评价器与论文指标目录 paper_results 共用）。"""
    by_route = {rt: _score([r for r in recs if routes[r["session_id"]] == rt], gt) for rt in ROUTES}
    by_ledger = {
        "读过": _score([r for r in recs if r["session_id"] in seen], gt),
        "没读过": _score([r for r in recs if r["session_id"] not in seen], gt),
    }
    by_route_ledger = {}
    for rt in ROUTES:
        for side, cond in (("读过", True), ("没读过", False)):
            sub = [r for r in recs if routes[r["session_id"]] == rt and ((r["session_id"] in seen) is cond)]
            by_route_ledger[f"{rt}|{side}"] = _score(sub, gt)
    return {"overall": _score(recs, gt), "by_route": by_route, "by_ledger": by_ledger, "by_route_ledger": by_route_ledger}



def evaluate_run(
    run_dir: Path,
    stage2_dir: Path,
    gt: dict[str, str],
    *,
    baseline_dir: Path | None = None,
    inspected: set[str] | None = None,
) -> dict:
    """核心评价函数（可单测调用）。不打印逐案案号或真因。"""
    seen = inspected if inspected is not None else inspected_as_of(LAST_UPDATED)
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    if not recs:
        raise ValueError(f"{run_dir} 无可评价记录")

    routes: dict[str, str] = {}
    enrich_cnt: Counter = Counter()
    status_cnt: Counter = Counter()
    in_tok = out_tok = calls = 0
    route_checked = 0
    for r in recs:
        sid = r["session_id"]
        s2_path = stage2_dir / f"{sid}.json"
        if not s2_path.exists():
            raise FileNotFoundError(f"缺少第二层产物：{s2_path}")
        s2_doc = json.loads(s2_path.read_text(encoding="utf-8"))
        actual = classify_structure(s2_doc)["route"]
        if "route" in r:
            if r["route"] != actual:
                raise ValueError(f"落盘 route 与表结构不符：{sid} 记为 {r['route']!r}，表结构实为 {actual!r}")
            route_checked += 1
        routes[sid] = actual
        if "enrichment" in r:
            enrich_cnt[r["enrichment"]] += 1
        status_cnt[r.get("status", "?")] += 1
        u = r.get("usage") or {}
        in_tok += int(u.get("in") or 0)
        out_tok += int(u.get("out") or 0)
        calls += int(r.get("llm_calls") or 1)

    out: dict = {
        "run": str(run_dir), "stage2": str(stage2_dir), "n": len(recs),
        "status": dict(status_cnt), "enrichment_counts": dict(enrich_cnt),
        "route_integrity_ok": route_checked == len(recs) if route_checked else None,
        "tokens": {"in": in_tok, "out": out_tok, "llm_calls": calls},
        **score_slices(recs, routes, gt, seen),
    }
    if baseline_dir is not None:
        base_map = {r["session_id"]: r for r in _jsonl(baseline_dir / "run_records.jsonl") if r["session_id"] in gt}
        out["baseline"] = str(baseline_dir)
        out["paired"] = {
            "overall": _pair(recs, base_map, gt),
            "by_route": {rt: _pair([r for r in recs if routes[r["session_id"]] == rt], base_map, gt) for rt in ROUTES},
            "by_ledger": {
                "读过": _pair([r for r in recs if r["session_id"] in seen], base_map, gt),
                "没读过": _pair([r for r in recs if r["session_id"] not in seen], base_map, gt),
            },
            "by_route_ledger": {
                f"{rt}|{side}": _pair(
                    [r for r in recs if routes[r["session_id"]] == rt and ((r["session_id"] in seen) is cond)],
                    base_map, gt,
                )
                for rt in ROUTES for side, cond in (("读过", True), ("没读过", False))
            },
        }
    return out


def _fmt_row(label: str, sc: dict) -> str:
    n = sc["n"]
    pct = (lambda k: f"{100 * sc[k] / n:.1f}%") if n else (lambda _: "-")
    return (f"{label:26s} | n={n:3d} (pool {sc['pool_hits']:3d}) | "
            f"AC@1 {sc['ac@1']:3d} ({pct('ac@1'):>5s}) | AC@3 {sc['ac@3']:3d} ({pct('ac@3'):>5s}) | "
            f"AC@5 {sc['ac@5']:3d} ({pct('ac@5'):>5s}) | MRR {sc['mrr@5']:.3f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--baseline", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    rep = evaluate_run(
        ROOT / a.run, ROOT / a.stage2, gt,
        baseline_dir=(ROOT / a.baseline) if a.baseline else None,
    )
    print(f"===== 分栏评价：{a.run}（表 {a.stage2}；状态 {rep['status']}）=====")
    print(_fmt_row("全量", rep["overall"]))
    print(_fmt_row("有状态事件 (state_event)", rep["by_route"][ROUTE_STATE_EVENT]))
    print(_fmt_row("无状态事件 (no_state_event)", rep["by_route"][ROUTE_NO_STATE_EVENT]))
    print(_fmt_row("台账：读过", rep["by_ledger"]["读过"]))
    print(_fmt_row("台账：没读过", rep["by_ledger"]["没读过"]))
    print("--- 2×2 交叉（结构 × 台账）---")
    for rt, name in ((ROUTE_STATE_EVENT, "有事件"), (ROUTE_NO_STATE_EVENT, "无事件")):
        for side in ("读过", "没读过"):
            print(_fmt_row(f"{name} × {side}", rep["by_route_ledger"][f"{rt}|{side}"]))
    if rep.get("enrichment_counts"):
        print(f"分支扩展统计：{rep['enrichment_counts']}（落盘 route 一致性：{rep['route_integrity_ok']}）")
    tok = rep["tokens"]
    print(f"Token：in={tok['in']/1e6:.3f}M, out={tok['out']/1e6:.3f}M, calls={tok['llm_calls']}")
    if "paired" in rep:
        print(f"--- 对基线 {a.baseline} 首名配对（都对 / 只新版对 / 只基线对 / 都错；净差）---")
        for label, d in [
            ("全量", rep["paired"]["overall"]),
            ("有状态事件", rep["paired"]["by_route"][ROUTE_STATE_EVENT]),
            ("无状态事件", rep["paired"]["by_route"][ROUTE_NO_STATE_EVENT]),
            ("读过", rep["paired"]["by_ledger"]["读过"]),
            ("没读过", rep["paired"]["by_ledger"]["没读过"]),
            ("有事件 × 没读过", rep["paired"]["by_route_ledger"][f"{ROUTE_STATE_EVENT}|没读过"]),
            ("无事件 × 没读过", rep["paired"]["by_route_ledger"][f"{ROUTE_NO_STATE_EVENT}|没读过"]),
        ]:
            net = d["only_new"] - d["only_base"]
            print(f"  {label:16s}: {d['both_ok']:3d} / {d['only_new']:2d} / {d['only_base']:2d} / {d['both_wrong']:2d}（净 {net:+d}）")
    if a.out:
        out_p = ROOT / a.out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
