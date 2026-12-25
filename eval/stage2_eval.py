"""第二层离线评价器（读 GT；与运行时 run_stage2 完全分离）。

读 run_stage2 产物 run_records.jsonl，按官方口径（gt_target 取
outputs/paper_final_142/statistical/baro/run_records.jsonl）计算：
- 池召回：第一层池 vs 第二层补盲后池（全量 / 10 案盲区 / 132 案非盲区）
- 池大小与补盲通道分解（platform_probe / signal_probe 分别净增几案、均增几人）
- 信号覆盖与区分度：GT vs 非 GT 在 own_active / in_edge_new / out_edge_new 的占比
- 诱饵检验：非 fisco-bcos 案里 fisco-bcos 被误补入池的比例
- 「只摆事实」表成本（字符数 / 估算 token）与残余漏案清单

用法：.venv/bin/python delta_rca/eval/stage2_eval.py --run delta_rca/outputs/stage2_m3_gen_v2
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                             # noqa: E402
from delta_rca.stage1_nomination.topological import build_context      # noqa: E402

BARO_RECORDS = ROOT / "outputs/paper_final_142/statistical/baro/run_records.jsonl"


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        raise FileNotFoundError(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _pct(x: float) -> str:
    return f"{x:.1%}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--adapter", default="")
    a = ap.parse_args(argv)
    run_dir = ROOT / a.run

    adp = load_adapter(a.adapter or None)
    members, _, _, edges = adp.load_inventory()
    deg = Counter()
    for c, e in edges:
        deg[c] += 1
        deg[e] += 1

    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    N = len(recs)
    if not N:
        raise ValueError(f"{run_dir} 无可评价记录")

    # 结构盲区（同第一层口径：无告警且零静态边）
    blind = set()
    sch = adp.alerts
    for r in recs:
        s = r["session_id"]
        alerts = json.loads((ROOT / "data/sessions" / s / f"{s}{sch.bundle_suffix}")
                            .read_text(encoding="utf-8"))[sch.alerts_field]
        prof = build_context(alerts, members, edges, sch)["profile"]
        if gt[s] not in prof and deg[gt[s]] == 0:
            blind.add(s)
    addr = [r["session_id"] for r in recs if r["session_id"] not in blind]

    s1_hits = s2_hits = 0
    s1_blind = s2_blind = 0
    s1_addr = s2_addr = 0
    recovered_by = Counter()
    promo_counts = Counter()

    gt_has_own = gt_has_in = gt_has_out = 0
    nongt_has_own = nongt_has_in = nongt_has_out = 0
    nongt_total = 0

    fisco_non_gt_cases = 0
    fisco_false_added = 0
    fisco_gt_cases = 0
    fisco_gt_active = 0

    misses = Counter()
    miss_sids = []

    for r in recs:
        s = r["session_id"]
        g = gt[s]
        s1_pool = r["pool_services"][:r["stage1_k"]]
        s2_pool = r["pool_services"]
        in1, in2 = (g in s1_pool), (g in s2_pool)
        s1_hits += int(in1)
        s2_hits += int(in2)
        if s in blind:
            s1_blind += int(in1)
            s2_blind += int(in2)
        else:
            s1_addr += int(in1)
            s2_addr += int(in2)

        for svc, reason in (r.get("added_reasons") or {}).items():
            promo_counts[reason] += 1
        if not in1 and in2:
            recovered_by[(r.get("added_reasons") or {}).get(g, "unknown")] += 1
        if not in2:
            misses[g] += 1
            miss_sids.append((s, g))

        for svc in s2_pool:
            own_n = r["own_active_n"][svc]
            in_n = r["in_edge_new_n"][svc]
            out_n = r["out_edge_new_n"][svc]
            if svc == g:
                gt_has_own += int(own_n > 0)
                gt_has_in += int(in_n > 0)
                gt_has_out += int(out_n > 0)
            else:
                nongt_total += 1
                nongt_has_own += int(own_n > 0)
                nongt_has_in += int(in_n > 0)
                nongt_has_out += int(out_n > 0)

        if g == "fisco-bcos":
            fisco_gt_cases += 1
            if g in s2_pool and (r["own_active_n"].get(g, 0) > 0 or r["in_edge_new_n"].get(g, 0) > 0):
                fisco_gt_active += 1
        else:
            fisco_non_gt_cases += 1
            if "fisco-bcos" in r.get("added_services", []):
                fisco_false_added += 1

    avg_k1 = statistics.mean(r["stage1_k"] for r in recs)
    avg_k2 = statistics.mean(r["k"] for r in recs)
    avg_tok = statistics.mean(r["table_est_tokens"] for r in recs)

    out = {
        "run": a.run, "n": N, "blind_n": len(blind),
        "stage1_recall": s1_hits / N, "stage2_recall": s2_hits / N,
        "stage1_hits": s1_hits, "stage2_hits": s2_hits,
        "blind_recall": {"stage1": s1_blind, "stage2": s2_blind, "total": len(blind)},
        "addr_recall": {"stage1": s1_addr / len(addr), "stage2": s2_addr / len(addr)},
        "pool_size_avg": {"stage1": round(avg_k1, 2), "stage2": round(avg_k2, 2)},
        "promotions_total": dict(promo_counts),
        "recovered_by_channel": dict(recovered_by),
        "separation": {
            "gt_in_pool_n": s2_hits,
            "gt_has_own_active": gt_has_own / max(1, s2_hits),
            "nongt_has_own_active": nongt_has_own / max(1, nongt_total),
            "gt_has_in_edge_new": gt_has_in / max(1, s2_hits),
            "nongt_has_in_edge_new": nongt_has_in / max(1, nongt_total),
            "gt_has_out_edge_new": gt_has_out / max(1, s2_hits),
            "nongt_has_out_edge_new": nongt_has_out / max(1, nongt_total),
        },
        "fisco_bait_check": {
            "non_gt_cases": fisco_non_gt_cases,
            "false_added_to_pool": fisco_false_added,
            "gt_cases": fisco_gt_cases,
            "gt_active_in_pool": fisco_gt_active,
        },
        "table_est_tokens_avg": round(avg_tok, 1),
        "misses_by_gt": dict(misses),
        "miss_sids": miss_sids,
    }
    (run_dir / "stage2_eval_report.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(f"===== 第二层评估：{a.run}（n={N}；结构盲区 {len(blind)} 案）=====")
    print(f"池召回：第一层 {s1_hits}/{N}（{_pct(s1_hits/N)}） -> 第二层 {s2_hits}/{N}（{_pct(s2_hits/N)}）"
          f"  [净增 +{s2_hits - s1_hits} 案]")
    print(f"  ├─ 10 案盲区：{s1_blind}/{len(blind)} -> {s2_blind}/{len(blind)}"
          f"；132 案非盲区：{_pct(s1_addr/len(addr))} -> {_pct(s2_addr/len(addr))}")
    print(f"  └─ 池均大小：{avg_k1:.2f} -> {avg_k2:.2f} 个；补盲渠道总计 {dict(promo_counts)}；找回真因 {dict(recovered_by)}")
    sep = out["separation"]
    print(f"信号区分度（池内 GT={s2_hits} vs 非 GT={nongt_total}）：")
    print(f"  ├─ 自身显著异动 own_new ：GT {_pct(sep['gt_has_own_active'])} vs 非 GT {_pct(sep['nongt_has_own_active'])}")
    print(f"  └─ 被调新发报错 in_edge ：GT {_pct(sep['gt_has_in_edge_new'])} vs 非 GT {_pct(sep['nongt_has_in_edge_new'])}"
          f"；出站报错 out_edge：GT {_pct(sep['gt_has_out_edge_new'])} vs 非 GT {_pct(sep['nongt_has_out_edge_new'])}")
    print(f"诱饵检验：fisco-bcos 非真因 {fisco_non_gt_cases} 案中误补入池 {fisco_false_added} 案；"
          f"真因 {fisco_gt_cases} 案检出显著变化 {fisco_gt_active} 案")
    print(f"表体积：均 ~{avg_tok:.0f} token/案；残余漏案 {sum(misses.values())}：{dict(misses)}")


if __name__ == "__main__":
    main()
