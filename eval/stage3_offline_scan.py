"""第二层产物离线体检台（读 GT；只在评价侧；零 LLM、不含任何打分器与分档/门控）。

对若干第二层产物目录计算：池召回、池均大小、补盲数（及其中真因数）、表体量（均/最大 token 与省略行数）、
以及真因在候选入池顺序中的位置。
配合 run_stage2.py --threshold-scale 0.7/1.0/1.3 与 --rel-floor 0.07/0.10/0.13 的产物即得敏感性曲线。

用法：
  .venv/bin/python delta_rca/eval/stage3_offline_scan.py \
    --run 1.0:delta_rca/outputs/stage2_m3_gen_v2 --run 0.7:delta_rca/outputs/stage2_m3_gen_v2_s07
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.stage3_rerank.prompt import order_candidates_for_view             # noqa: E402

BARO_RECORDS = ROOT / "outputs/paper_final_142/statistical/baro/run_records.jsonl"


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def scan(stage2_dir: Path, gt: dict[str, str]) -> dict:
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(stage2_dir.glob("session-*.json"))]
    docs = [d for d in docs if d["session_id"] in gt]
    ranks = [next((i for i, c in enumerate(order_candidates_for_view(d["candidates"])) if c["service"] == gt[d["session_id"]]), None)
             for d in docs]
    hit = [r for r in ranks if r is not None]
    trunc_own = trunc_edge = trunc_note = zd_total = zd_trunc = 0
    for d in docs:
        lines = d["table"]["text"].splitlines()
        row_by_svc = {ln.split(" | ", 1)[0]: ln.split(" | ") for ln in lines if " | " in ln and not ln.startswith("#")}
        for cols in row_by_svc.values():
            trunc_own += int("not listed)" in cols[5])
            trunc_edge += int("not listed)" in cols[6] or "not listed)" in cols[7])
            trunc_note += int(len(cols) > 8 and "not listed)" in cols[8])      # 第 9 列 callee notes（旧产物只有 8 列）
        for c in d["candidates"]:
            own_col = (row_by_svc.get(c["service"]) or [""] * 8)[5]
            for s in c["own_deltas"]:
                if (s.get("status") or s.get("verdict")) == "ZERO_DIP":
                    zd_total += 1
                    zd_trunc += int(s["signal"] not in own_col)
    toks = [d["table"]["est_tokens"] for d in docs]
    return {
        "n": len(docs),
        "pool_recall": sum(gt[d["session_id"]] in d["pool_services"] for d in docs),
        "pool_avg": sum(d["k"] for d in docs) / max(1, len(docs)),
        "promo": sum(len(d["added_services"]) for d in docs),
        "promo_gt": sum(gt[d["session_id"]] in d["added_services"] for d in docs),
        "table_tok": sum(toks) / max(1, len(toks)), "table_max": max(toks, default=0),
        "trunc_own": trunc_own, "trunc_edge": trunc_edge, "trunc_note": trunc_note,
        "zd_total": zd_total, "zd_trunc": zd_trunc,
        "row_top1": sum(1 for r in ranks if r == 0), "row_top3": sum(1 for r in ranks if r is not None and r < 3),
        "gt_mean_row": sum(r + 1 for r in hit) / max(1, len(hit)),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="标签:第二层产物目录（相对仓库根）")
    a = ap.parse_args(argv)
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    for spec in a.run:
        label, d = spec.split(":", 1)
        r = scan(ROOT / d, gt)
        n = r["n"]
        print(f"\n===== {label} @ {d} =====")
        print(f"池召回 {r['pool_recall']}/{n}（{r['pool_recall']/n:.1%}） 池均 {r['pool_avg']:.2f} "
              f"补盲 {r['promo']}（真因 {r['promo_gt']}） 表均 ~{r['table_tok']:.0f} tok（最大 {r['table_max']}）")
        print(f"  表省略：信号行 {r['trunc_own']}，边行 {r['trunc_edge']}，小注行 {r['trunc_note']}；ZERO_DIP 出现 {r['zd_total']}（被截掉 {r['zd_trunc']}）")
        print(f"  真因在入池行序中：首行 {r['row_top1']}/{n}，前 3 行 {r['row_top3']}/{n}，平均第 {r['gt_mean_row']:.2f} 行")


if __name__ == "__main__":
    main()
