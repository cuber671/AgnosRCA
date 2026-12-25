"""第三层离线评价器（读 GT；正式论文指标 AC@1 / AC@3 / AC@5 / MRR@5 + 池内转化率）。

读 run_stage3 产物 run_records.jsonl，按官方口径（gt_target 取
outputs/paper_final_142/statistical/baro/run_records.jsonl，统一分母 n=142）计算：
- 终榜 AC@1 / AC@3 / AC@5 / MRR@5
- 池内条件转化率 Rerank@1 / @3 / @5（在第二层池已覆盖的案里，第三层排进前 1/3/5 的比例）
- 失败状态与 token 消耗汇总
- 按真因服务的失分分布（排在池内但跌出 top-1 / top-5）

用法：.venv/bin/python delta_rca/eval/stage3_eval.py --run delta_rca/outputs/stage3_heuristic
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BARO_RECORDS = ROOT / "outputs/paper_final_142/statistical/baro/run_records.jsonl"
GT_DIR = ROOT / "data/ground-truth"


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        raise FileNotFoundError(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _pct(x: float) -> str:
    return f"{x:.1%}"


def _load_fault_splits() -> dict[str, str]:
    """与 stage3_probe_dryrun 完全一致的确定性故障类型 50/50 DEV/HOLDOUT 切分。"""
    out: dict[str, str] = {}
    if not GT_DIR.exists():
        return out
    for d in sorted(GT_DIR.iterdir()):
        if "__" in d.name:
            sid, ft = d.name.split("__", 1)
            h = int(hashlib.md5(ft.encode("utf-8")).hexdigest()[:8], 16)
            out[sid] = "DEV" if (h % 2 == 0) else "HOLDOUT"
    return out


def _score_subset(sub: list[dict], gt: dict[str, str]) -> dict:
    n = len(sub)
    if not n:
        return {"n": 0, "ac@1": 0, "ac@3": 0, "ac@5": 0, "mrr@5": 0.0}
    a1 = a3 = a5 = 0
    mrr = 0.0
    for r in sub:
        g = gt[r["session_id"]]
        rk = r.get("ranking") or []
        if g in rk[:1]:
            a1 += 1
        if g in rk[:3]:
            a3 += 1
        if g in rk[:5]:
            a5 += 1
            mrr += 1.0 / (rk[:5].index(g) + 1)
    return {
        "n": n, "ac@1": a1, "ac@3": a3, "ac@5": a5,
        "ac@1_rate": round(a1 / n, 4), "ac@3_rate": round(a3 / n, 4),
        "ac@5_rate": round(a5 / n, 4), "mrr@5": round(mrr / n, 4),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    run_dir = ROOT / a.run

    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    ft_split = _load_fault_splits()
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    N = len(recs)
    if not N:
        raise ValueError(f"{run_dir} 无可评价记录")

    ac1 = ac3 = ac5 = pool_hits = 0
    mrr = 0.0
    status_cnt = Counter()
    miss_top1_in_pool = Counter()
    miss_top5_in_pool = Counter()
    in_tok = out_tok = prompt_chars = llm_calls = 0

    for r in recs:
        g = gt[r["session_id"]]
        rk = r.get("ranking") or []
        pool = r.get("pool_services") or []
        status_cnt[r.get("status", "?")] += 1
        u = r.get("usage") or {}
        in_tok += int(u.get("in") or 0)
        out_tok += int(u.get("out") or 0)
        prompt_chars += int(r.get("prompt_chars") or 0)
        llm_calls += int(r.get("llm_calls") or (1 if r.get("mode") == "llm" else 0))

        in_pool = g in pool
        pool_hits += int(in_pool)
        h1, h3, h5 = (g in rk[:1]), (g in rk[:3]), (g in rk[:5])
        ac1 += int(h1)
        ac3 += int(h3)
        ac5 += int(h5)
        if h5:
            mrr += 1.0 / (rk[:5].index(g) + 1)
        if in_pool and not h1:
            miss_top1_in_pool[g] += 1
        if in_pool and not h5:
            miss_top5_in_pool[g] += 1

    has_gate = any("gated" in r for r in recs)
    has_probe = any("probed" in r for r in recs)
    route_breakdown = {}
    if has_gate:
        clear_recs = [r for r in recs if not r.get("gated")]
        gated_recs = [r for r in recs if r.get("gated")]
        route_breakdown = {
            "clear": _score_subset(clear_recs, gt),
            "gated": _score_subset(gated_recs, gt),
            "gated_dev": _score_subset([r for r in gated_recs if ft_split.get(r["session_id"]) == "DEV"], gt),
            "gated_holdout": _score_subset([r for r in gated_recs if ft_split.get(r["session_id"]) == "HOLDOUT"], gt),
        }
    elif has_probe:
        direct_recs = [r for r in recs if not r.get("probed")]
        probed_recs = [r for r in recs if r.get("probed")]
        route_breakdown = {
            "direct": _score_subset(direct_recs, gt),
            "probed": _score_subset(probed_recs, gt),
        }

    out = {
        "run": a.run, "n": N, "status": dict(status_cnt),
        "pool_recall": pool_hits / N, "pool_hits": pool_hits,
        "hits": {"ac@1": ac1, "ac@3": ac3, "ac@5": ac5},
        "metrics": {"ac@1": ac1 / N, "ac@3": ac3 / N, "ac@5": ac5 / N, "mrr@5": round(mrr / N, 4)},
        "rerank_given_pool": {
            "@1": ac1 / max(1, pool_hits),
            "@3": ac3 / max(1, pool_hits),
            "@5": ac5 / max(1, pool_hits),
        },
        "tokens_total": {"in": in_tok, "out": out_tok},
        "prompt_chars_total": prompt_chars,
        "llm_calls_total": llm_calls,
        "miss_top1_in_pool_by_gt": dict(miss_top1_in_pool.most_common()),
        "miss_top5_in_pool_by_gt": dict(miss_top5_in_pool.most_common()),
    }
    if route_breakdown:
        out["route_breakdown"] = route_breakdown
    (run_dir / "stage3_eval_report.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(f"===== 第三层终榜评估：{a.run}（n={N}；状态 {dict(status_cnt)}）=====")
    print(f"AC@1 = {ac1:3d}（{_pct(ac1/N)}） | AC@3 = {ac3:3d}（{_pct(ac3/N)}） | "
          f"AC@5 = {ac5:3d}（{_pct(ac5/N)}） | MRR@5 = {mrr/N:.3f}")
    print(f"第二层池召回 = {pool_hits}/{N}（{_pct(pool_hits/N)}）；"
          f"池内重排转化 Rerank@1/3/5 = {_pct(ac1/max(1,pool_hits))} / "
          f"{_pct(ac3/max(1,pool_hits))} / {_pct(ac5/max(1,pool_hits))}")
    if route_breakdown:
        if "clear" in route_breakdown:
            cl, gt_ = route_breakdown["clear"], route_breakdown["gated"]
            gd, gh = route_breakdown["gated_dev"], route_breakdown["gated_holdout"]
            print(f"路由切片：清晰直出 {cl['ac@1']}/{cl['n']}（{_pct(cl['ac@1_rate'])}, MRR {cl['mrr@5']:.3f}） | "
                  f"门控胶着 {gt_['ac@1']}/{gt_['n']}（{_pct(gt_['ac@1_rate'])}, MRR {gt_['mrr@5']:.3f}；"
                  f"DEV {gd['ac@1']}/{gd['n']}，HOLDOUT {gh['ac@1']}/{gh['n']}={_pct(gh['ac@1_rate']) if gh['n'] else '0%'}）")
        else:
            dr, pr = route_breakdown["direct"], route_breakdown["probed"]
            print(f"自主补查切片：模型直判 {dr['ac@1']}/{dr['n']}（{_pct(dr['ac@1_rate']) if dr['n'] else '0%'}, MRR {dr['mrr@5']:.3f}） | "
                  f"自主补查 {pr['ac@1']}/{pr['n']}（{_pct(pr['ac@1_rate']) if pr['n'] else '0%'}, MRR {pr['mrr@5']:.3f}）")
    if in_tok or out_tok or llm_calls:
        est_in = prompt_chars / 3.3 / 1e6 if prompt_chars else 0.0
        print(f"调用与 Token：LLM 调用 {llm_calls} 次；API 上报 in={in_tok/1e6:.3f}M, out={out_tok/1e6:.3f}M"
              f"（按 prompt_chars 估全量输入 ~{est_in:.3f}M）")
    print(f"池内漏进 top-5（共 {sum(miss_top5_in_pool.values())}）：{dict(miss_top5_in_pool.most_common(8))}")
    print(f"池内漏进 top-1（前 6）：{dict(miss_top1_in_pool.most_common(6))}")


if __name__ == "__main__":
    main()
