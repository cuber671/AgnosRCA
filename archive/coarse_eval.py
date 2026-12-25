"""初排产物离线评价 + 漏选归因（delta_rca/eval；读 GT；只在评价侧；零 LLM、不含任何打分器）。

对一次初排运行（run_stage3.py --mode coarse 的产物目录）计算初排口径——初排只对「真因在表里有行」的案子负责：
  - 名单覆盖：真因在名单里的案数 / 全部案数（只排序、不淘汰的初排 = 表内有行的案数）；
    初步顺位前 1 / 前 3 / 前 k 覆盖（旧版砍到 k 行的粗选存档上，「前 k 覆盖」即当年的 Top-k 召回，两种存档同一把尺）
  - 名单内位次：名单顺序只是初步顺位，这里只看真因落在名单第几位；按已读案台账分「读过 / 没读过」两栏
  - 与基线（另一份粗选名单或任一终榜运行）逐案配对：相对基线前 k 名「多留下 / 漏掉了」哪些真因
  - 模型漏排、由代码补在末尾的案数与人数、写了表外名字或重复的案数（只排序、不淘汰之后才有；旧存档没有这两项）
  - --autopsy：对「真因在表里有行但不在前 k」的案子逐个摆事实（自身最强变化 vs 入选者、被几个候选调用且调用变了、
    自身清单是否被表格预算截断），供人工归因；不替人下结论。

用法：
  .venv/bin/python delta_rca/eval/coarse_eval.py --run delta_rca/outputs/<初排目录> \\
      [--baseline delta_rca/outputs/<另一份初排目录或终榜目录>] [--autopsy]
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

from delta_rca.eval.inspected_cases import LAST_UPDATED, by_split, split_line                     # noqa: E402
from delta_rca.stage2_distill import table as T                                           # noqa: E402
from delta_rca.stage2_distill.table import render_table                       # noqa: E402

BARO_RECORDS = ROOT / "outputs/paper_final_142/statistical/baro/run_records.jsonl"


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _pct(x: float) -> str:
    return f"{x:.1%}"


def score_shortlist(recs: list[dict], gt: dict[str, str], k: int = 5) -> dict:
    """初排口径（纯函数；recs 的每条至少带 session_id / status / shortlist / pool_services / usage / prompt_chars）。
    in_list = 真因在名单里（名单可以长于 k）；recall = 真因在名单前 k 位（旧版砍到 k 行的存档上两者相同）。"""
    n = len(recs)
    pool_hits = in_list = recall = c1 = c3 = 0
    position: Counter = Counter()
    status: Counter = Counter()
    miss_in_pool, miss_not_in_pool = [], []
    in_tok = out_tok = prompt_chars = 0
    for r in recs:
        g = gt[r["session_id"]]
        sl = list(r.get("shortlist") or [])
        status[r.get("status", "?")] += 1
        u = r.get("usage") or {}
        in_tok += int(u.get("in") or 0)
        out_tok += int(u.get("out") or 0)
        prompt_chars += int(r.get("prompt_chars") or 0)
        in_pool = g in (r.get("pool_services") or [])
        pool_hits += int(in_pool)
        if g in sl:
            in_list += 1
            pos = sl.index(g) + 1
            if pos <= k:
                recall += 1
                position[pos] += 1
                c1 += int(pos == 1)
                c3 += int(pos <= 3)
        elif in_pool:
            miss_in_pool.append(r["session_id"])
        else:
            miss_not_in_pool.append(r["session_id"])
    return {
        "n": n, "k": k, "pool_hits": pool_hits, "in_list": in_list,
        "recall": recall, "recall_given_pool": recall / max(1, pool_hits),
        "cover@1": c1, "cover@3": c3,
        "position": dict(sorted(position.items())),
        "miss_in_pool": miss_in_pool, "miss_not_in_pool": miss_not_in_pool,
        "status": dict(status), "tokens": {"in": in_tok, "out": out_tok}, "prompt_chars": prompt_chars,
    }


def compare_baseline(
    recs: list[dict], baseline: dict[str, dict], gt: dict[str, str], k: int = 5, base_key: str = "ranking",
) -> dict:
    """逐案配对：本次名单前 k 名 vs 基线的前 k 名（base_key：基线是终榜用 ranking、是另一份粗选名单用 shortlist），
    各自是否留下了真因（只比两边都有的案）。"""
    out = {"both": [], "gained": [], "lost": [], "neither": []}
    for r in recs:
        b = baseline.get(r["session_id"])
        if b is None:
            continue
        g = gt[r["session_id"]]
        in_coarse = g in (r.get("shortlist") or [])[:k]
        in_base = g in (b.get(base_key) or [])[:k]
        out["both" if in_coarse and in_base else "gained" if in_coarse else "lost" if in_base else "neither"].append(r["session_id"])
    return out


def _strongest(cand: dict) -> float:
    """该候选自身可比信号里最大的统一尺子幅度（与表格排序同一个量）。"""
    mags = cand.get("magnitudes") or {}
    return max((T._mag_of(mags, s["signal"]) for s in cand["own_deltas"] if not s.get("from_zero")), default=0)


def autopsy(session_ids: list[str], stage2_dir: Path, recs_by_id: dict[str, dict], gt: dict[str, str]) -> None:
    """漏选归因：对「真因在池里但没进名单」的案子逐个摆事实，不下结论。"""
    for sid in session_ids:
        g = gt[sid]
        picked = recs_by_id[sid].get("shortlist") or []
        p = stage2_dir / f"{sid}.json"
        if not p.exists():
            print(f"  {sid}：第二层产物缺失（{p}）")
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        by = {c["service"]: c for c in doc["candidates"]}
        pool = set(doc["pool_services"])
        if g not in by:
            print(f"  {sid}：真因 {g} 不在候选行里")
            continue
        c = by[g]
        row = next(l for l in render_table(doc)["text"].splitlines() if l.startswith(g + " | ")).split(" | ")
        deltas = c["own_deltas"]
        kind = ("健康量表触 0" if any(x.get("status") == "ZERO_DIP" for x in deltas)
                else "仅从零出现" if any(x.get("from_zero") for x in deltas) else "仅连续变化")
        g_top = _strongest(c)
        truncated = ("smaller not listed" in row[5] or "less significant not listed" in row[5]
                     or "more from 0 not listed" in row[5])
        callers = sorted({e["caller"] for e in c["edges_in_new"] if e["caller"] in pool})
        callees = sorted({e["callee"] for e in c["edges_out_new"] if e["callee"] in pool})
        p_tops = sorted((_strongest(by[x]), x) for x in picked if x in by)
        row_idx = [x["service"] for x in doc["candidates"]].index(g) + 1
        print(f"  {sid}：真因 {g}｜{kind}｜表格第 {row_idx} 行，标签 {row[1]}，告警 {row[3]}")
        print(f"      真因自身最强变化 {g_top:.3g}x；自身清单被预算截断：{'是' if truncated else '否'}；"
              f"被候选调用且调用变了：{len(callers)} 个 {callers}；它调出去变了的候选：{callees}")
        print("      入选者自身最强变化：" + "，".join(f"{x} {m:.3g}x" for m, x in p_tops))
        if p_tops and g_top < p_tops[0][0]:
            print("      → 真因自身幅度小于全部入选者")
        elif p_tops:
            print(f"      → 真因自身幅度不低于 {sum(1 for m, _ in p_tops if g_top >= m)} 个入选者，却没进名单")
        if callers and set(callers) & set(picked):
            print(f"      → 入选者里调它的：{[x for x in picked if x in callers]}（调用边两边都在表里）")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="初排运行目录（run_stage3.py --mode coarse 的产物）")
    ap.add_argument("--baseline", default="", help="另一份初排目录或任一终榜运行目录，用来逐案配对前 k 名")
    ap.add_argument("--autopsy", action="store_true", help="对「真因在池里但不在前 k」的案子逐个摆事实")
    a = ap.parse_args(argv)

    run_dir = ROOT / a.run
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("mode") != "coarse":
        raise ValueError(f"{a.run} 不是粗选 / 初排产物（mode={cfg.get('mode')!r}）")
    k = int(cfg.get("k") or 5)
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    s = score_shortlist(recs, gt, k=k)
    n = max(1, s["n"])

    print(f"===== 初排评价：{a.run}（n={s['n']}；状态 {s['status']}）=====")
    print(f"名单覆盖（真因在名单里）= {s['in_list']}/{s['n']}（{_pct(s['in_list'] / n)}）；初步顺位前 {k} 覆盖 = "
          f"{s['recall']}/{s['n']}（{_pct(s['recall'] / n)}）；真因在池里 {s['pool_hits']} 案，其中在前 {k} "
          f"{s['recall']}（{_pct(s['recall_given_pool'])}）")
    print(f"初步顺位前 1 覆盖 {s['cover@1']}（{_pct(s['cover@1'] / n)}），前 3 覆盖 {s['cover@3']}"
          f"（{_pct(s['cover@3'] / n)}）；真因位次分布 {s['position']}")
    print(f"不在前 {k}：真因在池里 {len(s['miss_in_pool'])} 案 {s['miss_in_pool']}；真因不在池里 {len(s['miss_not_in_pool'])} 案")
    sides = by_split(recs, gt, k=k, rank_key="shortlist")
    print(f"按已读案台账切开（初排口径：真因进前 {k} / 初步顺位第 1 / 前 3；台账更新至 {LAST_UPDATED}）：{split_line(sides)}")
    report: dict = {"run": a.run, "k": k, **s, "by_split": sides, "ledger_updated": LAST_UPDATED}
    n_app = sum(1 for r in recs if r.get("n_appended"))
    n_app_svc = sum(int(r.get("n_appended") or 0) for r in recs)
    n_bad = sum(1 for r in recs if r.get("n_unknown") or r.get("n_duplicates"))
    if any("n_appended" in r for r in recs):
        print(f"模型漏排、由代码按表内行序补在末尾：{n_app} 案 {n_app_svc} 人；写了表外名字或重复的：{n_bad} 案")
        report["repair"] = {"cases_appended": n_app, "appended": n_app_svc, "cases_malformed": n_bad}
    if s["tokens"]["in"] or s["tokens"]["out"]:
        print(f"调用与 Token：LLM 调用 {s['n']} 次；API 上报 in={s['tokens']['in']/1e6:.3f}M, out={s['tokens']['out']/1e6:.3f}M")

    if a.baseline:
        bcfg_path = ROOT / a.baseline / "config.json"
        bcfg = json.loads(bcfg_path.read_text(encoding="utf-8")) if bcfg_path.exists() else {}
        base_key = "shortlist" if bcfg.get("mode") == "coarse" else "ranking"
        base = {r["session_id"]: r for r in _jsonl(ROOT / a.baseline / "run_records.jsonl") if r["session_id"] in gt}
        cmp_ = compare_baseline(recs, base, gt, k=k, base_key=base_key)
        report["vs_baseline"] = {kk: len(v) for kk, v in cmp_.items()}
        report["vs_baseline_ids"] = cmp_
        print(f"对比基线 {a.baseline} 的前 {k} 名（{base_key}）：都留下 {len(cmp_['both'])}，本次多留下 {len(cmp_['gained'])} "
              f"{cmp_['gained']}，本次漏掉 {len(cmp_['lost'])} {cmp_['lost']}，都漏 {len(cmp_['neither'])}")
    if a.autopsy:
        print("\n----- 不在前 k 的归因（只摆事实）-----")
        stage2_dir = ROOT / cfg["stage2_dir"]
        autopsy(s["miss_in_pool"], stage2_dir, {r["session_id"]: r for r in recs}, gt)
    (run_dir / "coarse_eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
