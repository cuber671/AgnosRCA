"""两步主线（fine_menu）产物离线评价（delta_rca/eval；读 GT；只在评价侧；零 LLM、不含打分器）。

对一次 fine_menu 运行（run_stage3.py --mode fine_menu 的产物目录）：
  - 精排口径（复用 eval/fine_eval.score_fine）：AC@1 / AC@3 / AC@5 / MRR@5（分母 = 全部案数）、
    「真因进了名单」的条件口径、相对粗选初步顺位的配对（挽回 / 误杀 / 净增益 / 原样不动）；
  - 粗选名单召回：真因进名单 / 进候选池（AC@5 的结构上限，由粗选锁定）；
  - 点单统计（复用 eval/menu_eval.request_stats）：有点单案数、每案条数、触上限、被丢弃原因、
    点中真因 / 点了没点中 / 没点三组的第 1 名命中；
  - --baseline：与同输入的一次过堂逐案配对（复用 eval/menu_eval.compare_runs / by_fact_kind）。

用法：
  .venv/bin/python delta_rca/eval/fine_menu_eval.py --run delta_rca/outputs/<两步主线目录> \\
      [--baseline delta_rca/outputs/<同输入一次过堂目录>]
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

from delta_rca.archive.coarse_eval import _jsonl, _pct                                  # noqa: E402
from delta_rca.archive.fine_eval import score_fine                                       # noqa: E402
from delta_rca.eval.menu_eval import by_fact_kind, compare_runs, request_stats         # noqa: E402
from delta_rca.eval.stage3_eval import BARO_RECORDS, GT_DIR, _score_subset            # noqa: E402
from delta_rca.archive.fine_menu import FINE_MENU_MODE                           # noqa: E402
from delta_rca.stage3_rerank.contract import FINE_MENU_SCHEMA                          # noqa: E402

REQUIRED = ("session_id", "mode", "status", "ranking", "pool_services", "shortlist", "requests", "rejected_requests")


def shortlist_recall(docs: list[dict], gt: dict[str, str]) -> dict:
    """粗选名单召回：真因进名单的案数 / 进候选池的案数（名单召回是 AC@5 的结构上限）。"""
    in_sl = in_pool = 0
    for d in docs:
        g = gt[d["session_id"]]
        in_pool += int(g in (d.get("pool_services") or []))
        in_sl += int(g in (d.get("shortlist") or []))
    return {"n": len(docs), "in_pool": in_pool, "in_shortlist": in_sl,
            "recall_given_pool": round(in_sl / in_pool, 4) if in_pool else None}


def _family(sid: str) -> str:
    import re
    for p in (ROOT / GT_DIR).iterdir():
        m = re.match(re.escape(sid) + r"__(.+)", p.name)
        if m:
            return m.group(1)
    return "?"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="两步主线运行目录（run_stage3.py --mode fine_menu 的产物）")
    ap.add_argument("--baseline", default="", help="同输入一次过堂运行目录（--mode llm），逐案配对")
    ap.add_argument("--detail", action="store_true", help="逐案列出相对初步顺位的升降与点了谁")
    a = ap.parse_args(argv)

    run_dir = ROOT / a.run
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("mode") != FINE_MENU_MODE:
        raise ValueError(f"{a.run} 不是两步主线产物（mode={cfg.get('mode')!r}，应为 {FINE_MENU_MODE!r}）")
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run_dir.glob("session-*.json"))]
    for d in docs:
        if d.get("schema") != FINE_MENU_SCHEMA:
            raise ValueError(f"{d.get('session_id')} schema={d.get('schema')!r}：不是两步主线产物")
        miss = [k for k in REQUIRED if k not in d]
        if miss:
            raise ValueError(f"{d.get('session_id')} 缺字段 {miss}：不是两步主线产物")
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    base = ([r for r in _jsonl(ROOT / a.baseline / "run_records.jsonl") if r["session_id"] in gt]
            if a.baseline else [])

    s = score_fine(recs, gt, k=int(docs[0]["k"]))
    sr = shortlist_recall(docs, gt)
    print(f"===== 两步主线（粗选带点名 → 精排带补查）：{a.run}（n={s['n']}；状态 {s['status']}）=====")
    print(f"粗选名单召回：{sr['in_shortlist']}/{sr['in_pool']}（真因进池 {_pct(sr['recall_given_pool'])}）—— AC@5 的结构上限")
    print(f"精排终榜：AC@1 {s['ac@1']}（{_pct(s['ac@1'] / max(1, s['n']))}） | AC@3 {s['ac@3']} | AC@5 {s['ac@5']} | "
          f"MRR@5 {s['mrr@5']:.3f}；真因进名单的 {s['given_shortlist']['n']} 案：AC@1 {s['given_shortlist']['ac@1']}")
    p = s["paired"]
    print(f"相对初步顺位：守住第 1 {p['kept_top1']}，挽回 {p['to_top1']}，误杀 {p['off_top1']}（净 {p['net_top1']:+d}）；"
          f"进前三 {p['into_top3']} / 出前三 {p['out_of_top3']}；原样不动 {p['unchanged']}")
    calls = sum(int(r.get("llm_calls") or 0) for r in recs)
    in_tok = sum(int((r.get("usage") or {}).get("in") or 0) for r in recs)
    out_tok = sum(int((r.get("usage") or {}).get("out") or 0) for r in recs)
    print(f"LLM 调用 {calls} 次；token in={in_tok / 1e6:.3f}M out={out_tok / 1e6:.3f}M")
    report: dict = {"run": a.run, "shortlist_recall": sr, "fine": s,
                    "tokens": {"in": in_tok, "out": out_tok, "llm_calls": calls}}

    rs = request_stats(docs, gt)
    report["requests"] = rs
    print(f"\n点单：{rs['cases_with_requests']}/{rs['n']} 案点了补查；每案条数 {rs['per_case']}；"
          f"点到上限 {rs['at_cap']} 案；被丢弃 {rs['dropped'] or '无'}")
    for key, name in (("hit_tc", "点了真因所在服务"), ("miss_tc", "点了别的、没点真因"), ("none", "一条没点")):
        v = rs["groups"][key]
        print(f"  {name}：{v['n']}｜其中第 1 名对 {v['top1']}" + (f"（{_pct(v['top1'] / v['n'])}）" if v["n"] else ""))

    if base:
        s0 = _score_subset(base, gt)
        print(f"\n对照 {a.baseline}（同输入一次过堂）：AC@1 {s0['ac@1']}（{_pct(s0['ac@1_rate'])}） | "
              f"AC@3 {s0['ac@3']}（{_pct(s0['ac@3_rate'])}） | AC@5 {s0['ac@5']} | MRR@5 {s0['mrr@5']:.3f}")
        cmp_ = compare_runs(recs, base, gt)
        report["vs_baseline"] = {"run": a.baseline, "baseline": s0, **cmp_}
        print(f"逐案配对：守住 {len(cmp_['kept'])}，救回 {len(cmp_['gained'])} {cmp_['gained']}；"
              f"做错 {len(cmp_['lost'])} {cmp_['lost']}；净增益 {cmp_['net']:+d}")
        kinds = by_fact_kind(recs, base, gt, ROOT / cfg["stage2_dir"])
        report["by_fact_kind"] = kinds
        print("按真因事实类型（只计进了候选池的案）：")
        for kind, c in sorted(kinds.items(), key=lambda kv: -kv[1]["n"]):
            print(f"  {kind}：{c['n']} 案｜基线第 1 {c['base@1']} → 两步第 1 {c['menu@1']}；"
                  f"基线前 3 {c['base@3']} → 两步前 3 {c['menu@3']}")

    if a.detail:
        doc_by = {d["session_id"]: d for d in docs}
        print("\n----- 逐案（相对粗选初步顺位动了第 1 名的案；★ = 点到了真因所在服务）-----")
        for sid in sorted(doc_by):
            d, g = doc_by[sid], gt[sid]
            sl, rk = d.get("shortlist") or [], d.get("ranking") or []
            if not sl or not rk or sl[0] == rk[0] == g or (sl[0] != g and rk[0] != g):
                continue
            tag = "挽回" if rk[0] == g else "误杀"
            reqs = ["★" + r["service"] if r["service"] == g else r["service"] for r in d.get("requests") or []]
            print(f"  {sid}（{_family(sid)}）{tag}：真因 {g}｜初步第 {sl.index(g) + 1 if g in sl else 0} → "
                  f"终榜第 {rk.index(g) + 1 if g in rk else 0}｜点了 {reqs}｜changes：{d.get('changes') or '（未写）'}")
    (run_dir / "fine_menu_eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
