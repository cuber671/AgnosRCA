"""精排产物离线评价 + 误杀归因（delta_rca/eval；读 GT；只在评价侧；零 LLM、不含任何打分器）。

对一次精排运行（run_stage3.py --mode fine 的产物目录）计算精排口径——精排只对「真因进了粗选名单」的案子负责，
只换顺序、不换人：
  - AC@1 / AC@3 / AC@5 / MRR@5（分母 = 全部案数；另给条件口径，分母 = 真因进了名单的案数）
  - 逐案配对（相对粗选的初步顺位）：守住第 1、升到第 1（挽回）、掉出第 1（误杀）、净增益 = 挽回 − 误杀；
    进前三 / 出前三；原样不动
  - 按真因事实类型拆（健康量表触 0 / 仅从零出现 / 仅连续变化）：初步顺位与精排终榜各对多少
  - --baseline：与任一终榜运行（如一次过堂）同口径对照，只比「真因进了名单」的案
  - --autopsy：对误杀案（掉出第 1、出前三）逐个摆事实——真因与挤到它前面的候选各自的事实类型与最强变化、
    两者之间的变化调用边、粗选给两者写的入选事实、精排自己写的改动说明；不替人下结论。

用法：
  .venv/bin/python delta_rca/eval/fine_eval.py --run delta_rca/outputs/<精排目录> \\
      [--baseline delta_rca/outputs/<终榜目录>] [--autopsy]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.archive.coarse_eval import BARO_RECORDS, _jsonl, _pct, _strongest   # noqa: E402
from delta_rca.eval.inspected_cases import LAST_UPDATED, by_split, pair_by_split, split_line   # noqa: E402
from delta_rca.policy import ZERO_DIP                                            # noqa: E402
from delta_rca.stage2_distill import table as T                                 # noqa: E402

PAIRED_KEYS = ("kept_top1", "to_top1", "off_top1", "into_top3", "out_of_top3", "unchanged")


def _pos(lst: list, svc: str) -> int:
    """svc 在榜单里的位次（从 1 起）；不在榜返回 0。"""
    return lst.index(svc) + 1 if svc in lst else 0


def score_fine(recs: list[dict], gt: dict[str, str], k: int = 5) -> dict:
    """精排口径（纯函数；recs 每条至少带 session_id / status / shortlist / ranking / pool_services / usage / prompt_chars）。
    shortlist = 粗选的初步顺位，ranking = 精排终榜。「真因进了名单」按整份名单算（只排序、不淘汰的名单可以长于 k；
    旧存档的名单不超过 k 人，口径不变）；AC@k 取终榜前 k 位。"""
    n = len(recs)
    ac1 = ac3 = ac5 = in_short = 0
    mrr = 0.0
    status: Counter = Counter()
    position: Counter = Counter()
    prelim: Counter = Counter()
    paired: Counter = Counter()
    ids: dict[str, list[str]] = {key: [] for key in (*PAIRED_KEYS, "failed", "not_in_shortlist")}
    in_tok = out_tok = prompt_chars = 0
    for r in recs:
        sid, g = r["session_id"], gt[r["session_id"]]
        sl, rk = list(r.get("shortlist") or []), (r.get("ranking") or [])[:k]
        status[r.get("status", "?")] += 1
        u = r.get("usage") or {}
        in_tok += int(u.get("in") or 0)
        out_tok += int(u.get("out") or 0)
        prompt_chars += int(r.get("prompt_chars") or 0)
        if g not in sl:
            ids["not_in_shortlist"].append(sid)
            continue
        in_short += 1
        p0 = sl.index(g) + 1
        prelim[p0] += 1
        if r.get("status") != "OK" or g not in rk:
            ids["failed"].append(sid)
            continue
        p1 = rk.index(g) + 1
        position[p1] += 1
        ac1 += int(p1 == 1)
        ac3 += int(p1 <= 3)
        ac5 += 1
        mrr += 1.0 / p1
        key = "kept_top1" if (p0 == 1 and p1 == 1) else "to_top1" if p1 == 1 else "off_top1" if p0 == 1 else ""
        if key:
            paired[key] += 1
            ids[key].append(sid)
        if p0 > 3 and p1 <= 3:
            paired["into_top3"] += 1
            ids["into_top3"].append(sid)
        elif p0 <= 3 and p1 > 3:
            paired["out_of_top3"] += 1
            ids["out_of_top3"].append(sid)
        if rk == sl[:k]:                                      # 终榜前 k 位与初步顺位前 k 位相同 = 原样不动
            paired["unchanged"] += 1
            ids["unchanged"].append(sid)
    return {
        "n": n, "k": k, "status": dict(status),
        "ac@1": ac1, "ac@3": ac3, "ac@5": ac5, "mrr@5": round(mrr / max(1, n), 4),
        "given_shortlist": {"n": in_short, "ac@1": ac1, "ac@3": ac3, "ac@5": ac5},
        "prelim_position": dict(sorted(prelim.items())), "position": dict(sorted(position.items())),
        "paired": {**{key: paired[key] for key in PAIRED_KEYS}, "net_top1": paired["to_top1"] - paired["off_top1"]},
        "ids": ids,
        "tokens": {"in": in_tok, "out": out_tok}, "prompt_chars": prompt_chars,
    }


def compare_baseline(recs: list[dict], baseline: dict[str, dict], gt: dict[str, str], k: int = 5) -> dict:
    """同口径对照：只在「真因进了粗选名单、且基线也有该案」的案子上，比精排终榜与任一终榜运行（如一次过堂）。"""
    out: dict = {"n": 0, "fine_ac@1": 0, "fine_ac@3": 0, "base_ac@1": 0, "base_ac@3": 0,
                 "fine_only_top1": [], "base_only_top1": []}
    for r in recs:
        b = baseline.get(r["session_id"])
        if b is None:
            continue
        g = gt[r["session_id"]]
        if g not in (r.get("shortlist") or []):
            continue
        fp = _pos((r.get("ranking") or [])[:k], g)
        bp = _pos((b.get("ranking") or [])[:k], g)
        out["n"] += 1
        out["fine_ac@1"] += int(fp == 1)
        out["fine_ac@3"] += int(0 < fp <= 3)
        out["base_ac@1"] += int(bp == 1)
        out["base_ac@3"] += int(0 < bp <= 3)
        if fp == 1 and bp != 1:
            out["fine_only_top1"].append(r["session_id"])
        elif bp == 1 and fp != 1:
            out["base_only_top1"].append(r["session_id"])
    return out


def _fact_kind(c: dict | None) -> str:
    if c is None:
        return "不在候选行里"
    deltas = c["own_deltas"]
    if any(x.get("status") == ZERO_DIP for x in deltas):
        return "健康量表触 0"
    if any(x.get("from_zero") for x in deltas):
        return "仅从零出现"
    return "仅连续变化"


def by_fact_kind(recs: list[dict], gt: dict[str, str], stage2_dir: Path, k: int = 5) -> dict:
    """按真因事实类型拆：案数、初步顺位排第 1、精排终榜排第 1 / 前 3（只计真因进了名单的案）。"""
    out: dict[str, Counter] = defaultdict(Counter)
    for r in recs:
        g = gt[r["session_id"]]
        sl = list(r.get("shortlist") or [])
        if g not in sl:
            continue
        p = stage2_dir / f"{r['session_id']}.json"
        if not p.exists():
            continue
        by = {c["service"]: c for c in json.loads(p.read_text(encoding="utf-8"))["candidates"]}
        c = out[_fact_kind(by.get(g))]
        c["n"] += 1
        c["prelim@1"] += int(sl.index(g) == 0)
        rk = (r.get("ranking") or [])[:k]
        c["fine@1"] += int(r.get("status") == "OK" and rk[:1] == [g])
        c["fine@3"] += int(r.get("status") == "OK" and g in rk[:3])
    return {kind: dict(cnt) for kind, cnt in out.items()}


def autopsy(session_ids: list[str], stage2_dir: Path, fine_by_id: dict[str, dict],
            coarse_by_id: dict[str, dict], gt: dict[str, str]) -> None:
    """误杀归因（只摆事实，不下结论）：真因初步第几 → 最终第几；挤到它前面的候选各自的事实类型与最强变化；
    真因与它们之间的变化调用边；粗选给两者写的入选事实；精排自己写的改动说明。"""
    for sid in session_ids:
        g = gt[sid]
        f = fine_by_id[sid]
        sl, rk = f.get("shortlist") or [], f.get("ranking") or []
        p0, p1 = _pos(sl, g), _pos(rk, g)
        print(f"  {sid}：真因 {g}｜初步第 {p0} → 最终第 {p1}")
        p = stage2_dir / f"{sid}.json"
        if not p.exists():
            print(f"      第二层产物缺失（{p}）")
            continue
        by = {c["service"]: c for c in json.loads(p.read_text(encoding="utf-8"))["candidates"]}
        above = rk[:p1 - 1] if p1 else rk[:1]            # 排在真因前面的；真因已被挤出名单外的失败案则列最终第 1
        tc = by.get(g)
        brief = lambda c: f"{_fact_kind(c)}，自身最强变化 {_strongest(c):.3g}x" if c else "不在候选行里"  # noqa: E731
        print(f"      真因：{brief(tc)}")
        print("      排在真因前面的：" + ("，".join(f"{s}（{brief(by.get(s))}）" for s in above) or "无"))
        if tc:
            edges = [e for e in [*tc["edges_in_new"], *tc["edges_out_new"]] if e["caller"] in above or e["callee"] in above]
            print("      真因与它们之间的变化调用边：" + ("；".join(f"{e['caller']} -> {e['callee']} | {T._edge_body(e)}"
                                                           for e in edges) or "表里没有"))
        reasons = (coarse_by_id.get(sid) or {}).get("reasons") or {}
        print("      粗选入选事实：" + "；".join(f"{s}：{reasons.get(s) or '（未写）'}" for s in [g, *above] if s))
        print(f"      精排改动说明：{f.get('changes') or '（未写）'}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="精排运行目录（run_stage3.py --mode fine 的产物）")
    ap.add_argument("--baseline", default="", help="任一终榜运行目录（如一次过堂），同口径对照")
    ap.add_argument("--autopsy", action="store_true", help="对误杀案（掉出第 1 / 出前三）逐个摆事实")
    a = ap.parse_args(argv)

    run_dir = ROOT / a.run
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("mode") != "fine":
        raise ValueError(f"{a.run} 不是精排产物（mode={cfg.get('mode')!r}）")
    k = int(cfg.get("k") or 5)
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    s = score_fine(recs, gt, k=k)
    n, gs, pr, ids = s["n"], s["given_shortlist"], s["paired"], s["ids"]

    print(f"===== 精排评价：{a.run}（n={n}；状态 {s['status']}）=====")
    print(f"AC@1 = {s['ac@1']}（{_pct(s['ac@1'] / n)}） | AC@3 = {s['ac@3']}（{_pct(s['ac@3'] / n)}） | "
          f"AC@5 = {s['ac@5']}（{_pct(s['ac@5'] / n)}） | MRR@5 = {s['mrr@5']:.3f}")
    print(f"真因进了名单 {gs['n']} 案（条件口径）：AC@1 {gs['ac@1']}（{_pct(gs['ac@1'] / max(1, gs['n']))}），"
          f"AC@3 {gs['ac@3']}（{_pct(gs['ac@3'] / max(1, gs['n']))}）")
    print(f"真因位次：初步顺位 {s['prelim_position']} → 精排终榜 {s['position']}")
    print(f"逐案配对（相对初步顺位）：守住第 1 {pr['kept_top1']}，升到第 1（挽回）{pr['to_top1']}，"
          f"掉出第 1（误杀）{pr['off_top1']}，净增益 {pr['net_top1']:+d}；进前三 {pr['into_top3']}，"
          f"出前三 {pr['out_of_top3']}；原样不动 {pr['unchanged']}/{gs['n']}")
    print(f"挽回 {ids['to_top1']}；误杀 {ids['off_top1']}；出前三 {ids['out_of_top3']}")
    print(f"真因不在名单 {len(ids['not_in_shortlist'])} 案；精排失败 {len(ids['failed'])} 案 {ids['failed']}")
    report: dict = {"run": a.run, **s}
    if s["tokens"]["in"] or s["tokens"]["out"]:
        print(f"调用与 Token：in={s['tokens']['in'] / 1e6:.3f}M, out={s['tokens']['out'] / 1e6:.3f}M")

    sides = by_split(recs, gt, k=k)
    report["by_inspected"] = sides
    print(f"按已读案台账切开（通用性看「没读过」一栏；台账更新至 {LAST_UPDATED}）：{split_line(sides)}")

    kinds = by_fact_kind(recs, gt, ROOT / cfg["stage2_dir"], k=k)
    report["by_fact_kind"] = kinds
    print("按真因事实类型（只计进了名单的案）：")
    for kind, c in sorted(kinds.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {kind}：{c['n']} 案｜初步第 1 {c['prelim@1']} → 精排第 1 {c['fine@1']}，精排前 3 {c['fine@3']}")

    if a.baseline:
        base = {r["session_id"]: r for r in _jsonl(ROOT / a.baseline / "run_records.jsonl") if r["session_id"] in gt}
        cmp_ = compare_baseline(recs, base, gt, k=k)
        report["vs_baseline"] = {"run": a.baseline, **cmp_}
        print(f"对比 {a.baseline}（同口径，只比真因进了名单的 {cmp_['n']} 案）：精排 AC@1 {cmp_['fine_ac@1']} / AC@3 "
              f"{cmp_['fine_ac@3']}，基线 AC@1 {cmp_['base_ac@1']} / AC@3 {cmp_['base_ac@3']}；"
              f"精排对基线错 {len(cmp_['fine_only_top1'])} {cmp_['fine_only_top1']}，基线对精排错 "
              f"{len(cmp_['base_only_top1'])} {cmp_['base_only_top1']}")
        paired = pair_by_split(recs, base, gt, k=k)
        report["vs_baseline_by_split"] = paired
        print("  切开：" + "；".join(
            f"{name} {c['n']} 案：本次 {c['ac@1']} / 基线 {c['base_ac@1']}（多对 {c['gained']}，丢掉 {c['lost']}）"
            for name, c in paired.items()))
    if a.autopsy:
        print("\n----- 误杀归因（只摆事实）-----")
        coarse_dir = ROOT / (cfg.get("coarse_dir") or "")
        want = sorted(set(ids["off_top1"]) | set(ids["out_of_top3"]))
        fine_docs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in run_dir.glob("session-*.json")}
        autopsy(
            want, ROOT / cfg["stage2_dir"], fine_docs,              # 逐案文档才带模型写的改动说明（run_records 不带）
            {sid: json.loads((coarse_dir / f"{sid}.json").read_text(encoding="utf-8")) for sid in want}, gt,
        )
    (run_dir / "fine_eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
