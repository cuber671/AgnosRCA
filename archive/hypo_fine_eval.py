"""因果假设精排产物离线评价（delta_rca/eval；读 GT；只在评价侧；零 LLM、不含任何打分器）。

对一次因果假设精排运行（run_stage3.py --mode hypo_fine 的产物目录）：
  - 精排口径照用（eval/fine_eval.score_fine）：AC@1 / AC@3 / AC@5 / MRR@5、相对初步顺位的守住第 1 / 挽回 / 误杀、进出前三；
  - 按真因事实类型拆（fine_eval.by_fact_kind）；
  - --baseline：与另一份读同一粗选名单的精排类运行（纯精排 / 另一次因果假设精排）逐案配对，只比真因进了名单的案：
    都对 / 本次独对（挽回）/ 基线独对（丢掉）/ 都错；
  - 角色假设摆事实（只数、不判）：真因被写成的角色与各角色下的排第 1 / 前 3；终榜第 1 名被写成的角色；误杀案里真因与
    挤上去者各被写成的角色；挽回案里真因与被挤下去者各被写成的角色；每案角色胶着（contested）的候选个数；
    needs 写了东西的假设条数；终榜第 1 名相对初步顺位换了多少案、整份名单原样不动多少案；
  - --autopsy：对误杀案（掉出第 1 / 出前三）逐个摆事实——真因与排在它前面的候选各自的角色假设（角色、行里数字、needs）、
    模型写的三维对比与改动说明。不替人下结论。

用法：
  .venv/bin/python delta_rca/eval/hypo_fine_eval.py --run delta_rca/outputs/<因果假设精排目录> \\
      [--baseline delta_rca/outputs/<纯精排目录>] [--autopsy]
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

from delta_rca.archive.coarse_eval import BARO_RECORDS, _jsonl, _pct                   # noqa: E402
from delta_rca.archive.fine_eval import _pos, by_fact_kind, compare_baseline, score_fine  # noqa: E402
from delta_rca.eval.inspected_cases import LAST_UPDATED, by_split, pair_by_split, split_line  # noqa: E402
from delta_rca.archive.hypo_fine import DIMENSIONS, HYPO_FINE_MODE, ROLES       # noqa: E402

NONE_NEEDS = ("", "none", "nothing", "n/a")          # needs 写成这些 = 行里已经定得下来（只用于计数）


def _named(v) -> bool:
    return str(v or "").strip().lower().strip(".") not in NONE_NEEDS


def role_stats(docs: list[dict], gt: dict[str, str], k: int = 5) -> dict:
    """按角色假设摆事实（读 GT，只在评价侧；只计 status=OK 的案）。
    docs = 逐案产物文档（带 shortlist / ranking / hypotheses）。"""
    tc_role: dict[str, Counter] = defaultdict(Counter)
    top1_role: Counter = Counter()
    assigned: Counter = Counter()
    mis_tc: Counter = Counter()
    mis_win: Counter = Counter()
    res_tc: Counter = Counter()
    res_dis: Counter = Counter()
    contested_hist: Counter = Counter()
    n_ok = in_short = kept = changed = unchanged = needs = 0
    for d in docs:
        if d.get("status") != "OK":
            continue
        n_ok += 1
        sl, rk = (d.get("shortlist") or [])[:k], (d.get("ranking") or [])[:k]
        hyps = d.get("hypotheses") or []
        role = {h.get("service"): h.get("role") for h in hyps}
        for h in hyps:
            assigned[h.get("role")] += 1
            needs += int(_named(h.get("needs")))
        contested_hist[sum(1 for r in role.values() if r == "contested")] += 1
        top1_role[role.get(rk[0])] += 1
        changed += int(rk[0] != sl[0])
        unchanged += int(rk == sl)
        g = gt[d["session_id"]]
        if g not in sl or g not in rk:
            continue
        in_short += 1
        p0, p1 = sl.index(g) + 1, rk.index(g) + 1
        c = tc_role[role.get(g)]
        c["n"] += 1
        c["top1"] += int(p1 == 1)
        c["top3"] += int(p1 <= 3)
        if p0 == 1 and p1 == 1:
            kept += 1
        elif p0 == 1:
            mis_tc[role.get(g)] += 1
            mis_win[role.get(rk[0])] += 1
        elif p1 == 1:
            res_tc[role.get(g)] += 1
            res_dis[role.get(sl[0])] += 1
    order = [r for r in ROLES if r in tc_role] + [r for r in tc_role if r not in ROLES]
    return {
        "n_ok": n_ok, "tc_in_shortlist": in_short,
        "tc_role": {r: dict(tc_role[r]) for r in order},
        "top1_role": dict(top1_role), "roles_assigned": dict(assigned),
        "mis_killed": {"n": sum(mis_tc.values()), "tc_role": dict(mis_tc), "winner_role": dict(mis_win)},
        "rescued": {"n": sum(res_tc.values()), "tc_role": dict(res_tc), "displaced_role": dict(res_dis)},
        "kept_top1": kept, "top1_changed": changed, "unchanged_order": unchanged,
        "contested_per_case": dict(sorted(contested_hist.items())), "needs_named": needs,
    }


def autopsy(session_ids: list[str], docs: dict[str, dict], gt: dict[str, str]) -> None:
    """误杀归因（只摆事实，不下结论）：真因初步第几 → 最终第几；真因与排在它前面的候选各自的角色假设；
    模型写的三维对比与改动说明。"""
    for sid in session_ids:
        d = docs[sid]
        g = gt[sid]
        sl, rk = d.get("shortlist") or [], d.get("ranking") or []
        p0, p1 = _pos(sl, g), _pos(rk, g)
        print(f"  {sid}：真因 {g}｜初步第 {p0} → 最终第 {p1}")
        hyp = {h.get("service"): h for h in d.get("hypotheses") or []}

        def show(svc: str, tag: str) -> None:
            h = hyp.get(svc)
            if h is None:
                print(f"      {tag} {svc}：（没有角色假设）")
            else:
                print(f"      {tag} {svc}：角色 {h.get('role')}｜数字 {h.get('facts') or '（未写）'}｜needs {h.get('needs') or '（未写）'}")

        show(g, "真因")
        for s in rk[:max(1, p1 - 1)]:
            show(s, "排在真因前面的")
        cmp_ = d.get("comparison") or {}
        for dim in DIMENSIONS:
            print(f"      {dim}：{cmp_.get(dim) or '（未写）'}")
        print(f"      改动说明：{d.get('changes') or '（未写）'}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="因果假设精排运行目录（run_stage3.py --mode hypo_fine 的产物）")
    ap.add_argument("--baseline", default="", help="另一份读同一粗选名单的精排类运行目录（如纯精排），逐案配对")
    ap.add_argument("--autopsy", action="store_true", help="对误杀案（掉出第 1 / 出前三）逐个摆事实")
    a = ap.parse_args(argv)

    run_dir = ROOT / a.run
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("mode") != HYPO_FINE_MODE:
        raise ValueError(f"{a.run} 不是因果假设精排产物（mode={cfg.get('mode')!r}）")
    k = int(cfg.get("k") or 5)
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    docs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in run_dir.glob("session-*.json")}
    s = score_fine(recs, gt, k=k)
    n, gs, pr, ids = s["n"], s["given_shortlist"], s["paired"], s["ids"]

    print(f"===== 因果假设精排评价：{a.run}（n={n}；状态 {s['status']}）=====")
    print(f"AC@1 = {s['ac@1']}（{_pct(s['ac@1'] / n)}） | AC@3 = {s['ac@3']}（{_pct(s['ac@3'] / n)}） | "
          f"AC@5 = {s['ac@5']}（{_pct(s['ac@5'] / n)}） | MRR@5 = {s['mrr@5']:.3f}")
    print(f"真因进了名单 {gs['n']} 案（条件口径）：AC@1 {gs['ac@1']}（{_pct(gs['ac@1'] / max(1, gs['n']))}），"
          f"AC@3 {gs['ac@3']}（{_pct(gs['ac@3'] / max(1, gs['n']))}）")
    print(f"真因位次：初步顺位 {s['prelim_position']} → 终榜 {s['position']}")
    print(f"逐案配对（相对初步顺位）：守住第 1 {pr['kept_top1']}，升到第 1（挽回）{pr['to_top1']}，"
          f"掉出第 1（误杀）{pr['off_top1']}，净增益 {pr['net_top1']:+d}；进前三 {pr['into_top3']}，"
          f"出前三 {pr['out_of_top3']}；原样不动 {pr['unchanged']}/{gs['n']}")
    print(f"挽回 {ids['to_top1']}；误杀 {ids['off_top1']}；出前三 {ids['out_of_top3']}")
    print(f"真因不在名单 {len(ids['not_in_shortlist'])} 案；精排失败 {len(ids['failed'])} 案 {ids['failed']}")
    if s["tokens"]["in"] or s["tokens"]["out"]:
        print(f"调用与 Token：in={s['tokens']['in'] / 1e6:.3f}M, out={s['tokens']['out'] / 1e6:.3f}M")
    report: dict = {"run": a.run, **s}

    rs = role_stats([docs[r["session_id"]] for r in recs if r["session_id"] in docs], gt, k=k)
    report["roles"] = rs
    print("角色假设（只数、不判）：")
    print(f"  真因被写成的角色 → 排第 1 / 前 3："
          + "；".join(f"{r} {c['n']} 案 → {c['top1']} / {c['top3']}" for r, c in rs["tc_role"].items()))
    print(f"  终榜第 1 名被写成的角色：{rs['top1_role']}；全部假设的角色分布：{rs['roles_assigned']}")
    print(f"  误杀 {rs['mis_killed']['n']} 案：真因角色 {rs['mis_killed']['tc_role']}，挤上去者角色 {rs['mis_killed']['winner_role']}")
    print(f"  挽回 {rs['rescued']['n']} 案：真因角色 {rs['rescued']['tc_role']}，被挤下去者角色 {rs['rescued']['displaced_role']}")
    print(f"  每案角色胶着（contested）的候选个数：{rs['contested_per_case']}；needs 写了东西的假设 {rs['needs_named']} 条")
    print(f"  终榜第 1 名相对初步顺位换了 {rs['top1_changed']}/{rs['n_ok']} 案；整份名单原样不动 {rs['unchanged_order']}/{rs['n_ok']} 案")

    sides = by_split(recs, gt, k=k)
    report["by_inspected"] = sides
    print(f"按已读案台账切开（通用性看「没读过」一栏；台账更新至 {LAST_UPDATED}）：{split_line(sides)}")

    kinds = by_fact_kind(recs, gt, ROOT / cfg["stage2_dir"], k=k)
    report["by_fact_kind"] = kinds
    print("按真因事实类型（只计进了名单的案）：")
    for kind, c in sorted(kinds.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {kind}：{c['n']} 案｜初步第 1 {c['prelim@1']} → 终榜第 1 {c['fine@1']}，终榜前 3 {c['fine@3']}")

    if a.baseline:
        base = {r["session_id"]: r for r in _jsonl(ROOT / a.baseline / "run_records.jsonl") if r["session_id"] in gt}
        cmp_ = compare_baseline(recs, base, gt, k=k)
        gained, lost = cmp_["fine_only_top1"], cmp_["base_only_top1"]
        both = cmp_["fine_ac@1"] - len(gained)
        same_sl = sum(1 for r in recs if r["session_id"] in base and (r.get("shortlist") or []) == (base[r["session_id"]].get("shortlist") or []))
        report["vs_baseline"] = {**cmp_, "both_top1": both, "neither_top1": cmp_["n"] - both - len(gained) - len(lost),
                                 "same_shortlist": same_sl}
        print(f"对比 {a.baseline}（只比真因进了本次名单的 {cmp_['n']} 案；两份名单相同 {same_sl}/{len(recs)} 案）："
              f"本次 AC@1 {cmp_['fine_ac@1']} / AC@3 {cmp_['fine_ac@3']}，基线 AC@1 {cmp_['base_ac@1']} / AC@3 {cmp_['base_ac@3']}；"
              f"都对 {both}，本次独对（多对）{len(gained)}，基线独对（丢掉）{len(lost)}，"
              f"净 {len(gained) - len(lost):+d}；多对 {gained}；丢掉 {lost}")
        paired = pair_by_split(recs, base, gt, k=k)
        report["vs_baseline_by_split"] = paired
        print("  按已读案台账切开（通用性看「没读过」一栏）：" + "；".join(
            f"{name} {c['n']} 案：本次 {c['ac@1']} / 基线 {c['base_ac@1']}（多对 {c['gained']}，丢掉 {c['lost']}）"
            for name, c in paired.items()))
    if a.autopsy:
        print("\n----- 误杀归因（只摆事实）-----")
        want = sorted(set(ids["off_top1"]) | set(ids["out_of_top3"]))
        autopsy([sid for sid in want if sid in docs], docs, gt)
    (run_dir / "hypo_fine_eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
