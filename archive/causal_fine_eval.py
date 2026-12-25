"""因果对位精排（causal_fine）产物离线评价（delta_rca/eval；读 GT；只在评价侧；零 LLM、不含任何打分器）。

对一次因果对位精排运行（run_stage3.py --mode causal_fine 的产物目录），把结果拆成三段，各回答一个问题：
  A. 只凭表的初榜（第 1 步，未取数）对同名单的纯精排存档（--baseline）：同一张表、同一份名单、同一段顺位文字，
     只多了「三组因果对照 + 局部换位 + 榜后定位 + 写缺口」——榜本身有没有被带好或带坏；
  B. 终榜对初榜：补查（取数 + 对位 + 实锤才换位）净带来多少；
  C. 终榜对纯精排存档：两头合计。
每一段都给精排口径（复用 fine_eval.score_fine）、按已读案台账切开（通用性只看没读过的一栏）、按真因事实类型与故障族拆。
另有几本账：
  克制账本（不读 GT）    相对初步顺位换了多少位置、相对只凭表的榜换了多少位置、先后关系翻转了多少对、整份原样不动的案数；
  因果定位账本（读 GT）  关系分布；真因被标成什么 → 排第 1 / 前 3；终榜第 1 名的关系 × 对错；误杀 / 挽回案里两边的关系；
  未定之路（读 GT）      真因在只凭表的定位里被标 unsettled 的案：有没有写进缺口、补查点没点到它、第 2 步状态、位次怎么变；
  越界账本               第 2 步换了不该换的位置被代码拒收的案数与种类（不读 GT）；被拒那份榜若采纳会多对 / 少对几个
                         （反事实，读 GT）；
  过程账本（不读 GT）    复用 gap_fine_eval.process_ledger：缺口、补查、取数状态、核对 settled、事实全取不到却写定下来了。

用法：
  .venv/bin/python delta_rca/eval/causal_fine_eval.py --run delta_rca/outputs/<因果对位精排目录> \\
      --baseline delta_rca/outputs/<纯精排目录>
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

from delta_rca.archive.coarse_eval import BARO_RECORDS, _jsonl, _pct                    # noqa: E402
from delta_rca.archive.fine_eval import _pos, by_fact_kind, compare_baseline, score_fine  # noqa: E402
from delta_rca.archive.gap_fine_eval import by_family, decompose, initial_recs, process_ledger, tool_outcomes  # noqa: E402
from delta_rca.eval.inspected_cases import (                                          # noqa: E402
    LAST_UPDATED, by_split, count_inspected, inspected_as_of, pair_by_split, split_line,
)
from delta_rca.archive.causal_fine import CAUSAL_FINE_MODE, RELATIONS           # noqa: E402
from delta_rca.stage3_rerank.contract import S3_OVERREACH                             # noqa: E402

UNLABELLED = "(未写)"          # 候选在那一份榜的前 k 名里、但没有定位


def _flips(before: list[str], after: list[str]) -> int:
    """同一集合的两份榜之间，先后关系翻转了的候选对数（相邻两个人对换 = 翻转 1 对）。只数、不判。"""
    pos = {s: i for i, s in enumerate(after)}
    return sum(1 for i, a in enumerate(before) for b in before[i + 1:] if pos[a] > pos[b])


def restraint(recs: list[dict], *, before: str = "shortlist", after: str = "initial_ranking") -> dict:
    """克制账本（不读 GT；只计 status=OK、两份榜是同一集合的案）：
    整份原样不动、第 1 名换人、换了人的位置数分布、先后关系翻转的候选对数分布、恰好是「相邻两个人对换」的案数。"""
    out: Counter = Counter()
    positions: Counter = Counter()
    flips: Counter = Counter()
    for r in recs:
        b, a = list(r.get(before) or []), list(r.get(after) or [])
        if r.get("status") != "OK" or not b or sorted(b) != sorted(a):
            continue
        out["n"] += 1
        out["unchanged"] += int(b == a)
        out["top1_changed"] += int(b[0] != a[0])
        p, f = sum(1 for x, y in zip(b, a) if x != y), _flips(b, a)
        out["positions_total"] += p
        out["flips_total"] += f
        out["adjacent_swap"] += int(p == 2 and f == 1)
        positions[str(p)] += 1
        flips[str(f)] += 1
    keys = ("n", "unchanged", "top1_changed", "positions_total", "flips_total", "adjacent_swap")
    return {**{k: out[k] for k in keys},
            "positions_per_case": dict(sorted(positions.items(), key=lambda kv: int(kv[0]))),
            "flips_per_case": dict(sorted(flips.items(), key=lambda kv: int(kv[0])))}


def _rel_tables() -> dict[str, dict]:
    """按契约词表建两张空表（键齐全）：榜第 1 名的关系 × 对错；真因的关系 → 排第 1 / 前 3。"""
    return {"top1": {rel: {"n": 0, "correct": 0} for rel in (*RELATIONS, UNLABELLED)},
            "tc": {rel: {"n": 0, "top1": 0, "top3": 0} for rel in (*RELATIONS, UNLABELLED)}}


def relation_stats(recs: list[dict], gt: dict[str, str], *, k: int = 5, key: str = "causal", rank_key: str = "ranking") -> dict:
    """因果定位账本（读 GT，只在评价侧；只数、不判）。key / rank_key 取两份中的一份：
    只凭表的（initial_causal / initial_ranking）或终榜的（causal / ranking）。误杀 / 挽回都相对初步顺位（shortlist）。"""
    seen = inspected_as_of(LAST_UPDATED)
    tables = {"all": _rel_tables(), "inspected": _rel_tables(), "never_inspected": _rel_tables()}
    out: Counter = Counter()
    assigned: Counter = Counter()
    mis_tc: Counter = Counter()
    mis_win: Counter = Counter()
    res_tc: Counter = Counter()
    res_dis: Counter = Counter()
    for r in recs:
        if r.get("status") != "OK":
            continue
        rk = list(r.get(rank_key) or [])
        if not rk:
            continue
        rel = {c["service"]: c["relation"] for c in r.get(key) or ()}
        out["n_ok"] += 1
        out["notes"] += len(rel)
        out["expected"] += int(r.get("causal_expected") or 0)
        out["dropped"] += int(r.get("n_dropped") or 0)
        out["cases_with_unsettled"] += int("unsettled" in rel.values())
        assigned.update(rel.values())
        side = "inspected" if r["session_id"] in seen else "never_inspected"
        g = gt[r["session_id"]]
        p = _pos(rk, g)
        for t in (tables["all"], tables[side]):
            c = t["top1"][rel.get(rk[0], UNLABELLED)]
            c["n"] += 1
            c["correct"] += int(rk[0] == g)
        if g in rel:
            for t in (tables["all"], tables[side]):
                c = t["tc"][rel[g]]
                c["n"] += 1
                c["top1"] += int(p == 1)
                c["top3"] += int(1 <= p <= 3)
        elif p:
            out["tc_in_top_unlabelled"] += 1
        sl = list(r.get("shortlist") or [])
        if sl and g in sl and p:                              # 进了名单 = 在整份名单里（名单可以长于 k）
            if sl[0] == g and p != 1:
                out["killed"] += 1
                mis_tc[rel.get(g, UNLABELLED)] += 1
                mis_win[rel.get(rk[0], UNLABELLED)] += 1
            elif sl[0] != g and p == 1:
                out["rescued"] += 1
                res_tc[rel.get(g, UNLABELLED)] += 1
                res_dis[rel.get(sl[0], UNLABELLED)] += 1
    return {"n_ok": out["n_ok"], "notes": out["notes"], "expected": out["expected"], "dropped": out["dropped"],
            "assigned": dict(assigned), "cases_with_unsettled": out["cases_with_unsettled"],
            "tc_in_top_unlabelled": out["tc_in_top_unlabelled"],
            "top1": tables["all"]["top1"], "tc": tables["all"]["tc"],
            "by_split": {s: tables[s] for s in ("inspected", "never_inspected")},
            "killed": {"n": out["killed"], "tc_relation": dict(mis_tc), "winner_relation": dict(mis_win)},
            "rescued": {"n": out["rescued"], "tc_relation": dict(res_tc), "displaced_relation": dict(res_dis)}}


def unsettled_path(recs: list[dict], gt: dict[str, str]) -> dict:
    """未定之路（读 GT，只数）：真因在只凭表的定位里被标 unsettled 的案——有没有把它写进缺口、补查有没有点到它、
    第 2 步的状态、它的位次从只凭表的榜到终榜怎么变。「看不清就去补查、实锤才调名次」这条路走没走通，看这本账。"""
    out: Counter = Counter()
    ids: dict[str, list[str]] = defaultdict(list)
    for r in recs:
        if r.get("status") != "OK":
            continue
        g = gt[r["session_id"]]
        rel = {c["service"]: c["relation"] for c in r.get("initial_causal") or ()}
        if rel.get(g) != "unsettled":
            continue
        out["n"] += 1
        in_gap = any(g in gp["between"] for gp in r.get("gaps") or ())
        requested = bool(r.get("supplemented")) and any(g in (f.get("args") or {}).values() for f in r.get("facts") or ())
        out["in_gap"] += int(in_gap)
        out["not_in_gap"] += int(not in_gap)
        out["requested"] += int(requested)
        out["in_gap_not_requested"] += int(in_gap and not requested)
        out[f"step2:{r.get('step2_status') or '?'}"] += 1
        p0, p1 = _pos(list(r.get("initial_ranking") or []), g), _pos(list(r.get("ranking") or []), g)
        if p0 and p1:
            out["up"] += int(p1 < p0)
            out["down"] += int(p1 > p0)
            out["same"] += int(p1 == p0)
            out["into_top1"] += int(p0 > 1 and p1 == 1)
            out["off_top1"] += int(p0 == 1 and p1 > 1)
            if p1 < p0:
                ids["up"].append(r["session_id"])
            elif p1 > p0:
                ids["down"].append(r["session_id"])
    return {**dict(out), "ids": dict(ids)}


def overreach_ledger(docs: list[dict], gt: dict[str, str]) -> dict:
    """越界账本：第 2 步换了不该换的位置、被代码拒收的案——数案数与种类（不读 GT），以及被拒那份榜若采纳会多对 / 少对
    几个（反事实，读 GT）。种类：换了没有实锤的缺口那一对（核对没定下来、或没取到事实）、动了缺口以外的人。只数、不判。"""
    out: Counter = Counter()
    for d in docs:
        if d.get("step2_status") != S3_OVERREACH:
            continue
        out["n"] += 1
        rej = d.get("step2_rejected") or {}
        init, rejected = list(d.get("initial_ranking") or []), list(rej.get("ranking") or [])
        gaps = d.get("gaps") or []
        settled = {c["gap"]: c.get("settled") for c in rej.get("checks") or ()}
        fetched = {f.get("gap") for f in d.get("facts") or () if f.get("status") == "ok"}
        hard = {i for i in range(len(gaps)) if settled.get(i) == "yes" and i in fetched}
        index_of = {frozenset(gp["between"]): i for i, gp in enumerate(gaps)}
        pos = {s: i for i, s in enumerate(rejected)}
        non_hard = outside = False
        for i, a in enumerate(init):
            for b in init[i + 1:]:
                if pos[a] > pos[b]:
                    gi = index_of.get(frozenset((a, b)))
                    if gi is None:
                        outside = True
                    elif gi not in hard:
                        non_hard = True
        out["swapped_a_gap_without_hard_evidence"] += int(non_hard)
        out["touched_candidates_outside_gaps"] += int(outside)
        g = gt[d["session_id"]]
        adopted_top1, rejected_top1 = init[:1] == [g], rejected[:1] == [g]
        out["adopted_top1"] += int(adopted_top1)
        out["rejected_top1"] += int(rejected_top1)
        out["gained_if_adopted"] += int(rejected_top1 and not adopted_top1)
        out["lost_if_adopted"] += int(adopted_top1 and not rejected_top1)
    return dict(out)


def _rels(table: dict, what: str) -> str:
    return "；".join(f"{rel} {c['n']}（{what} {c[what]}）" for rel, c in table.items() if c["n"])


def _restraint_line(label: str, c: dict) -> str:
    return (f"{label} {c['n']} 案：整份原样不动 {c['unchanged']}、第 1 名换人 {c['top1_changed']}、"
            f"恰好相邻两人对换 {c['adjacent_swap']}；每案换人的位置数 {c['positions_per_case']}（共 {c['positions_total']}）、"
            f"先后关系翻转的对数 {c['flips_per_case']}（共 {c['flips_total']}）")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="因果对位精排运行目录（run_stage3.py --mode causal_fine 的产物）")
    ap.add_argument("--baseline", default="", help="读同一份初排名单的纯精排目录（如 stage3_m3_gen_v5_fine）")
    a = ap.parse_args(argv)

    run_dir = ROOT / a.run
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("mode") != CAUSAL_FINE_MODE:
        raise ValueError(f"{a.run} 不是因果对位精排产物（mode={cfg.get('mode')!r}）")
    k = int(cfg.get("k") or 5)
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    docs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in run_dir.glob("session-*.json")}
    base_recs = []
    if a.baseline:
        base_recs = [r for r in _jsonl(ROOT / a.baseline / "run_records.jsonl") if r["session_id"] in gt]
    base = {r["session_id"]: r for r in base_recs}
    report: dict = {"run": a.run, "baseline": a.baseline, "k": k, "ledger_updated": LAST_UPDATED}

    def block(title: str, rs: list[dict]) -> dict:
        s = score_fine(rs, gt, k=k)
        sides = by_split(rs, gt, k=k)
        print(f"----- {title}（n={s['n']}；状态 {s['status']}）-----")
        print(f"AC@1 = {s['ac@1']}（{_pct(s['ac@1'] / s['n'])}） | AC@3 = {s['ac@3']}（{_pct(s['ac@3'] / s['n'])}） | "
              f"AC@5 = {s['ac@5']} | MRR@5 = {s['mrr@5']:.3f} | token in={s['tokens']['in'] / 1e6:.3f}M out={s['tokens']['out'] / 1e6:.3f}M")
        print(f"相对初步顺位：守住第 1 {s['paired']['kept_top1']}，挽回 {s['paired']['to_top1']}，误杀 {s['paired']['off_top1']}"
              f"（净 {s['paired']['net_top1']:+d}），进前三 {s['paired']['into_top3']}，出前三 {s['paired']['out_of_top3']}")
        print(f"台账分栏：{split_line(sides)}")
        return {"metrics": s, "by_inspected": sides}

    print(f"===== 因果对位精排评价：{a.run} =====")
    report["initial"] = block("A 只凭表的初榜（第 1 步，未取数）", initial_recs(recs))
    report["final"] = block("C 终榜（补查、对位之后）", recs)

    dec = decompose(recs, gt, k=k)
    report["decompose"] = dec
    print("----- B 终榜 vs 初榜（补查的净效应；只比真因进了名单、两份榜都有的案）-----")
    print(f"{dec['n']} 案：初榜第 1 {dec['initial_top1']} → 终榜第 1 {dec['final_top1']}；守住 {dec['kept_top1']}，挽回 {dec['rescued']}，"
          f"误杀 {dec['killed']}（净 {dec['net_top1']:+d}），都没排第 1 {dec['neither_top1']}；进前三 {dec['into_top3']}，出前三 {dec['out_of_top3']}")
    print(f"补查过的 {dec['supplemented']} 案里终榜与初榜不同 {dec['supplemented_changed']} 案；没补查的案里不同 {dec['unsupplemented_changed']} 案")
    for name, key in (("挽回", "rescued"), ("误杀", "killed"), ("出前三", "out_of_top3")):
        n_insp, tot = count_inspected(dec["ids"][key])
        print(f"  {name}的案里读过的 {n_insp}/{tot}")

    print("按真因事实类型（只计进了名单的案）：初榜第 1 → 终榜第 1（终榜前 3）")
    kinds_i = by_fact_kind(initial_recs(recs), gt, ROOT / cfg["stage2_dir"], k=k)
    kinds_f = by_fact_kind(recs, gt, ROOT / cfg["stage2_dir"], k=k)
    report["by_fact_kind"] = {"initial": kinds_i, "final": kinds_f}
    for kind, c in sorted(kinds_f.items(), key=lambda kv: -kv[1]["n"]):
        ci = kinds_i.get(kind, {})
        print(f"  {kind}：{c['n']} 案｜初榜第 1 {ci.get('fine@1', 0)} → 终榜第 1 {c['fine@1']}，终榜前 3 {c['fine@3']}")
    fam = by_family(recs, gt, k=k)
    report["by_family"] = fam
    print("按故障族（只计进了名单的案；初榜第 1 / 案数 → 终榜第 1 / 案数）：")
    print("  " + "；".join(f"{name} {c['initial@1']}/{c['n']}→{c['final@1']}" for name, c in fam.items()))

    if base:
        same_sl = sum(1 for r in recs if r["session_id"] in base and (r.get("shortlist") or []) == (base[r["session_id"]].get("shortlist") or []))
        for label, rs in (("A 初榜", initial_recs(recs)), ("C 终榜", recs)):
            cmp_ = compare_baseline(rs, base, gt, k=k)
            paired = pair_by_split(rs, base, gt, k=k)
            report[f"vs_baseline_{label[0].lower()}"] = {**cmp_, "by_split": paired}
            print(f"----- {label} vs 纯精排存档 {a.baseline}（只比真因进了名单的 {cmp_['n']} 案；两份名单相同 {same_sl}/{len(recs)} 案）-----")
            print(f"  本次 AC@1 {cmp_['fine_ac@1']} / AC@3 {cmp_['fine_ac@3']}，纯精排 AC@1 {cmp_['base_ac@1']} / AC@3 {cmp_['base_ac@3']}；"
                  f"多对 {len(cmp_['fine_only_top1'])}，丢掉 {len(cmp_['base_only_top1'])}，"
                  f"净 {len(cmp_['fine_only_top1']) - len(cmp_['base_only_top1']):+d}")
            print("  台账分栏：" + "；".join(
                f"{('读过' if n == 'inspected' else '没读过')} {c['n']} 案：本次 {c['ac@1']} / 纯精排 {c['base_ac@1']}"
                f"（多对 {c['gained']}，丢掉 {c['lost']}）" for n, c in paired.items()))
            print(f"  多对 {cmp_['fine_only_top1']}；丢掉 {cmp_['base_only_top1']}")

    print("----- 克制账本（不读 GT）-----")
    rep = {"initial_vs_preliminary": restraint(recs, before="shortlist", after="initial_ranking"),
           "final_vs_initial": restraint(recs, before="initial_ranking", after="ranking")}
    print(_restraint_line("只凭表的榜 对 初步顺位：", rep["initial_vs_preliminary"]))
    print(_restraint_line("终榜 对 只凭表的榜：", rep["final_vs_initial"]))
    if base_recs:
        rep["baseline_final_vs_preliminary"] = restraint(base_recs, before="shortlist", after="ranking")
        print(_restraint_line(f"纯精排 {a.baseline} 终榜 对 初步顺位：", rep["baseline_final_vs_preliminary"]))
    report["restraint"] = rep

    for label, name, kw in (("只凭表", "initial", {"key": "initial_causal", "rank_key": "initial_ranking"}),
                            ("终榜", "final", {"key": "causal", "rank_key": "ranking"})):
        rs = relation_stats(recs, gt, k=k, **kw)
        report[f"relations_{name}"] = rs
        print(f"----- 因果定位账本（{label}；读 GT，只数）-----")
        print(f"定位 {rs['notes']}/{rs['expected']} 条（丢弃 {rs['dropped']}）；按关系 {rs['assigned']}；带 unsettled 的案 {rs['cases_with_unsettled']}"
              f"；真因在前 k 名却没有定位 {rs['tc_in_top_unlabelled']} 案")
        print(f"  榜第 1 名的关系 → 案数（其中排对）：{_rels(rs['top1'], 'correct')}")
        print(f"  真因被标成 → 案数（排第 1 / 前 3）：{_rels(rs['tc'], 'top1')}")
        print(f"  误杀 {rs['killed']['n']} 案：真因关系 {rs['killed']['tc_relation']}，挤上去者关系 {rs['killed']['winner_relation']}")
        print(f"  挽回 {rs['rescued']['n']} 案：真因关系 {rs['rescued']['tc_relation']}，被挤下去者关系 {rs['rescued']['displaced_relation']}")
        for side, name in (("never_inspected", "没读过"), ("inspected", "读过")):
            t = rs["by_split"][side]
            print(f"  〔{name}〕榜第 1 名的关系：{_rels(t['top1'], 'correct')}；真因的关系：{_rels(t['tc'], 'top1')}")
        if label == "只凭表":
            print(f"  （真因关系 → 前 3 的数：{_rels(rs['tc'], 'top3')}）")

    up = unsettled_path(recs, gt)
    report["unsettled_path"] = up
    print("----- 未定之路（真因起初被标 unsettled 的案；读 GT，只数）-----")
    print(f"{up.get('n', 0)} 案：写进缺口 {up.get('in_gap', 0)}、没写进缺口 {up.get('not_in_gap', 0)}；补查点到真因 {up.get('requested', 0)}、"
          f"写进了缺口却没点到 {up.get('in_gap_not_requested', 0)}；第 2 步状态 "
          + "、".join(key.split(":", 1)[1] + f" {v}" for key, v in up.items() if key.startswith("step2:")))
    print(f"  位次：升 {up.get('up', 0)}、降 {up.get('down', 0)}、不动 {up.get('same', 0)}；升到第 1 {up.get('into_top1', 0)}、掉出第 1 {up.get('off_top1', 0)}")
    print(f"  升 {up['ids'].get('up', [])}；降 {up['ids'].get('down', [])}")

    ov = overreach_ledger([docs[r["session_id"]] for r in recs if r["session_id"] in docs], gt)
    report["overreach"] = ov
    print("----- 越界账本（第 2 步换了不该换的位置、被代码拒收）-----")
    print(f"{ov.get('n', 0)} 案：换了没有实锤的缺口那一对 {ov.get('swapped_a_gap_without_hard_evidence', 0)}、动了缺口以外的人 "
          f"{ov.get('touched_candidates_outside_gaps', 0)}；这些案按只凭表的榜计第 1 名对 {ov.get('adopted_top1', 0)}，"
          f"被拒那份榜若采纳对 {ov.get('rejected_top1', 0)}（会多对 {ov.get('gained_if_adopted', 0)}、少对 {ov.get('lost_if_adopted', 0)}）")

    doc_list = [docs[r["session_id"]] for r in recs if r["session_id"] in docs]
    led = process_ledger(doc_list)
    report["process_ledger"] = led
    print("----- 过程账本（不读 GT）-----")
    print(f"OK {led['n_ok']} 案：写缺口 {led['with_gap']}，发起补查 {led['with_request']}（缺口含自己初榜第 1 名的 {led['gap_with_own_top1']} 案）；"
          f"每案缺口数 {led['gaps_per_case']}")
    print(f"补查按工具 {led['tools']}；取数状态 {led['fact_status']}；内容 {led['fact_content']}")
    print(f"丢弃留痕 {led['rejected']}；第 2 步状态 {led['step2_status']}")
    print(f"对位 settled {led['settled']}；事实全取不到却写 settled=yes 的缺口 {led['n_settled_without_facts']} 案 {led['settled_without_facts']}")
    to = tool_outcomes(doc_list, gt, k=k)
    report["tool_outcomes"] = to
    print("----- 工具账本（读 GT，只数）-----")
    for tool, c in to["per_tool"].items():
        print(f"  用到 {tool} 的 {c['cases']} 案（换位 {c['order_changed']}）：真因在名单的 {c['n']} 案，初榜第 1 {c['initial_top1']} → 终榜第 1 {c['final_top1']}")
    rq = to["requests"]
    print(f"  补查点到了真因 {rq.get('requested_tc', 0)} 案（初榜第 1 {rq.get('tc_requested_initial_top1', 0)} → 终榜第 1 "
          f"{rq.get('tc_requested_final_top1', 0)}）；没点到 {rq.get('did_not_request_tc', 0)} 案（"
          f"{rq.get('tc_not_requested_initial_top1', 0)} → {rq.get('tc_not_requested_final_top1', 0)}）")

    (run_dir / "causal_fine_eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
