"""先出榜后补缺口精排（gap_fine）产物离线评价（delta_rca/eval；读 GT；只在评价侧；零 LLM、不含任何打分器）。

对一次 gap_fine 运行（run_stage3.py --mode gap_fine 的产物目录），把结果拆成三段，分别回答一个问题：
  A. 只凭表的初榜 vs 同名单的纯精排存档（--baseline）：同一张表、同一批行文、同一份原则，只多了「榜后写缺口」一段，
     榜本身有没有被扰动；
  B. 终榜 vs 初榜：补查（取数 + 对位 + 纠偏）净带来多少——守住 / 挽回 / 误杀、进出前三、换位的案数；
  C. 终榜 vs 纯精排存档：两头合计。
每一段都给出：
  - 精排口径（复用 fine_eval.score_fine）：AC@1 / AC@3 / AC@5 / MRR@5、条件分母、相对初步顺位的配对；
  - 按已读案台账切开（eval/inspected_cases.py）：读过的 / 没读过的各多少案、各对多少、配对多对 / 丢掉多少；
    通用性只看没读过的一栏；
  - 按真因事实类型拆、按故障族拆（data/ground-truth 的目录名）。
另有不读 GT 的过程账本（工具声明、缺口数、补查条数与状态、丢弃留痕、第 2 步状态、对位里 settled 的分布、
「事实全取不到却说定下来了」的缺口数、补查后换位的案数），以及读了 GT 的工具账本（用到各工具的案里真因的位次变化、
补查点没点到真因）。--autopsy 对补查后换位的案逐个摆事实（缺口原文、取回的事实、核对、两份榜），不替人下结论。

用法：
  .venv/bin/python delta_rca/eval/gap_fine_eval.py --run delta_rca/outputs/<gap_fine 目录> \\
      --baseline delta_rca/outputs/<纯精排目录> [--autopsy]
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
from delta_rca.eval.inspected_cases import (                                         # noqa: E402
    LAST_UPDATED, by_split, count_inspected, pair_by_split, split_line,
)
from delta_rca.archive.gap_fine import GAP_FINE_MODE                           # noqa: E402

GT_DIR = ROOT / "data/ground-truth"


def initial_recs(recs: list[dict]) -> list[dict]:
    """把每条记录的榜换成只凭表的初榜（其余不动），好让精排口径直接量初榜。"""
    return [{**r, "ranking": r.get("initial_ranking") or []} for r in recs]


def fault_families() -> dict[str, str]:
    """案号 → 故障族（取自 data/ground-truth 的目录名 <案号>__<故障族>）。"""
    out: dict[str, str] = {}
    if GT_DIR.is_dir():
        for p in GT_DIR.iterdir():
            if p.is_dir() and "__" in p.name:
                sid, fam = p.name.split("__", 1)
                out[sid] = fam
    return out


def decompose(recs: list[dict], gt: dict[str, str], k: int = 5) -> dict:
    """终榜 vs 初榜（只比真因进了名单、两份榜都有的案）：守住第 1 / 挽回 / 误杀 / 都没排第 1，进 / 出前三；
    另数补查过的案里终榜与初榜不同的案数（不看真因）。只数、不判。
    「进了名单」按整份名单算，两份榜的位次也按整份榜取（只排序、不淘汰的名单可以长于 k；旧存档的名单不超过 k 人，口径不变）。"""
    out: Counter = Counter({key: 0 for key in (
        "n", "initial_top1", "final_top1", "kept_top1", "rescued", "killed", "neither_top1", "into_top3", "out_of_top3",
        "supplemented", "supplemented_changed", "unsupplemented_changed")})
    ids: dict[str, list[str]] = {"rescued": [], "killed": [], "into_top3": [], "out_of_top3": [], "changed": []}
    for r in recs:
        sid = r["session_id"]
        init_all, final_all = list(r.get("initial_ranking") or []), list(r.get("ranking") or [])
        init, final = init_all[:k], final_all[:k]
        if r.get("status") != "OK" or not init or not final:
            continue
        changed = init != final
        out["supplemented"] += int(bool(r.get("supplemented")))
        out["supplemented_changed"] += int(bool(r.get("supplemented")) and changed)
        out["unsupplemented_changed"] += int(not r.get("supplemented") and changed)
        if changed:
            ids["changed"].append(sid)
        g = gt[sid]
        if g not in (r.get("shortlist") or []) or g not in init_all or g not in final_all:
            continue
        out["n"] += 1
        out["initial_top1"] += int(init[0] == g)
        out["final_top1"] += int(final[0] == g)
        p0, p1 = init_all.index(g) + 1, final_all.index(g) + 1
        key = "kept_top1" if p0 == 1 and p1 == 1 else "rescued" if p1 == 1 else "killed" if p0 == 1 else "neither_top1"
        out[key] += 1
        if key in ids:
            ids[key].append(sid)
        if p0 > 3 and p1 <= 3:
            out["into_top3"] += 1
            ids["into_top3"].append(sid)
        elif p0 <= 3 and p1 > 3:
            out["out_of_top3"] += 1
            ids["out_of_top3"].append(sid)
    out["net_top1"] = out["rescued"] - out["killed"]
    return {**dict(out), "net_top1": out["rescued"] - out["killed"], "ids": ids}


def process_ledger(docs: list[dict]) -> dict:
    """不读 GT 的过程账本：缺口、补查、取数状态、丢弃、第 2 步、对位。"""
    out: Counter = Counter()
    gaps_per_case: Counter = Counter()
    tools: Counter = Counter()
    fact_status: Counter = Counter()
    fact_content: Counter = Counter()
    rejected: Counter = Counter()
    step2: Counter = Counter()
    settled: Counter = Counter()
    pair_has_top1 = 0
    settled_without_facts: list[str] = []
    for d in docs:
        if d.get("status") != "OK":
            continue
        out["ok"] += 1
        gaps, reqs, facts, checks = d.get("gaps") or [], d.get("requests") or [], d.get("facts") or [], d.get("checks") or []
        gaps_per_case[len(gaps)] += 1
        out["with_gap"] += int(bool(gaps))
        out["with_request"] += int(bool(reqs))
        out["gap_with_own_top1"] += int(any((d.get("initial_ranking") or [None])[0] in g["between"] for g in gaps))
        step2[d.get("step2_status") or "?"] += 1
        for r in d.get("rejected_requests") or []:
            rejected[f"{r.get('kind')}:{r.get('reason')}"] += 1
        by_gap: dict[int, list[dict]] = defaultdict(list)
        for r, f in zip(reqs, facts):
            tools[r["tool"]] += 1
            fact_status[f["status"]] += 1
            by_gap[r["gap"]].append(f)
            meta = f.get("meta") or {}
            if f["status"] != "ok":
                fact_content["unavailable"] += 1
            elif "changed_templates" in meta:
                fact_content["logs_with_changed_templates" if meta["changed_templates"] else "logs_nothing_changed"] += 1
            elif "spans" in meta:
                fact_content["edge_no_spans" if not sum(meta["spans"]) else "edge_with_spans"] += 1
            elif "moved" in meta:
                fact_content["inside_moved" if meta["moved"] else "inside_nothing_moved"] += 1
        for c in checks:
            settled[c.get("settled") or "?"] += 1
            if c.get("settled") == "yes" and all(f["status"] != "ok" for f in by_gap.get(c["gap"], [])):
                settled_without_facts.append(d["session_id"])
    return {"n_ok": out["ok"], "with_gap": out["with_gap"], "with_request": out["with_request"],
            "gap_with_own_top1": out["gap_with_own_top1"], "gaps_per_case": dict(sorted(gaps_per_case.items())),
            "tools": dict(tools), "fact_status": dict(fact_status), "fact_content": dict(fact_content),
            "rejected": dict(rejected), "step2_status": dict(step2), "settled": dict(settled),
            "settled_without_facts": sorted(set(settled_without_facts)), "n_settled_without_facts": len(settled_without_facts)}


def tool_outcomes(docs: list[dict], gt: dict[str, str], k: int = 5) -> dict:
    """读了 GT 的工具账本（只数、不判）：用到各工具的案里真因的位次（初榜 → 终榜）、换位的案数；
    补查点没点到真因；被查的候选里真因排第 1 / 其余排第 1 的终榜对错。"""
    per_tool: dict[str, Counter] = defaultdict(Counter)
    req_target: Counter = Counter({key: 0 for key in (
        "requested_tc", "did_not_request_tc", "tc_requested_initial_top1", "tc_requested_final_top1",
        "tc_not_requested_initial_top1", "tc_not_requested_final_top1")})
    for d in docs:
        if d.get("status") != "OK" or not d.get("supplemented"):
            continue
        sid = d["session_id"]
        g = gt.get(sid)
        init_all, final_all = list(d.get("initial_ranking") or []), list(d.get("ranking") or [])
        init, final = init_all[:k], final_all[:k]
        in_short = g in (d.get("shortlist") or []) and g in init_all and g in final_all
        used = sorted({f["tool"] for f in d.get("facts") or []})
        for tool in used:
            c = per_tool[tool]
            for key in ("cases", "order_changed", "n", "initial_top1", "final_top1"):
                c[key] += 0
            c["cases"] += 1
            c["order_changed"] += int(init != final)
            if in_short:
                c["n"] += 1
                c["initial_top1"] += int(init[0] == g)
                c["final_top1"] += int(final[0] == g)
        hit = any(g in [a for a in f["args"].values()] for f in d.get("facts") or []) if g else False
        req_target["requested_tc"] += int(hit)
        req_target["did_not_request_tc"] += int(not hit)
        if in_short:
            key = "tc_requested" if hit else "tc_not_requested"
            req_target[f"{key}_initial_top1"] += int(init[0] == g)
            req_target[f"{key}_final_top1"] += int(final[0] == g)
    return {"per_tool": {t: dict(c) for t, c in per_tool.items()}, "requests": dict(req_target)}


def by_family(recs: list[dict], gt: dict[str, str], k: int = 5) -> dict:
    """按故障族拆（只计真因进了名单的案）：案数、初榜 / 终榜排第 1。"""
    fam = fault_families()
    out: dict[str, Counter] = defaultdict(Counter)
    for r in recs:
        g = gt[r["session_id"]]
        if g not in (r.get("shortlist") or []) or r.get("status") != "OK":
            continue
        c = out[fam.get(r["session_id"], "（无族名）")]
        c["n"] += 1
        c["initial@1"] += int((r.get("initial_ranking") or [])[:1] == [g])
        c["final@1"] += int((r.get("ranking") or [])[:1] == [g])
    return {name: dict(sorted(c.items())) for name, c in sorted(out.items(), key=lambda kv: -kv[1]["n"])}


def _side(s: dict[str, int]) -> str:
    return f"{s['ac@1']}/{s['n_in_shortlist']}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="gap_fine 运行目录（run_stage3.py --mode gap_fine 的产物）")
    ap.add_argument("--baseline", default="", help="读同一粗选名单的纯精排目录（如 stage3_m3_gen_v4v_fine）")
    ap.add_argument("--autopsy", action="store_true", help="对补查后换位的案逐个摆事实")
    a = ap.parse_args(argv)

    run_dir = ROOT / a.run
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("mode") != GAP_FINE_MODE:
        raise ValueError(f"{a.run} 不是先出榜后补缺口精排产物（mode={cfg.get('mode')!r}）")
    k = int(cfg.get("k") or 5)
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    docs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in run_dir.glob("session-*.json")}
    base = {}
    if a.baseline:
        base = {r["session_id"]: r for r in _jsonl(ROOT / a.baseline / "run_records.jsonl") if r["session_id"] in gt}
    report: dict = {"run": a.run, "baseline": a.baseline, "ledger_updated": LAST_UPDATED}

    def block(title: str, rs: list[dict]) -> dict:
        s = score_fine(rs, gt, k=k)
        sides = by_split(rs, gt, k=k)
        print(f"----- {title}（n={s['n']}；状态 {s['status']}）-----")
        print(f"AC@1 = {s['ac@1']}（{_pct(s['ac@1'] / s['n'])}） | AC@3 = {s['ac@3']}（{_pct(s['ac@3'] / s['n'])}） | "
              f"AC@5 = {s['ac@5']} | MRR@5 = {s['mrr@5']:.3f} | token in={s['tokens']['in'] / 1e6:.3f}M out={s['tokens']['out'] / 1e6:.3f}M")
        print(f"相对粗选初步顺位：守住第 1 {s['paired']['kept_top1']}，挽回 {s['paired']['to_top1']}，误杀 {s['paired']['off_top1']}"
              f"（净 {s['paired']['net_top1']:+d}），进前三 {s['paired']['into_top3']}，出前三 {s['paired']['out_of_top3']}")
        print(f"台账分栏：{split_line(sides)}")
        return {"metrics": s, "by_inspected": sides}

    print(f"===== 先出榜后补缺口精排评价：{a.run} =====")
    report["final"] = block("C 终榜（补查后）", recs)
    report["initial"] = block("A 只凭表的初榜（第 1 步，未取数）", initial_recs(recs))

    dec = decompose(recs, gt, k=k)
    report["decompose"] = dec
    print("----- B 终榜 vs 初榜（补查的净效应；只比真因进了名单、两份榜都有的案）-----")
    print(f"{dec['n']} 案：初榜第 1 {dec['initial_top1']} → 终榜第 1 {dec['final_top1']}；守住 {dec['kept_top1']}，挽回 {dec['rescued']}，"
          f"误杀 {dec['killed']}（净 {dec['net_top1']:+d}），都没排第 1 {dec['neither_top1']}；进前三 {dec['into_top3']}，出前三 {dec['out_of_top3']}")
    print(f"补查过的 {dec['supplemented']} 案里终榜与初榜不同 {dec['supplemented_changed']} 案；没补查的案里不同 {dec['unsupplemented_changed']} 案")
    print(f"挽回 {dec['ids']['rescued']}；误杀 {dec['ids']['killed']}；出前三 {dec['ids']['out_of_top3']}")
    for name, ids in (("挽回", dec["ids"]["rescued"]), ("误杀", dec["ids"]["killed"])):
        n_insp, tot = count_inspected(ids)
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
        for label, rs in (("A 初榜", initial_recs(recs)), ("C 终榜", recs)):
            cmp_ = compare_baseline(rs, base, gt, k=k)
            paired = pair_by_split(rs, base, gt, k=k)
            report[f"vs_baseline_{label[0].lower()}"] = {**cmp_, "by_split": paired}
            print(f"----- {label} vs 纯精排存档 {a.baseline}（只比真因进了名单的 {cmp_['n']} 案）-----")
            print(f"  本次 AC@1 {cmp_['fine_ac@1']} / AC@3 {cmp_['fine_ac@3']}，纯精排 AC@1 {cmp_['base_ac@1']} / AC@3 {cmp_['base_ac@3']}；"
                  f"多对 {len(cmp_['fine_only_top1'])}，丢掉 {len(cmp_['base_only_top1'])}，净 {len(cmp_['fine_only_top1']) - len(cmp_['base_only_top1']):+d}")
            print("  台账分栏：" + "；".join(
                f"{('读过' if n == 'inspected' else '没读过')} {c['n']} 案：本次 {c['ac@1']} / 纯精排 {c['base_ac@1']}"
                f"（多对 {c['gained']}，丢掉 {c['lost']}）" for n, c in paired.items()))
            print(f"  多对 {cmp_['fine_only_top1']}；丢掉 {cmp_['base_only_top1']}")

    led = process_ledger([docs[r["session_id"]] for r in recs if r["session_id"] in docs])
    report["process_ledger"] = led
    print("----- 过程账本（不读 GT）-----")
    print(f"OK {led['n_ok']} 案：写缺口 {led['with_gap']}，发起补查 {led['with_request']}（缺口含自己初榜第 1 名的 {led['gap_with_own_top1']} 案）；"
          f"每案缺口数 {led['gaps_per_case']}")
    print(f"补查按工具 {led['tools']}；取数状态 {led['fact_status']}；内容 {led['fact_content']}")
    print(f"丢弃留痕 {led['rejected']}；第 2 步状态 {led['step2_status']}")
    print(f"对位 settled {led['settled']}；事实全取不到却写 settled=yes 的缺口 {led['n_settled_without_facts']} 案 {led['settled_without_facts']}")
    to = tool_outcomes([docs[r["session_id"]] for r in recs if r["session_id"] in docs], gt, k=k)
    report["tool_outcomes"] = to
    print("----- 工具账本（读 GT，只数）-----")
    for tool, c in to["per_tool"].items():
        print(f"  用到 {tool} 的 {c['cases']} 案（换位 {c['order_changed']}）：真因在名单的 {c['n']} 案，初榜第 1 {c['initial_top1']} → 终榜第 1 {c['final_top1']}")
    rq = to["requests"]
    print(f"  补查点到了真因 {rq.get('requested_tc', 0)} 案（初榜第 1 {rq.get('tc_requested_initial_top1', 0)} → 终榜第 1 "
          f"{rq.get('tc_requested_final_top1', 0)}）；没点到 {rq.get('did_not_request_tc', 0)} 案（"
          f"{rq.get('tc_not_requested_initial_top1', 0)} → {rq.get('tc_not_requested_final_top1', 0)}）")

    if a.autopsy:
        print("\n----- 补查后换位的案（只摆事实）-----")
        autopsy(dec["ids"]["changed"], docs, gt, k=k)
    (run_dir / "gap_fine_eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def autopsy(session_ids: list[str], docs: dict[str, dict], gt: dict[str, str], k: int = 5) -> None:
    """对补查后换位的案逐个摆事实：真因位次（初榜 → 终榜）、缺口原文、每条补查取回的事实（截断）、核对、改动说明。"""
    for sid in session_ids:
        d = docs.get(sid)
        if d is None:
            continue
        g = gt[sid]
        init, final = (d.get("initial_ranking") or [])[:k], (d.get("ranking") or [])[:k]
        p0, p1 = _pos(init, g), _pos(final, g)
        print(f"  {sid}：真因 {g}｜初榜第 {p0} → 终榜第 {p1}｜初榜 {init} → 终榜 {final}")
        for i, gp in enumerate(d.get("gaps") or []):
            print(f"      缺口 {i}（{' '.join(gp['between'])}）：未定 {gp.get('undecided') or '（未写）'}｜能定下来的事实 {gp.get('settling') or '（未写）'}")
        for f in d.get("facts") or []:
            head = f["args"]
            print(f"      取回 [{f['tool']} {head}]（{f['status']}）：{' / '.join((f.get('text') or '').splitlines())[:600]}")
        for c in d.get("checks") or []:
            print(f"      核对 缺口 {c['gap']}：settled={c['settled']}｜{c.get('reading') or '（未写）'}")
        print(f"      终榜改动说明：{d.get('final_changes') or '（未写）'}")


if __name__ == "__main__":
    main()
