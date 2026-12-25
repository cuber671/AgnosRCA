"""「模型看菜单点名补查」离线评价（delta_rca/eval；读 GT；只在评价侧；零 LLM、不含打分器）。

对一次 menu_llm 运行（run_stage3.py --mode menu_llm 的产物目录）：
  - AC@1 / AC@3 / AC@5 / MRR@5（分母 = 全部案数），与同输入的一次过堂基线（--baseline）并排；
  - 逐案配对：两边都第 1 名对（守住）、只有菜单对（救回）、只有基线对（做错）、净增益；
  - 点单统计：有点单的案数、每案条数、触上限的案数、被丢弃的点单及原因、点中真因的案数；
    按「点中真因 / 点了但没点中 / 没点」三组分别报第 1 名命中数——补查看的是不是地方、看了有没有用；
  - 按真因事实类型拆（健康量表触 0 / 仅从零出现 / 仅连续变化；只计真因进了候选池的案）；
  - --detail：逐案列出真因在两边各排第几、点了谁（标出真因）、模型写的 open 一句。

用法：
  .venv/bin/python delta_rca/eval/menu_eval.py --run delta_rca/outputs/<菜单目录> \\
      [--baseline delta_rca/outputs/<同输入一次过堂目录>] [--detail]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.eval.common import _jsonl, _pct                                   # noqa: E402
from delta_rca.eval.common import _fact_kind                                        # noqa: E402
from delta_rca.eval.stage3_eval import BARO_RECORDS, GT_DIR, _score_subset             # noqa: E402
from delta_rca.policy import DEFAULT_GUARDRAILS                                        # noqa: E402

MENU_MODE = "menu_llm"
REQUIRED = ("session_id", "mode", "status", "ranking", "pool_services", "requests", "rejected_requests")


def _top1(r: dict, g: str) -> bool:
    return r.get("status") == "OK" and (r.get("ranking") or [])[:1] == [g]


def _pos(r: dict, g: str) -> int:
    rk = (r.get("ranking") or [])[:5]
    return rk.index(g) + 1 if r.get("status") == "OK" and g in rk else 0


def compare_runs(menu: list[dict], base: list[dict], gt: dict[str, str]) -> dict:
    """逐案配对（只在两边都有的案上）：守住 / 救回（只有菜单对）/ 做错（只有基线对）/ 都错 / 净增益。"""
    b = {r["session_id"]: r for r in base}
    out = {"n": 0, "kept": [], "gained": [], "lost": [], "neither": []}
    for r in menu:
        sid = r["session_id"]
        if sid not in b or sid not in gt:
            continue
        g = gt[sid]
        m_ok, b_ok = _top1(r, g), _top1(b[sid], g)
        out["n"] += 1
        out["kept" if m_ok and b_ok else "gained" if m_ok else "lost" if b_ok else "neither"].append(sid)
    out["net"] = len(out["gained"]) - len(out["lost"])
    return out


def request_stats(docs: list[dict], gt: dict[str, str], max_requests: int = DEFAULT_GUARDRAILS.max_requests) -> dict:
    """点单统计与三组命中：点了真因 / 点了但没点中真因 / 没点，各有多少案、其中第 1 名多少案。"""
    per_case: Counter = Counter()
    dropped: Counter = Counter()
    groups = {"hit_tc": [], "miss_tc": [], "none": []}
    for d in docs:
        g = gt[d["session_id"]]
        reqs = [r["service"] for r in d.get("requests") or []]
        per_case[len(reqs)] += 1
        dropped.update(x.get("reason", "?") for x in d.get("rejected_requests") or [])
        key = "none" if not reqs else "hit_tc" if g in reqs else "miss_tc"
        groups[key].append(d)
    return {
        "n": len(docs),
        "cases_with_requests": sum(n for k, n in per_case.items() if k),
        "per_case": dict(sorted(per_case.items())),
        "at_cap": per_case[max_requests],
        "dropped": dict(dropped),
        "groups": {k: {"n": len(v), "top1": sum(1 for d in v if _top1(d, gt[d["session_id"]]))} for k, v in groups.items()},
    }


def by_fact_kind(menu: list[dict], base: list[dict] | None, gt: dict[str, str], stage2_dir: Path) -> dict:
    """按真因事实类型拆（只计真因进了候选池的案）：案数、菜单第 1 / 前 3、基线第 1 / 前 3。"""
    b = {r["session_id"]: r for r in (base or [])}
    out: dict[str, Counter] = {}
    for r in menu:
        g = gt[r["session_id"]]
        if g not in (r.get("pool_services") or []):
            continue
        p = stage2_dir / f"{r['session_id']}.json"
        if not p.exists():
            continue
        by = {c["service"]: c for c in json.loads(p.read_text(encoding="utf-8"))["candidates"]}
        c = out.setdefault(_fact_kind(by.get(g)), Counter())
        c["n"] += 1
        mp, bp = _pos(r, g), (_pos(b[r["session_id"]], g) if r["session_id"] in b else 0)
        c["menu@1"] += int(mp == 1)
        c["menu@3"] += int(0 < mp <= 3)
        c["base@1"] += int(bp == 1)
        c["base@3"] += int(0 < bp <= 3)
    return {kind: dict(cnt) for kind, cnt in out.items()}


def _family(sid: str) -> str:
    for p in (ROOT / GT_DIR).iterdir():
        m = re.match(re.escape(sid) + r"__(.+)", p.name)
        if m:
            return m.group(1)
    return "?"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="菜单点名补查运行目录（run_stage3.py --mode menu_llm 的产物）")
    ap.add_argument("--baseline", default="", help="同输入的一次过堂运行目录（--mode llm），逐案配对")
    ap.add_argument("--detail", action="store_true", help="逐案列出两边位次、点了谁、open 一句")
    a = ap.parse_args(argv)

    run_dir = ROOT / a.run
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("mode") != MENU_MODE:
        raise ValueError(f"{a.run} 不是菜单点名补查产物（mode={cfg.get('mode')!r}）")
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run_dir.glob("session-*.json"))]
    for d in docs:
        miss = [k for k in REQUIRED if k not in d]
        if miss:
            raise ValueError(f"{d.get('session_id')} 缺字段 {miss}：不是菜单点名补查产物")
    base = [r for r in _jsonl(ROOT / a.baseline / "run_records.jsonl") if r["session_id"] in gt] if a.baseline else []
    base_by = {r["session_id"]: r for r in base}

    s_menu = _score_subset(recs, gt)
    s_base = _score_subset(base, gt) if base else None
    print(f"===== 菜单点名补查评价：{a.run}（n={s_menu['n']}；状态 {dict(Counter(r.get('status') for r in recs))}）=====")
    print(f"菜单点名：AC@1 {s_menu['ac@1']}（{_pct(s_menu['ac@1_rate'])}） | AC@3 {s_menu['ac@3']}（{_pct(s_menu['ac@3_rate'])}） | "
          f"AC@5 {s_menu['ac@5']} | MRR@5 {s_menu['mrr@5']:.3f}")
    calls = sum(int(r.get("llm_calls") or 0) for r in recs)
    in_tok = sum(int((r.get("usage") or {}).get("in") or 0) for r in recs)
    out_tok = sum(int((r.get("usage") or {}).get("out") or 0) for r in recs)
    print(f"LLM 调用 {calls} 次；token in={in_tok / 1e6:.3f}M out={out_tok / 1e6:.3f}M")
    report: dict = {"run": a.run, "menu": s_menu, "tokens": {"in": in_tok, "out": out_tok, "llm_calls": calls}}

    rs = request_stats(docs, gt)
    report["requests"] = rs
    print(f"\n点单：{rs['cases_with_requests']}/{rs['n']} 案点了补查；每案条数 {rs['per_case']}；"
          f"点到上限 {rs['at_cap']} 案；被丢弃 {rs['dropped'] or '无'}")
    g = rs["groups"]
    print("点单与第 1 名命中（案数｜其中第 1 名对）：")
    for key, name in (("hit_tc", "点了真因所在服务"), ("miss_tc", "点了别的、没点真因"), ("none", "一条没点")):
        v = g[key]
        print(f"  {name}：{v['n']}｜{v['top1']}" + (f"（{_pct(v['top1'] / v['n'])}）" if v["n"] else ""))

    if base:
        print(f"\n对照 {a.baseline}（同输入一次过堂）：AC@1 {s_base['ac@1']}（{_pct(s_base['ac@1_rate'])}） | "
              f"AC@3 {s_base['ac@3']}（{_pct(s_base['ac@3_rate'])}） | AC@5 {s_base['ac@5']} | MRR@5 {s_base['mrr@5']:.3f}")
        cmp_ = compare_runs(recs, base, gt)
        report["vs_baseline"] = {"run": a.baseline, "baseline": s_base, **cmp_}
        print(f"逐案配对：守住 {len(cmp_['kept'])}，救回 {len(cmp_['gained'])} {cmp_['gained']}；"
              f"做错 {len(cmp_['lost'])} {cmp_['lost']}；净增益 {cmp_['net']:+d}")
        kinds = by_fact_kind(recs, base, gt, ROOT / cfg["stage2_dir"])
        report["by_fact_kind"] = kinds
        print("按真因事实类型（只计进了候选池的案）：")
        for kind, c in sorted(kinds.items(), key=lambda kv: -kv[1]["n"]):
            print(f"  {kind}：{c['n']} 案｜基线第 1 {c['base@1']} → 菜单第 1 {c['menu@1']}；基线前 3 {c['base@3']} → 菜单前 3 {c['menu@3']}")

    if a.detail:
        print("\n----- 逐案（只列与基线第 1 名对错不同的案；★ = 点到了真因所在服务）-----")
        want = sorted(set(report.get("vs_baseline", {}).get("gained", [])) | set(report.get("vs_baseline", {}).get("lost", []))) \
            if base else sorted(d["session_id"] for d in docs)
        doc_by = {d["session_id"]: d for d in docs}
        for sid in want:
            d, tc = doc_by[sid], gt[sid]
            reqs = ["★" + r["service"] if r["service"] == tc else r["service"] for r in d.get("requests") or []]
            bp = _pos(base_by[sid], tc) if sid in base_by else 0
            tag = "救回" if _top1(d, tc) else "做错"
            print(f"  {sid}（{_family(sid)}）{tag}：真因 {tc}｜基线第 {bp} → 菜单第 {_pos(d, tc)}｜点了 {reqs}")
            print(f"      open：{d.get('open') or '（未写）'}")
            for t in d.get("request_trace") or []:
                if t["service"] == tc:
                    print(f"      真因的块：{t['text'][:400]}")
    (run_dir / "menu_eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
