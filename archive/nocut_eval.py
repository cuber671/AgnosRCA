"""「粗选只排序、不淘汰」评价（delta_rca/eval；读 GT；只在评价侧；零 LLM、不含任何打分器）。

对一次吃「只排序、不淘汰」初排存档的精排类运行，对比它改之前的那次精排（基线 = 吃旧版砍到 k 行粗选名单的那次），
回答两个事先登记的观察点（README 批 delta-coarse-nocut 的预注册）：

  观察点 1  召回与排名双看
    1a 初排：名单覆盖（真因在名单里）、初步顺位前 1 / 前 3 / 前 k 覆盖，对旧粗选名单的多留 / 漏掉；
    1b 终榜：AC@1 / AC@3 / AC@k（交卷取前 k），对基线逐案配对；
    两段都按已读案台账分「读过 / 没读过」两栏——通用性只看没读过的那栏。
  观察点 2  精排有没有被长名单带偏（带偏账本，只数、不判）
    按「真因在不在基线名单（旧 5 行粗选名单）里」把案分成两栏：
    · 原先在名单里：基线第 1 守住 / 丢掉（丢掉的再分三笔——被基线名单外的候选顶替 = 新面孔带偏、名单内重排顶替、
      调用 / 解析失败）、新得第 1；基线前 k 守住 / 掉出（掉出的再分两笔——新前 k 里有新面孔、没有新面孔，另记失败）；
    · 原先被砍掉：够得着（真因进了本次名单）/ 够不着（真因没有表行，或初排失败）、捞回第 1 / 前 3 / 前 k、仍在榜外。
    多出来的候选是「帮精排捞回了漏网真因」还是「增加了新的误杀干扰」，看这两栏的净账。
  另报规模与成本（名单人数、提示词体量、token）与过程账本（模型漏排、由代码补在末尾的案数；--pre 给了初排目录才算）。

用法：
  .venv/bin/python delta_rca/eval/nocut_eval.py --run delta_rca/outputs/<本次精排目录> \\
      --baseline delta_rca/outputs/<基线精排目录> [--pre delta_rca/outputs/<本次初排目录>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.archive.coarse_eval import BARO_RECORDS, _jsonl, _pct, compare_baseline, score_shortlist   # noqa: E402
from delta_rca.eval.inspected_cases import LAST_UPDATED, by_split, inspected_as_of, split_line             # noqa: E402

LEDGER_KEYS = (
    "n", "ok", "tc_in_list", "top1", "top3", "topk",
    "base_top1", "base_topk", "top1_kept", "top1_lost", "top1_gained", "topk_kept", "dropped_topk",
    "lost_to_newcomer", "lost_to_insider", "lost_failed", "dropped_with_newcomer", "dropped_insiders_only", "dropped_failed",
    "reached", "unreachable", "into_top1", "into_top3", "into_topk", "still_out",
)


def _zero() -> dict[str, int]:
    return dict.fromkeys(LEDGER_KEYS, 0)


def hits(recs: list[dict], gt: dict[str, str], k: int = 5) -> dict:
    """终榜口径（只计 status=OK 的案）：AC@1 / AC@3 / AC@k，交卷取前 k。"""
    n = ok = a1 = a3 = ak = 0
    for r in recs:
        n += 1
        if r.get("status") != "OK":
            continue
        ok += 1
        rk = list(r.get("ranking") or [])
        g = gt[r["session_id"]]
        if g not in rk:
            continue
        p = rk.index(g) + 1
        a1 += int(p == 1)
        a3 += int(p <= 3)
        ak += int(p <= k)
    return {"n": n, "ok": ok, "ac@1": a1, "ac@3": a3, f"ac@{k}": ak}


def ledger(recs: list[dict], base: dict[str, dict], gt: dict[str, str], k: int = 5) -> dict:
    """带偏账本（纯函数；只数、不判）。recs = 本次精排运行记录，base = 基线精排运行记录（按案号），
    两边的 shortlist 都是各自吃到的粗选名单、ranking 都是终榜。没有基线记录的案单列（no_base），不进账本。"""
    seen = inspected_as_of(LAST_UPDATED)
    out: dict = {"formerly_in": _zero(), "formerly_cut": _zero(), "no_base": 0,
                 "by_split": {side: {"formerly_in": _zero(), "formerly_cut": _zero()}
                              for side in ("inspected", "never_inspected")}}     # 两栏都在：没案的栏全零、键齐全
    for r in recs:
        b = base.get(r["session_id"])
        if b is None:
            out["no_base"] += 1
            continue
        g = gt[r["session_id"]]
        old_list = list(b.get("shortlist") or [])
        old_rank = list(b.get("ranking") or [])
        new_rank = list(r.get("ranking") or [])
        new_list = list(r.get("shortlist") or [])
        ok = r.get("status") == "OK"
        base_ok = b.get("status") == "OK"
        p = new_rank.index(g) + 1 if ok and g in new_rank else 0
        arm = "formerly_in" if g in old_list else "formerly_cut"
        side = "inspected" if r["session_id"] in seen else "never_inspected"
        cells = out["by_split"].setdefault(side, {"formerly_in": _zero(), "formerly_cut": _zero()})
        for c in (out[arm], cells[arm]):
            c["n"] += 1
            c["ok"] += int(ok)
            c["tc_in_list"] += int(g in new_list)
            c["top1"] += int(p == 1)
            c["top3"] += int(1 <= p <= 3)
            c["topk"] += int(1 <= p <= k)
        if arm == "formerly_in":
            b1 = bool(base_ok and old_rank and old_rank[0] == g)
            bk = bool(base_ok and g in old_rank[:k])
            for c in (out[arm], cells[arm]):
                c["base_top1"] += int(b1)
                c["base_topk"] += int(bk)
                c["top1_kept"] += int(b1 and p == 1)
                c["top1_lost"] += int(b1 and p != 1)
                c["top1_gained"] += int(not b1 and p == 1)
                c["topk_kept"] += int(bk and 1 <= p <= k)
                c["dropped_topk"] += int(bk and not 1 <= p <= k)
            if b1 and p != 1:
                key = ("lost_failed" if not ok or not new_rank
                       else "lost_to_newcomer" if new_rank[0] not in old_list else "lost_to_insider")
                for c in (out[arm], cells[arm]):
                    c[key] += 1
            if bk and not 1 <= p <= k:
                key = ("dropped_failed" if not ok
                       else "dropped_with_newcomer" if any(x not in old_list for x in new_rank[:k])
                       else "dropped_insiders_only")
                for c in (out[arm], cells[arm]):
                    c[key] += 1
        else:
            reached = g in new_list
            for c in (out[arm], cells[arm]):
                c["reached"] += int(reached)
                c["unreachable"] += int(not reached)
                c["into_top1"] += int(p == 1)
                c["into_top3"] += int(1 <= p <= 3)
                c["into_topk"] += int(1 <= p <= k)
                c["still_out"] += int(reached and not 1 <= p <= k)
    return out


def nets(formerly_in: dict[str, int], formerly_cut: dict[str, int]) -> dict[str, int]:
    """净账：第 1 = 名单内（新得 − 丢掉）+ 原先被砍的捞回；前 k = 原先被砍的捞回 − 名单内掉出。"""
    return {"net_top1": formerly_in["top1_gained"] - formerly_in["top1_lost"] + formerly_cut["into_top1"],
            "net_topk": formerly_cut["into_topk"] - formerly_in["dropped_topk"]}


def _mean(vals: list) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _status(recs: list[dict]) -> dict:
    out: dict = {}
    for r in recs:
        out[r.get("status", "?")] = out.get(r.get("status", "?"), 0) + 1
    return out


def _tokens(recs: list[dict]) -> dict[str, int]:
    return {"in": sum(int((r.get("usage") or {}).get("in") or 0) for r in recs),
            "out": sum(int((r.get("usage") or {}).get("out") or 0) for r in recs)}


def _hits_line(label: str, h: dict, k: int) -> str:
    n = max(1, h["n"])
    return (f"{label} {h['n']} 案（成功 {h['ok']}）：AC@1 {h['ac@1']}（{_pct(h['ac@1'] / n)}）、AC@3 {h['ac@3']}"
            f"（{_pct(h['ac@3'] / n)}）、AC@{k} {h[f'ac@{k}']}（{_pct(h[f'ac@{k}'] / n)}）")


def _fin_line(label: str, c: dict, k: int) -> str:
    return (f"{label} {c['n']} 案（成功 {c['ok']}；真因在本次名单 {c['tc_in_list']}）｜基线第 1 {c['base_top1']}：守住 "
            f"{c['top1_kept']}、丢掉 {c['top1_lost']}（被新面孔顶替 {c['lost_to_newcomer']}、名单内重排顶替 "
            f"{c['lost_to_insider']}、调用 / 解析失败 {c['lost_failed']}）、新得第 1 {c['top1_gained']}；基线前 {k} "
            f"{c['base_topk']}：守住 {c['topk_kept']}、掉出 {c['dropped_topk']}（新前 {k} 里有新面孔 "
            f"{c['dropped_with_newcomer']}、没有新面孔 {c['dropped_insiders_only']}、失败 {c['dropped_failed']}）")


def _cut_line(label: str, c: dict, k: int) -> str:
    return (f"{label} {c['n']} 案：够得着 {c['reached']}、够不着 {c['unreachable']}（真因没有表行或初排失败）；捞回第 1 "
            f"{c['into_top1']}、前 3 {c['into_top3']}、前 {k} {c['into_topk']}；够着了仍在榜外 {c['still_out']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="本次精排类运行目录（吃「只排序、不淘汰」初排存档的那次）")
    ap.add_argument("--baseline", required=True, help="基线精排运行目录（吃旧版砍到 k 行粗选名单的那次）")
    ap.add_argument("--pre", default="", help="本次初排产物目录（可选；给了才报模型漏排 / 表外名字的过程账本）")
    a = ap.parse_args(argv)

    run_dir, base_dir = ROOT / a.run, ROOT / a.baseline
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    k = int(cfg.get("k") or 5)
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    base_recs = [r for r in _jsonl(base_dir / "run_records.jsonl") if r["session_id"] in gt]
    base = {r["session_id"]: r for r in base_recs}
    report: dict = {"run": a.run, "baseline": a.baseline, "k": k, "ledger_updated": LAST_UPDATED}

    def sizes(rs: list[dict]) -> dict:
        return {"list_len": round(_mean([len(r.get("shortlist") or []) for r in rs]), 2),
                "prompt_chars": round(_mean([int(r.get("prompt_chars") or 0) for r in rs])),
                "tokens": _tokens(rs)}
    report["sizes"] = {"run": sizes(recs), "baseline": sizes(base_recs)}
    s, b = report["sizes"]["run"], report["sizes"]["baseline"]
    print(f"===== 只排序、不淘汰：{a.run} vs 基线 {a.baseline}（k={k}；台账更新至 {LAST_UPDATED}）=====")
    print(f"规模与成本：名单均 {s['list_len']} 人（基线 {b['list_len']}）；提示词均 {s['prompt_chars']} 字符"
          f"（基线 {b['prompt_chars']}）；token in {s['tokens']['in'] / 1e6:.3f}M（基线 {b['tokens']['in'] / 1e6:.3f}M）、"
          f"out {s['tokens']['out'] / 1e6:.3f}M（基线 {b['tokens']['out'] / 1e6:.3f}M）")

    # 观察点 1a：初排
    pre, pre_base = score_shortlist(recs, gt, k=k), score_shortlist(base_recs, gt, k=k)
    pre_sides, pre_base_sides = (by_split(recs, gt, k=k, rank_key="shortlist"),
                                 by_split(base_recs, gt, k=k, rank_key="shortlist"))
    cmp_pre = compare_baseline(recs, base, gt, k=k, base_key="shortlist")
    report.update(pre=pre, pre_by_split=pre_sides, pre_baseline=pre_base, pre_baseline_by_split=pre_base_sides,
                  pre_vs_baseline={kk: len(v) for kk, v in cmp_pre.items()})
    n = max(1, pre["n"])
    print(f"\n----- 观察点 1a 初排（本次的名单 = 表内全部候选的初步顺位；基线 = 旧粗选名单）-----")
    print(f"名单覆盖（真因在名单里）{pre['in_list']}/{pre['n']}（{_pct(pre['in_list'] / n)}）；初步顺位前 {k} 覆盖 "
          f"{pre['recall']}/{pre['n']}（{_pct(pre['recall'] / n)}），基线名单召回 {pre_base['in_list']}/{pre_base['n']}；"
          f"初步顺位第 1 {pre['cover@1']}、前 3 {pre['cover@3']}")
    print(f"对基线名单的前 {k} 名：都在 {len(cmp_pre['both'])}、本次多留 {len(cmp_pre['gained'])}、本次漏掉 "
          f"{len(cmp_pre['lost'])}、都漏 {len(cmp_pre['neither'])}")
    print(f"本次，按台账切开（真因进前 {k} / 初步顺位第 1 / 前 3）：{split_line(pre_sides)}")
    print(f"基线，按台账切开（真因进名单 / 粗选第 1 / 前 3）：{split_line(pre_base_sides)}")

    # 观察点 1b：终榜
    fin, fin_base = hits(recs, gt, k), hits(base_recs, gt, k)
    fin_sides, fin_base_sides = by_split(recs, gt, k=k), by_split(base_recs, gt, k=k)
    report.update(final=fin, final_by_split=fin_sides, final_baseline=fin_base, final_baseline_by_split=fin_base_sides)
    print(f"\n----- 观察点 1b 终榜（交卷取前 {k}）-----")
    print(_hits_line("本次", fin, k))
    print(_hits_line("基线", fin_base, k))
    print(f"本次，按台账切开：{split_line(fin_sides)}")
    print(f"基线，按台账切开：{split_line(fin_base_sides)}")

    # 观察点 2：带偏账本
    led = ledger(recs, base, gt, k=k)
    report["ledger"] = led
    net = nets(led["formerly_in"], led["formerly_cut"])
    report["nets"] = {"all": net}
    print(f"\n----- 观察点 2 精排有没有被长名单带偏（带偏账本；没有基线记录的 {led['no_base']} 案不进账本）-----")
    print(_fin_line("【原先在名单里】", led["formerly_in"], k))
    print(_cut_line("【原先被砍掉】", led["formerly_cut"], k))
    print(f"【净账】第 1 {net['net_top1']:+d}、前 {k} {net['net_topk']:+d}")
    for side, label in (("never_inspected", "没读过"), ("inspected", "读过")):
        cell = led["by_split"].get(side)
        if cell is None:
            continue
        sn = nets(cell["formerly_in"], cell["formerly_cut"])
        report["nets"][side] = sn
        print(f"  〔{label}〕")
        print("  " + _fin_line("原先在名单里", cell["formerly_in"], k))
        print("  " + _cut_line("原先被砍掉", cell["formerly_cut"], k))
        print(f"  〔{label}〕净账：第 1 {sn['net_top1']:+d}、前 {k} {sn['net_topk']:+d}")

    # 过程账本
    if a.pre:
        pre_recs = [r for r in _jsonl(ROOT / a.pre / "run_records.jsonl") if r["session_id"] in gt]
        rep = {"cases": len(pre_recs), "status": dict(_status(pre_recs)),
               "cases_appended": sum(1 for r in pre_recs if r.get("n_appended")),
               "appended": sum(int(r.get("n_appended") or 0) for r in pre_recs),
               "cases_malformed": sum(1 for r in pre_recs if r.get("n_unknown") or r.get("n_duplicates")),
               "rows": sum(len(r.get("table_services") or ()) for r in pre_recs)}
        report["process"] = rep
        print(f"\n----- 过程账本（初排 {a.pre}）-----")
        print(f"状态 {rep['status']}；名单共 {rep['rows']} 人（均 {_mean([len(r.get('table_services') or []) for r in pre_recs]):.1f}）；"
              f"模型漏排、由代码按表内行序补在末尾 {rep['cases_appended']} 案 {rep['appended']} 人；"
              f"写了表外名字或重复的 {rep['cases_malformed']} 案")

    (run_dir / "nocut_eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
