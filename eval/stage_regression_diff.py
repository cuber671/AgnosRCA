"""第二层改口径的逐案回归（读 GT；只在评价侧；零 LLM；不含任何打分器与分档/门控）。

对每个底座的候选池，比较「旧第二层产物」与「新第二层产物」：
  1. 池召回、池均大小、补盲数量（及其中真因数）；
  2. 逐信号判决迁移（按信号名归类）——每一处差异都必须能归因到已知改动；
  3. 池成员变化与表体量变化。

用法：.venv/bin/python delta_rca/eval/stage_regression_diff.py \
        --pool m3:stage2_m3_gen:stage2_m3_gen_v2 [--pool ds:...] [--verbose]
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

BARO_RECORDS = ROOT / "outputs/paper_final_142/statistical/baro/run_records.jsonl"


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _load_dir(d: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("session-*.json"))}


def _sig_map(doc: dict) -> dict[tuple[str, str], dict]:
    out = {}
    for c in doc["candidates"]:
        for x in [*c["own_deltas"], *(c.get("changed_quiet") or ())]:
            out[(c["service"], x["signal"])] = x
    return out


def _edge_map(doc: dict) -> dict[tuple[str, str, str], dict]:
    return {(e["caller"], e["callee"], e["kind"]): e for e in doc.get("active_edges") or ()}


def compare_pool(name: str, old_dir: Path, new_dir: Path, gt: dict[str, str], verbose: bool) -> dict:
    old, new = _load_dir(old_dir), _load_dir(new_dir)
    sids = sorted(set(old) & set(new))
    N = len(sids)

    recall = {"old": 0, "new": 0}
    pool_size = {"old": 0, "new": 0}
    promo = {"old": [0, 0], "new": [0, 0]}            # [补盲数, 其中真因数]
    sig_moves = Counter()                              # (signal, old_verdict, new_verdict) -> n
    sig_moves_gt = Counter()
    pool_diff = []
    tok = {"old": 0, "new": 0}

    for sid in sids:
        g = gt[sid]
        od, nd = old[sid], new[sid]
        recall["old"] += g in od["pool_services"]
        recall["new"] += g in nd["pool_services"]
        pool_size["old"] += od["k"]
        pool_size["new"] += nd["k"]
        tok["old"] += od["table"]["est_tokens"]
        tok["new"] += nd["table"]["est_tokens"]
        promo["old"][0] += len(od["added_services"]); promo["old"][1] += g in od["added_services"]
        promo["new"][0] += len(nd["added_services"]); promo["new"][1] += g in nd["added_services"]

        os_, ns_ = _sig_map(od), _sig_map(nd)
        for key in set(os_) | set(ns_):
            ov = os_.get(key, {}).get("status") or os_.get(key, {}).get("verdict")
            nv = ns_.get(key, {}).get("status") or ns_.get(key, {}).get("verdict")
            if ov != nv:
                tag = (key[1], str(ov), str(nv))
                sig_moves[tag] += 1
                if key[0] == g:
                    sig_moves_gt[tag] += 1
        oe, ne = _edge_map(od), _edge_map(nd)
        for key in set(oe) | set(ne):
            ov = oe.get(key, {}).get("status") or oe.get(key, {}).get("verdict")
            nv = ne.get(key, {}).get("status") or ne.get(key, {}).get("verdict")
            if ov != nv:
                tag = (f"edge:{key[2]}", str(ov), str(nv))
                sig_moves[tag] += 1
                if key[1] == g or key[0] == g:
                    sig_moves_gt[tag] += 1

        if od["pool_services"] != nd["pool_services"]:
            pool_diff.append((sid, sorted(set(nd["pool_services"]) - set(od["pool_services"])),
                              sorted(set(od["pool_services"]) - set(nd["pool_services"]))))

    return {
        "pool": name, "n": N, "recall": recall, "pool_size": pool_size, "promo": promo,
        "tok": tok, "sig_moves": sig_moves, "sig_moves_gt": sig_moves_gt, "pool_diff": pool_diff,
    }


def print_pool(r: dict, verbose: bool) -> None:
    N = r["n"]
    rec, ps, pr, tk = r["recall"], r["pool_size"], r["promo"], r["tok"]
    print(f"\n===== {r['pool']}（n={N}）=====")
    print(f"池召回：{rec['old']}/{N} -> {rec['new']}/{N}；池均 {ps['old']/N:.2f} -> {ps['new']/N:.2f}；"
          f"补盲 {pr['old'][0]}（真因 {pr['old'][1]}）-> {pr['new'][0]}（真因 {pr['new'][1]}）；"
          f"表均 ~{tk['old']/N:.0f} -> ~{tk['new']/N:.0f} tok")
    print("信号判决迁移（信号, 旧->新）：")
    for tag, n in sorted(r["sig_moves"].items(), key=lambda kv: -kv[1]):
        gtn = r["sig_moves_gt"].get(tag, 0)
        print(f"    {tag[0]:<22} {str(tag[1]):<8} -> {str(tag[2]):<8} {n:>3}（真因服务上 {gtn}）")
    if r["pool_diff"]:
        print(f"池成员变化 {len(r['pool_diff'])} 案：" + "; ".join(
            f"{s[0][-6:]} +{s[1]} -{s[2]}" for s in r["pool_diff"][:12]))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", action="append", required=True, help="名:旧目录:新目录（相对仓库根）")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    for spec in a.pool:
        name, old, new = spec.split(":")[:3]
        print_pool(compare_pool(name, ROOT / old, ROOT / new, gt, a.verbose), a.verbose)


if __name__ == "__main__":
    main()
