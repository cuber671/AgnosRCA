"""两份第二层产物的表面对比（delta_rca/eval；读 GT；只在评价侧；零 LLM、不含打分器）。

用于「只换适配器目录、不换算法」这类对照（同一第一层池）：表体量、预算挤占、逐信号可见度、候选池。
  - 表体量：估算 token 的均值 / 中位 / 最大——用现行代码重新渲染，不读归档里的 table.text
            （归档可能是加第 9 列之前渲染的，口径对不上）；
  - 预算挤占：每案 own_deltas 里被字符预算截掉未列的事实数、[from 0] 条数、触 0 事件数；
  - 可见度：每条信号在多少候选行里出现在 own 列文本中（旧 → 新），按变化量排序；--signals 只看指定的几条；
  - 触 0 事件：每条健康量表的触 0 行数与其中在行内可见的行数；
  - 候选池：池召回（真因在池里）、丢失 / 新增、池组成有变化的案。

用法：
  .venv/bin/python delta_rca/eval/stage2_table_diff.py --old delta_rca/outputs/<旧目录> \\
      --new delta_rca/outputs/<新目录> [--signals a,b,c] [--top 30] [--pool-detail]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.eval.common import BARO_RECORDS, _jsonl                               # noqa: E402
from delta_rca.policy import ZERO_DIP                                                        # noqa: E402
from delta_rca.stage2_distill import table as T                                              # noqa: E402


def _shown(name: str, cell: str) -> bool:
    """信号名作为独立的名字出现在 own 列文本里（不被别的名字含住）。"""
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", cell) is not None


def row_facts(c: dict) -> dict:
    """单个候选行：own 列文本里列出了哪些事实、哪些被字符预算截掉，从零出现与触 0 各几条。"""
    cell = T._own_cell(c)
    visible, hidden = set(), set()
    from0 = reached0 = 0
    for x in c["own_deltas"]:
        reached0 += int(x["status"] == ZERO_DIP)
        from0 += int(bool(x.get("from_zero")))
        (visible if _shown(x["signal"], cell) else hidden).add(x["signal"])
    return {"visible": visible, "hidden": hidden, "from0": from0, "reached0": reached0,
            "truncated": len(hidden)}


def table_stats(docs: list[dict]) -> dict:
    """表体量与预算挤占；visible / hidden = 每条信号在多少候选行里可见 / 被截。"""
    tok, trunc, from0, zd = [], [], [], []
    visible, hidden = Counter(), Counter()
    for d in docs:
        tok.append(T.render_table(d)["est_tokens"])
        t = f = z = 0
        for c in d["candidates"]:
            r = row_facts(c)
            t, f, z = t + r["truncated"], f + r["from0"], z + r["reached0"]
            visible.update(r["visible"])
            hidden.update(r["hidden"])
        trunc.append(t)
        from0.append(f)
        zd.append(z)
    return {
        "n": len(docs), "tok_mean": statistics.mean(tok), "tok_median": statistics.median(tok), "tok_max": max(tok),
        "truncated_mean": statistics.mean(trunc), "from0_mean": statistics.mean(from0), "reached0": sum(zd),
        "visible": visible, "hidden": hidden,
    }


def reached_zero_visibility(docs: list[dict]) -> dict[str, tuple[int, int]]:
    """每条健康量表：触 0 的行数 → 其中在行内可见的行数。"""
    rows, shown = Counter(), Counter()
    for d in docs:
        for c in d["candidates"]:
            dipped = [x["signal"] for x in c["own_deltas"] if x["status"] == ZERO_DIP]
            if not dipped:
                continue
            cell = T._own_cell(c)
            for name in dipped:
                rows[name] += 1
                shown[name] += int(_shown(name, cell))
    return {name: (rows[name], shown[name]) for name in sorted(rows)}


def pool_diff(old: list[dict], new: list[dict], gt: dict[str, str]) -> dict:
    """逐案比候选池：池召回（真因在池里）、丢失 / 新增、池组成有变化的案。两份产物案号必须一致。"""
    o = {d["session_id"]: d for d in old}
    n = {d["session_id"]: d for d in new}
    if not o or set(o) != set(n):
        raise ValueError(f"两份产物案号不一致（旧 {len(o)} 案 / 新 {len(n)} 案）：请用同一第一层池生成的两份产物")
    out: dict = {"n": len(o), "recall_old": 0, "recall_new": 0, "lost": [], "gained": [], "changed": []}
    for sid in sorted(o):
        op, np_ = list(o[sid]["pool_services"]), list(n[sid]["pool_services"])
        a, b = gt[sid] in op, gt[sid] in np_
        out["recall_old"] += int(a)
        out["recall_new"] += int(b)
        if a and not b:
            out["lost"].append(sid)
        if b and not a:
            out["gained"].append(sid)
        if op != np_:
            out["changed"].append({"session_id": sid, "added": [s for s in np_ if s not in op],
                                   "dropped": [s for s in op if s not in np_]})
    return out


def _load(run: str) -> list[dict]:
    d = ROOT / run
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("session-*.json"))]
    if not docs:
        raise FileNotFoundError(f"{d} 下无 session-*.json")
    return docs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old", required=True, help="旧第二层产物目录（相对仓库根）")
    ap.add_argument("--new", required=True, help="新第二层产物目录（相对仓库根）")
    ap.add_argument("--signals", default="", help="只看这些信号的可见度（逗号分隔；空 = 全部）")
    ap.add_argument("--top", type=int, default=30, help="可见度变化按幅度列出前几条")
    ap.add_argument("--pool-detail", action="store_true", help="列出池组成有变化的每一案")
    a = ap.parse_args(argv)

    old, new = _load(a.old), _load(a.new)
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    so, sn = table_stats(old), table_stats(new)

    print(f"===== 第二层表面对比：{a.old}  →  {a.new}（各 {so['n']} / {sn['n']} 案）=====")
    print(f"表 token/案（均值 / 中位 / 最大）：{so['tok_mean']:.0f} / {so['tok_median']:.0f} / {so['tok_max']}"
          f"  →  {sn['tok_mean']:.0f} / {sn['tok_median']:.0f} / {sn['tok_max']}"
          f"（{(sn['tok_mean'] / so['tok_mean'] - 1):+.1%}）")
    print(f"每案被预算截掉未列的事实：{so['truncated_mean']:.1f} → {sn['truncated_mean']:.1f}；"
          f"每案 [from 0] 条数：{so['from0_mean']:.1f} → {sn['from0_mean']:.1f}；"
          f"触 0 事件总数：{so['reached0']} → {sn['reached0']}")

    names = [s for s in a.signals.split(",") if s.strip()] or sorted(set(so["visible"]) | set(sn["visible"]))
    delta = sorted(names, key=lambda s: -abs(sn["visible"][s] - so["visible"][s]))[:a.top]
    print("信号可见度（出现该信号的候选行数：旧 → 新）：")
    for s in delta:
        if so["visible"][s] != sn["visible"][s]:
            print(f"  {s:28s} {so['visible'][s]:5d} → {sn['visible'][s]:5d} ({sn['visible'][s] - so['visible'][s]:+d})")

    eo, en = reached_zero_visibility(old), reached_zero_visibility(new)
    print("触 0 事件（触 0 的行数 → 其中在行内可见的行数）：")
    for s in sorted(set(eo) | set(en)):
        ro, vo = eo.get(s, (0, 0))
        rn, vn = en.get(s, (0, 0))
        print(f"  {s:28s} {ro:4d} → {vo:4d}   →   {rn:4d} → {vn:4d}")

    pd = pool_diff(old, new, gt)
    print(f"候选池：池召回 {pd['recall_old']}/{pd['n']} → {pd['recall_new']}/{pd['n']}；"
          f"丢失 {pd['lost']}；新增 {pd['gained']}；池组成有变化 {len(pd['changed'])} 案")
    if a.pool_detail:
        for c in pd["changed"]:
            print(f"  {c['session_id']}: +{c['added']}  -{c['dropped']}")


if __name__ == "__main__":
    main()
