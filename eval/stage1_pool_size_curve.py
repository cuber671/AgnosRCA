"""第一层候选池容量曲线（delta_rca/eval；离线读 GT；零 LLM）。

用已归档的 A 榜（某次 run_stage1 的 a_ranking，≤5）与 B 全量名次（statistical.py 转储），
按同一合并规则（A 前 5 全收 + B 榜里 A 没有的按 B 序补到 K；C 路默认不注入）重新合成候选池，
量 K 取不同值时的池召回——回答「漏案是不是因为池太小」。K=K_NOM 时合成的池应与归档
prior_order 逐案同集合（自检，不一致即报错）。

用法：
  .venv/bin/python delta_rca/eval/stage1_pool_size_curve.py --run delta_rca/outputs/stage1_m3_tl_onset \
      [--stat-dump delta_rca/outputs/stat_baro_full] [--ks 5,6,8,10,12,15,20] [--verbose]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                 # noqa: E402
from delta_rca.stage1_nomination.fuse import A_CAP, K_NOM                  # noqa: E402
from delta_rca.stage1_nomination.topological import build_context          # noqa: E402

BARO_RECORDS = ROOT / "outputs/paper_final_142/statistical/baro/run_records.jsonl"
SESSIONS = ROOT / "data/sessions"


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        raise FileNotFoundError(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def synth_pool(a: list[str], b: list[str], k: int) -> list[str]:
    """与 fuse_pool（c_inject=False）同一合并规则；这里不受 K_CAP 限制，方便看更大的 K。"""
    pool = list(dict.fromkeys(a[:A_CAP]))
    for x in b:
        if len(pool) >= k:
            break
        if x not in pool:
            pool.append(x)
    return pool


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="第一层运行目录（取归档 A 榜与候选池）")
    ap.add_argument("--stat-dump", default="delta_rca/outputs/stat_baro_full", help="B 全量名次转储目录")
    ap.add_argument("--ks", default="5,6,8,10,12,15,20", help="池容量列表（逗号分隔；all=A∪B 全收）")
    ap.add_argument("--verbose", action="store_true", help="逐案列出 K=K_NOM 时的漏案与其在 B 全量榜上的名次")
    a = ap.parse_args(argv)
    ks = [x.strip() for x in a.ks.split(",") if x.strip()]
    if "all" in ks:
        ks = [x for x in ks if x != "all"] + ["all"]
    for x in ks:
        if x != "all" and int(x) < 1:
            raise ValueError(f"池容量必须 ≥1：{x!r}")

    adp = load_adapter()                       # 系统清单与告警字段映射：与第一层驱动同一来源
    members, _, _, edges = adp.load_inventory()
    degree: Counter = Counter()
    for c, e in edges:
        degree[c] += 1
        degree[e] += 1

    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    recs = [r for r in _jsonl(ROOT / a.run / "run_records.jsonl") if r["session_id"] in gt]
    N = len(recs)
    if not N:
        raise ValueError(f"{a.run} 里没有可评价的记录")
    sids = [r["session_id"] for r in recs]
    a_c = {r["session_id"]: list(r["a_ranking"]) for r in recs}
    archived = {r["session_id"]: list(r["prior_order"]) for r in recs}
    b_full = {}
    for s in sids:
        p = ROOT / a.stat_dump / f"{s}.json"
        if not p.exists():
            raise FileNotFoundError(f"B 全量名次缺失：{p}")
        b_full[s] = list(json.loads(p.read_text(encoding="utf-8")).get("ranking") or [])

    # 自检：K=K_NOM 的合成池必须与归档候选池同集合（否则说明归档用的不是这份 B 转储）
    mism = [s for s in sids if set(synth_pool(a_c[s], b_full[s], K_NOM)) != set(archived[s])]
    if mism:
        raise ValueError(f"合成池与归档候选池不一致 {len(mism)} 案（如 {mism[:3]}）——归档运行所用的 B 转储与 --stat-dump 不同？")

    # 结构事实：真因是否带警、静态度
    bearing = {}
    for s in sids:
        bundle = json.loads((SESSIONS / s / f"{s}{adp.alerts.bundle_suffix}").read_text(encoding="utf-8"))
        bearing[s] = gt[s] in build_context(bundle[adp.alerts.alerts_field], members, edges, adp.alerts)["profile"]
    blind = {s for s in sids if not bearing[s] and degree[gt[s]] == 0}

    def pool_at(s: str, k: str) -> list[str]:
        return list(dict.fromkeys(a_c[s][:A_CAP] + b_full[s])) if k == "all" else synth_pool(a_c[s], b_full[s], int(k))

    print(f"===== 候选池容量曲线：{a.run}（n={N}；B 全量榜来自 {a.stat_dump}；自检 K={K_NOM} 与归档同集合）=====")
    print(f"{'K':>5} {'池召回':>12} {'池均大小':>9} {'只有A补回':>10} {'只有B补回':>10} {'都没有':>7}")
    for k in ks:
        pools = {s: pool_at(s, k) for s in sids}
        hit = sum(gt[s] in pools[s] for s in sids)
        only_a = sum(gt[s] in pools[s] and gt[s] in a_c[s] and gt[s] not in b_full[s] for s in sids)
        only_b = sum(gt[s] in pools[s] and gt[s] not in a_c[s] for s in sids)
        none = N - hit
        print(f"{k:>5} {hit:>4}（{hit / N:.1%}） {statistics.mean(len(v) for v in pools.values()):>9.1f} "
              f"{only_a:>10} {only_b:>10} {none:>7}")
    ceiling = sum(gt[s] in set(a_c[s][:A_CAP] + b_full[s]) for s in sids)
    print(f"A∪B 全收的召回上限 {ceiling}（{ceiling / N:.1%}）；再大也补不回的 {N - ceiling} 案里盲区 "
          f"{sum(1 for s in sids if gt[s] not in set(a_c[s] + b_full[s]) and s in blind)} 案")

    if a.verbose:
        k0 = str(K_NOM)
        for s in sids:
            if gt[s] in pool_at(s, k0):
                continue
            rank_b = (b_full[s].index(gt[s]) + 1) if gt[s] in b_full[s] else None
            print(f"  {s} gt={gt[s]} 带警={bearing[s]} 静态度={degree[gt[s]]} 盲区={s in blind} "
                  f"A名次={(a_c[s].index(gt[s]) + 1) if gt[s] in a_c[s] else None} B全量名次={rank_b}")


if __name__ == "__main__":
    main()
