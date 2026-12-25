"""第一层召回评价（离线，读 GT；与 run_stage1 的 GT 盲运行时分离）。

读 run_stage1 产物 run_records.jsonl，按官方口径（gt_target 取
paper_final_142/statistical/baro，与评价器同源）算：
- A 路（压缩输入）AC@1/3/5 vs 同模式原始包零样本归档（--raw-zs）
- 候选池召回@5/@8、池大小；先验序 AC@1/3/5（只记录，不卡门）
  （归档池最多 8 个，截到更大的 k 没有意义；更大的池容量须用 B 全量名次重新合并，
  见 eval/stage1_pool_size_curve.py）
- 覆盖来源：只有 A / 只有 B / 都有 / 都没有（B 取归档 top-5）
- 门控信号：A、B 榜首一致率；一致时先验榜首精确率 vs 不一致时
- 首发分组：真因首个报警 vs 非首个，压缩 A 的 AC@5 vs 原包 A 的 AC@5
- 残余漏案（按真因服务；盲区 = 自身无告警且零静态边，纯结构定义）

用法：.venv/bin/python delta_rca/eval/stage1_recall.py --run delta_rca/outputs/stage1_m3 \
        [--raw-zs outputs/eval-baseline-zeroshot]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                # noqa: E402
from delta_rca.stage1_nomination.topological import build_context   # noqa: E402

BARO_RECORDS = ROOT / "outputs/paper_final_142/statistical/baro/run_records.jsonl"
SESSIONS = ROOT / "data/sessions"


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        raise FileNotFoundError(p)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _pct(x: float) -> str:
    return f"{x:.1%}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--raw-zs", default="outputs/eval-baseline-zeroshot",
                    help="同模式原始包零样本归档目录（压缩回归对照）")
    a = ap.parse_args(argv)
    run_dir = ROOT / a.run
    adp = load_adapter()                       # 系统清单与告警字段映射：与第一层驱动同一来源
    members, _, _, edges = adp.load_inventory()
    degree = Counter()
    for c, e in edges:
        degree[c] += 1
        degree[e] += 1

    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    baro = {r["session_id"]: (r.get("ranking") or [])[:5] for r in _jsonl(BARO_RECORDS)}
    raw = {r["session_id"]: (r.get("ranking") or []) for r in
           _jsonl(ROOT / a.raw_zs / "run_records.jsonl")} if (ROOT / a.raw_zs / "run_records.jsonl").exists() else {}
    recs = [r for r in _jsonl(run_dir / "run_records.jsonl") if r["session_id"] in gt]
    N = len(recs)
    if not N:
        raise ValueError(f"{run_dir} 里没有可评价的记录")

    def ac(order_of: dict, k: int) -> int:
        return sum(gt[s] in order_of[s][:k] for s in order_of)

    pool = {r["session_id"]: r["prior_order"] for r in recs}
    a_c = {r["session_id"]: r["a_ranking"] for r in recs}
    a_raw = {s: v for s, v in raw.items() if s in pool}
    # 结构事实：带警 / 零边 / 真因首发位次
    bearing, first_rank = {}, {}
    for s in pool:
        bundle = json.loads((SESSIONS / s / f"{s}{adp.alerts.bundle_suffix}").read_text(encoding="utf-8"))
        prof = build_context(bundle[adp.alerts.alerts_field], members, edges, adp.alerts)["profile"]
        bearing[s] = gt[s] in prof
        first_rank[s] = list(prof).index(gt[s]) + 1 if gt[s] in prof else None
    blind = {s for s in pool if not bearing[s] and degree[gt[s]] == 0}
    addr = [s for s in pool if s not in blind]

    a_status = Counter(r["status"]["A"] for r in recs)
    used = [r["usage"] for r in recs if r.get("usage")]
    comp = [r["compressed"] for r in recs if r.get("compressed")]
    hits = {k: ac(pool, k) for k in (5, 8)}
    cov = Counter()
    for s in pool:
        inA, inB = gt[s] in a_c[s][:5], gt[s] in baro.get(s, [])
        cov["both" if inA and inB else "A_only" if inA else "B_only" if inB else "none"] += 1
    agree = [r for r in recs if r["gates"]["agree_top1"]]
    dis = [r for r in recs if not r["gates"]["agree_top1"]]
    prec_agree = sum(gt[r["session_id"]] == r["prior_order"][0] for r in agree) / len(agree) if agree else 0
    prec_dis = sum(gt[r["session_id"]] == r["prior_order"][0] for r in dis) / len(dis) if dis else 0
    early = [s for s in pool if first_rank[s] == 1]
    late = [s for s in pool if first_rank[s] not in (1, None)]
    miss = Counter(gt[s] for s in pool if gt[s] not in pool[s])
    miss_blind = sum(1 for s in pool if gt[s] not in pool[s] and s in blind)

    out = {
        "run": a.run, "n": N, "a_status": dict(a_status),
        "tokens_avg": {"in": statistics.mean(u["in"] for u in used) if used else 0,
                       "out": statistics.mean(u["out"] for u in used) if used else 0},
        "compressed_chars_avg": statistics.mean(c["chars"] for c in comp) if comp else 0,
        "A_compressed": {f"@{k}": ac(a_c, k) / N for k in (1, 3, 5)},
        "A_raw": ({f"@{k}": ac(a_raw, k) / len(a_raw) for k in (1, 3, 5)} if a_raw else None),
        "pool_recall": {f"@{k}": hits[k] / N for k in hits},
        "pool_recall_addr": {f"@{k}": sum(gt[s] in pool[s][:k] for s in addr) / len(addr) for k in hits},
        "pool_size_avg": statistics.mean(len(v) for v in pool.values()),
        "prior_order": {f"@{k}": ac(pool, k) / N for k in (1, 3, 5)},
        "proxy_union_rawA_baro": (sum(gt[s] in (a_raw.get(s, [])[:5] + baro.get(s, [])) for s in pool) / N
                                  if a_raw else None),
        "coverage": dict(cov), "blind_n": len(blind),
        "gates": {"agree_rate": len(agree) / N, "top1_precision_agree": prec_agree,
                  "top1_precision_disagree": prec_dis},
        "first_fire": {
            "early_n": len(early), "late_n": len(late),
            "A_compressed_ac5_early": sum(gt[s] in a_c[s][:5] for s in early) / max(1, len(early)),
            "A_raw_ac5_early": (sum(gt[s] in a_raw[s][:5] for s in early) / max(1, len(early))) if a_raw else None,
            "A_compressed_ac5_late": sum(gt[s] in a_c[s][:5] for s in late) / max(1, len(late)),
            "A_raw_ac5_late": (sum(gt[s] in a_raw[s][:5] for s in late) / max(1, len(late))) if a_raw else None,
        },
        "misses_by_gt": dict(miss), "misses_blind": miss_blind,
        "misses_addr": [s for s in pool if gt[s] not in pool[s] and s not in blind],
    }
    (run_dir / "recall_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    print(f"===== 第一层召回：{a.run}（n={N}；盲区 {len(blind)} 案）=====")
    print(f"A 状态 {dict(a_status)}；平均 token in={out['tokens_avg']['in']:.0f} "
          f"out={out['tokens_avg']['out']:.0f}；压缩文本 {out['compressed_chars_avg']:.0f} 字符/案")
    print("A 路（压缩）   AC@1/3/5 = " + "/".join(_pct(out['A_compressed'][f'@{k}']) for k in (1, 3, 5)))
    if a_raw:
        print("A 路（原包）   AC@1/3/5 = " + "/".join(_pct(out['A_raw'][f'@{k}']) for k in (1, 3, 5))
              + f"   （n={len(a_raw)}）")
        print(f"代理并集 原包A5∪BARO5 召回 = {_pct(out['proxy_union_rawA_baro'])}")
    print(f"候选池召回 @5/@8 = " + "/".join(_pct(out['pool_recall'][f'@{k}']) for k in (5, 8))
          + f"   剔盲区后 @8 = {_pct(out['pool_recall_addr']['@8'])}；池均 {out['pool_size_avg']:.1f} 个"
          + "（更大的池容量见 eval/stage1_pool_size_curve.py）")
    print("先验序（记录） AC@1/3/5 = " + "/".join(_pct(out['prior_order'][f'@{k}']) for k in (1, 3, 5)))
    print(f"覆盖来源 {out['coverage']}")
    print(f"门控：A/B 榜首一致率 {_pct(out['gates']['agree_rate'])}；一致时榜首精确率 "
          f"{_pct(prec_agree)}（{len(agree)} 案）vs 不一致 {_pct(prec_dis)}（{len(dis)} 案）")
    ff = out["first_fire"]
    print(f"首发分组：真因首发 {ff['early_n']} 案 A@5 压缩 {_pct(ff['A_compressed_ac5_early'])}"
          + (f" vs 原包 {_pct(ff['A_raw_ac5_early'])}" if a_raw else "")
          + f"；非首发 {ff['late_n']} 案 A@5 压缩 {_pct(ff['A_compressed_ac5_late'])}"
          + (f" vs 原包 {_pct(ff['A_raw_ac5_late'])}" if a_raw else ""))
    print(f"残余漏案 {sum(miss.values())}（盲区 {miss_blind}）：{dict(miss)}")


if __name__ == "__main__":
    main()
