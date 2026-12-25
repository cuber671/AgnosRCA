"""三路提名离线覆盖率（delta_rca 第一层 V0 门，零模型调用）。

归档现成输出当 A/B 路代理，C 路按设计现算（确定性、GT 盲）：
- A 语义路代理 = 零样本 top-5（其输入为原始告警包而非设计的压缩时间表，故为
  上限代理）；参照行 = Ours A1 名册序（minimax-m3，paper_final_142）
- B 统计路     = BARO 归档 top-5（只有名次、无分数，融合只能做名次级）
- C 拓扑路     = 本文件 topological_nominate（告警首发时序 + 清单静态调用边）

量四件事：① 各路单独与并集的召回；② 截到 K∈{5,6,8,10} × 融合规则后的召回
（裁决池上限）；③ 覆盖来源分布（哪一路单独补回的案）；④ 结构性盲区（GT 自身
无告警且零静态边——纯结构定义，不含服务名）剔除后的召回与残余漏案清单。

口径：142 案全 SCORED；GT 取 paper_final_142/statistical/baro 的 gt_target
（与官方评价器同源）。GT 只在本脚本评分处读；topological_nominate 签名不含 GT。

用法：.venv/bin/python delta_rca/eval/three_path_coverage.py [--json PATH]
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

# C 路单一来源：正式模块 stage1_nomination/topological（本脚本只做评价）
from delta_rca.adapter import load_adapter                                # noqa: E402
from delta_rca.stage1_nomination.topological import (  # noqa: E402
    alert_services, bearing_profile, topological_nominate)
SESSIONS = ROOT / "data/sessions"
BARO_RECORDS = ROOT / "outputs/paper_final_142/statistical/baro/run_records.jsonl"
OURS_A1_RECORDS = ROOT / "outputs/paper_final_142/minimax-m3/active-rca/run_records.jsonl"
ZS_RUNS = {
    "DS-off": "eval-baseline-zeroshot-dsflash-142",
    "M3-on": "eval-baseline-zeroshot-m3think-142",
    "Terra-off": "eval-baseline-zeroshot-terra-suppress",
    "M31F-low": "eval-baseline-zeroshot-m31flow-142",
}
KS = (5, 6, 8, 10)
RULES = ("rrf", "quota", "interleave", "a_first", "a_first_q")
QUOTA = (3, 2, 1)      # 配额保底：A 前 3 / B 前 2 / C 静默回溯前 1
C_SILENT_CAP = 3       # C1 静默回溯最多带入池的候选数
C_CAP_COVERAGE = 3     # 覆盖分布里算「C 路看得见」的 C1 截断（与带入池口径同）


# ---- 读数（只读归档 + 数据；缺文件/形状不对 fail-fast）----

def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"归档缺失：{path}")
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _names(lst) -> list[str]:
    """归档候选 → 服务名列表（service- 前缀归一，去重保序）。"""
    out = []
    for x in lst or []:
        if isinstance(x, dict):
            x = x.get("pod") or x.get("service") or x.get("entity") or x.get("name")
        if isinstance(x, str) and x not in out:
            out.append(x.removeprefix("service-"))
    return out


def load_ranking(path: Path, key: str = "ranking", cap: int = 10) -> dict[str, list[str]]:
    """会话 → 有序候选（≤cap）。归档里 ranking=null 是合法的「该槽无输出」= 空榜；
    非空非列表才是形状错误。"""
    out = {}
    for r in _jsonl(path):
        sid = r.get("session_id") or r.get("session")
        if sid is None:
            raise ValueError(f"{path.name}: 记录缺 session_id")
        v = r.get(key)
        if v is not None and not isinstance(v, list):
            raise ValueError(f"{path.name}: {sid} 的 {key} 非列表：{type(v).__name__}")
        out[sid] = _names(v)[:cap]
    return out


def load_inventory() -> tuple[list[str], list[tuple[str, str]]]:
    """系统清单与告警字段映射取自外部适配器（与第一层驱动同一来源）。"""
    members, _, _, edges = load_adapter().load_inventory()
    return members, edges


# ---- 融合 / 截断（确定性；名次级）----

def rrf_scores(paths: list[list[str]], k: int = 60) -> Counter:
    sc: Counter = Counter()
    for lst in paths:
        for i, x in enumerate(lst):
            sc[x] += 1.0 / (k + i + 1)
    return sc


def _ordered(sc: Counter) -> list[str]:
    return [x for x, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))]


def _extras(primary: list[str], others: list[list[str]]) -> list[str]:
    """其余路里不在 primary 的候选，按路序、名次序去重排列。"""
    out = []
    for lst in others:
        out += [x for x in lst if x not in primary and x not in out]
    return out


def fuse(paths: list[list[str]], rule: str, K: int, quota: tuple = QUOTA) -> list[str]:
    """paths = [A, B, C_silent]（各有序，可空）→ 按规则截到 K 的候选池（去重保序）。
    rrf=按 RRF 总分；quota=各路保底配额后余位按 RRF 补；interleave=轮转交错；
    a_first=A 序原样保留、其余路只追加 A 榜外候选（按各自名次）；a_first_q=A 前 3
    → 其余路榜外候选前 2 → A 第 4~5 → 余下榜外候选。"""
    sc = rrf_scores(paths)
    if rule == "rrf":
        pool = _ordered(sc)
    elif rule == "quota":
        pool = []
        for lst, q in zip(paths, quota):
            pool += [x for x in lst[:q] if x not in pool]
        pool += [x for x in _ordered(sc) if x not in pool]
    elif rule == "interleave":
        pool = []
        for i in range(max((len(p) for p in paths), default=0)):
            for lst in paths:
                if i < len(lst) and lst[i] not in pool:
                    pool.append(lst[i])
    elif rule == "a_first":
        primary = list(paths[0])
        pool = primary + _extras(primary, paths[1:])
    elif rule == "a_first_q":
        primary = list(paths[0])
        extras = _extras(primary, paths[1:])
        pool = primary[:3] + extras[:2] + primary[3:] + extras[2:]
    else:
        raise ValueError(f"未知融合规则：{rule!r}")
    return pool[:K]


# ---- 主流程 ----

def build_cases(gt: dict[str, str], members, edges) -> dict[str, dict]:
    """逐案：告警包 → C 路输出 + 结构事实。GT 仅用于记录 gt_degree（评分侧）。"""
    degree = Counter()
    for c, e in edges:
        degree[c] += 1
        degree[e] += 1
    cases = {}
    for sd in sorted(SESSIONS.iterdir()):
        sid = sd.name
        if sid not in gt:
            continue
        schema = load_adapter().alerts
        bundle = json.loads((sd / f"{sid}{schema.bundle_suffix}").read_text(encoding="utf-8"))
        alerts = bundle.get(schema.alerts_field)
        if not isinstance(alerts, list):
            raise ValueError(f"{sid}: 告警包缺 {schema.alerts_field} 列表")
        c = topological_nominate(alerts, members, edges, schema)
        c1_any = [n for n, _ in c["silent"]][:C_CAP_COVERAGE]
        c1_callee = [n for n, t in c["silent"] if "silent-callee" in t][:C_CAP_COVERAGE]
        cases[sid] = {
            "bearing": list(c["bearing_order"]),
            "gt_bearing": gt[sid] in c["tags"],
            "gt_degree": degree[gt[sid]],
            "c1_any": c1_any,
            "c1_callee": c1_callee,
            "c_silent_all": c["silent"],
        }
    return cases


def _hit(pool: list[str], sid: str, gt: dict[str, str]) -> bool:
    return gt[sid] in pool


def evaluate(a_name: str, A: dict[str, list[str]], B: dict[str, list[str]],
             cases: dict[str, dict], gt: dict[str, str]) -> dict:
    N = len(gt)
    blind = sorted(s for s in cases if not cases[s]["gt_bearing"] and cases[s]["gt_degree"] == 0)
    addr = N - len(blind)
    sids = sorted(gt)

    def rec(pool_fn, denom=sids):
        sizes, hits = [], 0
        for s in denom:
            pool = pool_fn(s)
            sizes.append(len(pool))
            hits += _hit(pool, s, gt)
        n = len(denom)
        return {"recall": hits / n, "hits": hits, "n": n,
                "size": statistics.mean(sizes) if sizes else 0.0}

    alone = {
        "A": rec(lambda s: A.get(s, [])[:5]),
        "B": rec(lambda s: B.get(s, [])[:5]),
        "C1_any": rec(lambda s: cases[s]["c1_any"]),
        "C1_callee": rec(lambda s: cases[s]["c1_callee"]),
    }
    union_fns = {
        "AB": lambda s: list(dict.fromkeys(A.get(s, [])[:5] + B.get(s, [])[:5])),
        "ABC_callee": lambda s: list(dict.fromkeys(
            A.get(s, [])[:5] + B.get(s, [])[:5] + cases[s]["c1_callee"])),
        "ABC_any": lambda s: list(dict.fromkeys(
            A.get(s, [])[:5] + B.get(s, [])[:5] + cases[s]["c1_any"])),
    }
    addr_sids = [s for s in sids if s not in blind]
    union = {k: rec(fn) for k, fn in union_fns.items()}
    # 剔盲区：只在可及子集上重计命中（盲区案的命中不计入分子）
    union_addr = {k: rec(fn, addr_sids) for k, fn in union_fns.items()}
    variants = {
        "AB": lambda s: [A.get(s, []), B.get(s, [])],
        "ABC_callee": lambda s: [A.get(s, []), B.get(s, []), cases[s]["c1_callee"]],
        "ABC_any": lambda s: [A.get(s, []), B.get(s, []), cases[s]["c1_any"]],
    }
    trunc = {}
    for vname, vf in variants.items():
        trunc[vname] = {}
        for rule in RULES:
            trunc[vname][rule] = {
                K: {"all": rec(lambda s, vf=vf, rule=rule, K=K: fuse(vf(s), rule, K)),
                    "addr": rec(lambda s, vf=vf, rule=rule, K=K: fuse(vf(s), rule, K),
                                [s for s in sids if s not in blind])}
                for K in KS}

    # 覆盖来源分布（A top-5 / B top-5 / C1_any 前 3）
    dist = Counter()
    dist_rows = defaultdict(list)
    for s in sids:
        key = "".join(k for k, lst in (("A", A), ("B", B)) if gt[s] in lst.get(s, [])[:5])
        if gt[s] in cases[s]["c1_any"]:
            key += "C"
        key = key or "none"
        dist[key] += 1
        dist_rows[key].append(s)
    # 融合先验序质量（各规则 K=8 池内顺序的 AC@k；仅看序，不代表终榜）
    prior = {}
    for vname, vf in variants.items():
        for rule in RULES:
            poolK = {s: fuse(vf(s), rule, 8) for s in sids}
            prior[f"{vname}|{rule}@K8"] = {
                f"ac@{k}": sum(gt[s] in poolK[s][:k] for s in sids) / N for k in (1, 3, 5)}

    misses = [{"session": s, "gt": gt[s], "gt_bearing": cases[s]["gt_bearing"],
               "gt_degree": cases[s]["gt_degree"],
               "in_A": gt[s] in A.get(s, [])[:5], "in_B": gt[s] in B.get(s, [])[:5],
               "in_C1_any": gt[s] in cases[s]["c1_any"]}
              for s in dist_rows.get("none", [])]
    return {"N": N, "blind_n": len(blind), "blind": blind, "alone": alone,
            "union": union, "union_addr": union_addr,
            "trunc": trunc, "dist": dict(dist), "prior": prior, "misses": misses}


def _pct(x: float) -> str:
    return f"{x:.1%}"


def print_report(a_name: str, r: dict) -> None:
    N = r["N"]
    print(f"\n===== A 路代理 = 零样本 {a_name}（n={N}；结构性盲区 {r['blind_n']} 案，"
          f"可及 {N - r['blind_n']} 案）=====")
    print("① 各路单独")
    for k, v in r["alone"].items():
        print(f"   {k:10s} recall={_pct(v['recall'])} ({v['hits']}/{N})  size={v['size']:.1f}")
    print("② 全并集（不截断）")
    for k, v in r["union"].items():
        ua = r["union_addr"][k]
        print(f"   {k:10s} recall={_pct(v['recall'])} ({v['hits']}/{N})  "
              f"size={v['size']:.1f}  剔盲区后={_pct(ua['recall'])} ({ua['hits']}/{ua['n']})")
    print("③ 截断到 K × 融合规则（召回；括号=平均池大小）")
    short = {"rrf": "rrf", "quota": "quota", "interleave": "ilv",
             "a_first": "a_first", "a_first_q": "a_first_q"}
    for vname in ("AB", "ABC_any"):
        print(f"   [{vname}]")
        print("   K   | " + " | ".join(f"{short[r]:>17s}" for r in RULES))
        for K in KS:
            cells = []
            for rule in RULES:
                x = r["trunc"][vname][rule][K]["all"]
                cells.append(f"{_pct(x['recall']):>9s} ({x['size']:4.1f})")
            print(f"   {K:<3d} | " + " | ".join(cells))
    print("④ 覆盖来源分布（GT 被哪些路看见；A/B 取 top-5，C1 取前 3）")
    for key in sorted(r["dist"], key=lambda k: (-r["dist"][k], k)):
        print(f"   {key:8s} {r['dist'][key]:3d} 案")
    print("⑤ 融合先验序质量（K=8 池内顺序的 AC@1/AC@3；非终榜）")
    for k, v in r["prior"].items():
        print(f"   {k:28s} AC@1={_pct(v['ac@1']):>6s}  AC@3={_pct(v['ac@3']):>6s}")
    print(f"⑥ 全并集 ABC_any 仍漏 {len(r['misses'])} 案：")
    for m in r["misses"]:
        flags = "".join(l if m[k] else "-" for k, l in
                        (("in_A", "A"), ("in_B", "B"), ("in_C1_any", "C")))
        print(f"   {m['session']} gt={m['gt']:20s} 带警={'Y' if m['gt_bearing'] else 'N'} "
              f"静态度={m['gt_degree']:2d} A/B/C={flags}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default=str(ROOT / "delta_rca/outputs/three_path_coverage.json"))
    args = ap.parse_args(argv)

    members, edges = load_inventory()
    baro_rows = _jsonl(BARO_RECORDS)
    classes = Counter(r.get("gt_class") for r in baro_rows)
    if set(classes) != {"SCORED"}:
        raise ValueError(f"gt_class 口径变化（预期全 SCORED）：{dict(classes)}")
    gt = {r["session_id"]: r["gt_target"] for r in baro_rows}
    B = load_ranking(BARO_RECORDS)
    cases = build_cases(gt, members, edges)
    missing = sorted(set(gt) - set(cases))
    if missing:
        raise ValueError(f"告警包缺失：{missing[:5]}")

    out = {"gt_source": str(BARO_RECORDS.relative_to(ROOT)), "N": len(gt),
           "quota": QUOTA, "C_SILENT_CAP": C_CAP_COVERAGE, "backbones": {}}
    for a_name, rel in ZS_RUNS.items():
        A = load_ranking(ROOT / "outputs" / rel / "run_records.jsonl")
        r = evaluate(a_name, A, B, cases, gt)
        out["backbones"][a_name] = r
        print_report(a_name, r)
    if OURS_A1_RECORDS.exists():
        A = load_ranking(OURS_A1_RECORDS, key="a1_entity_projection")
        r = evaluate("OursA1(M3)", A, B, cases, gt)
        out["backbones"]["OursA1(M3)"] = r
        print_report("OursA1(M3)", r)

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n===== 汇总（行 = A 路代理；并集 = A/B 各取 top-5 全并，ABC 再并 C1 前 3）=====")
    hdr = ("A 路代理", "A单独", "AB并集", "ABC并集", "AB@8 a_first", "AB@8 ilv",
           "剔盲区AB", "剔盲区ABC")
    print("   " + f"{hdr[0]:14s}" + "".join(f"{h:>14s}" for h in hdr[1:]))
    for name, r in out["backbones"].items():
        u, ua, t = r["union"], r["union_addr"], r["trunc"]
        cells = [f"{_pct(r['alone']['A']['recall'])} ({r['alone']['A']['hits']})",
                 f"{_pct(u['AB']['recall'])} ({u['AB']['hits']},{u['AB']['size']:.1f})",
                 f"{_pct(u['ABC_any']['recall'])} ({u['ABC_any']['hits']},{u['ABC_any']['size']:.1f})",
                 _pct(t["AB"]["a_first"][8]["all"]["recall"]),
                 _pct(t["AB"]["interleave"][8]["all"]["recall"]),
                 f"{_pct(ua['AB']['recall'])} ({ua['AB']['hits']})",
                 f"{_pct(ua['ABC_any']['recall'])} ({ua['ABC_any']['hits']})"]
        print("   " + f"{name:14s}" + "".join(f"{c:>14s}" for c in cells))
    print(f"\n[写出] {args.json}")


if __name__ == "__main__":
    main()
