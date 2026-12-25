"""第二层机制缺口审计（delta_rca/eval；零 LLM、不查 Prom / ES；读 GT 只出计数、不逐案读）。

问题：一次过堂排错的案，第二层欠的是什么——候选不全、事实不充分、方向证据缺失，还是事实都摆在表里而模型没用上。
第二层自己的尺度是「充分、无偏的客观事实 + 合理候选」，所以每个错案按「表里对真因有什么」归类，不按「哪条规则能排对」归类。

一行的硬事实（定义里没有经验数）：
  触 0          健康量表在故障窗落到 0（表里 [reached 0]）
  从零出现      基线窗为 0、故障窗出现（表里 [from 0]）
  离开基线范围  一条指标序列的故障窗均值落到基线窗出现过的取值范围 [最小值, 最大值] 之外
一行只有「没离开基线范围的可比变化」记作软变化：变化量再大，也没出过基线见过的取值。

归类（每案取第一个成立的）：
  A_not_in_table         真因不在表里（第一层没提名、第二层也没补进）
  B_no_hard_fact         真因在表里，但它的行没有硬事实
  D_direction_visible    真因有硬事实，被选中者 → 真因 有变化了的调用边，且在渲染出的表里看得见
  C_direction_missing    其余：真因有硬事实，但表里看不见被选中者指向它的调用边
对照 = 排对的案里真因对第 2 名（同一套计数）。只数、不判；输出里没有案号。
每案先出一份特征（事实等级、幅度名次、相连方向、调用拓扑、角色、是不是第二层补进的、故障族），再按特征交叉计数。

数据：第二层产物 + 它的遥测缓存（取基线窗原始序列；与「谁先变」核对同一套配对办法）+ 一次第三层运行。
用法：
  .venv/bin/python delta_rca/eval/stage2_gap_audit.py [--stage2-dir delta_rca/outputs/stage2_m3_gen_v6] \\
      [--run delta_rca/outputs/stage3_m3_gen_v6_llm]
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

from delta_rca.adapter import load_adapter                                    # noqa: E402
from delta_rca.eval.common import BARO_RECORDS, _jsonl                   # noqa: E402
from delta_rca.eval.inspected_cases import inspected_as_of                    # noqa: E402
from delta_rca.eval.onset_order_check import _finites, matched_series         # noqa: E402
from delta_rca.policy import ZERO_DIP                                         # noqa: E402
from delta_rca.stage2_distill.distill import distill_case                     # noqa: E402
from delta_rca.stage2_distill.table import _calls_cell                        # noqa: E402

MIN_POINTS = 2                        # 每个窗口最少样本点数（与第二层工程护栏同值）
SPLITS = ("没读过", "读过")
ROW_CLASSES = ("zd", "from0", "left", "other", "soft", "unknown", "none")
CLASS_LABEL = {"zd": "触 0", "from0": "从零出现", "left": "离开基线范围", "other": "只有日志/调用面的计数变化",
               "soft": "软漂移（没出基线范围）", "unknown": "说不清（缓存对不上）", "none": "没有自身变化"}
NO_FACT = ("soft", "unknown", "none")
GAPS = ("A_not_in_table", "B_no_hard_fact", "C_direction_missing", "D_direction_visible")
GAP_LABEL = {"A_not_in_table": "A 候选不全（真因不在表里）", "B_no_hard_fact": "B 事实不充分（真因行没有硬事实）",
             "C_direction_missing": "C 方向证据缺失", "D_direction_visible": "D 方向证据在表里"}
REL_LABEL = {"ab": "对方→真因", "ba": "真因→对方", "both": "双向", "none": "不直接相连"}
INDIRECT_LABEL = {"two_hop": "隔一跳相连", "shared_callee": "调用同一个下游", "shared_caller": "被同一个上游调用",
                  "unrelated": "在变化了的调用边上无关"}
TOPO_LABEL = {"calls": "对方调用真因（这条边没变化）", "called_by": "真因调用对方",
              "two_hop": "隔一跳相连", "shared_callee": "调用同一个下游", "unrelated": "两跳内无关"}
ROLE_LABEL = {"business": "业务", "platform": "平台", "infra": "基础设施"}
FEATURES = ("gap", "top5", "gt_cls", "other_cls", "mag", "rel", "visible", "indirect", "topo", "gt_mag_rank",
            "largest_selected", "s1", "role_pair", "gt_added", "other_added", "gt_n_left", "other_n_left", "gt_n_fz",
            "other_n_fz", "gt_rank_z", "other_rank_z", "gt_cv", "other_cv", "gt_callers", "other_callees", "family")
CV_BUCKETS = ("<=0.1", "<=0.5", "<=1", ">1")
CV_LABEL = {"<=0.1": "基线很稳（波动 ≤ 水平的 1 成）", "<=0.5": "波动 1~5 成", "<=1": "波动 5 成~1 倍", ">1": "波动超过水平",
            "none": "没有可比的指标序列"}
Z_RANKS = ("1", "2", "3", "4+", "none")
Z_LABEL = {"1": "第 1", "2": "第 2", "3": "第 3", "4+": "第 4 及以后", "none": "没有可比的指标序列"}
N_CALL_LABEL = {"0": "0 个", "1": "1 个", "2": "2 个", "3+": "3 个及以上"}
MISSING_LABEL = {"not_candidate": "清单声明它不是候选", "no_fact": "没有任何变化了的事实（没有资格）",
                 "below_cut": "有资格，但排在补盲预算之外"}


def left_range(base: list, fault: list, *, min_points: int = MIN_POINTS) -> bool | None:
    """故障窗均值是否落到基线窗出现过的取值范围之外；基线点数不足或故障窗没有有限值时说不清（None）。"""
    noise = series_noise(base, fault, min_points=min_points)
    return None if noise is None else noise["left"]


def series_noise(base: list, fault: list, *, min_points: int = MIN_POINTS) -> dict | None:
    """一条对得上缓存的指标序列的噪声面：水平（基线均值）、基线标准差、相对波动（标准差 ÷ |水平|）、
    以基线标准差计的变化量（|均值差| ÷ 基线标准差；基线完全平稳时为 None）、故障窗均值有没有离开基线范围。
    基线点数不足或故障窗没有有限值时返回 None。定义里没有经验数。"""
    bv, fv = _finites(base), _finites(fault)
    if len(bv) < min_points or not fv:
        return None
    mean_b = sum(bv) / len(bv)
    var = sum((v - mean_b) ** 2 for v in bv) / (len(bv) - 1)
    std = var ** 0.5
    mean_f = sum(fv) / len(fv)
    return {"level": abs(mean_b), "std": std, "cv": std / abs(mean_b) if mean_b else None,
            "z_std": abs(mean_f - mean_b) / std if std > 0 else None,
            "left": not (min(bv) <= mean_f <= max(bv))}


def row_facts(c: dict, metrics: dict) -> dict:
    """一行的事实面：cls 取第一个成立的（触 0 → 从零出现 → 离开基线范围 → 只有非指标的可比变化 → 软漂移 → 说不清 → 没有）；
    n_left / n_within / n_unknown = 可比指标变化里离开基线范围 / 没离开 / 缓存对不上的条数；n_other = 非指标的可比变化条数；
    max_fin = 可比变化的最大幅度（触 0 与从零出现不在一个尺度上，不计）；
    top = 现行尺子下幅度最大的那条可比指标变化的噪声面；max_z = 以基线标准差计的最大变化量（都没有可比序列时为 None）。"""
    own = c.get("own_deltas") or []
    n_zd = sum(1 for s in own if s.get("status") == ZERO_DIP)
    n_fz = sum(1 for s in own if s.get("from_zero"))
    fin = [s for s in own if s.get("status") != ZERO_DIP and not s.get("from_zero")]
    n_left = n_within = n_unknown = n_other = 0
    top, zs = None, []
    for s in fin:
        if s.get("modality") != "metric":
            n_other += 1
            continue
        ser = matched_series(metrics, c["service"], s)
        noise = series_noise(ser.get("base") or [], ser.get("fault") or []) if ser else None
        if noise is None:
            n_unknown += 1
            continue
        n_left += int(noise["left"])
        n_within += int(not noise["left"])
        if noise["z_std"] is not None:
            zs.append(noise["z_std"])
        mag = abs(float(s.get("magnitude") or 0.0))
        if top is None or mag > top["magnitude"]:
            top = {"signal": s["signal"], "magnitude": mag, **noise}
    if n_zd:
        cls = "zd"
    elif n_fz:
        cls = "from0"
    elif n_left:
        cls = "left"
    elif n_other:
        cls = "other"
    elif n_within:
        cls = "soft"
    elif n_unknown:
        cls = "unknown"
    else:
        cls = "none"
    mags = [abs(float(s["magnitude"])) for s in fin if s.get("magnitude") is not None]
    return {"cls": cls, "n_zd": n_zd, "n_fz": n_fz, "n_left": n_left, "n_within": n_within, "n_unknown": n_unknown,
            "n_other": n_other, "n_changed": len(own), "max_fin": max(mags, default=0.0), "top": top,
            "max_z": max(zs) if zs else None}


def moved_edge_up(e: dict) -> bool:
    """变化了的调用边里，报错边只看升高（与第二层补盲同口径）；延迟边升降都算。"""
    return e.get("kind") != "error" or (e.get("fault") or 0) > (e.get("base") or 0)


def relation(edges: list[dict], a: str, b: str) -> str:
    """a→b / b→a 两个方向上有没有变化了的调用边：ab / ba / both / none。"""
    ab = any(e["caller"] == a and e["callee"] == b and moved_edge_up(e) for e in edges)
    ba = any(e["caller"] == b and e["callee"] == a and moved_edge_up(e) for e in edges)
    return "both" if ab and ba else "ab" if ab else "ba" if ba else "none"


def edge_visible(doc: dict, caller: str, callee: str) -> bool:
    """caller→callee 这条边在渲染出的表里看不看得见（被调用边字符预算从尾部截掉的看不见）。"""
    by = {c["service"]: c for c in doc["candidates"]}
    if caller not in by or callee not in by:
        return False
    pool = set(doc["pool_services"])
    return (f"{caller}->" in _calls_cell(by[callee], doc, pool, "in")
            or f"->{callee}" in _calls_cell(by[caller], doc, pool, "out"))


def indirect(edges: list[dict], a: str, b: str) -> str:
    """a 与 b 没有直接相连的变化调用边时，看间接关系：隔一跳（a→X→b 或 b→X→a）/ 调用同一个下游 / 被同一个上游调用 / 无关。"""
    out: dict[str, set] = {}
    inn: dict[str, set] = {}
    for e in edges:
        if moved_edge_up(e):
            out.setdefault(e["caller"], set()).add(e["callee"])
            inn.setdefault(e["callee"], set()).add(e["caller"])
    if (out.get(a, set()) & inn.get(b, set())) or (out.get(b, set()) & inn.get(a, set())):
        return "two_hop"
    if out.get(a, set()) & out.get(b, set()):
        return "shared_callee"
    if inn.get(a, set()) & inn.get(b, set()):
        return "shared_caller"
    return "unrelated"


def topo_rel(topo: set, a: str, b: str) -> str:
    """调用拓扑（不看变没变）上 a 与 b 的关系：calls = a 调用 b；called_by = b 调用 a；
    two_hop = a→X→b 或 b→X→a；shared_callee = 调用同一个下游；unrelated = 两跳内无关。"""
    out: dict[str, set] = {}
    inn: dict[str, set] = {}
    for caller, callee in topo:
        out.setdefault(caller, set()).add(callee)
        inn.setdefault(callee, set()).add(caller)
    if b in out.get(a, set()):
        return "calls"
    if a in out.get(b, set()):
        return "called_by"
    if (out.get(a, set()) & inn.get(b, set())) or (out.get(b, set()) & inn.get(a, set())):
        return "two_hop"
    if out.get(a, set()) & out.get(b, set()):
        return "shared_callee"
    return "unrelated"


def _cv_bucket(top: dict | None) -> str:
    """现行尺子下幅度最大那条可比指标变化的基线相对波动（标准差 ÷ 水平）分桶；分桶只为了计数，不是判决门槛。"""
    if not top or top.get("cv") is None:
        return "none"
    cv = top["cv"]
    return "<=0.1" if cv <= 0.1 else "<=0.5" if cv <= 0.5 else "<=1" if cv <= 1 else ">1"


def _rank_z(facts: dict, f: dict) -> str:
    """这一行按「以基线标准差计的最大变化量」在表里的名次（大者在前；没有可比序列的行不参与比较）。"""
    if f.get("max_z") is None:
        return "none"
    rank = 1 + sum(1 for x in facts.values() if (x.get("max_z") or 0.0) > f["max_z"])
    return str(rank) if rank <= 3 else "4+"


def _bucket(n: int) -> str:
    """条数分桶：0 / 1 / 2 / 3+（不设经验数，只为了交叉表不散）。"""
    return str(n) if n <= 2 else "3+"


def _best_rank(c: dict) -> int | None:
    rk = (c.get("stage1") or {}).get("rank") or {}
    vals = [rk[p] for p in ("A", "B") if rk.get(p)]
    return min(vals) if vals else None


def _s1_cmp(by: dict, gt: str, other: str) -> str:
    """第一层名次相比（A、B 两路里较好的那个；第二层补进来的没有名次）。"""
    rg, ro = _best_rank(by[gt]), _best_rank(by[other])
    if rg is None and ro is None:
        return "neither"
    if ro is None:
        return "gt_only"
    if rg is None:
        return "other_only"
    return "gt_better" if rg < ro else "other_better" if ro < rg else "tie"


def _features(case: dict, gt: str, other: str, *, right: bool, facts: dict, doc: dict, topo: set, top_k: int) -> dict:
    """真因对一个候选（排错案的被选中者 / 排对案的第 2 名）的特征；真因不在表里时只有 gap 与 family。"""
    cands = doc["candidates"]
    by = {c["service"]: c for c in cands}
    edges = doc.get("active_edges") or []
    fg, fo = facts[gt], facts[other]
    rel = relation(edges, other, gt)
    visible = edge_visible(doc, other, gt)
    rank = 1 + sum(1 for f in facts.values() if f["max_fin"] > fg["max_fin"])
    top = max(f["max_fin"] for f in facts.values())
    largest = (sorted((s for s in facts if facts[s]["max_fin"] == top), key=lambda s: (s != other, s))[0]
               if top else None)
    return {
        "gap": "B_no_hard_fact" if fg["cls"] in NO_FACT
               else "D_direction_visible" if visible else "C_direction_missing",
        "top5": "in" if gt in (case.get("ranking") or [])[:top_k] else "out",
        "gt_cls": fg["cls"], "other_cls": fo["cls"],
        "mag": "other_bigger" if fo["max_fin"] > fg["max_fin"] else "gt_bigger" if fg["max_fin"] > fo["max_fin"] else "equal",
        "rel": rel, "visible": "yes" if visible else "no",
        "indirect": indirect(edges, other, gt) if rel == "none" else None,
        "topo": topo_rel(topo, other, gt) if rel == "none" else None,
        "gt_mag_rank": str(rank) if rank <= 3 else "4+",
        "largest_selected": "n/a" if largest is None else "yes" if largest == other else "no",
        "s1": _s1_cmp(by, gt, other),
        "role_pair": f"{by[gt]['role']}->{by[other]['role']}",
        "gt_added": "yes" if by[gt]["stage2_added"] else "no",
        "other_added": "yes" if by[other]["stage2_added"] else "no",
        "gt_n_left": _bucket(fg["n_left"]), "other_n_left": _bucket(fo["n_left"]),
        "gt_n_fz": _bucket(fg["n_fz"]), "other_n_fz": _bucket(fo["n_fz"]),
        "gt_rank_z": _rank_z(facts, fg), "other_rank_z": _rank_z(facts, fo),
        "gt_cv": _cv_bucket(fg["top"]), "other_cv": _cv_bucket(fo["top"]),
        "gt_top": (fg["top"] or {}).get("signal"), "other_top": (fo["top"] or {}).get("signal"),
        "gt_callers": _bucket(len({e["caller"] for e in by[gt]["edges_in_new"] if moved_edge_up(e)})),
        "other_callees": _bucket(len({e["callee"] for e in by[other]["edges_out_new"] if moved_edge_up(e)})),
        "family": case.get("family") or "?",
    }


def audit(cases: list[dict], gt: dict[str, str], *, top_k: int = 5) -> dict:
    """cases：每案 {session_id, stage2, metrics, ranking[, family][, topo]}。
    返回：recs = 每案一条（哪一栏、哪张表、特征、真因与对方的行位；不带案号）；error / right = 两栏的特征计数（键 形如 gap:C_direction_missing）；
    pos = 行位计数；rows / rows_src / unmatched = 全表行的事实面（不看真因）；family = 按故障族的错 / 总。只数、不判。"""
    seen = inspected_as_of()
    res: dict = {"recs": [], "rows": Counter(), "rows_src": {"stage1": Counter(), "added": Counter()}, "unmatched": Counter(),
                 "error": {s: Counter() for s in SPLITS}, "right": {s: Counter() for s in SPLITS},
                 "pos": {t: {s: Counter() for s in SPLITS} for t in ("error", "right")},
                 "family": {"error": Counter(), "total": Counter()}}
    for case in cases:
        sid = case["session_id"]
        doc, g = case["stage2"], gt[sid]
        side = "读过" if sid in seen else "没读过"
        cands = doc["candidates"]
        facts = {c["service"]: row_facts(c, case.get("metrics") or {}) for c in cands}
        for c in cands:
            f = facts[c["service"]]
            res["rows"][f["cls"]] += 1
            res["rows_src"]["added" if c["stage2_added"] else "stage1"][f["cls"]] += 1
            res["unmatched"]["comparable_metric"] += f["n_left"] + f["n_within"] + f["n_unknown"]
            res["unmatched"]["unknown"] += f["n_unknown"]
        fam = case.get("family")
        if fam:
            res["family"]["total"][fam] += 1
        rk = case.get("ranking") or []
        row_no = {c["service"]: i + 1 for i, c in enumerate(cands)}
        if g not in facts:
            res["family"]["error"][fam] += int(bool(fam))
            res["recs"].append({"side": side, "table": "error", "gap": "A_not_in_table", "family": fam})
            continue
        right = bool(rk) and rk[0] == g
        table = "right" if right else "error"
        other = rk[1] if right else (rk[0] if rk else None)
        rec = {"side": side, "table": table, "family": fam, "gt_row": row_no[g]}
        res["recs"].append(rec)
        res["pos"][table][side][f"gt_row:{row_no[g]}"] += 1
        if not right and fam:
            res["family"]["error"][fam] += 1
        if not right and other is not None and other not in facts:
            res["error"][side]["other:not_in_table"] += 1
        if other is None or other not in facts:
            continue
        rec["other_row"] = row_no[other]
        rec.update(_features(case, g, other, right=right, facts=facts, doc=doc,
                             topo=case.get("topo") or set(), top_k=top_k))
        res["pos"][table][side][f"other_row:{row_no[other]}"] += 1
    for rec in res["recs"]:
        cnt = res[rec["table"]][rec["side"]]
        for key in FEATURES:
            if rec.get(key) is not None:
                cnt[f"{key}:{rec[key]}"] += 1
    return res


def missing_reason(stage1_doc: dict, telemetry: dict, gt: str, *, members: list[str], roles: dict[str, str],
                   cand_flags: dict[str, bool], k_max: int, adapter=None) -> str:
    """真因不在表里时，第二层为什么没把它补进来（评价侧复用第二层同一份代码、只在内存里算，不改任何产物）：
    not_candidate = 清单声明它不是候选；no_fact = 没有任何变化了的事实，没有资格；
    below_cut = 有资格，但排在补盲预算之外。重算结果说它本该在表里时直接报错（存档与现行代码不一致）。"""
    if not cand_flags.get(gt, True):
        return "not_candidate"
    full = distill_case(stage1_doc, telemetry, members, roles, cand_flags, k_max=len(members), adapter=adapter)
    pool = full["pool_services"]
    if gt not in pool:
        return "no_fact"
    cut = k_max - full["stage1_k"]
    if pool.index(gt) - full["stage1_k"] < cut:
        raise ValueError("真因按现行代码本该进表，但存档的第二层产物里没有它：请重新生成第二层产物后再核对")
    return "below_cut"


def _families() -> dict[str, str]:
    gt_dir = ROOT / "data/ground-truth"
    return {p.name.split("__", 1)[0]: p.name.split("__", 1)[1] for p in sorted(gt_dir.iterdir()) if "__" in p.name}


def _n(cnt: Counter, key: str) -> int:
    return cnt.get(key, 0)


def _cls_line(cnts: list[Counter], who: str) -> str:
    tot = sum(_n(c, f"{who}_cls:{k}") for c in cnts for k in ROW_CLASSES)
    parts = " / ".join(f"{CLASS_LABEL[k]} {sum(_n(c, f'{who}_cls:{k}') for c in cnts)}" for k in ROW_CLASSES)
    return f"{parts}（共 {tot}）"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage2-dir", default="delta_rca/outputs/stage2_m3_gen_v6")
    ap.add_argument("--run", default="delta_rca/outputs/stage3_m3_gen_v6_llm")
    a = ap.parse_args(argv)
    s2 = ROOT / a.stage2_dir
    cfg = json.loads((s2 / "config.json").read_text(encoding="utf-8"))
    cache = ROOT / cfg["telemetry_cache"]
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    fam = _families()
    recs = {r["session_id"]: r for r in _jsonl(ROOT / a.run / "run_records.jsonl")}
    cases = []
    for p in sorted(s2.glob("session-*.json")):
        sid = p.stem
        if sid not in gt or sid not in recs:
            continue
        tel = json.loads((cache / p.name).read_text(encoding="utf-8"))
        topo = {tuple(k.split("->", 1)) for part in ("client_edges", "edge_metrics") for k in (tel.get(part) or {}) if "->" in k}
        cases.append({"session_id": sid, "stage2": json.loads(p.read_text(encoding="utf-8")), "telemetry": tel,
                      "metrics": tel.get("metrics") or {}, "ranking": list(recs[sid].get("ranking") or []),
                      "family": fam.get(sid, "?"), "topo": topo})
    res = audit(cases, gt)

    # A 类：第二层为什么没把真因补进来（复用第二层代码，只在内存里重算）
    adp = load_adapter(None)
    members, roles, flags, _ = adp.load_inventory()
    s1_dir = ROOT / cfg["stage1_dir"]
    why: Counter = Counter()
    for case in cases:
        if gt[case["session_id"]] not in {c["service"] for c in case["stage2"]["candidates"]}:
            s1_doc = json.loads((s1_dir / f"{case['session_id']}.json").read_text(encoding="utf-8"))
            why[missing_reason(s1_doc, case["telemetry"], gt[case["session_id"]], members=members, roles=roles,
                               cand_flags=flags, k_max=cfg["k_max"], adapter=adp)] += 1

    n_err = sum(sum(_n(res["error"][s], f"gap:{g}") for g in GAPS) for s in SPLITS)
    n_right = sum(res["pos"]["right"][s][k] for s in SPLITS for k in res["pos"]["right"][s] if k.startswith("gt_row:"))
    print(f"===== 第二层机制缺口审计：{a.stage2_dir} × {a.run}（{len(cases)} 案；一次过堂排对 {n_right}、排错 {n_err}）=====")
    rows, un = res["rows"], res["unmatched"]
    n_rows = sum(rows.values())
    print(f"① 全表 {n_rows} 行的事实面（不看真因）：" + " / ".join(f"{CLASS_LABEL[k]} {rows[k]}（{rows[k] / n_rows:.1%}）" for k in ROW_CLASSES))
    for src, name in (("stage1", "第一层候选行"), ("added", "第二层补进行")):
        c = res["rows_src"][src]
        n = sum(c.values())
        hard = sum(c[k] for k in ("zd", "from0", "left"))
        print(f"   {name} {n} 行：有硬事实 {hard}（{hard / n:.1%}）；只有软漂移 / 说不清 / 没有自身变化 "
              f"{c['soft'] + c['unknown'] + c['none']}（{(c['soft'] + c['unknown'] + c['none']) / n:.1%}）")
    print(f"   可比指标变化 {un['comparable_metric']} 条，其中缓存对不上的 {un['unknown']} 条"
          f"（{un['unknown'] / max(1, un['comparable_metric']):.1%}）")
    print("② 错案归类（括号里是 没读过 / 读过）：")
    for g in GAPS:
        parts = " / ".join(f"{_n(res['error'][s], f'gap:{g}')}" for s in SPLITS)
        print(f"   {GAP_LABEL[g]}：{sum(_n(res['error'][s], f'gap:{g}') for s in SPLITS)}（{parts}）")
    print("   排错案里真因的位置：前 5 名内 "
          f"{sum(_n(res['error'][s], 'top5:in') for s in SPLITS)} / 前 5 名外 {sum(_n(res['error'][s], 'top5:out') for s in SPLITS)}")
    print(f"   A 类原因：" + " / ".join(f"{MISSING_LABEL[k]} {v}" for k, v in sorted(why.items())))
    err = [res["error"][s] for s in SPLITS]
    print("③ 错案里真因对被选中者（真因不在表里的不进）：")
    print("   真因行：" + _cls_line(err, "gt"))
    print("   被选中者行：" + _cls_line(err, "other"))
    _pairs("error", res)
    print("④ 对照：排对的案里真因对第 2 名（同一套计数）：")
    rig = [res["right"][s] for s in SPLITS]
    print("   真因行：" + _cls_line(rig, "gt"))
    print("   第 2 名行：" + _cls_line(rig, "other"))
    _pairs("right", res)
    print("⑤ 位置（括号里是 没读过 / 读过）：")
    for table, name, who in (("error", "排错案", "被选中者"), ("right", "排对案", "第 2 名")):
        for what in ("gt_row", "other_row"):
            keys = sorted({k for s in SPLITS for k in res["pos"][table][s] if k.startswith(what + ":")},
                          key=lambda k: int(k.split(":")[1]))
            parts = ", ".join(f"第 {k.split(':')[1]} 行 {sum(_n(res['pos'][table][s], k) for s in SPLITS)}" for k in keys)
            print(f"   {name}里{'真因' if what == 'gt_row' else who}在表里的行位：{parts}")
    fam_e, fam_t = res["family"]["error"], res["family"]["total"]
    print("⑥ 按故障族（错 / 总）：" + "、".join(f"{k} {fam_e[k]}/{fam_t[k]}" for k in sorted(fam_t, key=lambda k: (-fam_e[k], k))))
    print("⑦ 交叉（每格 = 合计（没读过 / 读过））：")
    recs = res["recs"]
    _cross("错案：归类 × 真因行事实等级", recs, "error", "gap", "gt_cls", GAP_LABEL, CLASS_LABEL, GAPS, ROW_CLASSES)
    _cross("对照：归类 × 真因行事实等级（第 2 名指向真因的调用边看没看见）", recs, "right", "gap", "gt_cls",
           GAP_LABEL, CLASS_LABEL, GAPS, ROW_CLASSES)
    pairs = sorted({r["role_pair"] for r in recs if r.get("role_pair")})
    pair_label = {p: "→".join(ROLE_LABEL.get(x, x) for x in p.split("->")) for p in pairs}
    _cross("错案：归类 × 真因角色→被选中者角色", recs, "error", "gap", "role_pair", GAP_LABEL, pair_label, GAPS, tuple(pairs))
    _cross("对照：归类 × 真因角色→第 2 名角色", recs, "right", "gap", "role_pair", GAP_LABEL, pair_label, GAPS, tuple(pairs))
    for table, name in (("error", "错案"), ("right", "对照")):
        _cross(f"{name}：真因按自身幅度在表里的名次 × 真因行事实等级", recs, table, "gt_mag_rank", "gt_cls",
               RANK_LABEL, CLASS_LABEL, RANKS, ROW_CLASSES)
        _cross(f"{name}：真因是不是第二层补进的 × 真因行事实等级", recs, table, "gt_added", "gt_cls",
               ADDED_LABEL, CLASS_LABEL, ("no", "yes"), ROW_CLASSES)
        _cross(f"{name}：对方是不是第二层补进的 × 真因行事实等级", recs, table, "other_added", "gt_cls",
               ADDED_LABEL, CLASS_LABEL, ("no", "yes"), ROW_CLASSES)
        _cross(f"{name}：真因离开基线范围的自身信号条数 × 对方的条数", recs, table, "gt_n_left", "other_n_left",
               N_LABEL, N_LABEL, ("0", "1", "2", "3+"), ("0", "1", "2", "3+"))
    _cross("错案·方向证据缺失：两人在调用拓扑上的关系 × 真因行事实等级",
           [r for r in recs if r.get("gap") == "C_direction_missing"], "error", "topo", "gt_cls",
           TOPO_LABEL, CLASS_LABEL, tuple(TOPO_LABEL), ROW_CLASSES)
    top_fam = [k for k, v in fam_e.most_common() if v >= 2]
    _cross("错案 ≥ 2 的故障族 × 归类", recs, "error", "family", "gap", {k: k for k in top_fam}, GAP_LABEL, top_fam, GAPS)
    print("⑧ 机制诊断（每格 = 合计（没读过 / 读过））：")
    for table, name, who in (("error", "错案", "被选中者"), ("right", "对照", "第 2 名")):
        _cross(f"{name}：真因按「自身最大变化 ÷ 基线标准差」在表里的名次 × 真因行事实等级（现行尺子的名次见 ⑦）",
               recs, table, "gt_rank_z", "gt_cls", Z_LABEL, CLASS_LABEL, Z_RANKS, ROW_CLASSES)
        _cross(f"{name}：真因行最大变化那条信号的基线波动 × {who}行的基线波动", recs, table, "gt_cv", "other_cv",
               CV_LABEL, CV_LABEL, CV_BUCKETS + ("none",), CV_BUCKETS + ("none",))
    _cross("错案·方向证据缺失：真因行有几个调用方的边变了（含池外）× 被选中者行有几个被调方的边变了",
           [r for r in recs if r.get("gap") == "C_direction_missing"], "error", "gt_callers", "other_callees",
           N_CALL_LABEL, N_CALL_LABEL, ("0", "1", "2", "3+"), ("0", "1", "2", "3+"))
    for table, who in (("error", "被选中者"), ("right", "第 2 名")):
        for key, name in (("gt_top", "真因行"), ("other_top", f"{who}行")):
            cnt = Counter(r[key] for r in recs if r["table"] == table and r.get(key))
            print(f"   {table}·{name}现行尺子下幅度最大的信号（前 12）：" +
                  "、".join(f"{k} {v}" for k, v in cnt.most_common(12)))


RANK_LABEL = {"1": "真因幅度第 1", "2": "真因幅度第 2", "3": "真因幅度第 3", "4+": "真因幅度第 4 及以后"}
RANKS = ("1", "2", "3", "4+")
N_LABEL = {"0": "0 条", "1": "1 条", "2": "2 条", "3+": "3 条及以上"}
ADDED_LABEL = {"no": "第一层候选", "yes": "第二层补进的"}


def _cross(title: str, recs: list[dict], table: str, row_key: str, col_key: str,
           row_label: dict, col_label: dict, rows: tuple, cols: tuple) -> None:
    """打印一张交叉表：行 × 列，每格 = 合计（没读过 / 读过）；只出计数，不出案号。"""
    print(f"   {title}")
    for r in rows:
        cells = []
        for c in cols:
            hit = [x for x in recs if x["table"] == table and x.get(row_key) == r and x.get(col_key) == c]
            if hit:
                a = sum(1 for x in hit if x["side"] == "没读过")
                cells.append(f"{col_label.get(c, c)} {len(hit)}（{a} / {len(hit) - a}）")
        if cells:
            print(f"      {row_label.get(r, r)}：" + "；".join(cells))


def _pairs(table: str, res: dict) -> None:
    """一张配对表的计数（括号里是 没读过 / 读过）。"""
    cnts = [res[table][s] for s in SPLITS]
    mag = {"other_bigger": "对方更大", "gt_bigger": "真因更大", "equal": "相同"}
    s1 = {"gt_better": "真因更好", "other_better": "对方更好", "tie": "相同", "gt_only": "只有真因有名次",
          "other_only": "只有对方有名次", "neither": "都没有名次"}
    largest = {"yes": "是", "no": "否", "n/a": "表里没有可比变化的行"}
    for key, label in (("mag", mag), ("rel", REL_LABEL), ("visible", {"yes": "看得见", "no": "看不见"}),
                       ("indirect", INDIRECT_LABEL), ("largest_selected", largest), ("s1", s1)):
        parts = " / ".join(f"{label[k]} {sum(_n(c, f'{key}:{k}') for c in cnts)}"
                           f"（{_n(cnts[0], f'{key}:{k}')} / {_n(cnts[1], f'{key}:{k}')}）"
                           for k in label if any(_n(c, f"{key}:{k}") for c in cnts))
        if parts:
            print(f"   {key}: {parts}")


if __name__ == "__main__":
    main()
