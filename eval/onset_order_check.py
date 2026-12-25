"""信号级「谁先变」离线核对（delta_rca/eval；零 LLM、不查 Prom / ES；读 GT 只出计数）。

问题：第二层的事实表里与先后有关的只有「告警时间」一列，而「谁先告警」已核实分不开真因。这里核对信号级的「谁先变」
分不分得开——分得开才值得把「每个服务第一次离开基线范围的时间」补进表，分不开就不补。只数、不判，不逐案读。

「先变」的定义（不引入任何经验数）：一条序列在基线窗里出现过的取值范围是 [最小值, 最大值]；故障窗里第一个落到这个
范围之外、并且连着 persist 个点都在范围之外的点，记为这条序列的变化起点（第几个采样点 × 采样步长）。
一个服务的起点 = 它自身发生变化的信号里最早的那个。

数据：第二层蒸馏留下的原始序列缓存（stage2_telemetry_cache_rt1，与当前主线表同源——逐条核对过基线 / 故障窗均值）。
已知边界：缓存只存取值不存时间戳，序列中间缺了点时「第几个点」只是时间的下界；比较双方有序列缺点的对单列（可靠 = 双方都不缺）。

用法：
  .venv/bin/python delta_rca/eval/onset_order_check.py [--stage2-dir delta_rca/outputs/stage2_m3_gen_v4] \\
      [--cache-dir delta_rca/outputs/stage2_telemetry_cache_rt1] [--run delta_rca/outputs/stage3_m3_gen_v4p_llm]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.eval.common import BARO_RECORDS, _jsonl                        # noqa: E402
from delta_rca.eval.inspected_cases import inspected_as_of                            # noqa: E402

STEP_S = 15                        # 第二层拉序列的采样步长（stage2_distill.fetch.PromClient 的默认 step）
MIN_POINTS = 2                     # 每个窗口最少样本点数（与第二层工程护栏同值）
SPLITS = ("没读过", "读过")


def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _finites(vals) -> list[float]:
    return [float(v) for v in vals if _finite(v)]


def series_onset(base: list, fault: list, *, persist: int = 1, min_points: int = MIN_POINTS) -> dict:
    """一条序列的变化起点：{"onset_s": 秒数或 None, "why": "ok" | "never_left" | "base_short", "n_fault": 故障窗有限点数}。
    故障窗里缺的点（非有限值）不知道取值是多少，按「说不清连不连」处理：打断连续。"""
    bv = _finites(base)
    if len(bv) < min_points:
        return {"onset_s": None, "why": "base_short", "n_fault": len(_finites(fault))}
    lo, hi = min(bv), max(bv)
    start = run = 0
    for i, raw in enumerate(fault):
        if not _finite(raw):
            start = run = 0
            continue
        v = float(raw)
        if lo <= v <= hi:                                 # 落回基线出现过的范围：这一段不算
            start = run = 0
            continue
        start = i if run == 0 else start
        run += 1
        if run >= persist:
            return {"onset_s": start * STEP_S, "why": "ok", "n_fault": len(_finites(fault))}
    return {"onset_s": None, "why": "never_left", "n_fault": len(_finites(fault))}


def matched_series(metrics: dict, service: str, delta: dict) -> dict | None:
    """缓存里与这条自身变化对得上的那条原始序列（基线 / 故障窗均值四舍五入到 4 位后相同）。"""
    for s in (metrics.get(service) or {}).get(delta.get("signal")) or []:
        b, f = _finites(s.get("base") or []), _finites(s.get("fault") or [])
        if b and f and round(statistics.mean(b), 4) == delta.get("base") and round(statistics.mean(f), 4) == delta.get("fault"):
            return s
    return None


def case_max_fault(metrics: dict) -> int:
    """本案缓存里一条序列在故障窗最多有多少个有限点（少于它的序列中间缺点）。"""
    return max((len(_finites(s.get("fault") or [])) for svc in metrics.values() for lst in svc.values() for s in lst), default=0)


def service_onset(metrics: dict, service: str, own_deltas: list[dict], *, persist: int, max_fault: int) -> dict:
    """一个服务的变化起点：{"onset_s", "why": "ok" | "no_series" | "never_left" | "base_short", "gapped", "n"}。
    n = 缓存里对得上的序列数；gapped = 用到的序列里有缺点（起点只是时间的下界）。"""
    best, whys, gapped, n = None, Counter(), False, 0
    for d in own_deltas:
        s = matched_series(metrics, service, d)
        if s is None:
            whys["no_series"] += 1
            continue
        n += 1
        r = series_onset(s.get("base") or [], s.get("fault") or [], persist=persist)
        whys[r["why"]] += 1
        gapped = gapped or r["n_fault"] < max_fault
        if r["onset_s"] is not None:
            best = r["onset_s"] if best is None else min(best, r["onset_s"])
    why = "ok" if best is not None else "no_series" if not n else "never_left" if whys["never_left"] else "base_short"
    return {"onset_s": best, "why": why, "gapped": gapped, "n": n}


OUTCOMES = ("a_earlier", "same", "a_later", "a_none", "b_none", "both_none")


def compare(a: dict, b: dict) -> str:
    """两个服务的变化起点相比（a 在前）：a 早 / 同时 / a 晚 / 只有一方算不出 / 都算不出。"""
    if a["onset_s"] is None and b["onset_s"] is None:
        return "both_none"
    if a["onset_s"] is None:
        return "a_none"
    if b["onset_s"] is None:
        return "b_none"
    return "a_earlier" if a["onset_s"] < b["onset_s"] else "a_later" if a["onset_s"] > b["onset_s"] else "same"


def alert_compare(a: dict | None, b: dict | None) -> str:
    """两个服务按告警时间相比（a 在前；表里 onset 一列的口径）。"""
    ta = (a or {}).get("stage1", {}).get("first_onset") if (a or {}).get("stage1", {}).get("bearing") else None
    tb = (b or {}).get("stage1", {}).get("first_onset") if (b or {}).get("stage1", {}).get("bearing") else None
    if ta is None and tb is None:
        return "both_none"
    if ta is None or tb is None:
        return "a_none" if ta is None else "b_none"
    return "a_earlier" if ta < tb else "a_later" if ta > tb else "same"


def onset_tables(cases: list[dict], gt: dict[str, str], persist: int) -> dict:
    """cases：每案 {session_id, stage2, metrics, ranking}。返回 {"counts": {表名: {栏: Counter}}}，只出计数
    （以 _ 开头的键是辅助计数：_reliable 双方都不缺点的对数、_reliable_earlier 其中真因更早的对数、_cause_onset 真因算得出起点的案数）。
    pair  = 真因对表里其他自身有变化的候选；error = 一次过堂排错时真因对被选中者；right = 排对时真因对第 2 名（对照）。"""
    seen = inspected_as_of()
    out: dict[str, dict[str, Counter]] = {"pair": {}, "error": {}, "right": {}, "alert_error": {}, "alert_right": {}}
    for name in out:
        out[name] = {s: Counter() for s in SPLITS}
    for case in cases:
        sid = case["session_id"]
        g = gt[sid]
        by = {c["service"]: c for c in case["stage2"]["candidates"]}
        if g not in by:
            continue
        side = "读过" if sid in seen else "没读过"
        metrics, max_fault = case["metrics"], case_max_fault(case["metrics"])
        on = {svc: service_onset(metrics, svc, c.get("own_deltas") or [], persist=persist, max_fault=max_fault) for svc, c in by.items()}
        tg = on[g]
        for svc, c in by.items():
            if svc == g or not (c.get("own_deltas") or []):
                continue
            key = compare(tg, on[svc])
            reliable = not (tg["gapped"] or on[svc]["gapped"])
            out["pair"][side][key] += 1
            out["pair"][side]["_reliable"] += int(reliable and key != "both_none")
            out["pair"][side]["_reliable_earlier"] += int(reliable and key == "a_earlier")
        rk = case.get("ranking") or []
        if not rk or rk[0] not in by:
            continue
        table = "right" if rk[0] == g else "error"
        other = rk[1] if table == "right" else rk[0]
        if other not in by or other == g:
            continue
        out[table][side][compare(tg, on[other])] += 1
        out["alert_" + table][side][alert_compare(by[g], by[other])] += 1
        out[table][side]["_reliable"] += int(not (tg["gapped"] or on[other]["gapped"]))
        out[table][side]["_cause_onset"] += int(tg["onset_s"] is not None)
    return {"counts": out}


LABELS = {"a_earlier": "真因更早", "same": "同时", "a_later": "真因更晚", "a_none": "真因算不出", "b_none": "对方算不出", "both_none": "都算不出"}


def _line(c: Counter, total_keys=OUTCOMES) -> str:
    return "  ".join(f"{LABELS[k]} {c.get(k, 0)}" for k in total_keys)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage2-dir", default="delta_rca/outputs/stage2_m3_gen_v4")
    ap.add_argument("--cache-dir", default="delta_rca/outputs/stage2_telemetry_cache_rt1")
    ap.add_argument("--run", default="delta_rca/outputs/stage3_m3_gen_v4p_llm", help="任一终榜运行目录（看排错 / 排对的案里真因对被选中者谁先变）")
    a = ap.parse_args(argv)
    gt = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    rk = {p.stem: list(json.loads(p.read_text(encoding="utf-8")).get("ranking") or [])
          for p in sorted((ROOT / a.run).glob("session-*.json"))}
    cases, no_cause_row = [], 0
    for p in sorted((ROOT / a.stage2_dir).glob("session-*.json")):
        stage2 = json.loads(p.read_text(encoding="utf-8"))
        tel = json.loads((ROOT / a.cache_dir / p.name).read_text(encoding="utf-8"))
        cases.append({"session_id": p.stem, "stage2": stage2, "metrics": tel.get("metrics") or {}, "ranking": rk.get(p.stem, [])})
    for case in cases:
        no_cause_row += int(gt[case["session_id"]] not in {c["service"] for c in case["stage2"]["candidates"]})
    print(f"===== 信号级「谁先变」核对：{a.stage2_dir} × {a.cache_dir}；终榜取自 {a.run}（真因在表里没有行的 {no_cause_row} 案不进表）=====")
    for persist in (1, 2):
        counts = onset_tables(cases, gt, persist)["counts"]
        print(f"\n----- 连续 {persist} 个点在基线范围之外才算变化 -----")
        print("① 真因对表里其他自身有变化的候选（每一对计一次）：")
        for s in SPLITS:
            c = counts["pair"][s]
            tot = sum(c[k] for k in ("a_earlier", "same", "a_later"))
            print(f"  〔{s}〕{_line(c)}｜可比的对里真因更早的占 {c['a_earlier']}/{tot}；"
                  f"其中双方都不缺点的对里真因更早 {c['_reliable_earlier']}/{c['_reliable']}")
        for table, label in (("error", "② 一次过堂排错的案：真因对被选中者"), ("right", "③ 一次过堂排对的案（对照）：真因对第 2 名")):
            print(label + "：")
            for s in SPLITS:
                c = counts[table][s]
                print(f"  〔{s}〕{_line(c)}｜双方都不缺点 {c['_reliable']} 对；真因算得出起点 {c['_cause_onset']} 案")
            for s in SPLITS:
                print(f"     同一批对按告警时间：〔{s}〕{_line(counts['alert_' + table][s])}")


if __name__ == "__main__":
    main()
