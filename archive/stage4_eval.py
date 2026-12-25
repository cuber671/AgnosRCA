"""第四层「定位 + 诊断」判分（delta_rca/eval；读 GT 与裁判产物；零 LLM）。

读裁判产物 run_records.jsonl，按 GT 评「带故障类型的根因排序」：
- 服务对不对由代码字符串比对（官方口径 gt_target，与第三层同一把尺子），不交给裁判；
- 类型分三档：裁判标签 = 真因类型 → exact；落在真因类型的易混组（GT 自带的易混清单，取对称闭包）→ confusable；
  其余（含 NONE、裁判失败、说法不可用）→ wrong；
- 第 1 名「都对才算对」由代码合：第 1 名服务对 ∧ 类型档；
- 带类型的排序命中 typed AC@k：前 k 名里有一名「服务对 ∧ 类型档」；同表并报不带类型的服务命中作参照；
- 每案判若干遍，四种读法都报：majority（多数遍同一个标签才算，平票算错；三遍取多数时的主读数）、run1（第一遍）、
  strict（各遍都成立才算，偏严）、lenient（任一遍成立就算，偏松）；真实水平夹在两界之间；
- 下限同表并报（同一批评过的案上）：服务先验、类型先验、联合先验（都取最高频的那个）与随机期望——
  这个粒度上「不看数据」几乎没有白送的分；
- 另报：裁判各遍一致率（逐名）、第 1 名单独判与合判的同标数（裁判开了 --top1-alone 时）、不可用的说法数、
  按真因大类、按台账两栏（读过 / 没读过）、混淆对（只出计数）。

用法：.venv/bin/python delta_rca/eval/stage4_eval.py --judge-dir delta_rca/outputs/<裁判目录>
冒烟抽样（只抽已读过的案，按大类轮转）：加 --smoke-sample 20，只打印案号、不评分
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

from delta_rca.eval.common import BARO_RECORDS, _jsonl, _pct                        # noqa: E402
from delta_rca.eval.fault_types import GT_DIR, is_confusable, load_catalog            # noqa: E402
from delta_rca.eval.inspected_cases import LAST_UPDATED, inspected_as_of              # noqa: E402
from delta_rca.archive.stage4_judge import NONE_LABEL                                     # noqa: E402

OK_TIERS = frozenset({"exact", "confusable"})
READINGS = ("majority", "run1", "strict", "lenient")     # majority = 多数遍同一个标签才算（平票算错）
K_VALUES = (1, 3, 5)


def tier(label: str, gt_type: str, confusable: dict) -> str:
    """裁判标签相对真因类型的三档：exact / confusable / wrong。"""
    if label == gt_type:
        return "exact"
    return "confusable" if is_confusable(gt_type, label, {"confusable": confusable}) else "wrong"


def majority_label(labels: list[str]) -> str | None:
    """各遍标签里占严格多数的那个（过半）；平票或没有标签返回 None（判分时算错）。"""
    if not labels:
        return NONE_LABEL
    top, n = Counter(labels).most_common(1)[0]
    return top if 2 * n > len(labels) else None


def _reading(labels: list[str], gt_type: str, confusable: dict, name: str) -> tuple[bool, bool]:
    """某种读法下这一名说法的（类型精确对, 类型对或易混）。"""
    if name == "majority":
        label = majority_label(labels)
        if label is None:
            return False, False
        t = tier(label, gt_type, confusable)
        return t == "exact", t in OK_TIERS
    tiers = [tier(x, gt_type, confusable) for x in labels]
    if name == "run1":
        return tiers[0] == "exact", tiers[0] in OK_TIERS
    if name == "strict":
        return all(t == "exact" for t in tiers), all(t in OK_TIERS for t in tiers)
    return any(t == "exact" for t in tiers), any(t in OK_TIERS for t in tiers)


def _zero_reading() -> dict:
    out = {"type_exact": 0, "type_confusable": 0, "type_wrong": 0, "n_service_ok": 0,
           "type_exact_given_service": 0, "joint_exact": 0, "joint_exact_conf": 0}
    for k in K_VALUES:
        out[f"typed_ac@{k}_exact"] = 0
        out[f"typed_ac@{k}_exact_conf"] = 0
    return out


def _zero_side() -> dict:
    return {"n": 0, "joint_exact_run1": 0, "joint_exact_strict": 0}


def score(recs: list[dict], gt: dict, confusable: dict) -> dict:
    """判分（只数、不判）。gt：案号 → {service, type, family}；不在 gt 里的案不评。
    每条记录：{session_id, items: [{service, labels[逐遍], skipped}]}，items 按名次。"""
    readings = {name: _zero_reading() for name in READINGS}
    agreement = {"judged": 0, "agree": 0}
    top1_alone = {"n": 0, "same": 0}
    skipped: dict[str, int] = {"undetermined": 0, "no_fault": 0}
    by_family: dict[str, dict] = {}
    split = {"inspected": _zero_side(), "never_inspected": _zero_side()}
    confusion: Counter = Counter()
    seen = inspected_as_of(LAST_UPDATED)
    scored = []
    service_ok = service_k3 = service_k5 = 0
    for r in recs:
        sid = r.get("session_id")
        if sid not in gt:
            continue
        g = gt[sid]
        scored.append(g)
        items = list(r.get("items") or [])
        labels = [list(it.get("labels") or [NONE_LABEL]) for it in items]
        tiers = [[tier(x, g["type"], confusable) for x in ls] for ls in labels]
        hit = [it.get("service") == g["service"] for it in items]      # 各名次的服务对不对
        top1 = bool(hit) and hit[0]
        service_ok += int(top1)
        service_k3 += int(any(hit[:3]))
        service_k5 += int(any(hit[:5]))
        for name in READINGS:
            read = [_reading(ls, g["type"], confusable, name) for ls in labels]
            exact = [e for e, _ in read]
            conf = [c for _, c in read]
            c = readings[name]
            e0, c0 = (exact[0], conf[0]) if items else (False, False)
            c["type_exact" if e0 else "type_confusable" if c0 else "type_wrong"] += 1
            c["n_service_ok"] += int(top1)
            c["type_exact_given_service"] += int(top1 and e0)
            c["joint_exact"] += int(top1 and e0)
            c["joint_exact_conf"] += int(top1 and c0)
            for k in K_VALUES:
                m = min(k, len(items))
                c[f"typed_ac@{k}_exact"] += int(any(hit[i] and exact[i] for i in range(m)))
                c[f"typed_ac@{k}_exact_conf"] += int(any(hit[i] and conf[i] for i in range(m)))
        for it, ls in zip(items, labels):
            if it.get("skipped"):
                skipped[it["skipped"]] = skipped.get(it["skipped"], 0) + 1
            else:
                agreement["judged"] += 1
                agreement["agree"] += int(len(set(ls)) == 1)
            if it.get("labels_alone"):                               # 第 1 名单独判（--top1-alone）：与合判各遍同标才算一致
                top1_alone["n"] += 1
                top1_alone["same"] += int(list(it["labels_alone"]) == ls)
        fam = by_family.setdefault(g.get("family") or "unknown",
                                   {"n": 0, "joint_exact_run1": 0, "joint_exact_conf_run1": 0})
        fam["n"] += 1
        fam["joint_exact_run1"] += int(top1 and tiers[0][0] == "exact")
        fam["joint_exact_conf_run1"] += int(top1 and tiers[0][0] in OK_TIERS)
        side = split["inspected"] if sid in seen else split["never_inspected"]
        side["n"] += 1
        side["joint_exact_run1"] += int(top1 and tiers[0][0] == "exact")
        side["joint_exact_strict"] += int(top1 and all(t == "exact" for t in tiers[0]))
        if items and tiers[0][0] != "exact":
            confusion[f'{g["type"]} -> {labels[0][0]}'] += 1
    n = len(scored)
    svc_cnt = Counter(g["service"] for g in scored)
    type_cnt = Counter(g["type"] for g in scored)
    pair_cnt = Counter((g["service"], g["type"]) for g in scored)
    return {
        "n": n, "service_ok": service_ok, "service_ac@3": service_k3, "service_ac@5": service_k5,
        "readings": readings, "agreement": agreement, "top1_alone": top1_alone,
        "skipped": skipped, "by_family": dict(sorted(by_family.items())), "split": split,
        "confusion_top": dict(confusion.most_common(10)),
        "floors": {
            "n": n, "service_prior": max(svc_cnt.values(), default=0),
            "type_prior": max(type_cnt.values(), default=0),
            "joint_prior": pair_cnt.most_common(1)[0][1] if pair_cnt else 0,
            "joint_random_expected": (n / len(pair_cnt)) if pair_cnt else 0.0,
            "type_random_expected": (n / len(type_cnt)) if type_cnt else 0.0,
        },
    }


def smoke_sessions(n: int, catalog: dict, as_of: str = LAST_UPDATED) -> list[str]:
    """冒烟抽样：只从已读过的案里抽，按真因大类轮转（大类名、案号都按字典序），结果确定。不消耗没读过的案。"""
    if n < 1:
        raise ValueError(f"n 须 ≥ 1：{n}")
    seen = inspected_as_of(as_of)
    buckets: dict[str, list[str]] = {}
    for sid in sorted(catalog["sessions"]):
        if sid in seen:
            buckets.setdefault(catalog["sessions"][sid]["family"] or "unknown", []).append(sid)
    out: list[str] = []
    fams = sorted(buckets)
    while len(out) < n and any(buckets.values()):
        for f in fams:
            if buckets[f] and len(out) < n:
                out.append(buckets[f].pop(0))
    return sorted(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--judge-dir", default="", help="裁判产物目录（读其 run_records.jsonl；相对仓库根或绝对路径）")
    ap.add_argument("--catalog", default="", help="GT 目录（留空 = data/ground-truth）")
    ap.add_argument("--smoke-sample", type=int, default=0, help="只打印 N 个冒烟案号（已读过的案、按大类轮转），不评分")
    a = ap.parse_args(argv)
    catalog = load_catalog(Path(a.catalog) if a.catalog else GT_DIR)
    if a.smoke_sample:
        for sid in smoke_sessions(a.smoke_sample, catalog):
            print(sid)
        return
    if not a.judge_dir:
        raise ValueError("评分须给 --judge-dir（裁判产物目录）")
    judge_dir = Path(a.judge_dir)
    if not judge_dir.is_absolute():
        judge_dir = ROOT / judge_dir
    gt_service = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    gt = {sid: {"service": gt_service[sid], "type": v["type"], "family": v["family"]}
          for sid, v in catalog["sessions"].items() if sid in gt_service}
    recs = _jsonl(judge_dir / "run_records.jsonl")
    res = score(recs, gt, catalog["confusable"])
    if not res["n"]:
        raise ValueError(f"{judge_dir} 的记录没有一个在 GT 里，无法评分")
    used = [r.get("usage") or {} for r in recs]
    res["judge_dir"] = a.judge_dir
    res["tokens_total"] = {"in": sum(u.get("in", 0) for u in used), "out": sum(u.get("out", 0) for u in used)}
    res["judge_calls"] = sum(int(r.get("n_calls") or 0) for r in recs)
    (judge_dir / "stage4_eval_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    n, rd = res["n"], res["readings"]
    print(f"===== 第四层「定位 + 诊断」评估：{a.judge_dir}（n={n}）=====")
    print(f"服务命中（参照，不带类型；= 第三层那份终榜）：@1 {res['service_ok']} / @3 {res['service_ac@3']} / "
          f"@5 {res['service_ac@5']}（{_pct(res['service_ok']/n)} / {_pct(res['service_ac@3']/n)} / "
          f"{_pct(res['service_ac@5']/n)}）")
    for name in READINGS:
        c = rd[name]
        print(f"  {name:<8} 第 1 名：类型精确 {c['type_exact']:3d} / 对或易混 {c['type_exact'] + c['type_confusable']:3d}；"
              f"服务+类型都精确 {c['joint_exact']:3d}（{_pct(c['joint_exact']/n)}）/ 都对或易混 "
              f"{c['joint_exact_conf']:3d}（{_pct(c['joint_exact_conf']/n)}）；服务对的 {c['n_service_ok']} 案里类型精确 "
              f"{c['type_exact_given_service']}")
        print(f"           带类型的排序命中 typed AC@1/3/5：精确 "
              f"{c['typed_ac@1_exact']} / {c['typed_ac@3_exact']} / {c['typed_ac@5_exact']}；对或易混 "
              f"{c['typed_ac@1_exact_conf']} / {c['typed_ac@3_exact_conf']} / {c['typed_ac@5_exact_conf']}")
    ag, fl = res["agreement"], res["floors"]
    rate = _pct(ag["agree"] / ag["judged"]) if ag["judged"] else "-"
    print(f"裁判稳定性（逐名）：判了 {ag['judged']} 条说法，各遍一致 {ag['agree']}（{rate}）；"
          f"说法不可用 {res['skipped']}")
    if res["top1_alone"]["n"]:
        ta = res["top1_alone"]
        print(f"第 1 名单独判 vs 合判：{ta['n']} 案，各遍同标 {ta['same']}（{_pct(ta['same']/ta['n'])}）")
    print(f"下限（同一批 {n} 案）：服务先验 {fl['service_prior']}、类型先验 {fl['type_prior']}、"
          f"联合先验 {fl['joint_prior']}；随机期望 联合 {fl['joint_random_expected']:.1f}、"
          f"类型 {fl['type_random_expected']:.1f}")
    print("按真因大类（第 1 名服务对 ∧ 类型精确 / 对或易混，run1）：" + "；".join(
        f"{f} {v['joint_exact_run1']}/{v['n']} / {v['joint_exact_conf_run1']}" for f, v in res["by_family"].items()))
    sp = res["split"]
    print(f"台账两栏（第 1 名服务对 ∧ 类型精确）：读过 {sp['inspected']['joint_exact_run1']}/{sp['inspected']['n']}"
          f"（严格 {sp['inspected']['joint_exact_strict']}）；"
          f"没读过 {sp['never_inspected']['joint_exact_run1']}/{sp['never_inspected']['n']}"
          f"（严格 {sp['never_inspected']['joint_exact_strict']}）")
    if res["confusion_top"]:
        print(f"第 1 名混淆对前列（真因 -> 裁判归到，run1，只出计数）：{res['confusion_top']}")
    print(f"裁判调用 {res['judge_calls']} 次；token in={res['tokens_total']['in']} out={res['tokens_total']['out']}")


if __name__ == "__main__":
    main()
