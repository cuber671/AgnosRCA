"""故障类型目录（delta_rca/eval；读 GT；只在评价侧用，运行时代码不得导入）。

目录是裁判的名单和判分的真因，全部取自 GT 文件（grading.fault_type / fault.display_name / fault.fault_name /
grading.family / grading.confusable_with），不手抄一份：
  types       类型名 → 通俗写法（GT 的 display_name；fault_name 有则一并给，它更接近机制）、大类、案数
  sessions    案号 → 真因类型与大类（判分用）
  confusable  类型名 → 易混的类型集合。GT 的清单是单向写的（A 列了 B，B 未必列 A），这里取对称闭包
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GT_DIR = ROOT / "data/ground-truth"


def entry_of(gt_json: dict) -> dict:
    """从一份 GT 文件里取目录需要的字段（缺的补 None / 空表，不猜）。"""
    fault, grading = gt_json.get("fault") or {}, gt_json.get("grading") or {}
    return {
        "fault_type": grading.get("fault_type"),
        "display": fault.get("display_name"),
        "fault_name": fault.get("fault_name"),
        "family": grading.get("family"),
        "confusable_with": list(grading.get("confusable_with") or []),
    }


def build_catalog(entries) -> dict:
    """由 GT 条目（每案一条）构建类型目录：types + confusable（对称闭包）。同一类型多案累加案数。"""
    types: dict[str, dict] = {}
    conf: dict[str, set[str]] = {}
    for e in entries:
        ft = e.get("fault_type")
        if not isinstance(ft, str) or not ft:
            raise ValueError(f"GT 条目缺 fault_type：{e!r}")
        meta = types.setdefault(ft, {"display": None, "fault_name": None, "family": None, "cases": 0})
        for key in ("display", "fault_name", "family"):
            if meta[key] is None and e.get(key):
                meta[key] = e[key]
        meta["cases"] += 1
        for other in e.get("confusable_with") or []:
            if not isinstance(other, str) or not other:
                raise ValueError(f"GT 条目的 confusable_with 含非法项：{other!r}（{ft}）")
            conf.setdefault(ft, set()).add(other)
            conf.setdefault(other, set()).add(ft)
    return {"types": types, "confusable": {k: frozenset(v) for k, v in conf.items()}}


def load_catalog(gt_dir: Path = GT_DIR) -> dict:
    """读 GT 目录（每案一个 session-XXXX__<fault>/ground_truth.json）→ 目录 + 案号 → 真因类型 / 大类。"""
    if not gt_dir.exists():
        raise FileNotFoundError(gt_dir)
    entries, sessions = [], {}
    for d in sorted(gt_dir.iterdir()):
        if "__" not in d.name:
            continue
        entry = entry_of(json.loads((d / "ground_truth.json").read_text(encoding="utf-8")))
        entries.append(entry)
        sessions[d.name.split("__", 1)[0]] = {"type": entry["fault_type"], "family": entry["family"]}
    if not entries:
        raise ValueError(f"GT 目录下没有案：{gt_dir}")
    return {**build_catalog(entries), "sessions": sessions}


def is_confusable(a: str, b: str, catalog: dict) -> bool:
    """两种类型是否在同一个易混组（按对称闭包）。"""
    return b in catalog["confusable"].get(a, ())
