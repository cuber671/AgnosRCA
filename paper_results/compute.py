"""从冻结材料重算论文指标（零 LLM；真因只在评价侧读取；只输出集合级数字）。

登记表（registry.yaml）里每一条 = 论文里的一个指标 = 一组运行（一次，或几次取均值）。指标算法与日常评价同一把尺子
（eval/stage3_route_eval._score / score_slices）：
  - 任何运行都给「全量」AC@1 / AC@3 / AC@5 / MRR@5；
  - 逐案带结构分流的运行（delta_rca）另给 有 / 无状态事件、台账「读过 / 没读过」与 2×2 交叉。
台账按登记表里 ledger_as_of 那一天的切法，之后台账再变不影响已冻结的数字。

用法（相对仓库根）：
  .venv/bin/python delta_rca/paper_results/compute.py --write      # 重算并写入 numbers.json（冻结数字，须人工确认后提交）
  .venv/bin/python delta_rca/paper_results/compute.py --check      # 重算并与 numbers.json 逐项核对，不一致即退出码 1
  .venv/bin/python delta_rca/paper_results/compute.py --markdown   # 输出论文格式的表（案数（百分比）；MRR 三位小数）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml                                                                              # noqa: E402

from delta_rca.eval.common import BARO_RECORDS, _jsonl                                    # noqa: E402
from delta_rca.eval.inspected_cases import inspected_as_of                                 # noqa: E402
from delta_rca.eval.stage3_route_eval import _score, score_slices                          # noqa: E402
from delta_rca.paper_results import collect                                               # noqa: E402

HERE = Path(__file__).resolve().parent
REGISTRY = HERE / "registry.yaml"
NUMBERS = HERE / "numbers.json"
REGISTRY_SCHEMA = "delta_rca.paper_results.registry@v1"
NUMBERS_SCHEMA = "delta_rca.paper_results.numbers@v2"
ROLES = ("正式", "参照", "对照", "消融", "基线")
SLICES = (("overall", "全量"), ("state_event", "有状态事件"), ("no_state_event", "无状态事件"),
          ("没读过", "台账：没读过"), ("读过", "台账：读过"))


def load_registry() -> dict:
    reg = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    if reg.get("schema") != REGISTRY_SCHEMA:
        raise ValueError(f"registry.yaml 的 schema 不是 {REGISTRY_SCHEMA!r}")
    keys = [e["key"] for e in reg["entries"]]
    if len(keys) != len(set(keys)):
        raise ValueError("登记项 key 重复")
    for e in reg["entries"]:
        if e.get("role") not in ROLES:
            raise ValueError(f"登记项 {e['key']} 的 role={e.get('role')!r} 不在 {ROLES}")
        if not e.get("runs"):
            raise ValueError(f"登记项 {e['key']} 没有运行")
        for ref in e["runs"]:
            if ref.count("/") != 3:
                raise ValueError(f"登记项 {e['key']} 的运行 {ref!r} 应写成 <基座>/<方法>/<变体>/<运行名>")
    return reg


def load_gt() -> dict[str, str]:
    """真因（评价侧读取；不落盘、不打印）。"""
    if not BARO_RECORDS.exists():
        raise FileNotFoundError(f"缺少真因记录：{BARO_RECORDS}")
    return {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}


def run_metrics(ref: str, gt: dict[str, str], seen: set[str]) -> dict:
    snap = collect.load_snapshot(ref)
    recs = [c for c in snap["cases"] if c["session_id"] in gt]
    if not recs:
        raise ValueError(f"{ref} 没有可评价的案")
    if all("route" in c for c in recs):
        return score_slices(recs, {c["session_id"]: c["route"] for c in recs}, gt, seen)
    return {"overall": _score(recs, gt)}


def _mean(parts: list) -> dict:
    if isinstance(parts[0], dict):
        return {k: _mean([p[k] for p in parts]) for k in parts[0]}
    return sum(parts) / len(parts)


def _rounded(tree: dict) -> dict:
    """计数保留一位小数，MRR 三位，比率四位。"""
    out = {}
    for k, v in tree.items():
        if isinstance(v, dict):
            out[k] = _rounded(v)
        elif k == "mrr@5":
            out[k] = round(v, 3)
        elif k in ("n", "pool_hits", "ac@1", "ac@3", "ac@5"):
            out[k] = round(v, 1)
        else:
            out[k] = round(v, 4)
    return out


def entry_metrics(entry: dict, reg: dict, gt: dict[str, str]) -> dict:
    seen = inspected_as_of(reg["ledger_as_of"])
    runs = [run_metrics(ref, gt, seen) for ref in entry["runs"]]
    return _rounded(runs[0] if len(runs) == 1 else _mean(runs))


def slice_of(metrics: dict, key: str) -> dict | None:
    if key == "overall":
        return metrics["overall"]
    if key in metrics.get("by_route", {}):
        return metrics["by_route"][key]
    return metrics.get("by_ledger", {}).get(key.split(":")[-1])


def compute_all() -> dict:
    reg = load_registry()
    gt = load_gt()
    return {
        "schema": NUMBERS_SCHEMA, "ledger_as_of": reg["ledger_as_of"],
        "entries": {e["key"]: {"role": e["role"], "title": e.get("title", ""), "runs": list(e["runs"]),
                               "method": e.get("method", ""), "note": e.get("note", ""), **entry_metrics(e, reg, gt)}
                    for e in reg["entries"]},
    }


def write_numbers() -> dict:
    nums = compute_all()
    NUMBERS.write_text(json.dumps(nums, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")   # 保持登记表顺序
    return nums


def check() -> int:
    if not NUMBERS.exists():
        print("[check] 没有 numbers.json，先跑 --write")
        return 1
    frozen = json.loads(NUMBERS.read_text(encoding="utf-8"))
    now = compute_all()
    bad = 0
    if frozen.get("ledger_as_of") != now["ledger_as_of"]:
        print(f"[check] 台账切法变了：冻结 {frozen.get('ledger_as_of')}，现在 {now['ledger_as_of']}")
        bad += 1
    for key in sorted(set(frozen["entries"]) | set(now["entries"])):
        if key not in frozen["entries"]:
            print(f"[check] {key}：登记表里有、冻结数字里没有（跑 --write 后提交）")
            bad += 1
        elif key not in now["entries"]:
            print(f"[check] {key}：冻结数字里有、登记表里没有")
            bad += 1
        elif frozen["entries"][key] != now["entries"][key]:
            print(f"[check] {key}：数字不一致")
            for sl, name in SLICES:
                a, b = slice_of(frozen["entries"][key], sl), slice_of(now["entries"][key], sl)
                if a != b and a is not None and b is not None:
                    print(f"    {name}: 冻结 {a['ac@1']} / {a['ac@3']} / {a['ac@5']} / {a['mrr@5']}"
                          f"  ↔ 重算 {b['ac@1']} / {b['ac@3']} / {b['ac@5']} / {b['mrr@5']}")
            bad += 1
        else:
            print(f"[check] {key}：一致")
    print(f"[check] {'全部一致' if not bad else str(bad) + ' 处不一致'}（台账截至 {now['ledger_as_of']}）")
    return 1 if bad else 0


def _cell(sc: dict, k: str, n_runs: int) -> str:
    """案数（百分比）；多次运行取均值时案数保留一位小数。百分比直接按案数 ÷ 分母算，不对取过 4 位的比率二次取整。"""
    v = sc[k]
    shown = str(int(round(v))) if n_runs == 1 else f"{v:.1f}"
    return f"{shown}（{100 * v / sc['n']:.1f}%）"


def _mrr(sc: dict) -> str:
    return f"{sc['mrr@5']:.3f}"


def _short(runs: list[str]) -> str:
    return " × ".join(f"`{r.split('/')[-1]}`" for r in runs)


def markdown(nums: dict) -> str:
    out = [f"台账截至 {nums['ledger_as_of']}；AC 为案数（百分比），MRR@5 三位小数；多次运行取均值。", ""]
    struct = [(k, e) for k, e in nums["entries"].items() if "by_route" in e]
    plain = [(k, e) for k, e in nums["entries"].items() if "by_route" not in e]
    if struct:
        out += ["## 带结构分栏的指标（delta_rca）", "",
                "| 登记项 | 角色 | 运行 | 全量 AC@1 | AC@3 | AC@5 | MRR@5 | 有事件 AC@1 | 无事件 AC@1 | 没读过 AC@1 | 读过 AC@1 |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, e in struct:
            n = len(e["runs"])
            out.append(f"| **{e['title']}**（`{k}`） | {e['role']} | {_short(e['runs'])} | {_cell(e['overall'], 'ac@1', n)} | "
                       f"{_cell(e['overall'], 'ac@3', n)} | {_cell(e['overall'], 'ac@5', n)} | {_mrr(e['overall'])} | "
                       f"{_cell(e['by_route']['state_event'], 'ac@1', n)} | {_cell(e['by_route']['no_state_event'], 'ac@1', n)} | "
                       f"{_cell(e['by_ledger']['没读过'], 'ac@1', n)} | {_cell(e['by_ledger']['读过'], 'ac@1', n)} |")
        out.append("")
    if plain:
        out += ["## 只有全量口径的指标（基线与 Active-RCA v1）", "",
                "| 登记项 | 角色 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 |", "|---|---|---|---|---|---|---|"]
        for k, e in plain:
            n = len(e["runs"])
            out.append(f"| **{e['title']}**（`{k}`） | {e['role']} | {_short(e['runs'])} | {_cell(e['overall'], 'ac@1', n)} | "
                       f"{_cell(e['overall'], 'ac@3', n)} | {_cell(e['overall'], 'ac@5', n)} | {_mrr(e['overall'])} |")
        out.append("")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args(argv)
    if a.write:
        write_numbers()
        print(f"[compute] 已重算并写入 {NUMBERS.relative_to(ROOT)}")
    if a.check:
        sys.exit(check())
    if a.markdown:
        print(markdown(json.loads(NUMBERS.read_text(encoding="utf-8")) if NUMBERS.exists() else compute_all()))


if __name__ == "__main__":
    main()
