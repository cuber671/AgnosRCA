"""消融臂 w/ Sig-Filter：可比事实只列显著的（delta_rca/ablations；GT 盲、零系统硬编码；门槛由驱动传入）。

消融什么：正式路径的证据层不设显著性门槛——候选自己的每条「有变化」的信号都进第 6 列，按显著性装填，
装不下的才从尾部省略并写明条数（预算决定谁被看见）。本臂换成常规做法：可比事实里显著性不到 min_z 的不列，
条数并进同一条尾注。检验的是「不筛、全摆出来让模型自己读」这一设计有没有承重。

与正式路径的差别（只有第 6 列的可比段；其余逐字节不动）：
  - 筛的对象：候选自己的可比事实。显著性就是正式路径装填用的那一个（stage2_distill.table._sig_z）：
    指标 = 均值变化 ÷ 基线标准差，计数 = 泊松 z；
  - 不筛的：状态事件（[reached 0] / [restarted]）、从零出现（[from 0]）、算不出显著性的聚合标量与没有基线离散度
    的指标（正式路径本来就排在可比段后面）；调用边两栏、被调方小注、第 10 列起的追加栏都不动；
  - 第 5 列的 obs / changed / flat 计数不动：被筛掉的事实仍算 changed，只是不列，条数写进
    「(+N less significant not listed)」（与预算省略是同一句）；表头、图例、判读原则、回复格式不动。
装填顺序不变，所以被筛掉的只会是排在后面的事实；腾出的空间只可能让算不出显著性的那类事实多露面几条。
状态事件都留着，分流不变：本臂重放同一份归档追加栏。

min_z 没有默认值：门槛是实验参数，只能由驱动传入，代码里不写任何数字。min_z=None 即开关关着：
返回的就是正式路径 build_rerank_table 的结果，逐字节相同。

用法（零 LLM 体检，只出集合级计数）：
  .venv/bin/python delta_rca/ablations/sig_filter.py --inputs delta_rca/ablations/inputs_v8.json --min-z 1.5 [--min-z 3.0]

批次记录：尚未写进 README。
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.policy import RESTARTED, ZERO_DIP                                         # noqa: E402
from delta_rca.stage2_distill import table as T                                          # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                              # noqa: E402
    DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, build_rerank_prompt, build_rerank_table,
    order_candidates_for_view,
)
from delta_rca.stage3_rerank.routing import ROUTES                                       # noqa: E402

SEP = " | "
N_CORE_COLS = 9                      # 「只摆事实」表的列数
OWN_COL = 5                          # 第 6 列（候选自己的信号）的下标
FIRST_ROW_LINE = 3                   # 候选行的起始行：窗口行、表头、图例之后（与 content_table._append_columns 同一版式）
TAIL = "(+{n} less significant not listed)"      # 可比段的尾注，与 table._own_cell 是同一句
_TAIL_RE = re.compile(r"\(\+(\d+) less significant not listed\)")

ROW_STATS = ("n_comparable", "n_filtered", "n_no_z", "n_listed_before", "n_listed_after",
             "n_filtered_visible", "n_no_z_listed_change", "rows", "rows_filtered", "rows_without_comparable",
             "rows_truncated_before", "rows_truncated_after")
ROUTE_STATS = ("cases", "n_filtered", "n_filtered_visible", "rows_filtered", "rows_without_comparable")


def _omitted(cell: str) -> int:
    """第 6 列尾注里写的省略条数（没有尾注 = 0）。"""
    m = _TAIL_RE.search(cell)
    return int(m.group(1)) if m else 0


def _pack(fin: list[dict], n_filtered: int) -> str:
    """可比段的装填：与 table._own_cell 同一套规则（按显著性排好的顺序从头部装起、装不下只从尾部切并写明条数），
    区别只有尾注的条数另加被筛掉的 n_filtered 条。没筛掉任何一条时走的就是正式路径那个函数。"""
    items = [(0, T._fmt_fact(x)) for x in fin]
    if not n_filtered:
        return T._pack_ranked(items, T.OWN_CHARS, TAIL)
    for shown in range(len(items), -1, -1):
        text = "; ".join([txt for _, txt in items[:shown]] + [TAIL.format(n=len(items) - shown + n_filtered)])
        if len(text) <= T.OWN_CHARS:
            return text
    raise AssertionError("尾注本身超出可比段的字符预算")


def _own_cell(cand: dict, min_z: float) -> tuple[str, dict]:
    """与 table._own_cell 同构（状态事件 → 可比事实按显著性装填 → 从零出现），只多一步：可比段里显著性不到
    min_z 的不列，条数并进尾注。返回（第 6 列文本, 该行的计数）。"""
    mags = cand.get("magnitudes")
    ev, ev_rs, fin, fz = [], [], [], []
    n_filtered = 0
    for s in cand["own_deltas"]:
        if s.get("status") == ZERO_DIP:
            ev.append(T._fmt_event(s))
        elif s.get("status") == RESTARTED:
            ev_rs.append(T._fmt_event(s))
        elif s.get("from_zero"):
            fz.append((abs(float(s.get("fault") or 0)), T._fmt_fact(s)))
        else:
            z = T._sig_z(s)
            if z is not None and z < min_z:
                n_filtered += 1
            else:
                fin.append(s)
    fin.sort(key=lambda x: (T._sig_z(x) is None, -(T._sig_z(x) or 0), -T._mag_of(mags, x["signal"]), x["signal"]))
    fz.sort(key=lambda x: (-x[0], x[1]))
    parts = []
    if ev:
        parts.append("[reached 0] " + T._pack_ranked([(0, x) for x in ev], T.EVENT_CHARS, "(+{n} more reached-0 not listed)"))
    if ev_rs:
        parts.append("[restarted] " + T._pack_ranked([(0, x) for x in ev_rs], T.EVENT_CHARS, "(+{n} more restarted not listed)"))
    if fin or n_filtered:
        parts.append(_pack(fin, n_filtered))
    if fz:
        parts.append("[from 0] " + T._pack_ranked(fz, T.FROM_ZERO_CHARS, "(+{n} more from 0 not listed)"))
    n_none = sum(1 for s in fin if T._sig_z(s) is None)
    return "; ".join(parts) or "none", {"n_comparable": len(fin) + n_filtered, "n_filtered": n_filtered, "n_no_z": n_none}


def _check_layout(lines: list[str], n_cands: int) -> None:
    """候选行在表里的位置：窗口行、表头、图例之后，每候选一行，最后一行是平线计数。版式不是这样就不替换。"""
    if (len(lines) != FIRST_ROW_LINE + n_cands + 1
            or not lines[1].startswith(T.TABLE_HEADER[:-1])
            or not lines[2].startswith(T.TABLE_LEGEND)
            or not lines[FIRST_ROW_LINE + n_cands].startswith("# Not listed")):
        raise ValueError("表的版式与预期不符（窗口行、表头、图例之后应紧跟候选行，末尾一行平线计数）")


def sig_filter_table(
    stage2_doc: dict, *, min_z: float | None, order: str = DEFAULT_TABLE_ORDER, branch_cells: dict | None = None,
) -> dict:
    """本臂的事实表。min_z=None（开关关着）= 正式路径 build_rerank_table 的结果，逐字节相同；
    否则把每个候选行的第 6 列换成筛过的。text / chars / est_tokens 三个键与正式路径同形，
    其余是体检计数（被筛掉多少条、其中正式路径本来列出来的多少条、算不出显著性的因此多露面多少条等）。"""
    base = build_rerank_table(stage2_doc, order=order, branch_cells=branch_cells)
    stats = dict.fromkeys(ROW_STATS, 0)
    if min_z is None:
        return {**base, **stats}
    cands = order_candidates_for_view(stage2_doc["candidates"], order)
    lines = base["text"].split("\n")
    _check_layout(lines, len(cands))
    for i, c in enumerate(cands):
        parts = lines[FIRST_ROW_LINE + i].split(SEP)
        before = parts[OWN_COL]
        if len(parts) < N_CORE_COLS or parts[0] != c["service"] or before != T._own_cell(c):
            raise ValueError(f"表行版式与预期不符（第 {i + 1} 个候选行拆不出第 6 列）：不替换")
        cell, st = _own_cell(c, min_z)
        n_fin, n_lowz, n_none = st["n_comparable"], st["n_filtered"], st["n_no_z"]
        n_hi = n_fin - n_lowz - n_none               # 显著性达标的排在最前，其后是不到门槛的，最后是算不出显著性的
        truncated_before = _omitted(before)
        shown_before = n_fin - truncated_before
        none_before = max(0, shown_before - (n_fin - n_none))       # 列出来的里面落在「算不出显著性」那一段的条数
        if not n_lowz:
            if cell != before:                     # 没筛掉任何一条时必须与正式路径那一格逐字相同：镜子歪了就报错
                raise ValueError(f"表行版式与预期不符（第 {i + 1} 个候选行未筛却与正式路径不同）")
            truncated_after, shown_after = truncated_before, shown_before
        else:
            parts[OWN_COL] = cell
            lines[FIRST_ROW_LINE + i] = SEP.join(parts)
            truncated_after = _omitted(cell) - n_lowz            # 尾注 = 预算截掉的 + 被筛掉的
            shown_after = n_fin - n_lowz - truncated_after
        none_after = max(0, shown_after - n_hi)
        stats["n_comparable"] += n_fin
        stats["n_no_z"] += n_none
        stats["n_listed_before"] += shown_before
        stats["n_listed_after"] += shown_after
        stats["rows"] += 1
        stats["rows_filtered"] += int(n_lowz > 0)
        stats["rows_without_comparable"] += int(n_fin == n_lowz)
        stats["rows_truncated_before"] += int(truncated_before > 0)
        stats["rows_truncated_after"] += int(truncated_after > 0)
        stats["n_filtered"] += n_lowz
        stats["n_filtered_visible"] += max(0, min(shown_before, n_fin - n_none) - n_hi)     # 被筛掉的里面正式路径本来列出来的
        stats["n_no_z_listed_change"] += none_after - none_before
    text = "\n".join(lines)
    return {"text": text, "chars": len(text), "est_tokens": max(1, round(len(text) / 4)), **stats}


def sig_filter_prompt(
    stage2_doc: dict, *, min_z: float | None, k: int, variant: str = DEFAULT_PROMPT_VARIANT,
    order: str = DEFAULT_TABLE_ORDER, branch_cells: dict | None = None,
) -> tuple[str, dict]:
    """本臂的整份提示词：表经 sig_filter_table，判读原则与回复格式走正式路径的 build_rerank_prompt（不动）。"""
    tbl = sig_filter_table(stage2_doc, min_z=min_z, order=order, branch_cells=branch_cells)
    return build_rerank_prompt(tbl["text"], k=k, variant=variant), tbl


def precheck(inputs, thresholds: list[float]) -> list[tuple[float, dict]]:
    """零 LLM 体检：逐案用固定输入把正式路径的表和筛过的表各构一遍，只累加集合级计数（另按分流分栏）。"""
    rc = inputs.manifest["run_config"]
    k, variant, order = int(rc["k"]), rc["variant"], rc["table_order"]
    out = []
    for t in thresholds:
        agg: Counter = Counter()
        by_route = {rt: Counter(dict.fromkeys(ROUTE_STATS, 0)) for rt in ROUTES}
        for sid in inputs.session_ids:
            doc, cells = inputs.stage2_doc(sid), inputs.branch_cells(sid)
            rt = inputs.route_info(sid)["route"]
            base = build_rerank_table(doc, order=order, branch_cells=cells)
            got = sig_filter_table(doc, min_z=t, order=order, branch_cells=cells)
            prompt_len = len(build_rerank_prompt(got["text"], k=k, variant=variant))
            agg["cases"] += 1
            agg["cases_changed"] += int(got["text"] != base["text"])
            agg["table_chars_before"] += base["chars"]
            agg["table_chars_after"] += got["chars"]
            agg["prompt_chars_after"] += prompt_len
            agg.update({key: got[key] for key in ROW_STATS})
            by_route[rt]["cases"] += 1
            for key in ROUTE_STATS[1:]:
                by_route[rt][key] += got[key]
        out.append((t, {**dict(agg), "by_route": {rt: dict(c) for rt, c in by_route.items()}}))
    return out


def _pct(part: int, whole: int) -> str:
    return "-" if not whole else f"{part / whole:.1%}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", required=True, help="固定输入清单（ablations/frozen_inputs.py freeze 所出）")
    ap.add_argument("--min-z", type=float, action="append", required=True, help="显著性门槛，可给多个")
    a = ap.parse_args(argv)
    from delta_rca.ablations.frozen_inputs import load_frozen_inputs

    inputs = load_frozen_inputs(ROOT / a.inputs)
    p_before = int(inputs.manifest["prompt_chars_total"])
    for t, s in precheck(inputs, a.min_z):
        print(f"===== w/ Sig-Filter 零 LLM 体检（门槛 z ≥ {t:g}；{s['cases']} 案）=====")
        print(f"表有变化的案：{s['cases_changed']}/{s['cases']}")
        print(f"可比事实 {s['n_comparable']} 条：正式路径列出 {s['n_listed_before']} 条 → 筛后列出 {s['n_listed_after']} 条；"
              f"被筛掉 {s['n_filtered']} 条（{_pct(s['n_filtered'], s['n_comparable'])}），"
              f"其中正式路径本来列出来的 {s['n_filtered_visible']} 条（模型实际少看到的部分）；"
              f"算不出显著性的那类列出条数变化 {s['n_no_z_listed_change']:+d}")
        print(f"候选行 {s['rows']}：有事实被筛掉的 {s['rows_filtered']}，可比事实全被筛掉的 {s['rows_without_comparable']}；"
              f"第 6 列被预算截掉的行 {s['rows_truncated_before']} → {s['rows_truncated_after']}")
        print(f"字符：表 {s['table_chars_before']:,} → {s['table_chars_after']:,}；"
              f"提示词 {p_before:,} → {s['prompt_chars_after']:,}")
        for rt, c in s["by_route"].items():
            print(f"  {rt}：{c['cases']} 案，筛掉 {c['n_filtered']} 条（本来列出来的 {c['n_filtered_visible']}），"
                  f"涉及 {c['rows_filtered']} 行，可比事实全被筛掉的 {c['rows_without_comparable']} 行")


if __name__ == "__main__":
    main()
