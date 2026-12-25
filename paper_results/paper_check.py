"""论文稿里的数字 ↔ 冻结运行的自动对账（只读 paper/main.tex；不改论文稿；零 LLM）。

从论文稿的表格里读出每一行（方法、基座、AC@1 / AC@3 / AC@5、MRR@5），到冻结的运行里找「同方法、同基座、四个数字都相同」
的运行：对上的列出运行名（唯一才算对上），对不上的如实标出。对不上的行必须登记在 registry.yaml 的 paper_gaps 里
（写明原因），否则单测失败——这样论文数字要么能追到一次具体运行，要么是一处known、可见的缺口。

现在核对两张表：主结果表（tab:main-results）与思考档表（tab:thinking-axis，每行是「低档 → 高档」两个数）。

用法（相对仓库根）：
  .venv/bin/python delta_rca/paper_results/paper_check.py        # 打印报告并写 PAPER_CHECK.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml                                                                              # noqa: E402

from delta_rca.paper_results import collect                                               # noqa: E402
from delta_rca.paper_results.compute import load_gt, load_registry                         # noqa: E402

HERE = Path(__file__).resolve().parent
PAPER = ROOT / "paper/main.tex"
OUT = HERE / "PAPER_CHECK.md"
METHOD_BY_NAME = {
    "BARO": "baro", "PyRCA": "pyrca", "CausalRCA": "causalrca", "MicroRank": "microrank", "EasyRCA": "easyrca",
    "TraceRCA": "tracerca", "Nezha": "nezha", "RCD": "rcd", "CoT prompting": "cot", "CoT": "cot", "ReAct": "react",
    "mABC": "mabc", "MicroRCA-Agent": "microrca-agent", "TrioXpert": "trioxpert", "few-shot": "fewshot",
    "Active-RCA (ours)": "active-rca", "Active-RCA": "active-rca",
}
BACKBONE_BY_NAME = {
    "none": "none", "MiniMax-M3": "minimax-m3", "M3": "minimax-m3", "MiniMax-M3.1-Flash": "minimax-m3.1-flash",
    "M3.1-Flash": "minimax-m3.1-flash", "DeepSeek-V4.1-Flash": "deepseek-v4.1-flash", "DeepSeek": "deepseek-v4.1-flash",
    "GPT-5.6-Terra": "gpt-5.6-terra", "Terra": "gpt-5.6-terra",
}
_EPS_PCT, _EPS_MRR = 0.051, 0.00051                       # 论文百分数一位小数、MRR 三位小数的舍入余量


def _unwrap(s: str) -> str:
    """剥掉 \\textbf{…}、\\multirow{n}{*}{…}、\\multicolumn{1}{c}{…} 这类包装。"""
    pat = re.compile(r"\\(?:textbf|multirow\{\d+\}\{\*\}|multicolumn\{\d+\}\{[lcr]\})\{")
    while True:
        m = pat.search(s)
        if not m:
            return s
        depth, j = 1, m.end()
        while depth and j < len(s):
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        s = s[:m.start()] + s[m.end():j - 1] + s[j:]


def _rows(tex: str, label: str) -> list[list[str]]:
    i = tex.index(f"\\label{{{label}}}")
    a, b = tex.index("\\begin{tabular}", i), tex.index("\\end{tabular}", i)
    body = re.sub(r"\\shortstack\{([^{}]*)\}", lambda m: m.group(1).replace("\\\\", " "), tex[a:b])
    body = re.sub(r"\\(?:toprule|midrule|cmidrule(?:\{[^}]*\})?|bottomrule)", "", body)   # 先去掉横线命令，免得连带丢掉横线后的第一行
    rows = []
    for raw in body.split("\\\\"):
        if "&" not in raw:
            continue
        cells = [" ".join(_unwrap(c).split()) for c in raw.split("&")]
        if cells[0].endswith("Group") or cells[0].endswith("Backbone"):
            continue                                       # 表头
        rows.append(cells)
    return rows


EXPECTED_ROWS = {"tab:main-results": 32, "tab:thinking-axis": 12}   # 主表 = 8 个统计方法 + 4 底座 × 6 方法   # 表结构一变就在这里报错，而不是悄悄少查几行


def _num(s: str) -> float:
    m = re.search(r"(\d+\.\d+)", s.replace("$", "").replace("\\,", ""))
    if not m:
        raise ValueError(f"认不出数字：{s!r}")
    return float(m.group(1))


def read_paper() -> list[dict]:
    """论文稿两张表里的每一行 → {table, method, backbone, level, ac@1, ac@3, ac@5, mrr@5}（百分数与三位小数的原文）。"""
    tex = PAPER.read_text(encoding="utf-8")
    out, backbone = [], None
    for label in EXPECTED_ROWS:                          # 先核对行数
        got = len(_rows(tex, label))
        if got != EXPECTED_ROWS[label]:
            raise ValueError(f"论文稿 {label} 读到 {got} 行，应为 {EXPECTED_ROWS[label]} 行：表结构变了，先更新 paper_check.py")
    for cells in _rows(tex, "tab:main-results"):
        if len(cells) != 7:
            raise ValueError(f"主结果表某行不是 7 格：{cells}")
        method, bb = METHOD_BY_NAME[cells[1]], BACKBONE_BY_NAME.get(cells[2], backbone)
        if cells[2]:
            backbone = BACKBONE_BY_NAME[cells[2]]
        out.append({"table": "tab:main-results", "method": method, "backbone": bb, "level": "",
                    **{k: _num(c) for k, c in zip(("ac@1", "ac@3", "ac@5", "mrr@5"), cells[3:7])}})
    backbone = None
    for cells in _rows(tex, "tab:thinking-axis"):
        if len(cells) != 6:
            raise ValueError(f"思考档表某行不是 6 格：{cells}")
        if cells[0]:
            backbone = BACKBONE_BY_NAME[cells[0]]
        for level, side in (("低档", 0), ("高档", 1)):
            out.append({"table": "tab:thinking-axis", "method": METHOD_BY_NAME[cells[1]], "backbone": backbone, "level": level,
                        **{k: _num(c.split("$\\,\\to\\,$")[side]) for k, c in zip(("ac@1", "ac@3", "ac@5", "mrr@5"), cells[2:6])}})
    return out


def check_paper() -> list[dict]:
    """每一行论文数字 → 对得上的冻结运行（ref 列表）。"""
    gt = load_gt()
    pool: dict[tuple, list] = {}
    for snap in collect.all_snapshots():
        pool.setdefault((snap["method"], snap["backbone"]), []).append(
            {"ref": collect.ref_of(snap), "m": collect.metrics_of(snap, gt)})
    res = []
    for row in read_paper():
        hits = []
        for cand in pool.get((row["method"], row["backbone"]), []):
            m = cand["m"]
            if (all(abs(row[k] - 100 * m[k + "_rate"]) < _EPS_PCT for k in ("ac@1", "ac@3", "ac@5"))
                    and abs(row["mrr@5"] - m["mrr@5"]) < _EPS_MRR):
                hits.append(cand["ref"])
        res.append({**row, "matched": hits, "ok": len(hits) == 1})
    return res


def _gap_key(r: dict) -> str:
    return f"{r['table']}|{r['method']}|{r['backbone']}|{r['level']}"


def report(results: list[dict]) -> tuple[str, list[dict]]:
    gaps = {f"{g['table']}|{g['method']}|{g['backbone']}|{g.get('level', '')}": g.get("note", "")
            for g in load_registry().get("paper_gaps", [])}
    md = ["# 论文稿数字 ↔ 冻结运行 对账（自动生成，勿手改；`paper_check.py` 重写）", "",
          f"来源：`paper/main.tex` 的主结果表与思考档表，共 {len(results)} 行。规则：同方法、同基座，且 AC@1 / AC@3 / AC@5（百分数，"
          "一位小数）与 MRR@5（三位小数）都相同，才算对上；且必须唯一。", "",
          "| 表 | 方法 | 基座 | 档 | 论文 AC@1 / AC@3 / AC@5 / MRR | 对上的冻结运行 |", "|---|---|---|---|---|---|"]
    unresolved = []
    for r in results:
        shown = f"{r['ac@1']:.1f} / {r['ac@3']:.1f} / {r['ac@5']:.1f} / {r['mrr@5']:.3f}"
        if r["ok"]:
            md.append(f"| {r['table']} | {r['method']} | {r['backbone']} | {r['level']} | {shown} | ✓ `{r['matched'][0]}` |")
        elif r["matched"]:
            md.append(f"| {r['table']} | {r['method']} | {r['backbone']} | {r['level']} | {shown} | 数字相同的不止一次："
                      + "、".join(f"`{x}`" for x in r["matched"]) + " |")
        else:
            key = _gap_key(r)
            note = gaps.get(key)
            md.append(f"| {r['table']} | {r['method']} | {r['backbone']} | {r['level']} | {shown} | "
                      f"✗ 没有运行对得上{('（已登记缺口：' + note + '）') if note else '（**未登记**）'} |")
            if not note:
                unresolved.append(r)
    n_ok = sum(r["ok"] for r in results)
    md += ["", f"合计：对上 {n_ok} 行；数字相同但不唯一 {sum(1 for r in results if not r['ok'] and r['matched'])} 行；"
               f"对不上 {sum(1 for r in results if not r['matched'])} 行（其中未登记 {len(unresolved)} 行）。"]
    return "\n".join(md) + "\n", unresolved


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    results = check_paper()
    text, unresolved = report(results)
    OUT.write_text(text, encoding="utf-8")
    print(text.splitlines()[-1])
    for r in unresolved:
        print(f"   ✗ 未登记的缺口：{_gap_key(r)}  论文 {r['ac@1']} / {r['ac@3']} / {r['ac@5']} / {r['mrr@5']}")
    if unresolved:
        sys.exit(1)


if __name__ == "__main__":
    main()
