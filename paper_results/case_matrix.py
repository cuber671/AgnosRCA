"""逐案成败数据（每个方法在哪些案上成功、哪些失败；零 LLM；真因只在评价侧读取，输出里不写真因、不写预测）。

对象 = 主表与消融表里的每一次运行（登记表 107 次：主表 72、消融 35）。逐案记 AC@1 / AC@3 / AC@5 是否命中（1 / 0），
出三样东西（都在 paper_results/cases/ 下）：
  - AC{1,3,5}_matrix.csv：行 = 案号，列 = 每一次运行（多遍的登记项每次一列），值 = 是否命中；
  - AC{1,3,5}_matrix_mean.csv：行 = 案号，列 = 每个方法格（一个方法一列），值 = 多遍的逐案平均命中（0 ~ 1）；
  - AC1_case_counts.csv：行 = 案号，列 = 各类方法的命中数（统计方法 / LLM 基线 / 本方法各底座）；
  - CASE_VIEW.md、AC1_heatmap.png：按案看成败——AC@1/3/5 各一节、每块一张表（一个方法一列，多遍取逐案平均）与 AC@1 的热力图；
  - CASE_OUTCOMES_OTHER.md：索引里没进两张表的其余运行（其他底座、LATS-RCA、各思考档与开发期变体；不含 Active-RCA（v1））；
  - CASE_OUTCOMES.md、CASE_OUTCOMES_ABLATION.md：按方法列成功几案、失败几案、失败的案号；多遍的登记项另分
    「每遍都中 / 没有一遍中 / 时中时不中」；另有按案汇总的分布计数与逐案计数表。
「成功」= 该运行的最终榜单第 1 名是真因（AC@1 命中）；进前三 / 前五的版本在 AC3 / AC5 文件里。

**纪律**：输出只有案号与 0/1，不写真因、不写预测。开发时不要把这些文件的逐案内容读进上下文（已读案台账）；
逐案读过就要按台账记为已读。本文件自检靠「每列命中数 = 从冻结材料重算的 AC」与单测，不靠人眼读。

用法（相对仓库根）：
  .venv/bin/python delta_rca/paper_results/case_matrix.py --write   # 重写 cases/ 下的全部文件
  .venv/bin/python delta_rca/paper_results/case_matrix.py --check   # 与磁盘上的文件逐字核对，不一致即退出码 1
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.paper_results import ablation_table, compute, main_table                       # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "cases"
KS = (1, 3, 5)                                                                                 # AC@k 的 k，与 KEYS 一一对应
KEYS = main_table.KEYS
MATRIX = tuple(f"AC{k}_matrix.csv" for k in KS)
MEAN = tuple(f"AC{k}_matrix_mean.csv" for k in KS)      # 一个方法一列，多遍取逐案平均
COUNTS = "AC1_case_counts.csv"
COLUMNS = "columns.csv"
DOC_MAIN, DOC_ABLATION = "CASE_OUTCOMES.md", "CASE_OUTCOMES_ABLATION.md"
DOC_VIEW = "CASE_VIEW.md"                         # 按案的可读视图：每块一张 ✓/· 表
PNG = "AC1_heatmap.png"                            # 同一内容的图（不在核对范围里）
DOC_OTHER = "CASE_OUTCOMES_OTHER.md"             # 索引里没进主表 / 消融表的运行
FILES = MATRIX + MEAN + (COUNTS, COLUMNS, DOC_MAIN, DOC_ABLATION, DOC_OTHER, DOC_VIEW)
STAT_BLOCK = "统计方法"
LEDGER_NOTE = ("**纪律**：这份文件只有案号与成败，不写真因、不写预测。开发时不要把逐案内容读进上下文（已读案台账）；"
               "逐案读过就要按台账记为已读。")


@dataclass
class Col:
    """矩阵的一列 = 一次运行。"""
    name: str            # CSV 列名：<块>/<方法>[/r第几遍]
    block: str
    method: str
    key: str             # 登记项
    ref: str             # 运行引用
    part: str            # main（主表）/ ablation（消融）
    kind: str            # stat / baseline / ours / 消融臂名
    idx: int             # 该登记项里的第几遍（从 1 起）
    n_runs: int          # 该登记项共几遍


def hit_vectors(ref: str, gt: dict, cache: dict) -> dict:
    """一次运行的逐案命中：session_id → (AC@1, AC@3, AC@5 是否命中)。与评价器同一规则，并自检命中数。"""
    if ref not in cache:
        snap = compute.collect.load_snapshot(ref)
        cache[ref] = {c["session_id"]: tuple(int(gt[c["session_id"]] in (c.get("ranking") or [])[:k]) for k in KS)
                      for c in snap["cases"] if c["session_id"] in gt}
    return cache[ref]


def build() -> dict:
    gt = compute.load_gt()
    seen = main_table.inspected_as_of(compute.load_registry()["ledger_as_of"])
    cache, cols, check_cache = {}, [], {}

    def add(part: str, block: str, method: str, key: str, refs: list, kind: str) -> None:
        for i, ref in enumerate(refs):
            cols.append(Col(f"{block}/{method}" + (f"/r{i + 1}" if len(refs) > 1 else ""), block, method, key, ref, part,
                            kind, i + 1, len(refs)))

    main = main_table.build()
    for c in main["stat"]:
        add("main", STAT_BLOCK, c.method, c.key, c.runs, "stat")
    for name, g in main["groups"]:
        for c in g:
            add("main", name, c.method, c.key, c.runs, "ours" if c.method == main_table.OURS else "baseline")
    abl = ablation_table.build()
    for b in abl["blocks"]:
        for a in b["arms"]:
            add("ablation", b["backbone"], ablation_table.zh(a.label), a.key, [r.ref for r in a.runs], a.label)

    hits, sids = {}, None
    for col in cols:
        h = hit_vectors(col.ref, gt, cache)
        if col.ref not in check_cache:                         # 自检：逐案命中数 = 从冻结材料重算的 AC
            check_cache[col.ref] = compute.run_metrics(col.ref, gt, seen)["overall"]
        o = check_cache[col.ref]
        if any(sum(v[j] for v in h.values()) != o[k] for j, k in enumerate(KEYS)):
            raise ValueError(f"{col.ref} 的逐案命中数与重算的 AC 对不上")
        hits[col.ref] = h
        sids = sorted(h) if sids is None else sids
    if any(sorted(h) != sids for h in hits.values()) or len(sids) != main["n"]:
        raise ValueError("各次运行的案集不一致")
    # 索引里没进主表 / 消融表的运行（其余底座、LATS-RCA、各思考档与开发期变体；不含 Active-RCA（v1））逐案同样算，按索引顺序
    index = json.loads((HERE / "index.json").read_text(encoding="utf-8"))
    # Active-RCA（v1，上一代方法）不进逐案文件（2026-12-13 用户：「Active-RCA的不需要」）
    others = [r for r in index["runs"] if r["ref"] not in {c.ref for c in cols} and r["method"] != "active-rca"]
    other_hits = {r["ref"]: hit_vectors(r["ref"], gt, cache) for r in others}
    for r in others:                                     # 自检：逐案命中数 = 索引里对账过的 AC
        h = other_hits[r["ref"]]
        if sorted(h) != sids or any(sum(v[j] for v in h.values()) != r[f"ac@{k}"] for j, k in enumerate(KS)):
            raise ValueError(f"{r['ref']} 的逐案命中数与索引里的 AC 对不上")
    names = [c.name for c in cols]
    if len(set(names)) != len(names):
        raise ValueError("矩阵列名重复")
    return {"n": len(sids), "sids": sids, "cols": cols, "hits": hits, "others": others, "other_hits": other_hits}


# ---------- 文件内容 ----------
def _csv(rows: list) -> str:
    return "\n".join(",".join(str(x) for x in r) for r in rows) + "\n"


def _matrix(d: dict, j: int) -> str:
    rows = [["session_id"] + [c.name for c in d["cols"]]]
    rows += [[s] + [d["hits"][c.ref][s][j] for c in d["cols"]] for s in d["sids"]]
    return _csv(rows)


def _columns(d: dict) -> str:
    rows = [["column", "part", "block", "method", "registry_key", "run_dir", "run_index", "runs_in_cell"]]
    rows += [[c.name, c.part, c.block, c.method, c.key, c.ref.split("/")[-1], c.idx, c.n_runs] for c in d["cols"]]
    return _csv(rows)


def _ours_by_block(d: dict) -> "OrderedDict[str, list]":
    out: OrderedDict = OrderedDict()
    for c in d["cols"]:
        if c.kind == "ours":
            out.setdefault(c.block, []).append(c)
    return out


def _case_counts(d: dict) -> dict:
    """逐案计数（AC@1）：统计方法解出数、LLM 基线解出的运行次数、本方法各底座解出的遍数。"""
    stat = [c for c in d["cols"] if c.kind == "stat"]
    base = [c for c in d["cols"] if c.kind == "baseline"]
    ours = _ours_by_block(d)
    rows = []
    for s in d["sids"]:
        r = {"session_id": s, "stat_hit": sum(d["hits"][c.ref][s][0] for c in stat),
             "base_hit": sum(d["hits"][c.ref][s][0] for c in base)}
        r["ours_total"] = sum(sum(d["hits"][c.ref][s][0] for c in cs) for cs in ours.values())
        for b, cs in ours.items():
            r[f"ours|{b}"] = sum(d["hits"][c.ref][s][0] for c in cs)
        rows.append(r)
    return {"rows": rows, "n_stat": len(stat), "n_base": len(base), "ours": ours}


def _counts_csv(d: dict, cc: dict) -> str:
    keys = ["session_id", "stat_hit", "base_hit", "ours_total"] + [f"ours|{b}" for b in cc["ours"]]
    head = [k.replace("|", "_") for k in keys]                 # 列名 ours|<底座> → ours_<底座>
    return _csv([head] + [[r[k] for k in keys] for r in cc["rows"]])


def _cells(d: dict, part: str, kinds: tuple) -> "OrderedDict[tuple, list]":
    """按 (块, 登记项) 归并列，保持表里的顺序。"""
    out: OrderedDict = OrderedDict()
    for c in d["cols"]:
        if c.part == part and c.kind in kinds:
            out.setdefault((c.block, c.key, c.method, c.n_runs), []).append(c)
    return out


def _ids(sids: list) -> str:
    ids = [s.replace("session-", "") for s in sids]
    return " ".join(ids) if ids else "（无）"


def _stability(d: dict, cs: list) -> dict:
    """多遍登记项的逐案分类：每遍都中 / 没有一遍中 / 时中时不中。"""
    n = len(cs)
    out = {"all": [], "none": [], "sway": []}
    for s in d["sids"]:
        h = sum(d["hits"][c.ref][s][0] for c in cs)
        out["all" if h == n else "none" if h == 0 else "sway"].append(s)
    return out


def _run_line(d: dict, c: Col, label: str, indent: str = "  ") -> str:
    """一次运行的一行：成功几案、失败几案、失败的案号。"""
    miss = [s for s in d["sids"] if not d["hits"][c.ref][s][0]]
    hit = d["n"] - len(miss)
    return f"{indent}- {label}（`{c.ref.split('/')[-1]}`）：成功 {hit}，失败 {len(miss)}。失败案号：{_ids(miss)}"


def _cell_block(d: dict, method: str, cs: list) -> list:
    """一个登记项在文档里的几行：单遍给成败与失败案号；多遍先给分类再逐遍。"""
    if len(cs) == 1:
        return [_run_line(d, cs[0], f"**{method}**", "")]
    st = _stability(d, cs)
    head = (f"- **{method}（{len(cs)} 遍）**：每遍都中 {len(st['all'])} 案；没有一遍中 {len(st['none'])} 案；时中时不中 {len(st['sway'])} 案。"
            f"没有一遍中的案号：{_ids(st['none'])}。时中时不中的案号：{_ids(st['sway'])}。")
    return [head] + [_run_line(d, c, f"第 {c.idx} 遍") for c in cs]


def _hist(values: list, top: int) -> list:
    """取值 0..top 的案数分布表（只列案数非零的行）。"""
    return [[k, values.count(k)] for k in range(top + 1) if k in values]


def _md_table(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def render_main(d: dict) -> str:
    cc = _case_counts(d)
    rows = cc["rows"]
    L = ["# 逐案成败（主表里的各方法；AC@1）", "",
         f"> 由 `delta_rca/paper_results/case_matrix.py` 生成（分母 {d['n']} 案），**不要手改**；`--check` 核对是否过期。"
         "「成功」= 该运行的最终榜单第 1 名是真因；失败案号之外的就是成功的。", f"> {LEDGER_NOTE}", "",
         "## 1. 文件", ""]
    L += _md_table([" 文件 ", " 内容 "], [
        ["`AC1_matrix.csv`", f"{d['n']} 行 × {len(d['cols'])} 列；行 = 案号，列 = 每一次运行（主表 + 消融），值 = 是否解出"],
        ["`AC3_matrix.csv` / `AC5_matrix.csv`", "同上，值 = 是否排进前三 / 前五"],
        ["`AC1_case_counts.csv`", "逐案计数：统计方法解出数、LLM 基线解出的运行次数、本方法各底座解出的遍数（第 4 节是它的表格版）"],
        ["`columns.csv`", "矩阵每一列 ↔ 底座 / 方法 / 登记项 / 运行目录 / 第几遍"],
        ["`CASE_OUTCOMES_ABLATION.md`", "消融四行各臂的逐案成败"]])
    L += ["", "## 2. 分布（按案汇总的计数）", "",
          f"统计方法 {cc['n_stat']} 个；LLM 基线 {cc['n_base']} 次运行（主表 LLM 基线格，多遍的每次算一次）；"
          f"本方法 {sum(len(v) for v in cc['ours'].values())} 次运行（"
          + "、".join(f"{b} {len(v)} 遍" for b, v in cc["ours"].items()) + "）。", "",
          "### 2.1 每案有多少个统计方法解出", ""]
    L += _md_table(["解出的统计方法数", "案数"], _hist([r["stat_hit"] for r in rows], cc["n_stat"]))
    L += ["", f"### 2.2 每案有多少次 LLM 基线运行解出（共 {cc['n_base']} 次）", ""]
    L += _md_table(["解出的运行次数", "案数"], _hist([r["base_hit"] for r in rows], cc["n_base"]))
    L += ["", "### 2.3 每案本方法解出几次", ""]
    for b, cs in cc["ours"].items():
        L += [f"{b}（{len(cs)} 遍）：", ""]
        L += _md_table(["解出的遍数", "案数"], _hist([r[f"ours|{b}"] for r in rows], len(cs))) + [""]
    L += ["合计（全部底座的运行）：", ""]
    L += _md_table(["解出的运行次数", "案数"], _hist([r["ours_total"] for r in rows], sum(len(v) for v in cc["ours"].values())))
    L += ["", "## 3. 各方法成败清单", "", "案号写成六位数字（省略 `session-` 前缀）。", "", "### 统计方法", ""]
    for (block, key, method, n), cs in _cells(d, "main", ("stat",)).items():
        L += _cell_block(d, method, cs)
    for name, *_ in main_table.BLOCKS:
        L += ["", f"### {name}", ""]
        for (block, key, method, n), cs in _cells(d, "main", ("baseline", "ours")).items():
            if block == name:
                L += _cell_block(d, method, cs)
    L += ["", "## 4. 逐案计数表（AC@1）", "",
          "`LLM 基线` = 解出的基线运行次数；本方法各底座写成「解出的遍数 / 总遍数」。", ""]
    head = ["案号", f"统计方法（/{cc['n_stat']}）", f"LLM 基线（/{cc['n_base']}）"] + [f"本方法 {b}" for b in cc["ours"]]
    body = [[r["session_id"].replace("session-", ""), r["stat_hit"], r["base_hit"]]
            + [f"{r[f'ours|{b}']} / {len(cs)}" for b, cs in cc["ours"].items()] for r in rows]
    L += _md_table(head, body)
    return "\n".join(L) + "\n"


def render_ablation(d: dict) -> str:
    L = ["# 逐案成败（消融四行各臂；AC@1）", "",
         f"> 由 `delta_rca/paper_results/case_matrix.py` 生成（分母 {d['n']} 案），**不要手改**；`--check` 核对是否过期。"
         "「成功」= 该运行的最终榜单第 1 名是真因；失败案号之外的就是成功的。完整方法各遍的清单见 `CASE_OUTCOMES.md`。",
         f"> {LEDGER_NOTE}", "", "案号写成六位数字（省略 `session-` 前缀）。", ""]
    for name, *_ in main_table.BLOCKS:
        L += [f"## {name}", ""]
        for a, *_ in ablation_table.ARMS:
            cells = _cells(d, "ablation", (a,))
            for (block, key, method, n), cs in cells.items():
                if block == name:
                    L += _cell_block(d, method, cs)
        L.append("")
    return "\n".join(L).rstrip("\n") + "\n"


def render_other(d: dict) -> str:
    """索引里没进主表 / 消融表的运行，按底座 → 方法 → 变体列逐案成败。"""
    L = ["# 逐案成败（索引里没进主表 / 消融表的运行；AC@1）", "",
         f"> 由 `delta_rca/paper_results/case_matrix.py` 生成（分母 {d['n']} 案），**不要手改**；`--check` 核对是否过期。"
         "主表与消融表里的方法见 `CASE_OUTCOMES.md`、`CASE_OUTCOMES_ABLATION.md`；本文件是索引（`INDEX.md`）里其余的 "
         f"{len(d['others'])} 次全量运行。", f"> {LEDGER_NOTE}", "",
         "案号写成六位数字（省略 `session-` 前缀）。", ""]
    backbone = None
    for r in d["others"]:
        if r["backbone"] != backbone:
            backbone = r["backbone"]
            L += [f"## {r['backbone_name']}", ""]
        h = d["other_hits"][r["ref"]]
        miss = [s for s in d["sids"] if not h[s][0]]
        label = f"**{r['method_name']}**" + (f" / {r['variant_name']}" if r["variant_name"] != "—" else "")
        L += [f"- {label}（`{r['run']}`）：成功 {d['n'] - len(miss)}，失败 {len(miss)}。失败案号：{_ids(miss)}"]
    return "\n".join(L).rstrip("\n") + "\n"


SHORT = {"Zero-shot": "ZS", "CoT prompting": "CoT", "Few-shot": "FS", "ReAct": "ReAct", "mABC": "mABC",
         "MicroRCA-Agent": "MRA", "TrioXpert": "Trio", "DecompRCA": "DecompRCA", main_table.OURS: "Ours"}
BACKBONE = {"MiniMax-M3": "M3", "MiniMax-M3.1-Flash": "M3.1F", "DeepSeek-V4.1-Flash": "DS", "Qwen3.5-Plus": "Qwen+",
            "Qwen3.5-Flash": "QwenF", "GPT-5.6-Terra": "Terra"}
ARM = {"nofacts": "无事实", "raw_feed": "原始素材", "bare_table": "裸表", "reread": "重读"}
ARM_EN = {"nofacts": "NoFacts", "raw_feed": "RawFeed", "bare_table": "BareTable", "reread": "Reread"}   # 图里用（字体无中文）


def _short(c: Col) -> str:
    """矩阵列的短名：统计方法用方法名；基线 / 本方法用缩写，多遍的加遍号；消融臂用臂名加遍号。"""
    if c.kind in ("stat", "other"):
        return c.method
    if c.part == "main":
        return SHORT[c.method] + (str(c.idx) if c.n_runs > 1 else "")
    return ARM[c.kind] + (str(c.idx) if c.n_runs > 1 else "")


def _base(c: Col) -> str:
    """方法格的短名（不带遍号）。"""
    if c.kind in ("stat", "other"):
        return c.method
    return SHORT[c.method] if c.part == "main" else ARM[c.kind]


def _base_en(c: Col) -> str:
    if c.kind in ("stat", "other"):
        return c.method
    return SHORT[c.method] if c.part == "main" else ARM_EN[c.kind]


@dataclass
class Method:
    """矩阵的一列 = 一个方法格（登记项）；多遍的取逐案平均。"""
    part: str
    block: str
    name: str            # 表头短名
    key: str             # 方法
    n_runs: int

    @property
    def ref(self) -> str:          # 逐案向量缓存的键
        return f"{self.part}|{self.block}|{self.key}"


def _cells_all(d: dict) -> list:
    """按 (块, 方法) 归并主表 + 消融的列（同一格跨思考档的登记项并在一起），保持表里的顺序；与 methods() 一一对应。"""
    out: "OrderedDict[tuple, list]" = OrderedDict()
    for c in d["cols"]:
        out.setdefault((c.part, c.block, c.method), []).append(c)
    return list(out.values())


def methods(d: dict) -> list:
    """主表 + 消融表的全部方法格，保持表里的顺序。"""
    return [Method(cs[0].part, cs[0].block, _base(cs[0]) + (f"×{len(cs)}" if len(cs) > 1 else ""), cs[0].method, len(cs))
            for cs in _cells_all(d)]
    out: "OrderedDict[tuple, list]" = OrderedDict()
    out: "OrderedDict[tuple, list]" = OrderedDict()
    for c in d["cols"]:
        out.setdefault((c.part, c.block, c.key), []).append(c)
    ms = []
    for (part, block, key), cs in out.items():
        c = cs[0]
        label = _base(c) + (f"×{len(cs)}" if len(cs) > 1 else "")
        ms.append(Method(part, block, label, key, len(cs)))
    return ms


def mean_hits(d: dict, ms: list) -> dict:
    """{方法格的键: {案号: (AC@1, AC@3, AC@5 逐案平均命中)}}。"""
    runs: "OrderedDict[str, list]" = OrderedDict()
    for c in d["cols"]:
        runs.setdefault(f"{c.part}|{c.block}|{c.method}", []).append(c.ref)
    return {k: {s_: tuple(sum(d["hits"][r][s_][j] for r in rs) / len(rs) for j in range(len(KS))) for s_ in d["sids"]}
            for k, rs in runs.items()}


def _mean_csv(d: dict, mh: dict, ms: list, j: int) -> str:
    rows = [["session_id"] + [f"{m.block}/{m.name}" for m in ms]]
    rows += [[s_] + [f"{mh[m.ref][s_][j]:g}" for m in ms] for s_ in d["sids"]]
    return _csv(rows)


def _fmt(v: float) -> str:
    return f"{v:g}" if v else "·"


def _view_tables(d: dict, ms: list, mh: dict, j: int) -> list:
    """每块一张表：行 = 案号，列 = 该块的每个方法格，值 = 逐案平均命中（单遍的就是 1 / ·）。"""
    L = []
    blocks: "OrderedDict[tuple, list]" = OrderedDict()
    for m in ms:
        blocks.setdefault((m.part, m.block), []).append(m)
    for (part, block), group in blocks.items():
        L += [f"### {block if part == 'main' else '消融 ' + block}", "",
              "| 案号 | " + " | ".join(m.name for m in group) + " |", "|" + "---|" * (len(group) + 1)]
        for s_ in d["sids"]:
            L.append("| " + s_.replace("session-", "") + " | " + " | ".join(_fmt(mh[m.ref][s_][j]) for m in group) + " |")
        L.append("")
    return L


def _other_cols(d: dict) -> list:
    """索引里没进两张表的运行，包装成列（按索引顺序）。"""
    return [Col("", r["backbone_name"], r["method_name"] + (f" / {r['variant_name']}" if r["variant_name"] != "—" else ""),
                "", r["ref"], "other", "other", i, 1) for i, r in enumerate(d["others"])]


def render_view(d: dict) -> str:
    """按案的可读视图：AC@1 / AC@3 / AC@5 各一节，每块一张表；一个方法一列，多遍的取逐案平均。"""
    ms, mh = methods(d), mean_hits(d, methods(d))
    L = ["# 按案看成败（主表 + 消融；一个方法一列，多遍取逐案平均）", "",
         f"> 由 `delta_rca/paper_results/case_matrix.py` 生成（分母 {d['n']} 案），**不要手改**；`--check` 核对是否过期。"
         "每块一张表，行 = 案号，列 = 方法格；值 = 该方法在每一遍里是否命中（1 / 0）的**平均**，单遍的方法就是 1（成功）或 ·（失败）；"
         "多遍的（列名带 ×n）是 n 遍里命中的比例，例如 0.75 = 四遍里三遍命中。", f"> {LEDGER_NOTE}", "",
         "列名：ZS = Zero-shot、CoT、FS = Few-shot、ReAct、mABC、MRA = MicroRCA-Agent、Trio = TrioXpert；"
         "消融臂：无事实 / 原始素材 / 裸表 / 重读。", ""]
    for j, k in enumerate(KS):
        L += [f"## AC@{k}", "",
              "✓ 口径：真因在该运行的最终榜单第 1 名。" if k == 1 else f"口径：真因在该运行的最终榜单前 {k} 名。", ""]
        L += _view_tables(d, ms, mh, j)
    return "\n".join(L).rstrip("\n") + "\n"


def render_png(d: dict, path: Path) -> None:
    """热力图（AC@1）：行 = 案号，列 = 方法格（按块分组），绿深浅 = 逐案平均命中。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms, mh = methods(d), mean_hits(d, methods(d))
    blocks: "OrderedDict[tuple, list]" = OrderedDict()
    for c, m in zip([c for cs in _cells_all(d) for c in cs], ms):
        blocks.setdefault((m.part, m.block), []).append((c, m))
    pairs = [p for ps in blocks.values() for p in ps]
    grid = [[mh[m.ref][s_][0] for _, m in pairs] for s_ in d["sids"]]
    fig, ax = plt.subplots(figsize=(0.42 * len(pairs) + 5, 0.2 * len(d["sids"]) + 2.5))
    ax.imshow(grid, aspect="auto", interpolation="nearest", cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([_base_en(c) for c, _ in pairs], rotation=90, fontsize=7)
    ax.set_yticks(range(len(d["sids"])))
    ax.set_yticklabels([s_.replace("session-", "") for s_ in d["sids"]], fontsize=6)
    ax.set_xticks([x - 0.5 for x in range(1, len(pairs))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(d["sids"]))], minor=True)
    ax.grid(which="minor", color="white", linewidth=0.3)
    ax.tick_params(which="minor", length=0)
    x = 0
    for (part, block), ps in blocks.items():
        ax.axvline(x - 0.5, color="black", linewidth=1.2)
        ax.text(x + len(ps) / 2 - 0.5, -9, block if part == "main" else "abl. " + block, ha="center", va="bottom", fontsize=9, rotation=25)
        x += len(ps)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def render(d: dict) -> dict:
    """{文件名: 内容}。"""
    out = {name: _matrix(d, j) for j, name in enumerate(MATRIX)}
    ms, mh = methods(d), mean_hits(d, methods(d))
    out.update({name: _mean_csv(d, mh, ms, j) for j, name in enumerate(MEAN)})
    out[COLUMNS] = _columns(d)
    out[COUNTS] = _counts_csv(d, _case_counts(d))
    out[DOC_MAIN] = render_main(d)
    out[DOC_ABLATION] = render_ablation(d)
    out[DOC_OTHER] = render_other(d)
    out[DOC_VIEW] = render_view(d)
    return out


# ---------- 写入与核对 ----------
def write(d: dict) -> None:
    OUT.mkdir(exist_ok=True)
    for name, text in render(d).items():
        (OUT / name).write_text(text, encoding="utf-8")
    try:
        render_png(d, OUT / PNG)
    except ImportError:                                   # 没装 matplotlib 时只少一张图
        print("[case-matrix] 没装 matplotlib，跳过热力图")
    print(f"[case-matrix] 已写入 {OUT.relative_to(ROOT)}/ 下 {len(FILES)} 个文件")


def check() -> int:
    want = render(build())
    bad = 0
    for name in FILES:
        path = OUT / name
        if not path.exists():
            print(f"[case-matrix] 没有 {path.relative_to(ROOT)}：先跑 --write")
            bad += 1
        elif path.read_text(encoding="utf-8") != want[name]:
            print(f"[case-matrix] {name} 与按冻结材料算出的不一致：先跑 --write")
            bad += 1
    print(f"[case-matrix] {'全部一致' if not bad else str(bad) + ' 个文件不一致'}（共 {len(FILES)} 个）")
    return 1 if bad else 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.write:
        write(build())
    if a.check:
        sys.exit(check())


if __name__ == "__main__":
    main()
