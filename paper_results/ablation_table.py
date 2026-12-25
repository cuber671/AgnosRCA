"""消融数据记录（六底座 × 四行消融；零 LLM；真因只在评价侧读取，只输出集合级数字）。

对照 = 同一底座上的正式方法（主表里我们的方法那一格；底座顺序与登记键沿用 main_table.BLOCKS）。出两样东西：
  - ABLATION_RESULTS.md：写论文用的消融数据记录（消融表、案数核对、Δ 与配对检验、每格出处、派生量、口径说明）；
  - paper/notes/_ablation_table_six_backbones_preview.tex：同一批数据的 LaTeX（第 1 页两栏并排的消融表，
    第 2 页 ΔAC@1 与配对 p 的矩阵）。
指标与 numbers.json 同一把尺子（compute.run_metrics）。配对统计：消融臂的每一遍与完整方法的每一遍两两配对，
逐案比 AC@1 命中，不一致的案上做双侧精确二项检验（与此前各批结算用的 scipy.stats.binomtest 同口径）。
消融表不做「最优加粗」：重读臂在个别底座上略高于完整方法，按最优加粗会把它标成赢家；完整方法一行只加粗行名作参照。

用法（相对仓库根）：
  .venv/bin/python delta_rca/paper_results/ablation_table.py --write   # 重写上面两份文件
  .venv/bin/python delta_rca/paper_results/ablation_table.py --check   # 与磁盘上的两份文件逐字核对，不一致即退出码 1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.paper_results import compute, main_table                                     # noqa: E402

HERE = Path(__file__).resolve().parent
RECORD = HERE / "ABLATION_RESULTS.md"
LATEX = ROOT / "paper/notes/_ablation_table_six_backbones_preview.tex"
KEYS = main_table.KEYS
ALPHA = 0.05                                                                                   # 「显著」的门槛，且要每一对都显著
FULL = "full"
# 四行消融：(登记键里的臂名, 中文行名, LaTeX 行名, 检验的环节)。中文行名与环节的叫法同 ablations/CATALOG.md；英文行名待与论文术语表对齐
ARMS = [("nofacts", "去模型读表判读（零 LLM）", "w/o verdict", "判读"),
        ("raw_feed", "原始序列直喂", "w/o measurement", "测量"),
        ("bare_table", "裸表排序", "w/o scaffold", "读法"),
        ("reread", "重读（带第一遍答案）", "w/ re-read", "重读")]
SUFFIX = {"MiniMax-M3": "", "MiniMax-M3.1-Flash": "_m31flash", "DeepSeek-V4.1-Flash": "_ds", "Qwen3.5-Plus": "_qwen",
          "Qwen3.5-Flash": "_qwen35flash", "GPT-5.6-Terra": "_gpt56"}                            # 登记键后缀（MiniMax-M3 不带后缀）
FULL_ZH = "完整方法（我们的方法）"
# 手写的口径说明（不是算出来的数字）：登记表变了要同步改这里的句子
CAVEATS = (
    "- 裸表与重读两臂复用某一次正式运行的产物：裸表用它的表，重读用它的第一遍答案（各遍复用了哪一次见第 5 节），"
    "所以这两臂的遍与遍之间只有模型判读那一步不同。",
    "- 重读是加法不是减法：Δ 为正表示重读比完整方法高。",
    "- 只有这四行进了最终消融表（用户 2026-12-11/12 逐行确认）；其余实验臂（选栏、不分流等）留档在 `delta_rca/ablations/CATALOG.md`，不入表。",
)


# ---------- 逐案配对的精确检验 ----------
def mcnemar_exact_p(b: int, c: int) -> float:
    """逐案配对：消融对而完整错 b 案、消融错而完整对 c 案。零假设下 b ~ Binomial(b + c, 1/2)；
    双侧 p = 概率不超过观测值的所有结果之和（scipy.stats.binomtest 的双侧口径，容差同取 1e-7）。"""
    n = b + c
    if n == 0:
        return 1.0
    probs = [math.comb(n, k) / 2 ** n for k in range(n + 1)]
    return min(1.0, math.fsum(p for p in probs if p <= probs[b] * (1 + 1e-7)))


# ---------- 取数 ----------
@dataclass
class Run:
    ref: str
    hits: dict                 # session_id → AC@1 命中（0 / 1）
    ac: list                   # [AC@1, AC@3, AC@5]
    seed: str = ""             # 裸表 / 重读臂：复用了哪一次正式运行（运行目录名）
    cache: str = ""            # 原始序列直喂臂：读了哪个缓存目录

    @property
    def name(self) -> str:
        return self.ref.split("/")[-1]


@dataclass
class Arm:
    block: str
    label: str                 # 登记键里的臂名；完整方法记作 FULL
    key: str
    runs: list
    mean: list                 # 逐次运行取均值，不取整
    n: int
    mrr: float
    raw_tiers: list

    @property
    def n_runs(self) -> int:
        return len(self.runs)

    def tier_labels(self) -> list:
        return list(dict.fromkeys(main_table._tier(self.block, raw) for raw in self.raw_tiers))

    def reused(self) -> list:
        """各遍复用的正式运行 / 缓存，去重保序。"""
        return list(dict.fromkeys([r.seed for r in self.runs if r.seed] + [r.cache for r in self.runs if r.cache]))


def build() -> dict:
    reg = compute.load_registry()
    if not compute.NUMBERS.exists():
        raise FileNotFoundError("没有 numbers.json：先跑 delta_rca/paper_results/compute.py --write")
    nums = json.loads(compute.NUMBERS.read_text(encoding="utf-8"))
    entries = {e["key"]: e for e in reg["entries"]}
    gt = compute.load_gt()
    seen = main_table.inspected_as_of(reg["ledger_as_of"])

    def arm(block: str, label: str, key: str) -> Arm:
        if key not in entries:
            raise ValueError(f"消融表 {block} × {label} 的登记项 {key!r} 不在 registry.yaml 里")
        role = entries[key].get("role")
        if (label == FULL and role != "正式") or (label != FULL and role != "消融"):
            raise ValueError(f"消融表 {block} × {label} 的登记项 {key!r} 的角色是 {role!r}，应为 {'正式' if label == FULL else '消融'}")
        runs, raws = [], []
        for ref in entries[key]["runs"]:
            snap = compute.collect.load_snapshot(ref)
            recs = [c for c in snap["cases"] if c["session_id"] in gt]
            hits = {r["session_id"]: int(gt[r["session_id"]] in (r.get("ranking") or [])[:1]) for r in recs}
            overall = compute.run_metrics(ref, gt, seen)["overall"]
            if len(hits) != overall["n"] or sum(hits.values()) != overall["ac@1"]:
                raise ValueError(f"{ref} 的逐案命中与 run_metrics 的 AC@1 对不上")
            abl = snap["config"].get("ablation") or {}
            runs.append(Run(ref, hits, [float(overall[k]) for k in KEYS],
                            Path(abl["seed_run"]).name if abl.get("arm") in ("bare_table", "reread") and abl.get("seed_run") else "",
                            abl.get("cache", "")))
            raws.append(snap["thinking"] or snap["variant"])
        mean = [sum(r.ac[j] for r in runs) / len(runs) for j in range(3)]
        n = len(runs[0].hits)
        frozen = nums["entries"][key]["overall"]
        for j, k in enumerate(KEYS):
            if frozen["n"] != n or round(mean[j], 1) != frozen[k]:
                raise ValueError(f"{key} 的 {k} 与 numbers.json 不一致（{mean[j]} ↔ {frozen[k]}）：先跑 compute.py --write")
        return Arm(block, label, key, runs, mean, n, frozen["mrr@5"], raws)

    blocks = []
    for name, _keys, ours in main_table.BLOCKS:
        blocks.append({"backbone": name, "full": arm(name, FULL, ours),
                       "arms": [arm(name, a, f"ablation_{a}{SUFFIX[name]}") for a, _zh, _en, _facet in ARMS]})
    ns = {c.n for b in blocks for c in [b["full"]] + b["arms"]}
    if len(ns) != 1:
        raise ValueError(f"消融表各格分母不一致：{sorted(ns)}")
    return {"n": ns.pop(), "ledger_as_of": reg["ledger_as_of"], "n_entries": len(entries), "blocks": blocks}


# ---------- 配对统计 ----------
def paired(a: Arm, f: Arm) -> dict:
    """消融臂的每一遍与完整方法的每一遍两两配对（逐案比 AC@1）。多对时不折算成一个「显著」标签，
    如实给出显著的配对数（p < ALPHA）与 p 的范围。"""
    pairs = []
    for ar in a.runs:
        for fr in f.runs:
            sids = sorted(set(ar.hits) & set(fr.hits))
            if len(sids) != a.n:
                raise ValueError(f"{ar.name} 与 {fr.name} 的案集不同")
            b = sum(ar.hits[s] and not fr.hits[s] for s in sids)      # 消融对、完整错
            c = sum(fr.hits[s] and not ar.hits[s] for s in sids)      # 消融错、完整对
            if ar.ac[0] - fr.ac[0] != b - c:
                raise ValueError(f"{ar.name} 对 {fr.name}：Δ 与不一致对数对不上")
            pairs.append({"arm_run": ar.name, "base_run": fr.name, "delta": int(ar.ac[0] - fr.ac[0]), "b": b, "c": c,
                          "p": mcnemar_exact_p(b, c)})
    deltas, ps = [p["delta"] for p in pairs], [p["p"] for p in pairs]
    return {"pairs": pairs, "n": len(pairs), "neg": sum(x < 0 for x in deltas), "pos": sum(x > 0 for x in deltas),
            "tie": sum(x == 0 for x in deltas), "delta_lo": min(deltas), "delta_hi": max(deltas),
            "p_lo": min(ps), "p_hi": max(ps), "n_sig": sum(p < ALPHA for p in ps),
            "delta_mean": a.mean[0] - f.mean[0], "d_mean": {k: a.mean[j] - f.mean[j] for j, k in enumerate(KEYS)}}


def stats(d: dict) -> dict:
    """{(底座, 臂名): 配对统计}。"""
    return {(b["backbone"], a.label): paired(a, b["full"]) for b in d["blocks"] for a in b["arms"]}


# ---------- 格式（百分比 / 百分点 / 案数沿用主表） ----------
pct, pp, cnt = main_table.pct, main_table.pp, main_table.cnt


def fmt_p1(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fmt_p(lo: float, hi: float) -> str:
    """配对 p：单对给一个数；多对给范围（两端都小于 0.001 时只写 <0.001）。"""
    if hi < 0.001 or lo == hi:
        return fmt_p1(lo)
    return f"{fmt_p1(lo)}–{fmt_p1(hi)}"


def fmt_pp(v: float, n: int) -> str:
    """带号的百分点（0 不带号）。"""
    if abs(v) < 1e-12:
        return "0.0"
    return pp(v, n) if v < 0 else "+" + pp(v, n)


def zh(label: str) -> str:
    return FULL_ZH if label == FULL else {a: z for a, z, _en, _facet in ARMS}[label]


def en(label: str) -> str:
    return {a: e for a, _zh, e, _facet in ARMS}[label]


def facet(label: str) -> str:
    return {a: f for a, _zh, _en, f in ARMS}[label]


def _signed_cases(v: float) -> str:
    """Δ（案数，按均值）：带号，最多两位小数，0 不带号。"""
    return "0" if abs(v) < 1e-12 else f"{v:+.2f}".rstrip("0").rstrip(".")


# ---------- 数据记录（Markdown） ----------
def _md_table(d: dict, f) -> list:
    """两栏并排的消融表体：每个底座块 5 行（完整方法 + 四行消融），左右各三块。"""
    out = ["| 变体 | AC@1 | AC@3 | AC@5 | 变体 | AC@1 | AC@3 | AC@5 |", "|---|--:|--:|--:|---|--:|--:|--:|"]
    for lb, rb in zip(d["blocks"][:3], d["blocks"][3:]):
        out.append(f"| *{lb['backbone']}* | | | | *{rb['backbone']}* | | | |")
        for l, r in zip([lb["full"]] + lb["arms"], [rb["full"]] + rb["arms"]):
            row = []
            for c in (l, r):
                row.append(f"**{zh(c.label)}**" if c.label == FULL else zh(c.label))
                row += [f(c.mean[j]) for j in range(3)]
            out.append("| " + " | ".join(row) + " |")
    return out


def _md_matrix(d: dict, st: dict, cell) -> list:
    """行 = 底座，列 = 四行消融。"""
    out = ["| 底座 | " + " | ".join(zh(a) for a, *_ in ARMS) + " |", "|---|--:|--:|--:|--:|"]
    for b in d["blocks"]:
        out.append("| " + " | ".join([b["backbone"]] + [cell(st[(b["backbone"], a.label)]) for a in b["arms"]]) + " |")
    return out


def by_arm(d: dict, st: dict) -> dict:
    """每行消融跨六个底座的汇总。"""
    out = {}
    for a, *_ in ARMS:
        rows = [st[(b["backbone"], a)] for b in d["blocks"]]
        out[a] = {"d_lo": min(r["delta_mean"] for r in rows), "d_hi": max(r["delta_mean"] for r in rows),
                  "d_avg": sum(r["delta_mean"] for r in rows) / len(rows),
                  "neg": sum(r["neg"] for r in rows), "pos": sum(r["pos"] for r in rows), "tie": sum(r["tie"] for r in rows),
                  "n_pairs": sum(r["n"] for r in rows), "p_lo": min(r["p_lo"] for r in rows), "p_hi": max(r["p_hi"] for r in rows),
                  "n_sig": sum(r["n_sig"] for r in rows),
                  "per_bb": [(b["backbone"], r["n_sig"], r["n"]) for b, r in zip(d["blocks"], rows)],
                  }
    return out


def _per_bb_text(r: dict) -> str:
    """各底座的显著配对数，写成「底座 显著对数/总对数」。"""
    return "、".join(f"{b} {k}/{m}" for b, k, m in r["per_bb"])


def render_markdown(d: dict) -> str:
    n, st = d["n"], stats(d)
    by = by_arm(d, st)
    zero = [a for b in d["blocks"] for a in b["arms"] if a.label == "nofacts"]
    L = ["# 消融数据（六底座 × 四行消融；写论文时查这一份）", "",
         "> 数字全部由 `ablation_table.py` 从登记表 `registry.yaml` 重算得出，与 `numbers.json` 逐格核对；**不要手改**——"
         "改表先改登记表或脚本，再跑 `--write`（`--check` 核对是否过期）。",
         f"> 分母 {n} 案；登记项 {d['n_entries']} 条；台账截至 {d['ledger_as_of']}。主表见 `MAIN_RESULTS.md`。", "",
         "## 1. 怎么读", "",
         "- 对照 = 同一底座上的完整方法（主表里我们的方法那一格）。每个底座块 5 行：完整方法 + 四行消融。",
         "- Δ = 消融臂 − 完整方法；负 = 去掉后变差。重读是加法，Δ 为正表示重读更高。",
         "- 百分比 = 案数 ÷ 分母，一位小数；百分点 = 两个百分比之差；多遍运行先按逐次运行取均值再换算。",
         "- 配对统计：消融臂的每一遍与完整方法的每一遍两两配对，逐案比 AC@1，不一致的案上做双侧精确检验。"
         "单对给一个 p；多对给 p 的范围和显著的配对数（p < 0.05 的对数 / 总对数），不折算成一个「显著 / 不显著」的标签。",
         "- 消融表不做「最优加粗」；完整方法一行加粗行名作参照。", "",
         "四行消融各动的是什么：", ""]
    L += [f"- **{zh(a)}**：检验「{facet(a)}」这一环——{compute.collect.ABLATION_ARMS[a].split('：', 1)[1]}。" for a, *_ in ARMS]
    L += ["", "## 2. 消融表（论文口径：百分比，%）", ""]
    L += _md_table(d, lambda v: pct(v, n))
    L += ["", "## 3. 消融表（案数核对；多遍运行给精确均值）", ""]
    L += _md_table(d, cnt)
    L += ["", "## 4. ΔAC@1 与配对检验", "",
          "ΔAC@1（百分点；消融臂 − 完整方法，按两边的均值算）：", ""]
    L += _md_matrix(d, st, lambda r: fmt_pp(r["delta_mean"], n))
    L += ["", "配对 p（单对一个数；多对给范围）：", ""]
    L += _md_matrix(d, st, lambda r: fmt_p(r["p_lo"], r["p_hi"]))
    L += ["", "显著的配对数（p < 0.05 的对数 / 总对数）：", ""]
    L += _md_matrix(d, st, lambda r: f"{r['n_sig']} / {r['n']}")
    L += ["", "逐底座逐臂的明细：", "",
          "| 底座 | 消融臂 | 臂 AC@1 | 完整 AC@1 | Δ（案数） | 逐对 Δ 范围（案数） | 配对数 | 负 / 正 / 平 | 显著对数 | p 范围 |",
          "|---|---|--:|--:|--:|---|--:|---|--:|---|"]
    for b in d["blocks"]:
        for a in b["arms"]:
            r = st[(b["backbone"], a.label)]
            lo, hi = r["delta_lo"], r["delta_hi"]
            L.append(f"| {b['backbone']} | {zh(a.label)} | {cnt(a.mean[0])} | {cnt(b['full'].mean[0])} | {_signed_cases(r['delta_mean'])} | "
                     f"{lo if lo == hi else f'{lo}~{hi}'} | {r['n']} | {r['neg']} / {r['pos']} / {r['tie']} | {r['n_sig']} | "
                     f"{fmt_p(r['p_lo'], r['p_hi'])} |")
    L += ["", "「Δ（案数）」与「逐对 Δ 范围」的区别：前者按两边的均值算（多遍时带小数），后者是每一对实际的案数之差。", "",
          "## 5. 每格出处", "",
          "| 底座 | 格 | 登记项 | 遍数 | 档位 | AC@1 逐遍 | 复用了什么 | 运行目录 |", "|---|---|---|--:|---|---|---|---|"]
    for b in d["blocks"]:
        for c in [b["full"]] + b["arms"]:
            L.append(f"| {b['backbone']} | {zh(c.label)} | `{c.key}` | {c.n_runs} | {'、'.join(c.tier_labels())} | "
                     f"{' / '.join(cnt(r.ac[0]) for r in c.runs)} | {'、'.join(f'`{x}`' for x in c.reused()) or '—'} | "
                     f"{'、'.join(f'`{r.name}`' for r in c.runs)} |")
    caches = OrderedDict()
    for b in d["blocks"]:
        for x in next(a for a in b["arms"] if a.label == "raw_feed").reused():
            caches.setdefault(x, []).append(b["backbone"])
    L += ["", "## 6. 派生量（每行消融跨六个底座的汇总）", "",
          "按未取整的案数算、最后才取一位小数。「显著对数」= p < 0.05 的配对数。", "",
          "| 消融臂 | 检验的环节 | ΔAC@1 范围（百分点） | 六底座均值 Δ | 配对合计（负 / 正 / 平） | 显著对数 | p 范围 | 各底座的显著配对数 |",
          "|---|---|--:|--:|---|--:|---|---|"]
    for a, *_ in ARMS:
        r = by[a]
        L.append(f"| {zh(a)} | {facet(a)} | {fmt_pp(r['d_lo'], n)} ~ {fmt_pp(r['d_hi'], n)} | {fmt_pp(r['d_avg'], n)} | "
                 f"{r['neg']} / {r['pos']} / {r['tie']}（共 {r['n_pairs']} 对） | {r['n_sig']} | {fmt_p(r['p_lo'], r['p_hi'])} | "
                 f"{_per_bb_text(r)} |")
    L += ["", "## 7. 口径事实", ""]
    L.append("- 完整方法的遍数：" + "、".join(f"{b['backbone']} {b['full'].n_runs} 遍" for b in d["blocks"]) + "。")
    for a, *_ in ARMS:
        L.append(f"- **{zh(a)}**的遍数：" + "、".join(
            f"{b['backbone']} {next(x for x in b['arms'] if x.label == a).n_runs} 遍" for b in d["blocks"]) + "。")
    L += ["- 遍数不一（1~3 遍），表里都取均值；配对数因此随底座不同（单遍对单遍只有 1 对，三遍对四遍有 12 对）。"
          "单次运行有 ±5 案的随机波动（AGENTS.md 硬性纪律 6）。",
          "- 原始序列直喂臂读的缓存：" + "；".join(f"`{k}`（{'、'.join(v)}）" for k, v in caches.items()) + "。", *CAVEATS, "",
          "**没做的**：", "",
          "- 只对 AC@1 做了配对检验；AC@3 / AC@5 只有均值。",
          "- 表里没有显著性星号；p 与显著配对数在第 4 节的矩阵里。", "",
          "## 8. 相关文件", "",
          "- LaTeX 表与排版预览：`paper/notes/_ablation_table_six_backbones_preview.{tex,pdf}`（第 1 页消融表，第 2 页 Δ、p 与显著配对数的矩阵）。",
          "- 生成器：`delta_rca/paper_results/ablation_table.py`（本文件与 LaTeX 表都由它出）；主表见 `MAIN_RESULTS.md`。",
          "- 消融目录（机制读数、逐批结算、留档的实验臂）：`delta_rca/ablations/CATALOG.md`。"]
    return "\n".join(L) + "\n"


# ---------- LaTeX ----------
def _tex_caption(d: dict) -> str:
    arms = [a for b in d["blocks"] for a in b["arms"]]
    lo, hi = min(a.n_runs for a in arms), max(a.n_runs for a in arms)
    how = ("a single run" if lo == hi == 1 else f"the mean of its registered runs ({main_table._num_word(lo)} to {main_table._num_word(hi)})")
    return (f"Ablation on SCF-142 ({d['n']} cases). Each block compares \\sysname{{}} (full) with four variants on one backbone: "
            f"removing the model verdict (zero-LLM ranking), replacing the code-side measurement with raw series, removing the "
            f"reading scaffold, and re-reading the same material with the first-pass answer. \\sysname{{}} is "
            f"{main_table.runs_clause([(b['backbone'], b['full'].n_runs) for b in d['blocks']])}; each variant is {how}. "
            f"Accuracy in \\%.")


def _tex_table(d: dict, f, unit: str) -> str:
    L = ["\\toprule",
         " & \\multicolumn{3}{c}{Accuracy (" + unit + ")} & & \\multicolumn{3}{c}{Accuracy (" + unit + ")} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){6-8}",
         "Variant & AC$@$1 & AC$@$3 & AC$@$5 & Variant & AC$@$1 & AC$@$3 & AC$@$5 \\\\"]
    for lb, rb in zip(d["blocks"][:3], d["blocks"][3:]):
        L.append("\\midrule")
        L.append(" & ".join(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{b['backbone']}}}}}" for b in (lb, rb)) + " \\\\")
        for l, r in zip([lb["full"]] + lb["arms"], [rb["full"]] + rb["arms"]):
            row = []
            for c in (l, r):
                row.append("\\textbf{\\sysname{} (full)}" if c.label == FULL else en(c.label))
                row += [f(c.mean[j]) for j in range(3)]
            L.append(" & ".join(row) + " \\\\")
    L.append("\\bottomrule")
    return "\n".join(["\\begin{tabular}{@{}lrrr@{\\hspace{14pt}}lrrr@{}}"] + L + ["\\end{tabular}"])


TEX_HEAD = {"nofacts": "\\shortstack{w/o\\\\verdict\\\\(zero LLM)}", "raw_feed": "\\shortstack{w/o\\\\measurement\\\\(raw series)}",
            "bare_table": "\\shortstack{w/o\\\\scaffold}", "reread": "\\shortstack{w/\\\\re-read}"}
MATRIX_COL = "2.35cm"                                                                       # 四列固定同宽，三块上下对齐


def _tex_matrix(d: dict, st: dict, cell, head: str) -> str:
    """行 = 底座，列 = 四行消融。小标题是普通文字行（超宽自己换行），不塞进表格。"""
    L = ["\\toprule", "Backbone & " + " & ".join(TEX_HEAD[a] for a, *_ in ARMS) + " \\\\", "\\midrule"]
    for b in d["blocks"]:
        L.append(b["backbone"] + " & " + " & ".join(cell(st[(b["backbone"], a.label)]) for a in b["arms"]) + " \\\\")
    L.append("\\bottomrule")
    return ("\\textit{" + head + "}\\par\\smallskip\n"
            "\\begin{tabular}{@{}l*{4}{>{\\centering\\arraybackslash}p{" + MATRIX_COL + "}}@{}}\n" + "\n".join(L)
            + "\n\\end{tabular}")


def render_latex(d: dict) -> str:
    n, st = d["n"], stats(d)

    def table(body: str, caption: str, label: str) -> str:
        return ("\\begin{table}[!ht]\n\\centering\n\\small\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\footnotesize\n"
                "\\setlength{\\tabcolsep}{3pt}\n" + body + "\n\\end{table}\n")

    minus = lambda s: s.replace("-", "$-$")                                                          # noqa: E731
    dashes = lambda s: s.replace("–", "--")                                                           # noqa: E731
    cap_a = "(a) $\\Delta$AC$@$1 in percentage points, variant $-$ full method; negative means the variant is worse."
    cap_b = "(b) Two-sided exact paired test on AC$@$1 over all run pairs: one value for a single pair, the range otherwise."
    cap_c = "(c) Run pairs with $p<0.05$, out of all variant-run / full-run pairs."
    parts = [_tex_matrix(d, st, lambda r: minus(fmt_pp(r["delta_mean"], n)), cap_a),
             _tex_matrix(d, st, lambda r: dashes(fmt_p(r["p_lo"], r["p_hi"])), cap_b),
             _tex_matrix(d, st, lambda r: f"{r['n_sig']}/{r['n']}", cap_c)]
    doc = ("\\documentclass[preprint,12pt]{elsarticle}\n\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n"
           "\\usepackage{booktabs}\n\\usepackage{array}\n"
           "% 方法在论文里的用名待定；定稿后只改这一行（main.tex 里现值是 Active-RCA，指 v1）\n"
           "\\newcommand{\\sysname}{delta\\_rca}\n\\begin{document}\n\n"
           + table(_tex_table(d, lambda v: pct(v, n), "\\%"), _tex_caption(d), "tab:ablation-six-backbones")
           + "\n\\clearpage\n\n"
           + table("\n\\vspace{12pt}\n".join(parts),
                   "Ablation summary on SCF-142: change in AC$@$1 when each variant replaces the full method, "
                   "and the paired test of every variant run against every full-method run.", "tab:ablation-summary")
           + "\n\\end{document}\n")
    return ("% 由 delta_rca/paper_results/ablation_table.py 生成，不要手改数字；改表先改登记表或脚本，再跑 --write。\n"
            "% 排版预览：第 1 页 = 消融表（两栏并排），第 2 页 = ΔAC@1、配对 p 与显著配对数的矩阵。"
            "数据记录见 delta_rca/paper_results/ABLATION_RESULTS.md。\n"
            + doc)


# ---------- 写入与核对 ----------
TARGETS = (("ABLATION_RESULTS.md", RECORD, render_markdown), ("LaTeX 预览", LATEX, render_latex))


def write(d: dict) -> None:
    for _name, path, render in TARGETS:
        path.write_text(render(d), encoding="utf-8")
        print(f"[ablation-table] 已写入 {path.relative_to(ROOT)}")


def check() -> int:
    d = build()
    bad = 0
    for name, path, render in TARGETS:
        if not path.exists():
            print(f"[ablation-table] 没有 {path.relative_to(ROOT)}：先跑 --write")
            bad += 1
        elif path.read_text(encoding="utf-8") != render(d):
            print(f"[ablation-table] {name} 与按登记表算出的不一致：先跑 --write")
            bad += 1
        else:
            print(f"[ablation-table] {name}：一致")
    print(f"[ablation-table] {'全部一致' if not bad else str(bad) + ' 处不一致'}")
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
