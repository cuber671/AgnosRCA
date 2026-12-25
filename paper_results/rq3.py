"""RQ3 数据记录与图表（方法形态 / 底座 / 思考档；零 LLM；只输出集合级数字）。

口径（2026-12-13 用户裁定）：只比较 zero-shot / few-shot / CoT / ReAct 四种形态，四个指标 AC@1 / AC@3 / AC@5 / MRR@5 都比；
三个因素一次只变一个，另外两个固定。数据全部来自登记表，与主表同一批登记项（`main_table.build()` 已逐格与冻结数字核对）：
  ① 方法形态：固定底座与思考档（最低档），同一底座上比四种形态
  ② 底座：固定形态与思考档（最低档），同一形态在六个底座上怎么变
     ①② 是同一批格子（四种形态 × 六底座 × 四指标，都在最低档，即主表里的格子）→ 图 `figures/fig-rq3-lowest-level.pdf`：
     行 = 指标，列 = 形态，每格六根柱 = 六底座；比同一行的四格是形态的影响，比一格里的六根柱是底座的影响
  ③ 思考档：固定形态与底座，最低档 → 开思考，四个指标的净变化
     → 图 `figures/fig-rq3-thinking.pdf`（版式同上）+ 思考档两档的精确表 `tables/rq3-thinking.tex`（一格一个数；论文已去掉附录，2026-12-14 用户裁定附录单独成文，
       此表照常生成与核对，留给单独成文的附录）
  正文小表 `tables/rq3-factors.tex`（3 行 × 4 列）：三个因素各自让每个指标最多变多少，一格一个数——换形态 / 换底座取最低档下的
     最大极差，开思考取 24 对差值的最大绝对值；放在 RQ3 开头，先给「哪个因素影响大」
数据记录 `RQ3_RESULTS.md`：三部分的表、派生量、每格出处、口径事实（只放数据，不做分析）。

用法（相对仓库根）：
  .venv/bin/python delta_rca/paper_results/rq3.py --write   # 重写数据记录、思考档两档表、两张图
  .venv/bin/python delta_rca/paper_results/rq3.py --check   # 数据记录与思考档两档表逐字核对，不一致即退出码 1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.paper_results import collect, compute, main_table                      # noqa: E402

HERE = Path(__file__).resolve().parent
RECORD = HERE / "RQ3_RESULTS.md"
PAPER = ROOT / "delta_rca" / "paper"
TABLE_THINK = PAPER / "tables" / "rq3-thinking.tex"               # 思考档两档的精确表（论文已无附录，留给单独成文的附录）
TABLE_FACTORS = PAPER / "tables" / "rq3-factors.tex"             # 正文：三个因素各自的最大变化（3 行 × 4 列）
FIG_DIR = PAPER / "figures"
FIG_LOW, FIG_THINK = "fig-rq3-lowest-level.pdf", "fig-rq3-thinking.pdf"

METRICS = ("ac@1", "ac@3", "ac@5", "mrr@5")                       # 四个指标；前三个在冻结数字里是案数，最后一个是三位小数
AC = METRICS[:3]
OURS = main_table.OURS
# 思考档的四种形态：(主表行名, 索引里的方法记号)。顺序 = 正文 Setup 的顺序：提示类三种在前，ReAct 在后
THINK_FORMS = (("Zero-shot", "zeroshot"), ("Few-shot", "fewshot"), ("CoT prompting", "cot"), ("ReAct", "react"))
THINK_HIGH = {  # 开思考那档的登记键。最低档不另立条目，一律取主表那一格（同一遍运行），保证两处同格同数
    "MiniMax-M3": {"zeroshot": "think_m3_zeroshot_high", "fewshot": "think_m3_fewshot_high", "cot": "think_m3_cot_high",
                   "react": "think_m3_react_high"},
    "MiniMax-M3.1-Flash": {"zeroshot": "think_m3_1_flash_zeroshot_high", "fewshot": "think_m3_1_flash_fewshot_high",
                           "cot": "think_m3_1_flash_cot_high", "react": "think_m3_1_flash_react_high"},
    "DeepSeek-V4.1-Flash": {"zeroshot": "think_dsflash_zeroshot_high", "fewshot": "think_dsflash_fewshot_high",
                            "cot": "think_dsflash_cot_high", "react": "think_dsflash_react_high"},
    "Qwen3.5-Plus": {"zeroshot": "think_qwen35plus_zeroshot_high", "fewshot": "think_qwen35plus_fewshot_high",
                     "cot": "think_qwen35plus_cot_high", "react": "think_qwen35plus_react_high"},
    "Qwen3.5-Flash": {"zeroshot": "think_qwen35flash_zeroshot_high", "fewshot": "think_qwen35flash_fewshot_high",
                      "cot": "think_qwen35flash_cot_high", "react": "think_qwen35flash_react_high"},
    "GPT-5.6-Terra": {"zeroshot": "think_terra_zeroshot_high", "fewshot": "think_terra_fewshot_high",
                      "cot": "think_terra_cot_high", "react": "think_terra_react_high"},
}
# 柱色 = 底座（2026-12-14 用户裁定：图 7 / 图 8 按底座上色）。Okabe–Ito 色盲安全调色板去掉黑、黄两色；
# 相邻两根柱取色相最远的一对，灰度打印时横轴短名仍然认得出柱子
BACK_COLOR = {"MiniMax-M3": "#0072B2", "MiniMax-M3.1-Flash": "#D55E00", "DeepSeek-V4.1-Flash": "#009E73",
              "Qwen3.5-Plus": "#CC79A7", "Qwen3.5-Flash": "#56B4E9", "GPT-5.6-Terra": "#E69F00"}
EDGE, INK = "#1B1F23", "#1B1F23"                            # 柱边用中性深色，六种填充色通用
SHORT = {"MiniMax-M3": "M3", "MiniMax-M3.1-Flash": "3.1F", "DeepSeek-V4.1-Flash": "DS", "Qwen3.5-Plus": "Q+",
         "Qwen3.5-Flash": "QF", "GPT-5.6-Terra": "GPT"}
# 柱状图横轴的短名。GPT-5.6-Terra 写全称、不缩写成 GT（2026-12-14 用户裁定：GT 容易读成 ground truth）；
# 它约 17.7 mm 长，所以横轴标签竖排、图底部按最长的标签留白（grid 里的 BOTTOM_MM）。
BOTTOM_MM = 20.0                                                # 图底部留给竖排标签的高度（mm），含刻度间距与余量
NAME = {"ac@1": "AC@1", "ac@3": "AC@3", "ac@5": "AC@5", "mrr@5": "MRR@5"}
CASES_LABEL_ROOM, MRR_LABEL_ROOM = 6, 0.02                                 # 柱状图负侧给案数标注留的余量（案 / MRR）


def level_en(block: str, raw: str) -> str:
    """冻结材料里运行声明的档位 → 记录里的说法。认不出直接报错，不猜。"""
    word = {"off": "disabled", "none": "disabled", "on": "enabled", "low": "vendor low", "suppress": "lowest channel level"}
    if raw in word:
        return word[raw]
    if raw == "default":
        return "disabled (vendor default)" if block in main_table.NO_THINK_DEFAULT else "vendor default (thinking on)"
    if raw == "max":
        return "vendor default (max)"
    raise ValueError(f"{block} 的运行档位 {raw!r} 不在词表里")


def _sgn(v: float) -> int:
    return (v > 0) - (v < 0)


def _show(k: str):
    """差值的记录口径：AC 带符号的整数案，MRR@5 带符号的三位小数。"""
    return (lambda v: f"{v:+.3f}") if k == "mrr@5" else (lambda v: f"{v:+d}")


def _mean_show(k: str, v: float, n: int) -> str:
    """平均变化的记录口径：AC 给带一位小数的案数与百分点，MRR@5 给三位小数。"""
    return f"{v:+.3f}" if k == "mrr@5" else f"{v:+.1f} 案（{fmt_delta(k, v, n)} 个百分点）"


def _spread(names: list, vals: list) -> dict:
    """固定其余变量时，一个因素各水平上的取值范围：最低、最高、极差，以及取到最低 / 最高的水平（并列都列出）。"""
    lo, hi = min(vals), max(vals)
    return {"lo": lo, "hi": hi, "spread": hi - lo, "hi_names": [x for x, v in zip(names, vals) if v == hi],
            "lo_names": [x for x, v in zip(names, vals) if v == lo]}


def fmt(k: str, v: float, n: int) -> str:
    """论文口径：AC 给一位小数的百分比，MRR@5 给三位小数。"""
    return f"{v:.3f}" if k == "mrr@5" else main_table.pct(v, n)


def fmt_delta(k: str, v: float, n: int) -> str:
    """差值的论文口径：AC 给百分点，MRR@5 给三位小数，都带符号。"""
    return f"{v:+.3f}" if k == "mrr@5" else main_table.pp(v, n) if v < 0 else "+" + main_table.pp(v, n)


# ---------- 取数 ----------
def build() -> dict:
    m = main_table.build()
    reg = compute.load_registry()
    entries = {e["key"]: e for e in reg["entries"]}
    nums = json.loads(compute.NUMBERS.read_text(encoding="utf-8"))["entries"]
    index = {r["ref"]: r for r in json.loads((HERE / "index.json").read_text(encoding="utf-8"))["runs"]}
    n = m["n"]
    backs = [name for name, _ in m["groups"]]
    cells = {(name, c.method): c for name, g in m["groups"] for c in g}
    forms = [f for f, _ in THINK_FORMS]

    # ①② 最低思考档下的格子 = 主表里的格子（四种形态都是单遍运行）
    low = {}
    for b in backs:
        for f in forms:
            c = cells[(b, f)]
            if c.n_runs != 1:
                raise ValueError(f"{b} × {f} 在主表里是 {c.n_runs} 遍运行，RQ3 的两档都要求单遍")
            low[(b, f)] = {"ac@1": c.mean[0], "ac@3": c.mean[1], "ac@5": c.mean[2], "mrr@5": c.mrr, "key": c.key, "run": c.runs[0]}
    by_backbone = [{"backbone": b, "vals": {k: [low[(b, f)][k] for f in forms] for k in METRICS}} for b in backs]
    for r in by_backbone:
        r["span"] = {k: _spread(forms, r["vals"][k]) for k in METRICS}                 # ① 固定底座与指标：比四种形态
    by_form = [{"form": f, "vals": {k: [low[(b, f)][k] for b in backs] for k in METRICS}} for f in forms]
    for r in by_form:
        r["span"] = {k: _spread(backs, r["vals"][k]) for k in METRICS}                 # ② 固定形态与指标：比六个底座
    form_range = {k: {"lo": min((r["span"][k]["spread"], r["backbone"]) for r in by_backbone),
                      "hi": max((r["span"][k]["spread"], r["backbone"]) for r in by_backbone)} for k in METRICS}
    back_range = {k: {"lo": min((r["span"][k]["spread"], r["form"]) for r in by_form),
                      "hi": max((r["span"][k]["spread"], r["form"]) for r in by_form)} for k in METRICS}
    n_best = {f: sum(f in r["span"]["ac@1"]["hi_names"] for r in by_backbone) for f in forms}     # AC@1 上在几个底座里最高
    level_range = {k: (min(x[k] for x in low.values()), max(x[k] for x in low.values())) for k in METRICS}

    # ③ 思考档：最低档 = 主表那一格；开思考那档 = 登记项，单遍
    pairs = []
    for b in backs:
        for form_name, slug in THINK_FORMS:
            c = cells[(b, form_name)]
            key = THINK_HIGH[b][slug]
            if key not in entries:
                raise ValueError(f"{b} × {form_name} 开思考那档的登记项 {key!r} 不在 registry.yaml 里")
            e = entries[key]
            if e.get("role") != "基线":
                raise ValueError(f"{key} 的角色是 {e.get('role')!r}，不是基线")
            if len(e["runs"]) != 1:
                raise ValueError(f"{key} 不是单遍运行")
            run = e["runs"][0]
            hi, row = nums[key]["overall"], index[run]
            if collect.BACKBONES[row["backbone"]] != b or collect.LLM_BASELINES[row["method"]].lower() != form_name.lower():
                raise ValueError(f"{key} 的运行 {run} 不是 {b} × {form_name}")
            # 冻结数字的 MRR@5 取三位小数，索引里是四位：按三位小数比
            if hi["n"] != n or any(abs(hi[k] - row[k]) > 0.0005 + 1e-9 if k == "mrr@5" else hi[k] != row[k] for k in METRICS):
                raise ValueError(f"{key} 的冻结数字与索引不一致：先跑 collect.py --write 与 compute.py --write")
            lv_lo, lv_hi = c.raw_tiers[0], compute.collect.load_snapshot(run)["thinking"] or row["variant"]
            if run in c.runs or lv_lo == lv_hi:
                raise ValueError(f"{b} × {form_name} 的两档不是两个不同的档位（{lv_lo!r} / {lv_hi!r}）")
            h = {k: float(hi[k]) for k in METRICS}
            delta = {k: round(h[k] - low[(b, form_name)][k], 3) for k in METRICS}
            if any(not float(delta[k]).is_integer() for k in AC):
                raise ValueError(f"{b} × {form_name} 的 AC 差值不是整数案：两档必须都是单遍运行")
            delta = {k: int(v) if k in AC else v for k, v in delta.items()}           # AC 的差值存成整数案
            pairs.append({"backbone": b, "form": form_name, "low_key": c.key, "low_run": c.runs[0], "high_key": key, "high_run": run,
                          "low": {k: low[(b, form_name)][k] for k in METRICS}, "high": h, "delta": delta,
                          "level_low": lv_lo, "level_high": lv_hi})
    if len(pairs) != len(THINK_FORMS) * len(backs):
        raise ValueError("思考档的配对数不对")

    def tally(sel: list, k: str) -> dict:
        s = [_sgn(p["delta"][k]) for p in sel]
        return {"down": s.count(-1), "flat": s.count(0), "up": s.count(1),
                "lo": min(p["delta"][k] for p in sel), "hi": max(p["delta"][k] for p in sel)}

    t_all = {k: tally(pairs, k) for k in METRICS}
    mean_delta = {k: sum(p["delta"][k] for p in pairs) / len(pairs) for k in METRICS}     # 24 对的平均变化（开思考 − 最低档）
    factor_max = {  # 正文小表：单个因素让每个指标最多变多少（其余两个固定）。形态与底座取最低档下的最大极差，思考档取 24 对差值的最大绝对值
        "Method form": {k: form_range[k]["hi"][0] for k in METRICS},
        "Backbone": {k: back_range[k]["hi"][0] for k in METRICS},
        "Thinking level": {k: max(abs(t_all[k]["lo"]), abs(t_all[k]["hi"])) for k in METRICS}}
    # 正文结尾两句：开思考一行四个指标都是最小；它与另两个因素的比值在 AC@5 上最小。不成立就报错，不让正文说过头
    if not all(factor_max["Thinking level"][k] < factor_max["Method form"][k] and factor_max["Thinking level"][k] < factor_max["Backbone"][k]
               for k in METRICS):
        raise ValueError(f"开思考的最大变化不是每个指标都最小：{factor_max}")
    ratio = {k: (factor_max["Thinking level"][k] / factor_max["Method form"][k], factor_max["Thinking level"][k] / factor_max["Backbone"][k])
             for k in METRICS}                                                         # 开思考 ÷ 形态、开思考 ÷ 底座；越接近 1 差距越小
    if any(max(ratio, key=lambda k: ratio[k][j]) != "ac@5" for j in (0, 1)):
        raise ValueError(f"开思考与另两个因素的差距不在 AC@5 上最小：{ratio}")

    ours = {b: {**{k: cells[(b, OURS)].mean[j] for j, k in enumerate(AC)}, "mrr@5": cells[(b, OURS)].mrr} for b in backs}
    top = {k: max(max(p["low"][k], p["high"][k]) for p in pairs) for k in METRICS}                 # 四种形态在两档所有格子里的最高值
    return {"n": n, "ledger_as_of": m["ledger_as_of"], "backs": backs, "forms": forms, "low": low,
            "by_backbone": by_backbone, "by_form": by_form, "form_range": form_range, "back_range": back_range,
            "n_best": n_best, "level_range": level_range, "pairs": pairs,
            "tally": t_all, "mean_delta": mean_delta, "factor_max": factor_max, "ratio": ratio,
            "tally_form": {f: {k: tally([p for p in pairs if p["form"] == f], k) for k in METRICS} for f in forms},
            "ours": ours, "top": top}


# ---------- 数据记录 ----------
def render_record(d: dict) -> str:
    n, backs, forms, M = d["n"], d["backs"], d["forms"], METRICS
    pct, cnt = main_table.pct, main_table.cnt
    head = "| " + " | ".join(NAME[k] for k in M) + " |"
    rule = "|" + "---|" * (len(M) + 1)
    L = [f"# RQ3 数据记录（方法形态 / 底座 / 思考档；{n} 案；台账截至 {d['ledger_as_of']}）", "",
         "数据记录，只有表与口径事实。来源：`main_table.build()`（登记表 + 冻结材料，已逐格与 `numbers.json` 核对）与登记表里开思考那档的条目，"
         "本文件 `--write` 重算；**不要手改**。", "",
         "## 1. 怎么读", "",
         "- 口径：只比较 zero-shot / few-shot / CoT prompting / ReAct 四种形态；AC@1 / AC@3 / AC@5 / MRR@5 四个指标都比；"
         "三个因素（方法形态、底座、思考档）一次只变一个，另外两个固定。",
         "- 最低思考档下的「四种形态 × 六底座 × 四指标」就是主表里的格子（第 2 节）。按底座看是形态的影响（第 3 节），按形态看是底座的影响（第 4 节），"
         "对应论文图 `fig:rq3-lowest-level`。",
         "- 思考档：固定形态与底座，最低档 → 开思考，四个指标的净变化（第 5 节），对应论文图 `fig:rq3-thinking`；两档的精确值另出为 `tables/rq3-thinking.tex`（论文已无附录，此表留给单独成文的附录）。",
         "- 表里每格只写一个数：单遍运行取那一遍；同一格在主表、本记录、论文各表里同数。", "",
         "## 2. 最低思考档下的取值（主表里的格子）", "",
         "### 2.1 论文口径（AC 一位小数百分比，MRR@5 三位小数）", "",
         "| 底座 | 形态 | " + head[2:], rule]
    for b in backs:
        for f in forms:
            L.append(f"| {b} | {f} | " + " | ".join(fmt(k, d["low"][(b, f)][k], n) for k in M) + " |")
    L += ["", "### 2.2 案数核对（MRR@5 三位小数）", "", "| 底座 | 形态 | " + head[2:], rule]
    for b in backs:
        for f in forms:
            L.append(f"| {b} | {f} | " + " | ".join(cnt(d["low"][(b, f)][k]) if k != "mrr@5" else f"{d['low'][(b, f)][k]:.3f}" for k in M) + " |")
    L += ["", "## 3. ① 方法形态的影响（固定底座与思考档：同一底座、同一指标上比四种形态）", "",
          "| 底座 | 指标 | 最高 | 最低 | 极差（AC 百分点 / MRR） |", "|---|---|---|---|--:|"]
    for r in d["by_backbone"]:
        for k in M:
            s = r["span"][k]
            v = ", ".join(f"{x} {fmt(k, r['vals'][k][forms.index(x)], n)}" for x in s["hi_names"])
            w = ", ".join(f"{x} {fmt(k, r['vals'][k][forms.index(x)], n)}" for x in s["lo_names"])
            L.append(f"| {r['backbone']} | {NAME[k]} | {v} | {w} | {fmt_delta(k, s['spread'], n).lstrip('+')} |")
    L += ["", "## 4. ② 底座的影响（固定形态与思考档：同一形态、同一指标上比六个底座）", "",
          "| 形态 | 指标 | 最好 | 最差 | 极差（AC 百分点 / MRR） |", "|---|---|---|---|--:|"]
    for r in d["by_form"]:
        for k in M:
            s = r["span"][k]
            v = ", ".join(f"{x} {fmt(k, r['vals'][k][backs.index(x)], n)}" for x in s["hi_names"])
            w = ", ".join(f"{x} {fmt(k, r['vals'][k][backs.index(x)], n)}" for x in s["lo_names"])
            L.append(f"| {r['form']} | {NAME[k]} | {v} | {w} | {fmt_delta(k, s['spread'], n).lstrip('+')} |")
    L += ["", "### 派生量（AC 按未取整的案数换算成百分点；MRR 为三位小数）", ""]
    for k in M:
        fr, br = d["form_range"][k], d["back_range"][k]
        unit = "" if k == "mrr@5" else " 个百分点"
        L.append(f"- {NAME[k]}：形态的极差 {fmt_delta(k, fr['lo'][0], n).lstrip('+')}{unit}（{fr['lo'][1]}）~ "
                 f"{fmt_delta(k, fr['hi'][0], n).lstrip('+')}{unit}（{fr['hi'][1]}）；"
                 f"底座的极差 {fmt_delta(k, br['lo'][0], n).lstrip('+')}{unit}（{br['lo'][1]}）~ {fmt_delta(k, br['hi'][0], n).lstrip('+')}{unit}（{br['hi'][1]}）。")
    L.append("- 最低档下 24 格的取值范围：" + "；".join(
        f"{NAME[k]} {fmt(k, d['level_range'][k][0], n)}~{fmt(k, d['level_range'][k][1], n)}" for k in M) + "。")
    L.append("- AC@1 上在各底座里最高的次数：" + "、".join(f"{f} {d['n_best'][f]}" for f in forms) + "（共六个底座，并列都计）。")
    L.append("- 三个因素各自让每个指标最多变多少（正文表 `tab:rq3-factors`，一格一个数 = 最大变化；依次 AC@1 / AC@3 / AC@5 / MRR@5，"
             "AC 百分点 / MRR@5 三位小数；形态与底座取最低档下的最大极差，思考档取 5.5 节 24 对差值的最大绝对值）：" + "；".join(
                 f"{name} " + " / ".join(fmt_delta(k, v[k], n).lstrip("+") for k in M) for name, v in d["factor_max"].items()) + "。")
    L.append("- 开思考 ÷ 形态、开思考 ÷ 底座（正文结尾：开思考一行四个指标都是最小，差距在 AC@5 上最小）：" + "；".join(
        f"{NAME[k]} {d['ratio'][k][0]:.2f} / {d['ratio'][k][1]:.2f}" for k in M) + "。")
    L += ["", "## 5. ③ 思考档（固定形态与底座：最低档 → 开思考）", "",
          "### 5.1 两档各是什么（冻结材料里运行声明的档位）", "",
          "| 底座 | 最低档 | 开思考 | 声明的档位记号（冻结材料） |", "|---|---|---|---|"]
    for b in backs:
        bs = [p for p in d["pairs"] if p["backbone"] == b]
        lo = "、".join(sorted({level_en(b, p["level_low"]) for p in bs}))            # 各形态声明的档位不同但含义相同的并成一句
        hi = "、".join(sorted({level_en(b, p["level_high"]) for p in bs}))
        raw = "、".join(sorted({p["level_low"] for p in bs} | {p["level_high"] for p in bs}))
        L.append(f"| {b} | {lo} | {hi} | `{raw}` |")
    for title, f in (("5.2 两档取值（AC 案数，MRR@5 三位小数；一格一个数）", lambda k, v: f"{v:.3f}" if k == "mrr@5" else f"{v:.0f}"),
                     ("5.3 两档取值（论文口径）", lambda k, v: fmt(k, v, n))):
        L += ["", f"### {title}", "",
              "| 底座 | 形态 | " + " | ".join(f"{NAME[k]} 最低档 | {NAME[k]} 开思考" for k in M) + " |", "|---|---|" + "--:|" * (2 * len(M))]
        for p in d["pairs"]:
            L.append(f"| {p['backbone']} | {p['form']} | " + " | ".join(f"{f(k, p['low'][k])} | {f(k, p['high'][k])}" for k in M) + " |")
    L += ["", "### 5.4 差值 = 开思考 − 最低档（AC 案数，MRR@5 三位小数；柱状图画净变化）", "",
          "| 底座 | 形态 | " + head[2:], rule]
    for p in d["pairs"]:
        L.append(f"| {p['backbone']} | {p['form']} | " + " | ".join(_show(k)(p["delta"][k]) for k in M) + " |")
    L += ["", "### 5.5 升 / 平 / 降的配对数与差值范围", "",
          "| 范围 | 指标 | 降 | 平 | 升 | 最小差 | 最大差 |", "|---|---|--:|--:|--:|--:|--:|"]
    for scope, t in [("24 对", d["tally"])] + [(f"仅 {f}", d["tally_form"][f]) for f in forms]:
        for k in M:
            show = _show(k)
            L.append(f"| {scope} | {NAME[k]} | {t[k]['down']} | {t[k]['flat']} | {t[k]['up']} | {show(t[k]['lo'])} | {show(t[k]['hi'])} |")
    L += ["", "- 24 对的平均变化（开思考 − 最低档）：" + "；".join(f"{NAME[k]} {_mean_show(k, d['mean_delta'][k], n)}" for k in M) + "。"]
    L += ["", "### 5.6 每格出处", "",
          "| 底座 | 形态 | 最低档登记项 | 最低档运行 | 开思考登记项 | 开思考运行 |", "|---|---|---|---|---|---|"]
    for p in d["pairs"]:
        L.append(f"| {p['backbone']} | {p['form']} | `{p['low_key']}` | `{p['low_run']}` | `{p['high_key']}` | `{p['high_run']}` |")
    L += ["", "## 6. 与本方法的对照（只列数）", "",
          "- 四种形态在两档全部 48 个格子里各指标的最高值：" + "；".join(f"{NAME[k]} {fmt(k, d['top'][k], n)}" for k in M) + "。",
          "- 本方法（主表，最低档）各底座的取值：", "",
          "| 底座 | " + head[2:], rule]
    for b in backs:
        L.append(f"| {b} | " + " | ".join(fmt(k, d["ours"][b][k], n) for k in M) + " |")
    L += ["", "## 7. 口径事实", "",
          "- 最低档 = 主表那一格的同一遍运行；开思考那档 = 登记项 `think_*_high`，各一遍。两档都是单遍运行，AC 的差值是整数案。",
          "- 差值是净变化（开思考命中的案数 − 最低档命中的案数），不是逐案方向一致的案数；逐案材料不在本记录里。",
          "- 本方法只有最低档的运行（MiniMax-M3.1-Flash 为厂商低档、GPT-5.6-Terra 为渠道最低档），没有开思考的对照，所以不进本节的图。",
          "- mABC / MicroRCA-Agent / TrioXpert / DecompRCA 没有开思考的运行，不进本节的比较（只在主表里）。",
          "- 每个方法、每个底座、每档各只用一个数（单遍运行）。", ""]
    return "\n".join(L)


# ---------- LaTeX ----------
def render_think_table(d: dict) -> str:
    """思考档两档的精确表：四种形态在两档上的四个指标。一格一个数（最低档、开思考各一列）。
    论文已去掉附录（2026-12-14 用户裁定：附录单独成文），本表不在 main.tex 里；留给单独成文的附录，届时题注按 v8.21
    写成「标题 + 读表说明」（低档 / 高档与单位）。
    浮动参数不给 p：带 p 时这张表会被排成单独的一页、夹在参考文献中间（2026-12-14 实测）；只给 h / t / b，
    它排在下一页页顶、参考文献接在表后。"""
    n = d["n"]
    L = [r"\begin{table}[!htb]", r"\centering", r"\small",
         r"\caption{Four LLM baseline forms at two thinking levels on SCF-142 (AC@1, AC@3, AC@5, and MRR@5).}",
         r"\label{tab:rq3-thinking}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}llcccccccc@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{AC$@$1} & \multicolumn{2}{c}{AC$@$3} & \multicolumn{2}{c}{AC$@$5} & \multicolumn{2}{c}{MRR$@$5} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
         r"Backbone & Form & Low & High & Low & High & Low & High & Low & High \\", r"\midrule"]
    for bi, b in enumerate(d["backs"]):
        for fi, p in enumerate([q for q in d["pairs"] if q["backbone"] == b]):
            head = r"\multirow{4}{*}{" + b + "}" if fi == 0 else ""
            L.append(head + f" & {p['form']} & " + " & ".join(
                f"{main_table.pct(p['low'][k], n)} & {main_table.pct(p['high'][k], n)}" for k in AC)
                + f" & {p['low']['mrr@5']:.3f} & {p['high']['mrr@5']:.3f} \\\\")
        L.append(r"\midrule" if bi < len(d["backs"]) - 1 else r"\bottomrule")
    L += [r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def render_factor_table(d: dict) -> str:
    """正文小表：三个因素各自让每个指标最多变多少（3 行 × 4 列，一格一个数）。数与记录的派生量同源（`factor_max`）。
    题注 = 标题 + 必要的一句说明（单位；2026-12-19 用户裁定：题注只保留标题和必要的说明，必须简洁紧凑——每格是什么标题已说，只留单位）；
    「最大变化」对三个因素各怎么算仍写在 RQ3 正文里。"""
    n = d["n"]
    L = [r"\begin{table}[!htbp]", r"\centering", r"\small",
         r"\caption{Largest change in each metric under each factor. AC@$k$ in percentage points; "
             r"MRR@5 in absolute differences.}",
         r"\label{tab:rq3-factors}",
         r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r"Factor varied & AC$@$1 & AC$@$3 & AC$@$5 & MRR$@$5 \\", r"\midrule"]
    for name, v in d["factor_max"].items():
        L.append(name + " & " + " & ".join(f"{v[k]:.3f}" if k == "mrr@5" else main_table.pp(v[k], n) for k in METRICS) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


# ---------- 图 ----------
def render_figures(d: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.unicode_minus": False})
    W_MM, FS = 137.5, 8                                                 # 正文全宽（按 \textwidth 放入，不缩放）；图内文字不小于 8 pt
    TOP_MM = 14.0                                                       # 顶部留给两行图例 + 格标题 + 上边距的高度
    backs, forms, n, M = d["backs"], d["forms"], d["n"], METRICS
    if set(backs) != set(BACK_COLOR):                                   # 底座名单变了先补颜色，不悄悄兜底
        raise ValueError(f"底座与柱色表对不上：{sorted(set(backs) ^ set(BACK_COLOR))}")

    def grid(rows: list, take, height_mm: int, fname: str, left: float = 0.078) -> None:
        """两张图共用的版式：行 = 四个指标（rows 给每行的纵轴范围、刻度、要不要画零线和标数），列 = 四种形态，
        每格六根柱 = 六底座（主表顺序），柱色按底座，图顶图例给底座全名；横轴短名照旧。"""
        fig, axes = plt.subplots(len(rows), len(forms), figsize=(W_MM / 25.4, height_mm / 25.4), sharex=True, sharey="row")
        for j, f in enumerate(forms):
            for r, spec in enumerate(rows):
                ax = axes[r, j]
                vals = [take(f, spec["k"], b) for b in backs]
                ax.bar(range(len(backs)), vals, width=0.72, color=[BACK_COLOR[b] for b in backs], edgecolor=EDGE, linewidth=0.5,
                       zorder=2)
                if spec["zero"]:                                           # 净变化图：标出零线
                    ax.axhline(0, color=INK, lw=0.8, zorder=3)
                if spec["labels"]:                                       # 净变化的负值保留负号
                    for i, v in enumerate(vals):
                        # 相邻两位负数同高时，给负号留出水平间距。
                        dx = 0
                        if v <= -10:
                            for step in (-1, 1):
                                k = i + step
                                if 0 <= k < len(vals) and vals[k] <= -10 and abs(vals[k] - v) < 5:
                                    dx -= 1.5 * step
                        ax.annotate(str(v).replace("-", "−"), (i, v), xytext=(dx, 2 if v >= 0 else -2), textcoords="offset points", ha="center",
                                    va="bottom" if v >= 0 else "top", fontsize=FS, color=INK)
                ax.set_ylim(*spec["ylim"])
                ax.set_yticks(spec["ticks"])
                ax.set_yticklabels(spec["ticklabels"], fontsize=FS)
                ax.yaxis.grid(True, color="#E5E9EF", lw=0.5, zorder=0)
                ax.set_axisbelow(True)
                if r == 0:
                    ax.set_title(f, fontsize=FS, pad=4)
                if j == 0:
                    ax.set_ylabel(spec["ylabel"], fontsize=FS)
                if r == len(rows) - 1:                                   # 横轴短名竖排：一格 6 根，横排放不下
                    ax.set_xticks(range(len(backs)))
                    ax.set_xticklabels([SHORT[b] for b in backs], fontsize=FS, rotation=90)
                ax.tick_params(length=0, labelsize=FS)
                for sp in ("top", "right", "left") + (("bottom",) if r < len(rows) - 1 else ()):
                    ax.spines[sp].set_visible(False)
        fig.subplots_adjust(left=left, right=0.99, top=1 - TOP_MM / height_mm, bottom=BOTTOM_MM / height_mm, wspace=0.14, hspace=0.20)
        fig.legend([Patch(facecolor=BACK_COLOR[b], edgecolor=EDGE, linewidth=0.5) for b in backs],
                   [f"{b} ({SHORT[b]})" for b in backs], loc="upper center",
                   bbox_to_anchor=(0.5, 0.992), ncol=3, frameon=False, fontsize=FS, handlelength=1.0, handletextpad=0.5,
                   columnspacing=1.4, labelspacing=0.25, borderaxespad=0.0, borderpad=0.0)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        leg = fig.legends[0]
        leg_box = leg.get_window_extent(rend)                            # 图例不许压到第一行的格标题
        title_top = max(axes[0, j].title.get_window_extent(rend).y1 for j in range(len(forms)))
        if leg_box.y0 < title_top:
            raise ValueError(f"图例压到格标题：图例下沿 {leg_box.y0:.1f} < 标题上沿 {title_top:.1f}（{fname}）")
        lab_bottom = min(t.get_window_extent(rend).y0 for j in range(len(forms)) for t in axes[-1, j].get_xticklabels())
        if lab_bottom < 0:                                               # 竖排的底座标签（最长的是 GPT-5.6-Terra）不许伸出图外
            raise ValueError(f"横轴标签伸出图外：下沿 {lab_bottom:.1f} px（{fname}）——先加大 BOTTOM_MM")
        fig.savefig(FIG_DIR / fname)
        plt.close(fig)

    def low(f: str, k: str, b: str) -> float:
        return 100 * d["low"][(b, f)][k] / n if k in AC else d["low"][(b, f)][k]

    def delta(f: str, k: str, b: str) -> float:
        return next(p for p in d["pairs"] if p["backbone"] == b and p["form"] == f)["delta"][k]

    pct_ticks = [0, 20, 40, 60, 80, 100]
    mrr_ticks = [0.0, 0.2, 0.4, 0.6, 0.8]
    # ① 最低思考档下的取值：AC 百分比 0~100，MRR@5 0~0.8（柱子从 0 起）
    grid([dict(k="ac@1", ylim=(0, 100), ticks=pct_ticks, ticklabels=[str(t) for t in pct_ticks], ylabel="AC@1 (%)", zero=False, labels=False),
          dict(k="ac@3", ylim=(0, 100), ticks=pct_ticks, ticklabels=[str(t) for t in pct_ticks], ylabel="AC@3 (%)", zero=False, labels=False),
          dict(k="ac@5", ylim=(0, 100), ticks=pct_ticks, ticklabels=[str(t) for t in pct_ticks], ylabel="AC@5 (%)", zero=False, labels=False),
          dict(k="mrr@5", ylim=(0, 0.8), ticks=mrr_ticks, ticklabels=[f"{t:.1f}" for t in mrr_ticks], ylabel="MRR@5", zero=False, labels=False)],
         low, 128, FIG_LOW)
    # ② 开思考后的净变化：三行 AC 共用一个纵轴（便于跨指标比大小），MRR@5 自成一档
    top_c = max(abs(p["delta"][k]) for p in d["pairs"] for k in AC)
    lim_c = 5 * math.ceil((top_c + 3) / 5)                               # 最大的柱连同标注留出余量，取 5 的倍数
    top_m = max(abs(p["delta"]["mrr@5"]) for p in d["pairs"])
    lim_m = 0.10 * math.ceil((top_m + 0.01) / 0.10)
    n_c = max(1, lim_c // 15)
    c_ticks = [15 * i for i in range(-n_c, n_c + 1)]                     # 对称刻度且包含 0，避免密集数字墙
    n_m = max(1, int(round(lim_m / 0.10)))
    m_ticks = [round(0.10 * i, 2) for i in range(-n_m, n_m + 1)]
    grid([dict(k=k, ylim=(-lim_c - CASES_LABEL_ROOM, lim_c), ticks=c_ticks, ticklabels=[f"{t:+d}" if t else "0" for t in c_ticks],
               ylabel=f"Δ top-{k.split('@')[1]} hits", zero=True, labels=True) for k in AC]      # 行标题要短：一行只有 3 厘米高
         + [dict(k="mrr@5", ylim=(-lim_m - MRR_LABEL_ROOM, lim_m + 0.01), ticks=m_ticks,
                 ticklabels=[f"{t:+.2f}" if t else "0" for t in m_ticks], ylabel="ΔMRR@5", zero=True, labels=False)],
         delta, 128, FIG_THINK, left=0.097)


# ---------- 写入与核对 ----------
TARGETS = (("RQ3_RESULTS.md", RECORD, render_record), ("正文影响幅度表", TABLE_FACTORS, render_factor_table),
           ("思考档两档表", TABLE_THINK, render_think_table))


def write(d: dict | None = None) -> None:
    d = d or build()
    for _name, path, render in TARGETS:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(d), encoding="utf-8")
        print(f"[rq3] 已写入 {path.relative_to(ROOT)}")
    render_figures(d)
    for f in (FIG_LOW, FIG_THINK):
        print(f"[rq3] 已写入 {(FIG_DIR / f).relative_to(ROOT)}")


def check() -> int:
    d = build()
    bad = 0
    for name, path, render in TARGETS:
        if not path.exists():
            print(f"[rq3] 没有 {path.relative_to(ROOT)}：先跑 --write")
            bad += 1
        elif path.read_text(encoding="utf-8") != render(d):
            print(f"[rq3] {name} 与按登记表算出的不一致：先跑 --write")
            bad += 1
        else:
            print(f"[rq3] {name}：一致")
    for f in (FIG_LOW, FIG_THINK):
        if not (FIG_DIR / f).exists():
            print(f"[rq3] 没有 {f}：先跑 --write")
            bad += 1
    print(f"[rq3] {'全部一致' if not bad else str(bad) + ' 处不一致'}")
    return 1 if bad else 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.write:
        write()
    if a.check:
        sys.exit(check())


if __name__ == "__main__":
    main()
