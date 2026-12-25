"""主实验数据记录（六底座主表；零 LLM；真因只在评价侧读取，只输出集合级数字）。

把登记表（registry.yaml）里构成论文主表的条目排成一张表——统计方法 8 条只列一次（不调 LLM，与底座无关），
六个底座各一块（8 条 LLM 基线 + 本方法），三个指标 AC@1 / AC@3 / AC@5——出两样东西：
  - MAIN_RESULTS.md：写论文用的主实验数据记录（论文口径的表、案数核对表、每格出处、派生量、口径说明）；
  - paper/notes/_main_table_six_backbones_preview.tex：同一张表的 LaTeX（第 1 页百分比，第 2 页整数案数），排版预览用。
指标与 numbers.json 同一把尺子（compute.run_metrics：从冻结材料重算）。多遍运行按逐次运行取均值、不先取整，
再与 numbers.json 里取过一位小数的数字逐格核对——numbers.json 不新鲜时这里直接报错。
派生量（最强基线、差值、跨底座极差等）一律按未取整的案数算，最后才格式化。
没给出榜单的案（榜单为空，计零分）也从冻结材料逐案数出来：LLM 基线再按终态分成到达调用上限（STEP_CAP）与其余。
运行次数（每格跑一次还是几次取均值）记在本记录里（§6），并由 setup_runs_tex 生成论文 §6.1 Setup 的三句
（2026-12-19 评审预演后用户同意补写，修订 2026-12-14「Setup 不写遍数」；单测逐句锁进正文）。
表注仍不写遍数，mABC 两格的补跑只记在本记录里（§5.3、§6），不进论文——2026-12-14 用户裁定：
论文关注最终结果，不写实验过程的细节。

用法（相对仓库根）：
  .venv/bin/python delta_rca/paper_results/main_table.py --write   # 重写上面两份文件
  .venv/bin/python delta_rca/paper_results/main_table.py --check   # 与磁盘上的两份文件逐字核对，不一致即退出码 1
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.eval.inspected_cases import inspected_as_of                              # noqa: E402
from delta_rca.paper_results import compute                                                # noqa: E402

HERE = Path(__file__).resolve().parent
RECORD = HERE / "MAIN_RESULTS.md"
LATEX = ROOT / "paper/notes/_main_table_six_backbones_preview.tex"
TABLE_PAPER = ROOT / "delta_rca" / "paper" / "tables" / "main.tex"           # 论文里的主表（delta_rca 论文工程；AC@1/3/5 + MRR@5）
KEYS = ("ac@1", "ac@3", "ac@5")
OURS = "delta_rca"
STAT_BLOCK = "统计方法"
ROLES_OK = ("基线", "正式")
# mABC 两个底座上「没出榜的案补跑」前后对照（§5.3 下表从这里出数；只记在记录里，不进论文）。
# 首遍的数字是手写常量：首遍材料在仓库外（collect.py 不扫），登记表里只有补跑后的记录。出处 baselines/mabc/RESULTS.md
# 「超帽案补跑」两节；2026-12-14 用首遍备份的 run_records.jsonl 重算核对一致（首遍已出榜的案榜单没动，首遍空榜的案全部出榜）。
# 每项 = (底座, 首遍 AC@1 / AC@3 / AC@5 命中数, 首遍没出榜的案数, 补跑时每案最多跑几遍)
MABC_BACKUP_DIR = "/home/llm_rca/RCA/_mabc_m31flash_rerun_12013/"
MABC_FIRST_RUN = (("MiniMax-M3.1-Flash", (28, 49, 66), 61, 5), ("Qwen3.5-Flash", (9, 19, 27), 108, 6))
# §5.3 里关于 mABC 空榜案补跑的说明（口径事实，不是算出来的数字）
RERUN_NOTE = (
    "mABC 在 MiniMax-M3.1-Flash 与 Qwen3.5-Flash 上首遍没出榜的案补跑过（2026-12-13~14，用户裁定）：只补跑没出榜的案，"
    "已出榜的案不动；出榜的那一遍覆盖首遍记录、取首次出榜，不是多遍择优。补跑后两个底座都没有空榜案，所以上表里没有这两行。"
    f"首遍原样备份在仓库外 `{MABC_BACKUP_DIR}`；下表是补跑前后的对照。"
)
# 这四个底座的默认档就是不思考：表里把它们的默认档与显式关思考记成同一档
NO_THINK_DEFAULT = ("MiniMax-M3", "DeepSeek-V4.1-Flash", "Qwen3.5-Plus", "Qwen3.5-Flash")
# 手写的口径说明（不是算出来的数字）：登记表变了要同步改这里的句子
CAVEATS = (
    "- MiniMax-M3.1-Flash 的思考关不掉，低档就是它允许的最低档；其中 TrioXpert 低档那遍没有官方汇总可对账（按逐案记录重算）。",
    "- GPT-5.6-Terra 经中转，suppress 档仍余少量思考 token，与其余底座口径不同（详见 `delta_rca/ablations/CATALOG.md` 的 GPT 节）；"
    "MicroRCA-Agent 与 TrioXpert 在 GPT 上只有默认档运行。",
    "- GPT 列 mABC 登记的是 suppress 三遍里的第 3 遍，ReAct 登记的是两遍里的第 1 遍（2026-12-13 用户裁定维持现状，不改多遍均值）。",
    "- mABC 的空榜案补跑（2026-12-13~14，用户裁定）：MiniMax-M3.1-Flash 首遍 61 案到达调用上限、Qwen3.5-Flash 首遍 108 案到达调用上限；"
    "只补跑没出榜的案（已出榜的案不动），出榜的那一遍覆盖首遍记录、取首次出榜，不是多遍择优；"
    "帽值不变（20 步 / 60 调用）。M3.1-Flash 补跑四遍后全部出榜（每案最多 5 遍）；Qwen3.5-Flash 补跑四遍后仍空榜 1 案"
    "（session-000067，五遍都到上限），用户再裁定跑第 6 遍后出榜，每案最多跑 6 遍。"
    "这与主表其余单遍基线口径不同（没出榜的案被多给了几次机会，只会抬高 mABC 的分）。",
)


def _tier(block: str, raw: str) -> str:
    """冻结材料里运行声明的档位 → 表里的说法。认不出直接报错，不猜。"""
    if raw in ("off", "none"):
        return "不思考"
    if raw == "default":
        return "不思考" if block in NO_THINK_DEFAULT else "默认档"
    if raw == "low":
        return "低档"
    if raw == "suppress":
        return "suppress 档"
    if raw in ("suppress-2", "suppress-3"):
        return f"suppress 档（第 {raw[-1]} 遍）"
    raise ValueError(f"{block} 的运行档位 {raw!r} 不在词表里")
NUM_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}

# 主表长什么样：改表只改这里（每格 = 一个登记项 key；顺序即表里的行序）
STAT = [("BARO", "baseline_stat_baro"), ("PyRCA", "baseline_stat_pyrca"), ("CausalRCA", "baseline_stat_causalrca"),
        ("MicroRank", "baseline_stat_microrank"), ("EasyRCA", "baseline_stat_easyrca"), ("TraceRCA", "baseline_stat_tracerca"),
        ("Nezha", "baseline_stat_nezha"), ("RCD", "baseline_stat_rcd")]
ROWS = ["Zero-shot", "CoT prompting", "Few-shot", "ReAct", "mABC", "MicroRCA-Agent", "TrioXpert", "DecompRCA"]
BLOCKS = [  # (底座, 8 条基线的登记键, 正式项键)
    ("MiniMax-M3", ["baseline_m3_zeroshot", "baseline_m3_cot", "think_m3_fewshot_low", "baseline_m3_react", "baseline_m3_mabc",
                    "baseline_m3_microrca_agent", "baseline_m3_trioxpert", "baseline_m3_decoprca"], "v8_m3_mm_modelselect_kmax10"),
    ("MiniMax-M3.1-Flash", ["baseline_m3_1_flash_zeroshot_low", "think_m3_1_flash_cot_low", "think_m3_1_flash_fewshot_low",
                            "think_m3_1_flash_react_low", "baseline_m3_1_flash_mabc_low", "baseline_m3_1_flash_microrca_agent_low",
                            "baseline_m3_1_flash_trioxpert_low", "baseline_m31flash_decoprca"], "v8_m31flash_mm_modelselect_kmax10"),
    ("DeepSeek-V4.1-Flash", ["baseline_ds_zeroshot", "baseline_dsflash_cot", "think_dsflash_fewshot_low", "baseline_dsflash_react",
                             "baseline_dsflash_mabc", "baseline_dsflash_microrca_agent", "baseline_dsflash_trioxpert",
                             "baseline_dsflash_decoprca"], "v8_ds_flash_mm_modelselect_kmax10"),
    ("Qwen3.5-Plus", ["baseline_qwen_zeroshot", "baseline_qwen_cot", "baseline_qwen_fewshot", "baseline_qwen_react", "baseline_qwen_mabc",
                      "baseline_qwen_microrca", "baseline_qwen_trioxpert", "baseline_qwen35plus_decoprca"],
     "v8_qwen_plus_mm_modelselect_kmax10"),
    ("Qwen3.5-Flash", ["baseline_qwen35flash_zeroshot", "baseline_qwen35flash_cot", "baseline_qwen35flash_fewshot", "baseline_qwen35flash_react",
                       "baseline_qwen35flash_mabc", "baseline_qwen35flash_microrca_agent", "baseline_qwen35flash_trioxpert",
                       "baseline_qwen35flash_decoprca"], "v8_qwen35flash_mm_modelselect_kmax10"),
    ("GPT-5.6-Terra", ["baseline_gpt_zeroshot", "baseline_terra_cot", "think_terra_fewshot_low", "baseline_terra_react", "baseline_terra_mabc",
                       "baseline_terra_microrca_agent", "baseline_terra_trioxpert", "baseline_terra_decoprca"],
     "v8_gpt_terra_mm_modelselect_kmax10"),
]


@dataclass
class Cell:
    """主表的一格：一个登记项（一次运行，或几次取均值）。"""
    block: str
    method: str
    key: str
    runs: list
    per_run: list                 # 每遍的 [AC@1, AC@3, AC@5]（案数）
    mean: list                    # 逐次运行取均值，不取整
    n: int
    mrr: float                    # numbers.json 里的 MRR@5
    raw_tiers: list               # 每遍运行声明的档位（冻结材料的 thinking / variant）
    no_rank: dict                 # 没给出榜单的案数（榜单为空；多遍累加）：{"STEP_CAP": 到达调用上限, "other": 其余}

    @property
    def n_runs(self) -> int:
        return len(self.runs)

    def tier_labels(self) -> list:
        return list(dict.fromkeys(_tier(self.block, raw) for raw in self.raw_tiers))

    def tier_set(self) -> list:
        out = []
        for t in self.tier_labels():
            if t.split("（")[0] not in out:
                out.append(t.split("（")[0])
        return out


# ---------- 取数 ----------
def build() -> dict:
    reg = compute.load_registry()
    if not compute.NUMBERS.exists():
        raise FileNotFoundError("没有 numbers.json：先跑 delta_rca/paper_results/compute.py --write")
    nums = json.loads(compute.NUMBERS.read_text(encoding="utf-8"))
    entries = {e["key"]: e for e in reg["entries"]}
    gt = compute.load_gt()
    seen = inspected_as_of(reg["ledger_as_of"])
    cache: dict = {}

    def no_rank(snap: dict) -> dict:
        """这一遍里没给出榜单的案，按终态分。只看榜单本身：运行状态 OK 不代表出了榜（TraceRCA 的 84 个空榜状态都是 OK）。"""
        out = {"STEP_CAP": 0, "other": 0}
        for c in snap["cases"]:
            if not (c.get("ranking") or []):
                out["STEP_CAP" if c.get("status") == "STEP_CAP" else "other"] += 1
        return out

    def run_info(ref: str) -> tuple:
        """（该遍的全量指标, 运行声明的档位, 没出榜的案数）。档位取冻结材料的 thinking，没有就取变体名。"""
        if ref not in cache:
            snap = compute.collect.load_snapshot(ref)
            cache[ref] = (compute.run_metrics(ref, gt, seen)["overall"], snap["thinking"] or snap["variant"], no_rank(snap))
        return cache[ref]

    def cell(block: str, method: str, key: str) -> Cell:
        if key not in entries:
            raise ValueError(f"主表格 {block} × {method} 的登记项 {key!r} 不在 registry.yaml 里")
        if entries[key].get("role") not in ROLES_OK:
            raise ValueError(f"主表格 {block} × {method} 的登记项 {key!r} 的角色是 {entries[key].get('role')!r}，不是 {'/'.join(ROLES_OK)}")
        runs = entries[key]["runs"]
        infos = [run_info(ref) for ref in runs]
        per = [[float(o[k]) for k in KEYS] for o, _, _ in infos]
        n = infos[0][0]["n"]
        if any(o["n"] != n for o, _, _ in infos):
            raise ValueError(f"{key} 的各次运行分母不同")
        mean = [sum(p[j] for p in per) / len(per) for j in range(3)]
        frozen = nums["entries"][key]["overall"]
        for j, k in enumerate(KEYS):
            if frozen["n"] != n or round(mean[j], 1) != frozen[k]:
                raise ValueError(f"{key} 的 {k} 与 numbers.json 不一致（{mean[j]} ↔ {frozen[k]}）：先跑 compute.py --write")
        return Cell(block, method, key, runs, per, mean, n, frozen["mrr@5"], [] if block == STAT_BLOCK else [raw for _, raw, _ in infos],
                    {k: sum(nr[k] for _, _, nr in infos) for k in ("STEP_CAP", "other")})

    stat = [cell(STAT_BLOCK, m, k) for m, k in STAT]
    groups = [(name, [cell(name, m, k) for m, k in zip(ROWS, keys)] + [cell(name, OURS, ours)])
              for name, keys, ours in BLOCKS]
    ns = {c.n for c in stat + [c for _, g in groups for c in g]}
    if len(ns) != 1:
        raise ValueError(f"主表各格分母不一致：{sorted(ns)}")
    return {"n": ns.pop(), "ledger_as_of": reg["ledger_as_of"], "n_entries": len(entries), "stat": stat, "groups": groups}


# ---------- 格式（只在最后一步调用；中间一律用未取整的数） ----------
def pct(v: float, n: int) -> str:
    """百分比一位小数，直接按案数 ÷ 分母算。v 必须是未取整的均值（117.25 → 82.6%；先取成 117.2 会算成 82.5%）。"""
    return f"{100 * v / n:.1f}"


def pp(delta: float, n: int) -> str:
    """案数之差换算成百分点。"""
    return f"{100 * delta / n:.1f}"


def cnt(v: float) -> str:
    """案数：单遍是整数，多遍给精确均值（最多两位小数）。"""
    return f"{v:.2f}".rstrip("0").rstrip(".")


def cnt_int(v: float) -> str:
    """整数案数口径：均值四舍五入（106.5 → 107）。"""
    return str(int(Decimal(str(v)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)))


def marks(vals: list) -> list:
    """按未取整的值排：每指标最大者 'b'（加粗），其余 ''。只标最优，不标次优。"""
    out = [[""] * 3 for _ in vals]
    for j in range(3):
        mx = max(v[j] for v in vals)
        for i, v in enumerate(vals):
            if v[j] == mx:
                out[i][j] = "b"
    return out


def _label(c: Cell) -> str:
    return f"{OURS} (ours)" if c.method == OURS else c.method


def _num_word(k: int) -> str:
    return NUM_WORD.get(k, str(k))


def _enum(items: list) -> str:
    """并列项：A and B；三项及以上 A, B, and C（带 Oxford 逗号，与正文标点一致）。"""
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


# ---------- 派生量（全是未取整的案数差） ----------
def _derived(d: dict) -> dict:
    """由主表算出的派生量（全是未取整的案数差，格式化放在渲染那一步）。"""
    per = []
    for name, g in d["groups"]:
        row = {"backbone": name}
        for j, k in enumerate(KEYS):
            best = max(b.mean[j] for b in g[:8])
            row[k] = {"ours": g[8].mean[j], "best": best, "margin": g[8].mean[j] - best,
                      "names": [b.method for b in g[:8] if b.mean[j] == best]}
        per.append(row)
    across = []
    for i in range(9):
        vals = [g[1][i].mean[0] for g in d["groups"]]
        across.append({"method": _label(d["groups"][0][1][i]), "avg": sum(vals) / len(vals), "lo": min(vals),
                       "hi": max(vals), "spread": max(vals) - min(vals)})
    multi = [g[8] for _, g in d["groups"] if g[8].n_runs > 1]
    # 没出榜的案（记录 §5.3）。哪句对不上就报错，不让记录说过头：
    #   每个 LLM 基线（含 mABC）在每个底座上至多 1 案；mABC 没出榜的案全是到达调用上限
    llm = [(name, c) for name, g in d["groups"] for c in g[:8]]
    total = {id(c): sum(c.no_rank.values()) for _, c in llm}
    mabc = [(name, c) for name, c in llm if c.method == "mABC"]
    if any(total[id(c)] > 1 for _, c in llm):
        got = {f"{n}/{c.method}": total[id(c)] for _, c in llm if total[id(c)] > 1}
        raise ValueError(f"有 LLM 基线没出榜超过 1 案的格，记录 §5.3「LLM 基线每底座至多 1 案」不成立：{got}")
    if any(c.no_rank["other"] for _, c in mabc):
        raise ValueError("mABC 有不是到达调用上限的空榜案，记录 §5.3「mABC 没出榜的案都是到了调用上限」不成立")
    #   mABC 在 MABC_FIRST_RUN 列的两个底座上：首遍没出榜的案补跑后全部出榜（现在没有空榜），补跑只会加分；
    #   记录写「其余四个底座至多 1 案」「每案至多 6 遍」
    if len(d["groups"]) - len(MABC_FIRST_RUN) != 4 or max(r[3] for r in MABC_FIRST_RUN) != 6:
        raise ValueError("记录 §5.3 按「两个底座补跑、其余四个底座至多 1 案、每案至多 6 遍」写的，与 MABC_FIRST_RUN 或底座数对不上")
    rerun = []
    for backbone, first, first_empty, max_runs in MABC_FIRST_RUN:
        c = next((c for name, c in mabc if name == backbone), None)
        if c is None or c.n_runs != 1 or sum(c.no_rank.values()) or first_empty + first[0] > d["n"]:
            raise ValueError(f"{backbone} 的 mABC 格与补跑说明对不上（应登记一遍、现在没有空榜案、首遍已出榜的案不少于首遍 AC@1 命中数）")
        if any(c.mean[j] < first[j] for j in range(3)):
            raise ValueError(f"{backbone} 的 mABC 格低于首遍（{[cnt(v) for v in c.mean]} 对 {list(first)}）：补跑只加分，记录 §5.3 对照表对不上")
        rerun.append({"backbone": backbone, "first": list(first), "first_empty": first_empty, "max_runs": max_runs,
                      "now": list(c.mean), "now_empty": sum(c.no_rank.values())})
    return {
        "per": per, "across": across,
        "n_best": sum(marks([c.mean for c in g])[8] == ["b"] * 3 for _, g in d["groups"]) * 3,
        "n_cells": 3 * len(d["groups"]), "round_example": multi[0] if multi else None,
        "no_rank": [{"block": c.block, "method": _label(c), "runs": c.n_runs, **c.no_rank}
                    for c in d["stat"] + [c for _, g in d["groups"] for c in g] if sum(c.no_rank.values())],
        "rerun": rerun,
    }


def runs_parts(items: list) -> list:
    """LaTeX 表注里「我们的方法跑了几遍」的几个分句，按数据生成。items = [(底座, 遍数)]（主表与消融表共用）。"""
    by = OrderedDict()
    for name, k in items:
        by.setdefault(k, []).append(name)
    multi = [(k, v) for k, v in by.items() if k > 1]
    parts = [f"the mean of {_num_word(k)} runs on {_enum(v)}" for k, v in multi]
    if 1 in by:
        others = by[1]
        if multi and len(multi) == 1:
            parts.append(f"a single run on the other {_num_word(len(others))} backbones")
        else:
            parts.append(f"a single run on {_enum(others)}")
    return parts


def runs_clause(items: list) -> str:
    """几个分句连成半句：两部分用 and 连，其余用分号。"""
    parts = runs_parts(items)
    return (" and " if len(parts) == 2 else "; ").join(parts)


def _runs_clause(d: dict) -> str:
    return runs_clause([(name, g[8].n_runs) for name, g in d["groups"]])


# 论文 §6.1 Setup 里关于运行次数与基线出处的句子（2026-12-19 评审预演后用户同意补写；修订 2026-12-14「Setup 不写遍数」）。
# 按数据生成，单测逐句锁进正文（test_setup_run_sentences_are_generated_from_the_records）。表注照旧不写遍数，
# 重跑 / 补跑的过程照旧只记在本记录里。句子不点名表 7：表 7 的首次提及留在 RQ1（提了会把它的首次提及挪到 6.1，
# 隔着 6.2 的小节标题才出表，floatdrift 记一笔）。


def setup_runs_tex(d: dict) -> list[str]:
    """Setup 里关于运行次数的三句 LaTeX，按登记表生成：
      ① 本方法各底座是几遍取均值（沿用 runs_clause 的分句）；
      ② 多遍的底座上逐遍 AC@1 最多差几案，与对最强基线的最小差值（§5.1 的 AC@1 差值）比；
      ③ LLM 基线每格取单遍，几遍取均值的格点名。
    多遍的底座遍数不一致时直接报错（②的「the four runs」就不成立）。"""
    out = [f"The main results of \\sysname{{}} are {_runs_clause(d)}."]
    multi = [g[8] for _, g in d["groups"] if g[8].n_runs > 1]
    if multi:
        ks = {c.n_runs for c in multi}
        if len(ks) != 1:
            raise ValueError(f"本方法多遍的底座遍数不一致（{sorted(ks)}），Setup 的「Across the … runs」一句不成立")
        spread = max(max(p[0] for p in c.per_run) - min(p[0] for p in c.per_run) for c in multi)
        gap = min(r["ac@1"]["margin"] for r in _derived(d)["per"])
        out.append(f"Across the {_num_word(ks.pop())} runs, top-1 hits for \\sysname{{}} vary by at most {cnt(spread)} cases, "
                   f"below the smallest gap of {cnt(gap)} cases to the strongest baseline.")
    else:
        raise ValueError("本方法每个底座都只有单遍，Setup 的运行次数三句要改写法")
    multi_base = [(c.method, c.block, c.n_runs) for _, g in d["groups"] for c in g[:8] if c.n_runs > 1]
    if len(multi_base) > 1:
        raise ValueError(f"LLM 基线里多遍取均值的格超过一个（{multi_base}），Setup 的第三句要改写法")
    if multi_base:
        m, b, k = multi_base[0]
        out.append(f"We average {_num_word(k)} results for {m} on {b}.")
    else:
        out.append("Each LLM baseline is reported from a single run.")
    return out


def setup_provenance_tex(d: dict) -> str:
    """Setup 里统计基线出处的一句：八个都是已发表的方法，跑的是原作者发布的代码或安装包（baselines/ 下各目录 README 记了
    每个的来源：pip 包 baro / sfr-pyrca，其余是官方仓库的克隆），读的是同一份遥测（各方法的输入面不同，见 RQ2）。"""
    return f"We use the authors' implementations or packages for all {_num_word(len(d['stat']))} statistical baselines."


# ---------- 数据记录（Markdown） ----------
def _md_table(d: dict, f) -> list:
    """两栏并排的表体（与 LaTeX 同一结构）：统计行左右各四条；六个底座块左右各三，同一行左右方法相同。"""
    def cells(c: Cell, mk: list) -> list:
        out = []
        for j, m in enumerate(mk):
            s = f(c.mean[j])
            out.append(f"**{s}**" if m == "b" else s)
        return out

    out = ["| 方法 | AC@1 | AC@3 | AC@5 | 方法 | AC@1 | AC@3 | AC@5 |", "|---|--:|--:|--:|---|--:|--:|--:|",
           "| *统计方法（不调 LLM，与底座无关，只列一次）* | | | | | | | |"]
    sm = marks([c.mean for c in d["stat"]])
    for k in range(4):
        row = []
        for s in (k, k + 4):
            row.append(d["stat"][s].method)
            row += cells(d["stat"][s], sm[s])
        out.append("| " + " | ".join(row) + " |")
    for lb, rb in zip(d["groups"][:3], d["groups"][3:]):
        out.append(f"| *{lb[0]}* | | | | *{rb[0]}* | | | |")
        lm, rm = marks([c.mean for c in lb[1]]), marks([c.mean for c in rb[1]])
        for i in range(9):
            row = []
            for grp, mk in ((lb, lm), (rb, rm)):
                c = grp[1][i]
                row.append(f"**{_label(c)}**" if c.method == OURS else _label(c))
                row += cells(c, mk[i])
            out.append("| " + " | ".join(row) + " |")
    return out


def _tier_line(name: str, g: list) -> str:
    """一个块的档位：全块同档一句话带过，否则列出例外。"""
    main = g[8].tier_set()
    odd = [(c.method, c.tier_set()) for c in g if c.tier_set() != main]
    base = "、".join(main)
    if not odd:
        return f"{name}：整块 9 行都是{base}"
    return f"{name}：{base}（{9 - len(odd)} 行）；例外：" + "；".join(f"{m} 为{'、'.join(t)}" for m, t in odd)


def render_markdown(d: dict) -> str:
    n, dv = d["n"], _derived(d)
    L = ["# 主实验数据（六底座主表；写论文时查这一份）", "",
         "> 数字全部由 `main_table.py` 从登记表 `registry.yaml` 重算得出，与 `numbers.json` 逐格核对；**不要手改**——"
         "改表先改登记表或脚本，再跑 `--write`（`--check` 核对是否过期）。",
         f"> 分母 {n} 案；登记项 {d['n_entries']} 条；台账截至 {d['ledger_as_of']}。", "",
         "## 1. 怎么读", "",
         "- 结构：统计方法 8 条只列一次（不调 LLM，与底座无关）；六个底座各一块，每块 8 条 LLM 基线加我们的方法，"
         "三个指标 AC@1 / AC@3 / AC@5。左右两栏方法顺序相同，同一行可以横着比一个方法跨底座的表现。",
         "- 第 2 节是论文口径（百分比，一位小数）；第 3 节是案数核对表（多遍运行给精确均值）。",
         "- **粗体** = 该块该指标最优；次优不标。",
         "- 百分比 = 案数 ÷ 分母；多遍运行先按逐次运行取均值再换算百分比（不先用取过一位小数的均值）。", "",
         "## 2. 主表（论文口径：百分比，%）", ""]
    L += _md_table(d, lambda v: pct(v, n))
    L += ["", "## 3. 主表（案数核对；多遍运行给精确均值）", ""]
    L += _md_table(d, cnt)
    ex = dv["round_example"]
    L += (["", f"整数案数口径（此前整理数据时用）按四舍五入：例如 {ex.block} 上我们的方法 {cnt(ex.mean[0])} 对应 {cnt_int(ex.mean[0])}。"]
          if ex else [])
    L += ["", "## 4. 每格出处", "",
          "| 块 | 方法 | 登记项 | 遍数 | 档位 | AC@1 逐遍 | MRR@5 | 运行目录 |", "|---|---|---|--:|---|---|--:|---|"]
    for c in d["stat"] + [c for _, g in d["groups"] for c in g]:
        L.append(f"| {c.block} | {_label(c)} | `{c.key}` | {c.n_runs} | {'、'.join(c.tier_labels()) or '—'} | "
                 f"{' / '.join(cnt(p[0]) for p in c.per_run)} | {c.mrr:.3f} | "
                 f"{'、'.join(f'`{r.split('/')[-1]}`' for r in c.runs)} |")
    L += ["", "## 5. 派生量（由上面的表算出）", "",
          f"全部由上面的表算出，按未取整的案数算、最后才取一位小数（百分点 = 两个百分比之差）。"
          f"六块 × 三指标共 {dv['n_cells']} 格，我们的方法在其中 {dv['n_best']} 格为块内最优。", "",
          "### 5.1 每个底座上：我们的方法对该指标上最强的基线", "",
          "| 底座 | 我们的方法 AC@1 | 最强基线（AC@1） | 其 AC@1 | AC@1 差值 | AC@3 差值 | AC@5 差值 |",
          "|---|--:|---|--:|--:|--:|--:|"]
    for r in dv["per"]:
        L.append(f"| {r['backbone']} | {pct(r['ac@1']['ours'], n)} | {'、'.join(r['ac@1']['names'])} | {pct(r['ac@1']['best'], n)} | "
                 f"+{pp(r['ac@1']['margin'], n)} | +{pp(r['ac@3']['margin'], n)} | +{pp(r['ac@5']['margin'], n)} |")
    L += ["", "AC@3 / AC@5 的差值各对该指标上最强的基线算，所以与 AC@1 那列的最强基线不一定是同一条。", "",
          "### 5.2 每个方法跨六个底座的 AC@1（均值、最低、最高、极差）", "",
          "| 方法 | 六底座均值 | 最低 | 最高 | 极差（百分点） |", "|---|--:|--:|--:|--:|"]
    for a in dv["across"]:
        L.append(f"| {a['method']} | {pct(a['avg'], n)} | {pct(a['lo'], n)} | {pct(a['hi'], n)} | {pp(a['spread'], n)} |")
    L += ["", "### 5.3 没给出榜单的案（榜单为空，计零分）", "",
          "从冻结材料逐案数出来的：榜单为空即算，不看运行状态（TraceRCA 的空榜案运行状态都是 OK）。"
          "LLM 基线再按终态分成「到达调用上限」与其余；多遍运行的格按遍累加。只列非零的格。", "",
          "| 块 | 方法 | 遍数 | 到达调用上限 | 其余 |", "|---|---|--:|--:|--:|"]
    L += [f"| {r['block']} | {r['method']} | {r['runs']} | {r['STEP_CAP']} | {r['other']} |" for r in dv["no_rank"]]
    L += ["", RERUN_NOTE, "",
          "| 底座 | 运行 | 没出榜的案 | 每案最多跑几遍 | AC@1 | AC@3 | AC@5 |", "|---|---|--:|--:|---|---|---|"]
    for r in dv["rerun"]:
        L.append(f"| {r['backbone']} | 首遍（补跑前） | {r['first_empty']} | 1 | "
                 + " | ".join(f"{v}（{pct(v, n)}%）" for v in r["first"]) + " |")
        L.append(f"| {r['backbone']} | 补跑后（主表用的） | {r['now_empty']} | {r['max_runs']} | "
                 + " | ".join(f"{cnt(v)}（{pct(v, n)}%）" for v in r["now"]) + " |")
    L += ["", "## 6. 口径事实", "", "**思考档位**（每个基线与本方法在同一底座上尽量同档）：", ""]
    L += [f"- {_tier_line(name, g)}。" for name, g in d["groups"]]
    L += ["- " + "、".join(NO_THINK_DEFAULT) + " 的默认档就是不思考，表里统一记作「不思考」。", *CAVEATS, "", "**运行次数**：", ""]
    for name, g in d["groups"]:
        c = g[8]
        per_run = "" if c.n_runs == 1 else "（AC@1 逐遍 " + " / ".join(cnt(p[0]) for p in c.per_run) + "）"
        L.append(f"- {name}：我们的方法 {c.n_runs} 遍{per_run}。")
    multi_base = [(c.block, c.method, c.n_runs) for _, g in d["groups"] for c in g[:8] if c.n_runs > 1]
    L.append("- LLM 基线都是单遍" + ("" if not multi_base else "，例外：" + "、".join(f"{b} 的 {m}（{k} 遍）" for b, m, k in multi_base))
             + "；mABC 在 " + "、".join(r["backbone"] for r in dv["rerun"]) + " 两格登记为一遍，但其中首遍没出榜的案是补跑后并入的（§5.3），"
             "与其余单遍基线口径不同；单次运行有 ±5 案的随机波动（AGENTS.md 硬性纪律 6）。")
    seen = len(inspected_as_of(d["ledger_as_of"]) & set(compute.load_gt()))
    L += ["- 正文仅报告最终统计口径，基线配置、重试和开发期查阅明细保留在内部记录。",
          "- PyRCA 以依赖图、CPU 和内存做回归假设检验。DecompRCA 取 6 种信号（CPU、限流、内存、重启、存活、HTTP p95），"
          "前窗 40 分钟，检索上限 15 条指标。以 decoprca_adapter.SIGNALS 为准。",
          f"- 截至 {d['ledger_as_of']} 的开发台账，逐案查阅 {seen} 案，其余 {d['n'] - seen} 案也参与过集合统计，不是独立测试集。",
          "- MiniMax-M3 的原始序列消融有 1 案首答无效，重试后有效。mABC 的重试见 §5.3。",
          "- 论文 §6.1 运行次数说明（由 setup_runs_tex 生成）"]
    L += [f"  - {s}" for s in setup_runs_tex(d)]
    L += ["- 消融结果见 delta_rca/ablations/CATALOG.md。分组配对区间见 paper/notes/review_statistics.md。", "",
          "## 7. 相关文件", "",
          "- LaTeX 表与排版预览：`paper/notes/_main_table_six_backbones_preview.{tex,pdf}`（第 1 页百分比，第 2 页整数案数）。",
          "- 生成器：`delta_rca/paper_results/main_table.py`（本文件与 LaTeX 表都由它出）。",
          "- 登记表 `registry.yaml`、冻结数字 `numbers.json`、索引 `INDEX.md`、对账 `PAPER_CHECK.md`（都在本目录）。"]
    return "\n".join(L) + "\n"


# ---------- LaTeX ----------
def _tex_caption(d: dict) -> str:
    return (f"Main results on SCF-142 ({d['n']} cases). Statistical methods use no LLM and are listed once, as their scores do not "
            f"depend on the backbone. Each LLM block compares {_num_word(len(ROWS))} baselines with \\sysname{{}} on one backbone, "
            f"run at the lowest thinking level the backbone permits or its default thinking level; \\sysname{{}} is "
            f"{_runs_clause(d)}. Best per column in bold.")


def _tex_table(d: dict, f, unit: str, gap: int = 14, mrr_head: str = "MRR$@$5", *, ours_suffix: str = " (ours)") -> str:
    def cells(c: Cell, mk: list) -> list:
        out = []
        for j, m in enumerate(mk):
            s = f(c.mean[j])
            out.append(f"\\textbf{{{s}}}" if m == "b" else s)
        return out

    def mrr_cell(c: Cell, best: float) -> str:
        return f"\\textbf{{{c.mrr:.3f}}}" if c.mrr == best else f"{c.mrr:.3f}"

    def rrule(lr: str) -> str:
        return "\\cmidrule(lr)" + lr

    L = ["\\toprule",
         " & \\multicolumn{3}{c}{Accuracy (" + unit + ")} & & & \\multicolumn{3}{c}{Accuracy (" + unit + ")} & \\\\",
         rrule("{2-4}") + rrule("{7-9}"),
         "Method & AC$@$1 & AC$@$3 & AC$@$5 & " + mrr_head + " & Method & AC$@$1 & AC$@$3 & AC$@$5 & " + mrr_head + " \\\\",
         "\\midrule",
         "\\multicolumn{10}{@{}l}{\\textit{Statistical baselines --- backbone-independent}} \\\\"]
    stat_best = max(c.mrr for c in d["stat"])
    sm = marks([c.mean for c in d["stat"]])
    for k in range(4):
        row = []
        for s in (k, k + 4):
            row.append(d["stat"][s].method)
            row += cells(d["stat"][s], sm[s])
            row.append(mrr_cell(d["stat"][s], stat_best))
        L.append(" & ".join(row) + " \\\\")
    for lb, rb in zip(d["groups"][:3], d["groups"][3:]):
        L.append("\\midrule")
        L.append(" & ".join(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{g[0]}}}}}" for g in (lb, rb)) + " \\\\")
        lm, rm = marks([c.mean for c in lb[1]]), marks([c.mean for c in rb[1]])
        for i in range(9):
            row = []
            for grp, mk in ((lb, lm), (rb, rm)):
                c = grp[1][i]
                row.append(f"\\textbf{{\\sysname{{}}{ours_suffix}}}" if c.method == OURS else c.method)
                row += cells(c, mk[i])
                row.append(mrr_cell(c, max(x.mrr for x in grp[1])))
            L.append(" & ".join(row) + " \\\\")
    L.append("\\bottomrule")
    return "\n".join([f"\\begin{{tabular}}{{@{{}}lrrrr@{{\\hspace{{{gap}pt}}}}lrrrr@{{}}}}"] + L + ["\\end{tabular}"])


def render_latex(d: dict) -> str:
    n = d["n"]

    def table(body: str, caption: str, label: str) -> str:
        return ("\\begin{table}[!ht]\n\\centering\n\\small\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\footnotesize\n"
                "\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{0.96}\n" + body + "\n\\end{table}\n")

    cap = _tex_caption(d)
    return ("\\documentclass[preprint,12pt]{elsarticle}\n\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n"
            "\\usepackage{booktabs}\n\\usepackage{array}\n"
            "% 方法在论文里的用名待定；定稿后只改这一行（main.tex 里现值是 Active-RCA，指 v1）\n"
            "\\newcommand{\\sysname}{delta\\_rca}\n\\begin{document}\n\n"
            + table(_tex_table(d, lambda v: pct(v, n), "\\%"), cap, "tab:main-six-backbones") + "\n\\clearpage\n\n"
            + table(_tex_table(d, cnt_int, "count"),
                    cap.replace(f"Main results on SCF-142 ({n} cases).",
                                f"Main results on SCF-142 (number of correct cases out of {n})."),
                    "tab:main-six-backbones-int") + "\n\\end{document}\n")


PAPER_FONT, PAPER_GAP_PT, PAPER_COLSEP_PT, PAPER_MRR_HEAD = "\\scriptsize", 9, 2, "MRR"
# 版面实测（2026-12-13，同文档类 \settowidth，版心 390pt）：每块四列并排时 10pt 最窄也要 395.8pt，放不下；
# 8pt + 列距 2pt + 两栏间距 9pt + 表头写 MRR = 378.6pt，余量 11.4pt（表头改成 MRR@5 会宽出 20pt，放不下，
# 所以指标全称写进题注的说明句「MRR is MRR@5」）。改这里后须重编译确认 Overfull 为 0。


def render_paper_table(d: dict) -> str:
    r"""论文里的主表（delta_rca/paper/tables/main.tex）：表体同预览版（每块 AC@1 / AC@3 / AC@5 / MRR@5 四列），
    题注 = 标题 + 必要的一句说明（MRR 列即 MRR@5、加粗规则）。2026-12-19 用户裁定：题注只保留标题和必要的说明，必须简洁紧凑——
    表头已写 Accuracy (\%)，指标名与百分号不再进题注；表头写不下 MRR@5，「MRR is MRR@5」照旧留在题注里。
    表注不写每格是几次运行（2026-12-14 用户裁定：论文关注最终结果，不写实验过程的细节）；遍数由 setup_runs_tex
    写进 §6.1 Setup（2026-12-19 补写），mABC 两格的补跑只记在本记录里（§5.3、§6）。
    每块四列并排，字号与两栏间距见 PAPER_FONT / PAPER_GAP_PT / PAPER_COLSEP_PT（版心 390pt；编译后 Overfull 必须为 0）。
    浮动参数不给 p：这张表占大半页，前面文字一短它就会被排成单独的一页、落在 RQ1 标题之前（2026-12-14 实测）；
    只给 h / t / b，它排在下一页页顶、RQ1 正文接在表后。"""
    caption = "Main results on SCF-142. MRR is MRR@5; bold marks the best in each block."
    return ("\\begin{table}[!htb]\n\\centering\n\\small\n\\caption{" + caption + "}\n"
            "\\label{tab:main-six-backbones}\n" + PAPER_FONT + "\n"
            f"\\setlength{{\\tabcolsep}}{{{PAPER_COLSEP_PT}pt}}\\renewcommand{{\\arraystretch}}{{0.96}}\n"
            + _tex_table(d, lambda v: pct(v, d["n"]), "\\%", gap=PAPER_GAP_PT, mrr_head=PAPER_MRR_HEAD, ours_suffix="") + "\n\\end{table}\n")


# ---------- 写入与核对 ----------
TARGETS = (("MAIN_RESULTS.md", RECORD, render_markdown), ("LaTeX 预览", LATEX, render_latex),
           ("论文主表", TABLE_PAPER, render_paper_table))


def write(d: dict) -> None:
    for _name, path, render in TARGETS:
        path.write_text(render(d), encoding="utf-8")
        print(f"[main-table] 已写入 {path.relative_to(ROOT)}")


def check() -> int:
    d = build()
    bad = 0
    for name, path, render in TARGETS:
        if not path.exists():
            print(f"[main-table] 没有 {path.relative_to(ROOT)}：先跑 --write")
            bad += 1
        elif path.read_text(encoding="utf-8") != render(d):
            print(f"[main-table] {name} 与按登记表算出的不一致：先跑 --write")
            bad += 1
        else:
            print(f"[main-table] {name}：一致")
    print(f"[main-table] {'全部一致' if not bad else str(bad) + ' 处不一致'}")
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
