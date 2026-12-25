"""消融的损失分解与重读配对（零 LLM；从 `ablation_table.build()` 的同一份数据再切一刀）。

论文消融章用的三样东西都由本文件出，数字不手改：

  - `paper_results/ablation_detail/ABLATION_DETAIL.md`：数据记录（只有表与口径事实）。
    ① 前三行消融（去判读 / 原始序列直喂 / 裸表）的 AC@1 损失分解，六个底座：损失 = 真因掉出前三的部分 + 进了前三却没被排第一的部分
       （恒等式：完整 AC@3 − 本行 AC@3；完整 (AC@1 − AC@3) − 本行 (AC@1 − AC@3)），并附逐对配对的差值范围与显著对数；
    ② 重读臂的配对：每一遍重读只跟它出发的那一遍完整方法配对（2026-12-14 用户裁定），差值（案数）与 p；
    ③ 按底座汇总，附其余完整方法各遍相对出发那一遍的差（基线波动）；④ 重读与完整方法每一遍两两全配的旧口径，存档。
  - `delta_rca/paper/tables/abl-main.tex`：论文消融表（完整方法 + 前三行，六个底座，AC@1 / AC@3 / AC@5）。
  - `delta_rca/paper/figures/fig-abl-loss.pdf`、`fig-abl-reread.pdf`：损失分解柱状图、重读的配对差值散点图
    （带基线波动区间；不在 --check 的核对范围里）。

重读不进消融表与损失分解图（它是加法，单独成图）。

用法（相对仓库根）：
  .venv/bin/python delta_rca/paper_results/ablation_figs.py --write   # 重写记录、表与图
  .venv/bin/python delta_rca/paper_results/ablation_figs.py --check   # 记录与表同磁盘上的文件逐字核对，不一致即退出码 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.paper_results import ablation_table, main_table                                          # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "ablation_detail"
RECORD = "ABLATION_DETAIL.md"
PAPER = ROOT / "delta_rca" / "paper"
TABLE_MAIN = PAPER / "tables" / "abl-main.tex"                    # 正文消融表
FIG_DIR = PAPER / "figures"
FIG_LOSS, FIG_REREAD = "fig-abl-loss.pdf", "fig-abl-reread.pdf"
LEDGER_DATE = "2026-12-13"
REMOVALS = ("nofacts", "raw_feed", "bare_table")                  # 进损失分解图的三行（都是「去掉一环」）
REREAD = "reread"
EN = {"full": r"\textbf{Full method}", "nofacts": "w/o LLM ranking", "raw_feed": "w/o measurement",
      "bare_table": "w/o guidance"}                                 # 论文表里的行名（去掉的是什么见正文；图里的组名同此）
GROUP_EN = {"nofacts": "w/o LLM ranking", "raw_feed": "w/o measurement", "bare_table": "w/o guidance"}   # 图与表同名（2026-12-14 术语统一）
SHORT = {"MiniMax-M3": "M3", "MiniMax-M3.1-Flash": "3.1F", "DeepSeek-V4.1-Flash": "DS", "Qwen3.5-Plus": "Q+",
         "Qwen3.5-Flash": "QF", "GPT-5.6-Terra": "GPT"}
# 损失分解图横轴的短名：统一 2–4 字符（不用 GT，避免读成 ground truth），水平排布
BOTTOM_MM = 18.5                                                 # 损失分解图底部留白（mm）：横排标签约 5 mm + 图例两行约 9.5 mm + 余量
REREAD_TICK = 6                                                   # 重读点图的纵轴刻度到 ±6（案）：差值超出就报错，先改纵轴再出图


def decomp(d: dict, st: dict) -> list:
    """前三行消融的损失分解：一行 = (底座, 臂, 损失, 掉出前三, 进了前三没点准, 逐对差值范围, 显著对数, 配对数)。"""
    rows = []
    for b in d["blocks"]:
        f = b["full"]
        for a in b["arms"]:
            if a.label not in REMOVALS:
                continue
            s = st[(b["backbone"], a.label)]
            loss = f.mean[0] - a.mean[0]
            out3 = f.mean[1] - a.mean[1]
            not_first = loss - out3
            if abs(out3 + not_first - loss) > 1e-9:
                raise ValueError(f"{b['backbone']} × {a.label}：损失分解不闭合")
            rows.append({"backbone": b["backbone"], "arm": a.label, "loss": loss, "out3": out3, "not_first": not_first,
                         "lo": -s["delta_hi"], "hi": -s["delta_lo"], "n_sig": s["n_sig"], "n_pairs": s["n"],
                         "ac1": a.mean[0], "ac3": a.mean[1]})
    return rows


def matched(d: dict) -> dict:
    """重读臂的配对（2026-12-14 用户裁定）：每一遍重读只跟它出发的那一遍完整方法配对（登记材料记着复用了哪一次正式运行），
    不再与完整方法的每一遍两两全配（全配见记录 ④）。{底座: 出发那一遍、其余完整方法各遍相对它的差、逐对差值与 p、汇总}。"""
    out = {}
    for b in d["blocks"]:
        f = b["full"]
        a = next(x for x in b["arms"] if x.label == REREAD)
        by = {r.name: r for r in f.runs}
        seeds = list(dict.fromkeys(r.seed for r in a.runs))
        if "" in seeds or len(seeds) != 1:
            raise ValueError(f"{b['backbone']} 的重读各遍出发自 {seeds}：图以出发的那一遍为零点，各遍须从同一遍出发且都登记 seed_run")
        if seeds[0] not in by:
            raise ValueError(f"{b['backbone']} 的重读出发自 {seeds[0]}，它不在完整方法的运行里")
        start = by[seeds[0]]
        pairs = []
        for ar in a.runs:
            sids = sorted(set(ar.hits) & set(start.hits))
            if len(sids) != a.n:
                raise ValueError(f"{ar.name} 与 {start.name} 的案集不同")
            bb = sum(ar.hits[s] and not start.hits[s] for s in sids)
            cc = sum(start.hits[s] and not ar.hits[s] for s in sids)
            if ar.ac[0] - start.ac[0] != bb - cc:
                raise ValueError(f"{ar.name} 对 {start.name}：Δ 与不一致对数对不上")
            pairs.append({"arm_run": ar.name, "base_run": start.name, "delta": int(ar.ac[0] - start.ac[0]), "b": bb, "c": cc,
                          "p": ablation_table.mcnemar_exact_p(bb, cc)})
        deltas, ps = [p["delta"] for p in pairs], [p["p"] for p in pairs]
        out[b["backbone"]] = {"start": int(start.ac[0]), "start_run": start.name, "pairs": pairs,
                              "others": [int(r.ac[0] - start.ac[0]) for r in f.runs if r.name != start.name],
                              "n": len(pairs), "neg": sum(x < 0 for x in deltas), "pos": sum(x > 0 for x in deltas),
                              "tie": sum(x == 0 for x in deltas), "delta_lo": min(deltas), "delta_hi": max(deltas),
                              "n_sig": sum(p < ablation_table.ALPHA for p in ps), "delta_mean": sum(deltas) / len(deltas)}
    return out


def _f(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _d(v: int) -> str:
    return "0" if v == 0 else f"{v:+d}"


def _spread(vals: list) -> list:
    """点图里同一取值有多个点时左右错开：返回与 vals 逐项对应的横向偏移（顺序不乱，p 值才能跟着各自的点走）。"""
    n, seen, out = {}, {}, []
    for v in vals:
        n[v] = n.get(v, 0) + 1
    for v in vals:
        k = seen.get(v, 0)
        seen[v] = k + 1
        out.append((k - (n[v] - 1) / 2) * 0.13)
    return out


def render_record(d: dict, st: dict, rows: list, mr: dict) -> str:
    backs = [b["backbone"] for b in d["blocks"]]
    L = [f"# 消融的损失分解与重读配对（{d['n']} 案；{LEDGER_DATE}）", "",
         "数据记录，只有表与口径事实。来源：`ablation_table.build()`（登记表 + 冻结材料），本文件 `--write` 重算。", "",
         "口径事实：", "",
         "- 完整方法与各消融臂的 AC@1 / AC@3 都是逐次运行取均值（不取整），所以带小数。",
         "- 损失 = 完整方法 AC@1 − 本行 AC@1（正 = 去掉后变差）。",
         "- 损失分解（恒等式，逐行核对相加相等）：掉出前三 = 完整 AC@3 − 本行 AC@3；进了前三没点准 = 完整 (AC@1 − AC@3) − 本行 (AC@1 − AC@3)。",
         "- 「逐对差值范围」= 本行每一遍与完整方法每一遍两两配对的损失（案数）的最小~最大；「显著」= 双侧精确检验 p < 0.05 的配对数 / 配对数。",
         "- 重读不进本分解：它是加法（带第一遍答案再读一遍），差值为正表示重读更高。",
         "- 重读的配对（2026-12-14 用户裁定）：每一遍重读只跟它出发的那一遍完整方法配对，差值 = 重读那一遍 − 出发那一遍；"
         "「其余各遍相对它的差」= 同一个方法重复跑时，其余几遍落在出发那一遍的哪里（基线波动）。两两全配的旧口径存档在 ④。", "",
         "## ① 前三行消融的 AC@1 损失分解（案数）", "",
         "| 底座 | 消融 | 本行 AC@1 | 本行 AC@3 | 损失 | 其中：掉出前三 | 其中：进了前三没点准 | 逐对差值范围 | 显著对数 |",
         "|---|---|--:|--:|--:|--:|--:|---|---|"]
    for r in rows:
        L.append(f"| {r['backbone']} | {ablation_table.zh(r['arm'])} | {_f(r['ac1'])} | {_f(r['ac3'])} | {_f(r['loss'])} | "
                 f"{_f(r['out3'])} | {_f(r['not_first'])} | {_f(r['lo'])}~{_f(r['hi'])} | {r['n_sig']} / {r['n_pairs']} |")
    L += ["", "## ② 重读的配对（差值 = 重读那一遍 − 它出发的完整方法那一遍，案数）", "",
          "| 底座 | 重读运行 | 出发的完整方法运行 | 差值 | p |", "|---|---|---|--:|--:|"]
    for b in d["blocks"]:
        for p in mr[b["backbone"]]["pairs"]:
            L.append(f"| {b['backbone']} | `{p['arm_run']}` | `{p['base_run']}` | {_d(p['delta'])} | {ablation_table.fmt_p1(p['p'])} |")
    L += ["", "## ③ 重读按底座汇总（相对出发的那一遍）", "",
          "| 底座 | 完整 AC@1（逐遍） | 出发的那一遍 | 重读 AC@1（逐遍） | 其余各遍相对出发那一遍的差 | 重读各遍相对出发那一遍的差 | "
          "平均变化 | 配对数 | 负 / 正 / 平 | 显著对数 |", "|---|---|--:|---|---|---|--:|--:|---|---|"]
    for b in d["blocks"]:
        m = mr[b["backbone"]]
        a = next(x for x in b["arms"] if x.label == REREAD)
        L.append(f"| {b['backbone']} | {' / '.join(_f(r.ac[0]) for r in b['full'].runs)} | {m['start']} | "
                 f"{' / '.join(_f(r.ac[0]) for r in a.runs)} | {' / '.join(_d(x) for x in m['others']) or '（无）'} | "
                 f"{' / '.join(_d(p['delta']) for p in m['pairs'])} | {m['delta_mean']:+.2f} | {m['n']} | "
                 f"{m['neg']} / {m['pos']} / {m['tie']} | {m['n_sig']} / {m['n']} |")
    tot = {k: sum(m[k] for m in mr.values()) for k in ("n", "neg", "pos", "tie", "n_sig")}
    L.append(f"| 合计 | | | | | | | {tot['n']} | {tot['neg']} / {tot['pos']} / {tot['tie']} | {tot['n_sig']} / {tot['n']} |")
    L += ["", f"合计差值范围：{_d(min(m['delta_lo'] for m in mr.values()))}~{_d(max(m['delta_hi'] for m in mr.values()))}；"
          f"平均变化按底座：{min(m['delta_mean'] for m in mr.values()):+.2f}~{max(m['delta_mean'] for m in mr.values()):+.2f}。"]
    L += ["", "## ④ 重读与完整方法每一遍两两全配（2026-12-14 之前的口径；存档，论文不用）", "",
          "| 底座 | 重读运行 | 完整方法运行 | 差值 | p |", "|---|---|---|--:|--:|"]
    for b in d["blocks"]:
        for p in st[(b["backbone"], REREAD)]["pairs"]:
            L.append(f"| {b['backbone']} | `{p['arm_run']}` | `{p['base_run']}` | {_d(p['delta'])} | {ablation_table.fmt_p1(p['p'])} |")
    L.append("")
    return "\n".join(L) + "\n"


def render_table(d: dict) -> str:
    """论文消融表：六个底座分左右两栏（左 M3 / M3.1-Flash / DS，右 Qwen3.5-Plus / Qwen3.5-Flash / GPT-Terra），行 = 完整方法 + 前三行。
    题注只有标题（2026-12-19 用户裁定：题注只保留标题和必要的说明，必须简洁紧凑；块名、行名与单位表里都已写明；
    每一行是什么变体写在消融章正文里）。"""
    n = d["n"]
    L = [r"\begin{table}[!tb]", r"\centering", r"\small",
         r"\caption{Ablation of \sysname{} on SCF-142. Bold identifies the full method.}",
         r"\label{tab:ablation}", r"\footnotesize",
         r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{0.96}",
         r"\begin{tabular}{@{}lrrr@{\hspace{9pt}}lrrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Accuracy (\%)} & & \multicolumn{3}{c}{Accuracy (\%)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){6-8}",
         r"Variant & AC$@$1 & AC$@$3 & AC$@$5 & Variant & AC$@$1 & AC$@$3 & AC$@$5 \\", r"\midrule"]
    left, right = d["blocks"][:3], d["blocks"][3:]
    for lb, rb in zip(left, right):
        L.append(r" & ".join(rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{g['backbone']}}}}}" for g in (lb, rb)) + r" \\")
        rows_l = [lb["full"]] + [a for a in lb["arms"] if a.label in REMOVALS]
        rows_r = [rb["full"]] + [a for a in rb["arms"] if a.label in REMOVALS]
        for cl, cr in zip(rows_l, rows_r):
            row = []
            for c in (cl, cr):
                row.append(EN["full"] if c.label == ablation_table.FULL else EN[c.label])
                row += [main_table.pct(v, n) for v in c.mean]
            L.append(" & ".join(row) + r" \\")
        if lb is not left[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def render_figures(d: dict, rows: list, mr: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    class _WhiteTickPatch(HandlerBase):
        """图例图标：深陶红矩形中间穿一条白横线，表示 ranks 2–3 下降时的净损失刻度。"""
        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            rect = Rectangle((xdescent, ydescent), width, height, facecolor=orig_handle.get_facecolor(),
                             edgecolor=orig_handle.get_edgecolor(), lw=orig_handle.get_linewidth(), transform=trans)
            mid = ydescent + height * 0.5
            tick = Line2D([xdescent + 0.5, xdescent + width - 0.5], [mid, mid], color="white", lw=1.6, transform=trans)
            return [rect, tick]

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.unicode_minus": False})
    W_MM, FS, H_MM = 137.5, 8, 76.0                                 # 版心宽 390pt（1:1）；横排短标签后图高收紧至 76 mm
    backs = [b["backbone"] for b in d["blocks"]]
    # 柔和学术陶红系：全部配对显著用饱和实色，非全部显著用降饱和淡色（视觉一眼区分）
    DARK_SIG, LIGHT_SIG, EDGE_SIG, HATCH_SIG = "#B64926", "#F2C4AE", "#3A3F45", "#7A341C"
    DARK_NS, LIGHT_NS, EDGE_NS, HATCH_NS = "#D8A493", "#F7E5DD", "#9AA3AD", "#B58778"

    # ① 损失分解：三组 × 六根，向下；细须 = 逐对差值范围；色深与边框区分全部显著 vs 非全部显著
    fig, ax = plt.subplots(figsize=(W_MM / 25.4, H_MM / 25.4))
    ymax = max(r["hi"] for r in rows) + 9.5
    x = 0.0
    for ai, arm in enumerate(REMOVALS):
        for b in backs:
            r = next(q for q in rows if q["backbone"] == b and q["arm"] == arm)
            sig = r["n_sig"] == r["n_pairs"]
            dark, light = (DARK_SIG, LIGHT_SIG) if sig else (DARK_NS, LIGHT_NS)
            edge, hcol = (EDGE_SIG, HATCH_SIG) if sig else (EDGE_NS, HATCH_NS)
            ax.bar(x, -r["out3"], color=dark, width=0.72, edgecolor=edge, lw=0.65, zorder=2)
            if r["not_first"] > 0:                                                   # 浅色段只在非负时向下接（恒等式：损失 = 掉出前三 + 进了前三没点准）
                ax.bar(x, -r["not_first"], bottom=-r["out3"], color=light, hatch="///", edgecolor=hcol, lw=0.0, zorder=2)
                ax.bar(x, -r["not_first"], bottom=-r["out3"], color="none", edgecolor=edge, lw=0.65, zorder=2.5)
            elif r["not_first"] < 0:                                                 # 负分段：总损失比「掉出前三」短，用一道白横线标出总损失
                ax.plot([x - 0.36, x + 0.36], [-r["loss"]] * 2, color="white", lw=1.7, zorder=5, solid_capstyle="butt")
            if r["n_pairs"] > 1:
                ax.plot([x, x], [-r["lo"], -r["hi"]], color="#2C3238", lw=0.85, zorder=4)
            # 长数字朝组间留白微调，避开相邻柱的边框
            offset = -2.5 if b == backs[0] and ai > 0 else 0
            ax.annotate(_f(r["loss"]), (x, -max(r["hi"], r["out3"]) - 1.5),
                        xytext=(offset, 0), textcoords="offset points",
                        ha="center", va="top", fontsize=7.5, color="#1B1F23")
            x += 1
        ax.text(x - 3.5, 6.2, GROUP_EN[arm], ha="center", va="bottom", fontsize=FS, fontweight="bold", color="#1B1F23")
        if ai < len(REMOVALS) - 1:
            ax.axvline(x - 0.5, color="#D8DEE6", lw=0.7, zorder=1)
        x += 0.8
    ax.axhline(0, color="#1B1F23", lw=0.8, zorder=3)
    ax.set_xticks([i * 6.8 + j for i in range(3) for j in range(6)])
    ax.set_xticklabels([SHORT[b] for _ in range(3) for b in backs], fontsize=7.5, rotation=0)

    ticks = list(range(-40, 1, 10))
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(-t) for t in ticks], fontsize=FS)
    ax.yaxis.grid(True, color="#E8ECF1", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(-ymax, 11.5)
    ax.set_xlim(-0.7, x - 0.8 + 0.6)
    ax.set_ylabel("Net loss in top-1 hits", fontsize=FS)
    ax.tick_params(length=0, pad=3)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#C5CDD6")
    white_tick_proxy = Rectangle((0, 0), 1, 1, facecolor=DARK_SIG, edgecolor=EDGE_SIG, lw=0.6)
    h_top3 = Rectangle((0, 0), 1, 1, facecolor=DARK_SIG, edgecolor=EDGE_SIG, lw=0.6)
    h_r23 = Rectangle((0, 0), 1, 1, facecolor=LIGHT_SIG, hatch="///", edgecolor=HATCH_SIG, lw=0.6)
    h_sig = Rectangle((0, 0), 1, 1, facecolor=DARK_SIG, edgecolor=EDGE_SIG, lw=0.65)
    h_ns = Rectangle((0, 0), 1, 1, facecolor=DARK_NS, edgecolor=EDGE_NS, lw=0.65)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.98, bottom=BOTTOM_MM / H_MM)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    px_per_mm = fig.get_size_inches()[1] * fig.dpi / H_MM
    xt_boxes = [t.get_window_extent(rend) for t in ax.get_xticklabels()]
    for a_box, b_box in zip(xt_boxes, xt_boxes[1:]):
        if a_box.x1 > b_box.x0 - 0.5:
            raise ValueError("损失分解图的横轴标签发生重叠")
    lab_bottom_mm = min(b.y0 for b in xt_boxes) / px_per_mm
    if lab_bottom_mm < 0.5:
        raise ValueError(f"损失分解图的横轴标签伸出图外：下沿 {lab_bottom_mm:.1f} mm——先加大 BOTTOM_MM")
    # 两行独立图例：第一行解释柱段与白线，第二行解释显著性深浅，视觉对齐更工整
    leg1 = fig.legend(
        [h_top3, h_r23, white_tick_proxy],
        ["Net loss in top-3 hits", "Net increase at ranks 2–3", "Net loss when ranks 2–3 fell"],
        handler_map={white_tick_proxy: _WhiteTickPatch()},
        loc="upper center", bbox_to_anchor=(0.53, (lab_bottom_mm - 2.0) / H_MM),
        ncol=3, fontsize=7.5, frameon=False, handlelength=1.4, handletextpad=0.5, columnspacing=1.3,
        borderpad=0.0, borderaxespad=0.0,
    )
    fig.canvas.draw()
    leg1_bottom_mm = leg1.get_window_extent(rend).y0 / px_per_mm
    leg2 = fig.legend(
        [h_sig, h_ns],
        ["All pairs significant", "Not all pairs significant"],
        loc="upper center", bbox_to_anchor=(0.53, (leg1_bottom_mm - 1.2) / H_MM),
        ncol=2, fontsize=7.5, frameon=False, handlelength=1.4, handletextpad=0.5, columnspacing=1.8,
        borderpad=0.0, borderaxespad=0.0,
    )
    fig.canvas.draw()
    for lg in (leg1, leg2):
        bb = lg.get_window_extent(rend)
        if bb.x0 < fig.bbox.x0 or bb.x1 > fig.bbox.x1 or bb.y0 / px_per_mm < 0.5:
            raise ValueError("损失分解图的图例超出图边界：先微调 BOTTOM_MM 或间距")
    fig.savefig(FIG_DIR / FIG_LOSS)
    plt.close(fig)

    # ② 重读的配对差值散点图，带基线波动区间（2026-12-14 用户裁定）：零点 = 重读出发的那一遍完整方法；
    #    橙点 = 每一遍重读相对它的差（黑边 = 显著的配对）；蓝点与浅蓝带 = 其余完整方法各遍相对它的差及其范围（基线波动）；粗横线 = 平均变化
    fig, ax = plt.subplots(figsize=(W_MM / 25.4, 62 / 25.4))
    FULL, READ, BAND, INK, RULE = "#0072B2", "#D9820B", "#DCEAF7", "#1B1F23", "#C5CDD6"
    XB, XR = -0.19, 0.19                                          # 蓝点 / 橙点两列的中心（以底座刻度为准）
    reach = max(abs(v) for m in mr.values() for v in m["others"] + [p["delta"] for p in m["pairs"]])
    if reach > REREAD_TICK:
        raise ValueError(f"重读点图有差值超出 ±{REREAD_TICK}（最大 {reach}）：先改纵轴刻度再出图")
    for i, b in enumerate(backs):
        m = mr[b]
        others = m["others"]
        if i < len(backs) - 1:
            ax.axvline(i + 0.5, color="#EDF0F4", lw=0.7, zorder=0)
        if others and max(others) > min(others):                  # 基线波动区间：其余几遍的最低到最高（只跑过一遍的底座没有）
            ax.add_patch(Rectangle((i - 0.36, min(others)), 0.72, max(others) - min(others), facecolor=BAND, edgecolor="none", zorder=0.5))
        for v, o in zip(others, _spread(others)):
            ax.plot(i + XB + o, v, "o", ms=4.8, mfc=FULL, mec="white", mew=0.6, zorder=3)
        ax.plot(i + XB - (0.16 if 0 in others else 0), 0, "o", ms=4.8, mfc="white", mec=FULL, mew=1.4, zorder=4)  # 出发的那一遍 = 零点
        for p, o in zip(m["pairs"], _spread([p["delta"] for p in m["pairs"]])):
            sig = p["p"] < ablation_table.ALPHA
            ax.plot(i + XR + o, p["delta"], "o", ms=5.5 if sig else 4.8, mfc=READ, mec="black" if sig else "white",
                    mew=0.9 if sig else 0.6, zorder=3)
        ax.plot([i + XR - 0.16, i + XR + 0.16], [m["delta_mean"]] * 2, color=INK, lw=1.8, zorder=4, solid_capstyle="butt")
        ax.text(i, -7.35, f"{m['delta_mean']:+.1f}", ha="center", va="top", fontsize=FS, color=INK)
    mean_lbl = ax.text(-0.62, -7.35, "Mean", ha="right", va="top", fontsize=7.5, color="#5A636E")
    ax.axhline(0, color=INK, lw=0.8, zorder=2)
    ax.set_xticks(range(len(backs)))
    ax.set_xticklabels(["MiniMax-\nM3", "MiniMax-\nM3.1-Flash", "DeepSeek-\nV4.1-Flash", "Qwen3.5-\nPlus", "Qwen3.5-\nFlash", "GPT-5.6-\nTerra"],
                       fontsize=FS, linespacing=1.1)
    ax.set_xlim(-0.58, len(backs) - 0.42)
    ax.set_ylim(-8.7, 7.2)
    ax.set_yticks([-REREAD_TICK, -3, 0, 3, REREAD_TICK])
    ax.set_yticklabels([f"-{REREAD_TICK}", "-3", "0", "+3", f"+{REREAD_TICK}"], fontsize=FS)
    ax.yaxis.grid(True, color="#E8ECF1", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel("Change in top-1 hits", fontsize=FS, labelpad=6)
    ax.tick_params(length=0, pad=3)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    dot = dict(marker="o", ls="none", ms=4.8)
    handles = [Line2D([], [], mfc="white", mec=FULL, mew=1.4, **dot),
               Line2D([], [], mfc=FULL, mec="white", mew=0.6, **dot),
               Rectangle((0, 0), 1, 1, facecolor=BAND, edgecolor="none"),
               Line2D([], [], color=INK, lw=1.8),
               Line2D([], [], mfc=READ, mec="white", mew=0.6, **dot),
               Line2D([], [], mfc=READ, mec="black", mew=0.9, ms=5.5, marker="o", ls="none")]
    labels = ["Starting run", "Other full runs", "Full-run range", "Mean change",
              "Second-read runs", "Significant pair"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.985), ncol=3, frameon=False, fontsize=FS, handlelength=1.3,
               handletextpad=0.5, columnspacing=1.8, labelspacing=0.35, borderaxespad=0.0, borderpad=0.0)
    fig.subplots_adjust(left=0.125, right=0.99, top=0.81, bottom=0.17)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    leg, box = fig.legends[0].get_window_extent(rend), fig.bbox          # 图例不许超出图宽，也不许压到坐标区或纵轴标题
    if leg.x0 < box.x0 or leg.x1 > box.x1:
        raise ValueError(f"重读点图的图例超出图宽：{leg.x0:.1f}~{leg.x1:.1f}，图宽 {box.x1:.1f} pt")
    ylab_box = ax.yaxis.label.get_window_extent(rend)
    for name, other in (("坐标区", ax.get_window_extent(rend)), ("纵轴标题", ylab_box)):
        if leg.overlaps(other):
            raise ValueError(f"重读点图的图例压到{name}")
    if mean_lbl.get_window_extent(rend).overlaps(ylab_box):
        raise ValueError("重读点图的 Mean 标签压到纵轴标题")
    fig.savefig(FIG_DIR / FIG_REREAD)
    plt.close(fig)


def build_all() -> tuple:
    d = ablation_table.build()
    st = ablation_table.stats(d)
    return d, st, decomp(d, st)


def write() -> None:
    d, st, rows = build_all()
    mr = matched(d)
    OUT.mkdir(exist_ok=True)
    TABLE_MAIN.parent.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    (OUT / RECORD).write_text(render_record(d, st, rows, mr), encoding="utf-8")
    print(f"[abl-figs] 已写入 {(OUT / RECORD).relative_to(ROOT)}")
    TABLE_MAIN.write_text(render_table(d), encoding="utf-8")
    print(f"[abl-figs] 已写入 {TABLE_MAIN.relative_to(ROOT)}")
    render_figures(d, rows, mr)
    for f in (FIG_LOSS, FIG_REREAD):
        print(f"[abl-figs] 已写入 {(FIG_DIR / f).relative_to(ROOT)}")


def check() -> int:
    d, st, rows = build_all()
    mr = matched(d)
    bad = 0
    for path, text in ((OUT / RECORD, render_record(d, st, rows, mr)), (TABLE_MAIN, render_table(d))):
        if not path.exists():
            print(f"[abl-figs] 没有 {path.relative_to(ROOT)}：先跑 --write")
            bad += 1
        elif path.read_text(encoding="utf-8") != text:
            print(f"[abl-figs] {path.relative_to(ROOT)} 与按冻结材料算出的不一致：先跑 --write")
            bad += 1
        else:
            print(f"[abl-figs] {path.relative_to(ROOT)}：一致")
    print(f"[abl-figs] {'全部一致' if not bad else str(bad) + ' 处不一致'}")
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
