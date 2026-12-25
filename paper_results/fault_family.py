"""按故障族的逐案数据（零 LLM；真因只在评价侧读取；只输出按族聚合后的计数，不列逐案）。

对象 = 主表里的每一次运行（统计方法 8 次；六个底座各 8 条 LLM 基线 + 本方法，本方法多遍时每遍各算一次再取均值）。
每个案按真因记录的故障类型归入五个故障族（与论文数据集章的故障族表同一口径：60 / 48 / 24 / 6 / 4）。出两样东西：

  - `paper_results/fault_family/FAULT_FAMILY.md` 与同名 CSV：只有表与口径事实，不做分析、不下结论。
    ① 各方法在各族的 AC@1 / AC@5 命中数（多遍取逐遍命中数的均值）；
    ② 各方法 142 案的真因名次去向（第 1 / 第 2~3 / 第 4~5 / 第 5 之后仍在榜 / 榜非空但真因不在榜 / 空榜）；
    ③ 统计方法的「第 1 名选了谁」集中度（预测侧的计数，不写真因）；
    ⑨ 真因落在各服务上的案数（评价侧，按服务汇总、不列逐案）；⑩ 本方法主表登记遍的「第 1 名选了谁」（按底座）；
    ⑪ 第 1 名的对错拆分（选对 / 选错〔按错选成的服务计〕/ 没出榜〔含按故障族〕；统计方法与本方法各一张）。
    ⑨⑩⑪ 是 2026-12-18 为论文 RQ2「两个网关很少是真因、却总被排第一」与「TraceRCA 没出榜的 84 案」的解读而加，单测把正文那几句与这里对锁；
    ⑫ LLM 基线第 1 名的对错拆分（六个底座各 8 条，口径同 ⑪）与六底座合计，同日按用户要求「把大模型方法也画进错案图」而加，同样对锁。
  - `delta_rca/paper/figures/fig-rq2-*.pdf`：图（矢量；不在 --check 的核对范围里）。三张热图按类别各一张（传统基线 / LLM 基线 / 本方法），
    都只画 AC@1 的**未命中案数**（= 族内案数 − 命中数；2026-12-13 用户裁定「都只统计 AC@1」「错误分布用红色」），
    格内写未命中数、色深 = 族内未命中率（红黄阶）、零格不上色；类别写在标题里，色条写明指标，列头写缩写、
    图下的注写全名与各族案数（2026-12-14 按用户的审图意见重排）。另有一张真因名次去向图。
    2026-12-18 再加一张「错案的第 1 名选了谁」（fig-rq2-wrong-picks.pdf，render_wrong_picks_figure）：只画错案，按错选成的服务分段，
    它替下了论文里原来的表 rq2-rank1（每个统计方法的前两名选择）；那份表的数仍在记录 ④ 里。
    同图分两块：上块统计方法，下块 BACKBONE_FIG_ROWS 上的 8 条 LLM 基线（同日用户要求加画），末行本方法。

自检：每个方法各族的 AC@k 命中数之和 = 该次运行从冻结材料重算的 AC@k（与 `compute.run_metrics` 同一把尺子）。

用法（相对仓库根）：
  .venv/bin/python delta_rca/paper_results/fault_family.py --write   # 重写记录与图
  .venv/bin/python delta_rca/paper_results/fault_family.py --check   # 记录与磁盘上的文件逐字核对，不一致即退出码 1
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.paper_results import collect, compute, main_table                                  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "fault_family"
RECORD, CSV_HITS, CSV_PLACE, CSV_TOP1 = "FAULT_FAMILY.md", "family_hits.csv", "placement.csv", "top1_pick.csv"
FILES = (RECORD, CSV_HITS, CSV_PLACE, CSV_TOP1)
FIG_DIR = ROOT / "delta_rca" / "paper" / "figures"
FIG_STAT, FIG_LLM, FIG_OURS, FIG_PLACE = ("fig-rq2-stat-families.pdf", "fig-rq2-llm-families.pdf", "fig-rq2-ours-families.pdf",
                                        "fig-rq2-placement.pdf")
FIG_WRONG = "fig-rq2-wrong-picks.pdf"                                       # 错案的第 1 名选了谁（render_wrong_picks_figure）
GT_DIR = ROOT / "data" / "ground-truth"
LEDGER_AS_OF = "2026-12-13"
BACKBONE_FIG_ROWS = "MiniMax-M3"                                          # 名次去向图里本方法取哪个底座（与 LLM 热图左上角同一底座）

# 故障族：与论文数据集章的故障族表同一口径（类型 → 族）
FAMILIES = (
    ("Resource--runtime", "Resource--runtime", 60, ("cpu_saturation", "cpu_limit_squeeze", "container_kill", "oom_by_quota",
                                                  "memory_stress", "jvm_full_gc", "clock_skew", "otel_collector_outage")),
    ("Dependency", "Dependency", 48, ("network_loss", "network_delay", "network_bandwidth_limit", "http_response_delay",
                                      "http_response_abort", "http_request_abort", "mysql_network_partition", "mysql_pod_kill",
                                      "redis_pod_kill", "nacos_network_partition_all", "disk_io_stress")),
    ("Context--configuration", "Context--config.", 24, ("db_password_mismatch", "jwt_secret_mismatch", "db_pool_exhaustion",
                                                        "dns_resolution_failure", "dns_random_misdirection",
                                                        "http_response_replace_code")),
    ("External--blockchain", "External--blockchain", 6, ("fisco_p2p_delay", "fisco_node_partition_2", "fisco_rpc_partition_all")),
    ("Database--transaction", "Database--trans.", 4, ("mysql_lock_wait",)),
)
TYPE2FAM = {t: f[0] for f in FAMILIES for t in f[3]}
# 真因名次去向的六段（互斥，每行合计 142）
SEGMENTS = ("rank 1", "rank 2-3", "rank 4-5", "listed beyond rank 5", "listed but absent", "no output")


def load_families() -> dict:
    """案号 → (故障族, 故障类型)。族内案数必须与论文口径一致。"""
    out = {}
    for d in sorted(GT_DIR.glob("session-*__*")):
        g = json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
        ft = (g.get("grading") or {}).get("fault_type") or (g.get("fault") or {}).get("type")
        if ft not in TYPE2FAM:
            raise ValueError(f"{d.name} 的故障类型 {ft!r} 不在故障族映射里")
        out[d.name.split("__")[0]] = (TYPE2FAM[ft], ft)
    for _, _, n, types in FAMILIES:
        got = sum(1 for v in out.values() if v[0] == TYPE2FAM[types[0]])
        if got != n:
            raise ValueError(f"故障族案数与论文口径不一致：{TYPE2FAM[types[0]]} {got} != {n}")
    return out


def _ranks(ref: str, gt: dict) -> dict:
    """一次运行的逐案真因名次：案号 → 名次（1 起）；榜里没有真因为 None。与评价器同一规则。"""
    snap = collect.load_snapshot(ref)
    ranks = {c["session_id"]: (c.get("ranking") or []).index(gt[c["session_id"]]) + 1 if gt[c["session_id"]] in (c.get("ranking") or [])
             else None for c in snap["cases"] if c["session_id"] in gt}
    if len(ranks) != len(gt):
        raise ValueError(f"{ref} 的案集不是 142 案")
    return ranks


def _split_pick(snap: dict, gt: dict, fam: dict):
    """一次运行的第 1 名：预测侧的计数（只统计非空榜）+ 评价侧的对错拆分——选对的案数、选错的案数（按错选成的服务计）、
    没出榜的案数（含按故障族）。真因只在评价侧读取，这里只出汇总计数，不列逐案。"""
    picks = {x["session_id"]: (x.get("ranking") or [None])[0] for x in snap["cases"] if x["session_id"] in gt}
    picks = {s: p for s, p in picks.items() if p}
    right = sum(1 for s, p in picks.items() if p == gt[s])
    wrong = Counter(p for s, p in picks.items() if p != gt[s])
    no_out = [s for s in gt if s not in picks]
    if right + sum(wrong.values()) + len(no_out) != len(gt):
        raise ValueError("第 1 名的对错拆分与案集对不上")
    split = {"right": right, "wrong": wrong.most_common(), "no_output": len(no_out),
             "no_output_family": {f[0]: sum(1 for s in no_out if fam[s][0] == f[0]) for f in FAMILIES}}
    return Counter(picks.values()), split


def mean_picks(refs, gt, fam):
    """Average counts within a table cell before combining backbones or taking ratios."""
    picks, wrong, empty = Counter(), Counter(), Counter()
    right = 0
    for ref in refs:
        counts, split = _split_pick(collect.load_snapshot(ref), gt, fam)
        picks.update(counts)
        wrong.update(dict(split["wrong"]))
        empty.update(split["no_output_family"])
        right += split["right"]

    def average(counts):
        return Counter({k: v / len(refs) for k, v in counts.items()})

    return average(picks), {"right": right / len(refs), "wrong": average(wrong).most_common(),
                            "no_output": sum(empty.values()) / len(refs),
                            "no_output_family": dict(average(empty))}


def build() -> dict:
    fam = load_families()
    gt = compute.load_gt()
    main = main_table.build()
    sids = sorted(fam)
    if sorted(gt) != sids:
        raise ValueError("真因案集与故障族案集不一致")
    rows, cache = [], {}
    for block, cells in [("Statistical methods", main["stat"])] + list(main["groups"]):
        for c in cells:
            per = []
            for ref in c.runs:
                if ref not in cache:
                    cache[ref] = _ranks(ref, gt)
                rk = cache[ref]
                h1 = {f[0]: sum(1 for s in sids if fam[s][0] == f[0] and rk[s] == 1) for f in FAMILIES}
                h5 = {f[0]: sum(1 for s in sids if fam[s][0] == f[0] and rk[s] is not None and rk[s] <= 5) for f in FAMILIES}
                seg = Counter()
                for s in sids:
                    r = rk[s]
                    if r == 1:
                        seg["rank 1"] += 1
                    elif r is not None and r <= 3:
                        seg["rank 2-3"] += 1
                    elif r is not None and r <= 5:
                        seg["rank 4-5"] += 1
                    elif r is not None:
                        seg["listed beyond rank 5"] += 1
                    else:
                        seg["no output" if not load_len(cache, ref, s) else "listed but absent"] += 1
                # 自检：逐族命中数之和 = 冻结材料的 AC@1 / AC@5
                want = compute.run_metrics(ref, gt, main_table.inspected_as_of(LEDGER_AS_OF))["overall"]
                if sum(h1.values()) != want["ac@1"] or sum(h5.values()) != want["ac@5"]:
                    raise ValueError(f"{ref} 的逐族命中数之和与重算的 AC 对不上")
                per.append((h1, h5, seg))
            rows.append({
                "block": block, "method": c.method, "key": c.key, "n_runs": len(c.runs),
                "h1": {f[0]: sum(p[0][f[0]] for p in per) / len(per) for f in FAMILIES},
                "h5": {f[0]: sum(p[1][f[0]] for p in per) / len(per) for f in FAMILIES},
                "h1_runs": [[p[0][f[0]] for f in FAMILIES] for p in per],
                "h5_runs": [[p[1][f[0]] for f in FAMILIES] for p in per],
                "seg": {k: sum(p[2][k] for p in per) / len(per) for k in SEGMENTS},
                "seg_runs": [[p[2][k] for k in SEGMENTS] for p in per],
            })
    # 统计方法的第 1 名集中度（预测侧，只统计非空榜）与对错拆分（评价侧：选对 / 选错 / 没出榜）
    top1, pick_split = {}, {}
    for c in main["stat"]:
        snap = collect.load_snapshot(c.runs[0])
        cnt, sp = _split_pick(snap, gt, fam)
        top1[c.method] = cnt.most_common()
        pick_split[c.method] = sp
    # 真因落在各服务上的案数（评价侧，只做按服务的汇总）：论文 RQ2 用来说明两个网关很少是真因
    rc = Counter(gt.values())
    if sum(rc.values()) != len(sids):
        raise ValueError("真因按服务汇总的案数与案集不一致")
    # 主表每格先取所有登记运行的均值，再跨底座汇总，避免给四遍底座四倍权重。
    ours_top1, ours_split, llm_split = {}, {}, {}
    for block, cells in main["groups"]:
        llm_split[block] = {}
        for c in cells:
            counts, sp = mean_picks(c.runs, gt, fam)
            if sp["right"] != c.mean[0]:
                raise ValueError(f"{block} / {c.method} 的选对数与主表 AC@1 不符")
            if c.method == main_table.OURS:
                ours_top1[block] = counts.most_common()
                ours_split[block] = sp
            else:
                llm_split[block][c.method] = sp
    if any(len(v) != 8 for v in llm_split.values()):
        raise ValueError("每个底座的 LLM 基线数不是 8 条，错案图的下块与记录 ⑫ 要同步")
    # 六底座合计（评价侧，只出汇总计数）：错选的第 1 名落在各服务上的次数；blockchain-gateway 是该条基线错选最多的服务（并列也算）的条数
    pairs = [sp for ms in llm_split.values() for sp in ms.values()]
    pooled = Counter()
    for sp in pairs:
        pooled.update(dict(sp["wrong"]))
    gw_top = sum(1 for sp in pairs if sp["wrong"] and dict(sp["wrong"]).get("blockchain-gateway", 0) == max(v for _, v in sp["wrong"]))
    llm_pool = {"n": len(pairs), "wrong": sum(pooled.values()), "blockchain-gateway": pooled["blockchain-gateway"],
                "api-gateway": pooled["api-gateway"], "gw_top": gw_top, "most_picked": pooled.most_common(1)[0][0]}
    llm_pool["gw_pct"] = main_table.pct(llm_pool["blockchain-gateway"], llm_pool["wrong"])
    # blockchain-gateway 在「错选的第 1 名」里的占比（= 该服务被错选的次数 ÷ 该条方法的错选总数）：LLM 基线逐条、本方法逐底座，存 (分子, 分母)
    def gw_num(sp):
        return dict(sp["wrong"]).get("blockchain-gateway", 0), sum(v for _, v in sp["wrong"])

    gw_share = {block: {"llm": {m: gw_num(sp) for m, sp in ms.items()}, "ours": gw_num(ours_split[block])}
                for block, ms in llm_split.items()}
    return {"n": len(sids), "families": [(f[0], f[1], f[2]) for f in FAMILIES], "rows": rows, "top1": top1,
            "root_cause": rc.most_common(), "ours_top1": ours_top1, "pick_split": pick_split, "ours_split": ours_split,
            "llm_split": llm_split, "llm_pool": llm_pool, "gw_share": gw_share, "stat_keys": [c.key for c in main["stat"]]}


def load_len(cache: dict, ref: str, sid: str) -> int:
    """该案榜单长度（0 = 空榜）。榜单长度另存一份缓存，避免在循环里反复读冻结材料。"""
    if ("len", ref) not in cache:
        cache[("len", ref)] = {c["session_id"]: len(c.get("ranking") or []) for c in collect.load_snapshot(ref)["cases"]}
    return cache[("len", ref)][sid]


def display_rows(d: dict) -> list:
    """Use the same unrounded run means as Table 7 for every RQ2 figure."""
    return d["rows"]


def _f(v: float) -> str:
    return f"{v:g}"


def render(d: dict) -> dict:
    fams = [f[0] for f in d["families"]]
    L = [f"# 按故障族的逐案数据（{d['n']} 案；{LEDGER_AS_OF}）", "",
         "数据记录，只有表与口径事实。来源：登记表里主表的每一次运行，从冻结材料重算（`fault_family.py --write`）。", "",
         "口径事实：", "",
         f"- 案数 {d['n']}；故障族案数 " + "、".join(f"{f[1]} {f[2]}" for f in d["families"]) + "（与论文数据集章的故障族表相同）。",
         "- 「命中数」= 最终榜单第 1 名（AC@1）或前 5 名内（AC@5）是真因的案数；多遍运行取逐遍命中数的均值。",
         "- 「名次去向」六段互斥、每行合计 142：rank 1 / rank 2-3 / rank 4-5 / 第 5 名之后仍在榜 / 榜非空但真因不在榜 / no output（整条榜为空）。",
         "- 「第 1 名选了谁」是预测侧的计数（只统计非空榜），不写真因。",
         "- 「真因落在各服务上的案数」（⑨）是评价侧的汇总：按服务合计 142 案，不列逐案；⑩ 是本方法的预测侧计数，口径同 ④。",
         "- ⑪⑫ 是评价侧的对错拆分（⑪ 统计方法与本方法，⑫ LLM 基线）：选对 / 选错〔按错选成的服务计〕/ 没出榜，都只列汇总计数；⑫ 末尾另有"
         "六底座合计与 blockchain-gateway 在错选里的占比（本方法逐底座，LLM 基线取最小~最大）。",
         "- 热图画的是 AC@1 的未命中案数 = 族内案数 − 命中数（本记录只列命中数，未命中数由出图脚本相减）。", ""]
    # ① 故障族 × 方法 AC@1 / AC@5
    for title, key in (("① 各故障族的 AC@1 命中数", "h1"), ("② 各故障族的 AC@5 命中数", "h5")):
        L += [f"## {title}", "", "| 块 | 方法 | 遍数 | 登记项 | " + " | ".join(f"{f[1]} ({f[2]})" for f in d["families"]) + " | 合计 |",
              "|---|---|--:|---|" + "---:" * (len(fams) + 1)]
        for r in d["rows"]:
            L.append(f"| {r['block']} | {r['method']} | {r['n_runs']} | `{r['key']}` | "
                     + " | ".join(_f(r[key][f]) for f in fams) + f" | {_f(sum(r[key].values()))} |")
        L.append("")
    # ③ 名次去向
    L += ["## ③ 真因名次去向（案数）", "", "| 块 | 方法 | 遍数 | 登记项 | " + " | ".join(SEGMENTS) + " |",
          "|---|---|--:|---|" + "---:" * len(SEGMENTS)]
    for r in d["rows"]:
        L.append(f"| {r['block']} | {r['method']} | {r['n_runs']} | `{r['key']}` | " + " | ".join(_f(r["seg"][k]) for k in SEGMENTS) + " |")
    L += ["", "## ④ 统计方法的「第 1 名选了谁」（次）", "", "| 方法 | 第 1 名的选择（降序） | 榜非空的案数 |", "|---|---|---:|"]
    for m, pairs in d["top1"].items():
        L.append(f"| {m} | " + "、".join(f"{k} {v}" for k, v in pairs) + f" | {sum(v for _, v in pairs)} |")
    # ⑨⑩⑪（真因侧与对错拆分）放在记录末尾，见 _root_cause_sections
    # ⑤⑥⑦ 与主表一致，⑧ 保留各遍结果。
    fams_n = [f[2] for f in d["families"]]
    dr = display_rows(d)
    L += ["", "## ⑤ 图里展示的命中数：每个方法取主表逐格均值（统计方法 + 六个底座）", "",
          "| 方法 | " + " | ".join(f"{f[1]} ({f[2]}) AC@1" for f in d["families"]) + " | 合计 AC@1 | "
          + " | ".join(f"{f[1]} AC@5" for f in d["families"]) + " | 合计 AC@5 |", "|---|" + "---:" * (2 * len(fams) + 2)]
    for r in dr:
        L.append(f"| {r['method']} | " + " | ".join(_f(r["h1"][f]) for f in fams) + f" | {_f(sum(r['h1'].values()))} | "
                 + " | ".join(_f(r["h5"][f]) for f in fams) + f" | {_f(sum(r["h5"].values()))} |")
    L += ["", "## ⑥ 真因名次去向：每个方法取主表逐格均值（案数）", "", "| 方法 | " + " | ".join(SEGMENTS) + " |", "|---|" + "---:" * len(SEGMENTS)]
    for r in dr:
        L.append(f"| {r['method']} | " + " | ".join(_f(r["seg"][k]) for k in SEGMENTS) + " |")
    fr = dr
    backs = list(dict.fromkeys(r["block"] for r in fr if r["block"] != "Statistical methods"))
    ours = main_table.OURS

    def rng(vals):
        return f"{min(vals)}~{max(vals)}"

    L += ["", f"## ⑦ 跨底座范围（主表逐格均值；{len(backs)} 个底座上的最小~最大命中数）", "",
          "| 故障族 | 案数 | 本方法 AC@1 | 本方法 AC@5 | LLM 基线里最强者的 AC@1（逐底座取最强再取范围） | 同左 AC@5 |", "|---|--:|---|---|---|---|"]
    for f, n in zip(fams, fams_n):
        bs1, bs5 = [], []
        for b in backs:
            rs = [r for r in fr if r["block"] == b and r["method"] != ours]
            bs1.append(max(r["h1"][f] for r in rs))
            bs5.append(max(r["h5"][f] for r in rs))
        L.append(f"| {f} | {n} | {rng([r['h1'][f] for r in fr if r['method'] == ours])} | {rng([r['h5'][f] for r in fr if r['method'] == ours])} | "
                 f"{rng(bs1)} | {rng(bs5)} |")
    L += ["", "## ⑧ 多遍运行的逐遍 AC@1 命中数（按族）", "", "| 块 | 方法 | 登记项 | " + " | ".join(f[0] for f in d["families"]) + " | 合计 |", "|---|---|---|" + "---:" * (len(fams) + 1)]
    for r in d["rows"]:
        if r["n_runs"] > 1:
            for i, a1 in enumerate(r["h1_runs"], 1):
                tot = sum(a1)
                L.append(f"| {r['block']} | {r['method']} 第 {i} 遍 | `{r['key']}` | " + " | ".join(_f(v) for v in a1) + f" | {tot} |")
    L += _root_cause_sections(d)
    hits = [["block", "method", "n_runs", "registry_key", "metric", *[f for f in fams], "all"]]
    for r in d["rows"]:
        for key, name in (("h1", "AC@1"), ("h5", "AC@5")):
            hits.append([r["block"], r["method"], r["n_runs"], r["key"], name, *[f"{r[key][f]:.4f}" for f in fams], f"{sum(r[key].values()):.4f}"])
    place = [["block", "method", "n_runs", "registry_key", *SEGMENTS]]
    for r in d["rows"]:
        place.append([r["block"], r["method"], r["n_runs"], r["key"], *[f"{r['seg'][k]:.4f}" for k in SEGMENTS]])
    top = [["method", "rank1_pick", "cases"]]
    for m, pairs in d["top1"].items():
        top += [[m, k, v] for k, v in pairs]
    return {RECORD: "\n".join(L) + "\n", CSV_HITS: _csv(hits), CSV_PLACE: _csv(place), CSV_TOP1: _csv(top)}


def _root_cause_sections(d: dict) -> list:
    """记录末尾的四节（2026-12-18 加）：⑨ 真因落在各服务上的案数（评价侧汇总）；⑩ 本方法的第 1 名分布（按底座）；
    ⑪ 第 1 名的对错拆分（选对 / 选错〔按错选成的服务计〕/ 没出榜〔含按故障族〕）；⑫ LLM 基线的对错拆分（按底座）与六底座合计。都只有汇总计数。"""
    X = ["", "## ⑨ 真因落在各服务上的案数（评价侧，按服务汇总）", "", "| 服务 | 案数 |", "|---|--:|"]
    for k, v in d["root_cause"]:
        X.append(f"| {k} | {v} |")
    X += [f"| 合计 | {sum(v for _, v in d['root_cause'])} |"]
    X += ["", "## ⑩ 本方法的「第 1 名选了谁」（主表逐格均值；按底座；只统计非空榜）", "",
          "| 底座 | 第 1 名的选择（降序） | 不同服务数 | blockchain-gateway | api-gateway | 榜非空的案数 |", "|---|---|--:|--:|--:|--:|"]
    for b, pairs in d["ours_top1"].items():
        cnt = dict(pairs)
        X.append(f"| {b} | " + "、".join(f"{k} {v}" for k, v in pairs)
                 + f" | {len(pairs)} | {cnt.get('blockchain-gateway', 0)} | {cnt.get('api-gateway', 0)} | {sum(v for _, v in pairs)} |")
    X += ["", "## ⑪ 第 1 名的对错拆分（评价侧：选对 / 选错 / 没出榜；选错的按错选成的服务计，只列汇总计数）", "",
          "| 方法 | 选对 | 选错 | 没出榜 | 没出榜按故障族 | 错选成的服务（降序） |", "|---|--:|--:|--:|---|---|"]
    for m, sp in d["pick_split"].items():
        X.append(f"| {m} | {sp['right']} | {sum(v for _, v in sp['wrong'])} | {sp['no_output']} | "
                 + "、".join(f"{k} {v}" for k, v in sp["no_output_family"].items() if v) + " | "
                 + "、".join(f"{k} {v}" for k, v in sp["wrong"]) + " |")
    X += ["", "本方法（主表逐格均值；按底座）：", "",
          "| 底座 | 选对 | 选错 | 没出榜 | 错选成的服务（降序） |", "|---|--:|--:|--:|---|"]
    for b, sp in d["ours_split"].items():
        X.append(f"| {b} | {sp['right']} | {sum(v for _, v in sp['wrong'])} | {sp['no_output']} | "
                 + "、".join(f"{k} {v}" for k, v in sp["wrong"]) + " |")
    p = d["llm_pool"]
    X += ["", "## ⑫ LLM 基线第 1 名的对错拆分（评价侧：选对 / 选错 / 没出榜；主表逐格均值；按底座；口径同 ⑪）", "",
          "| 底座 | 方法 | 选对 | 选错 | 没出榜 | 错选成的服务（降序） |", "|---|---|--:|--:|--:|---|"]
    for b, ms in d["llm_split"].items():
        for m, sp in ms.items():
            X.append(f"| {b} | {m} | {sp['right']} | {sum(v for _, v in sp['wrong'])} | {sp['no_output']} | "
                     + "、".join(f"{k} {v}" for k, v in sp["wrong"]) + " |")
    X += ["", f"六底座合计（{p['n']} 条 = {len(d['llm_split'])} 个底座 × 每个底座 {len(next(iter(d['llm_split'].values())))} 条基线）："
          f"选错的第 1 名共 {p['wrong']} 次，其中 blockchain-gateway {p['blockchain-gateway']} 次（{p['gw_pct']}%）、"
          f"api-gateway {p['api-gateway']} 次；错选最多的服务是 {p['most_picked']}；"
          f"blockchain-gateway 是该条基线错选最多的服务（并列也算）的有 {p['gw_top']} 条。"]
    # blockchain-gateway 在错选里的占比：本方法逐底座、LLM 基线的最小~最大；本方法占比高于全部基线的底座只有一个（展示底座），其余都在基线范围内
    X += ["", "blockchain-gateway 在「错选的第 1 名」里的占比（= 该服务被错选的次数 ÷ 该条方法的错选总数；本方法逐底座，LLM 基线取最小~最大）：", "",
          "| 底座 | 本方法：错选 blockchain-gateway / 错选总数（占比） | LLM 基线占比最小~最大 | 本方法占比与基线范围 |", "|---|---|---|---|"]
    rel = []
    for b, gs in d["gw_share"].items():
        on, od = gs["ours"]
        llm = sorted(((n / t, m, n, t) for m, (n, t) in gs["llm"].items()))
        r = "高于全部基线" if on / od > llm[-1][0] else "低于全部基线" if on / od < llm[0][0] else "在基线范围内"
        rel.append((b, on, od, r))
        X.append(f"| {b} | {on} / {od}（{main_table.pct(on, od)}%） | {main_table.pct(llm[0][2], llm[0][3])}%（{llm[0][1]}） ~ "
                 f"{main_table.pct(llm[-1][2], llm[-1][3])}%（{llm[-1][1]}） | {r} |")
    lo = min(rel, key=lambda x: x[1] / x[2])
    hi = max(rel, key=lambda x: x[1] / x[2])
    rc_gw = dict(d["root_cause"])["blockchain-gateway"]
    X += ["", f"本方法六底座的占比：{main_table.pct(lo[1], lo[2])}%（{lo[0]}）~ {main_table.pct(hi[1], hi[2])}%（{hi[0]}）；"
          f"高于全部 LLM 基线的底座 {sum(1 for x in rel if x[3] == '高于全部基线')} 个、在基线范围内的 "
          f"{sum(1 for x in rel if x[3] == '在基线范围内')} 个、低于全部基线的 {sum(1 for x in rel if x[3] == '低于全部基线')} 个；"
          f"真因落在 blockchain-gateway 上的案数 {rc_gw} / {d['n']} = {main_table.pct(rc_gw, d['n'])}%。"]
    return X


def _csv(rows: list) -> str:
    return "\n".join(",".join(str(x) for x in r) for r in rows) + "\n"


# ---------- 图 ----------
def paper_method_name() -> str:
    """图里本方法的用名：取论文 main.tex 的 \\sysname 定义（图与正文同名，不另写一份）。"""
    import re
    tex = (ROOT / "delta_rca" / "paper" / "main.tex").read_text(encoding="utf-8")
    m = re.search(r"\\newcommand\{\\sysname\}\{([^}]*)\}", tex)
    if not m:
        raise ValueError("paper/main.tex 里找不到 \\sysname 的定义")
    return m.group(1)


# 热图的列：五个故障族的缩写（六面板小图用）与全名；单面板宽图直接用可读短名 + 样本量
HEAT_COLS = (("Res.", "resource–runtime"), ("Dep.", "dependency"), ("Cfg.", "context–configuration"), ("BC", "external–blockchain"),
             ("DB", "database–transaction"))
SINGLE_SHORT = ("Resource", "Dependency", "Config.", "Blockchain", "Database")
UNITS = 6.3                                                        # 热图的横向单位数
INK, NOTE_INK, ZERO_BG, RULE = "#1B1F23", "#4D4D4D", "#EEF0F3", "#D0D5DC"
CB_LABEL = "Within-family miss rate"                                                  # 色条的指标名
PT_PER_MM = 72 / 25.4


def _text_w(s: str, fs: float, weight: str = "normal") -> float:
    """一行文字的宽度（pt，Arial / Liberation Sans）：排版前量尺寸用。"""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    return TextPath((0, 0), s, size=fs, prop=FontProperties(family=["Arial", "Liberation Sans", "DejaVu Sans"], weight=weight)).get_extents().width


def _wrap(text: str, fs: float, max_pt: float) -> list:
    """按词折行，每行不超过 max_pt 宽。"""
    lines, cur = [], ""
    for w in text.split():
        if cur and _text_w(cur + " " + w, fs) > max_pt:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + [cur]


def _check_texts(fig, heat_axes=()) -> None:
    """出图前的自检：所有文字都在图的边界内，任意两段文字不重叠，坐标区外的文字不压到热图的格子上；不满足就报错，不出带毛病的图。"""
    import matplotlib.text as mtext

    fig.canvas.draw()
    box, rend = fig.bbox, fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(mtext.Text) if t.get_visible() and t.get_text().strip()]
    for t in texts:
        e = t.get_window_extent(rend)
        if e.x0 < box.x0 - 0.5 or e.x1 > box.x1 + 0.5 or e.y0 < box.y0 - 0.5 or e.y1 > box.y1 + 0.5:
            raise ValueError(f"热图里有文字超出图的边界：{t.get_text()!r}")
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            ea, eb = a.get_window_extent(rend), b.get_window_extent(rend)
            if min(ea.x1, eb.x1) - max(ea.x0, eb.x0) > 1 and min(ea.y1, eb.y1) - max(ea.y0, eb.y0) > 1:
                raise ValueError(f"热图里有两段文字重叠：{a.get_text()!r} 与 {b.get_text()!r}")
    for ax in heat_axes:                                                        # 色条刻度、标题、图下的注不许压到格子
        ea = ax.get_window_extent(rend)
        for t in texts:
            if t.axes is ax:
                continue
            e = t.get_window_extent(rend)
            if min(ea.x1, e.x1) - max(ea.x0, e.x0) > 1 and min(ea.y1, e.y1) - max(ea.y0, e.y0) > 1:
                raise ValueError(f"热图外的一段文字压到了格子：{t.get_text()!r}")


def render_figures(d: dict) -> None:
    """三张热图（传统基线 / LLM 基线 / 本方法各一张）+ 一张名次去向图。热图都只画 AC@1 的未命中案数：
    格内 = 该族里没把真因排第一的案数，色深 = 族内未命中率（红黄阶），零格不上色。
    2026-12-14 按用户的审图意见重排：类别写在标题里（不再用左侧色条，它压过行名）；色条写明指标；格内数的颜色按底色深浅取对比度高的那一种；
    列头写缩写，图下的注写全名、各族案数与合计列的含义；六个面板等距；图内文字不小于 8 pt（单面板热图 9 pt，三联面板受宽度限制用 8 pt）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.unicode_minus": False})
    W_MM, FS, FS_BIG = 137.5, 8, 9                                                  # 版心宽 390pt；图内文字 8 pt，单面板热图 9 pt
    fams = [f[0] for f in d["families"]]
    sizes = [f[2] for f in d["families"]]
    if sizes != [60, 48, 24, 6, 4]:
        raise ValueError("故障族案数变了，热图图下的注要同步")
    denoms = sizes + [d["n"]]
    head = [c[0] for c in HEAT_COLS] + ["All"]
    single_head = [f"{lbl}\nn={k}" for lbl, k in zip(SINGLE_SHORT + ("All",), denoms)]
    # 六面板小图（Fig. 7）底部缩写对照：统一 "=" 与 ";" 分隔，固定两行不拆断括号
    note_lines = [
        f"Res. = resource–runtime ({sizes[0]}); Dep. = dependency ({sizes[1]}); Cfg. = context–configuration ({sizes[2]});",
        f"BC = external–blockchain ({sizes[3]}); DB = database–transaction ({sizes[4]}); All = all {d['n']} cases.",
    ]
    for line in note_lines:
        if _text_w(line, FS) > (W_MM - 1.0) * PT_PER_MM:
            raise ValueError(f"热图底注超宽：{line}")
    note_mm = len(note_lines) * FS * 1.25 / PT_PER_MM
    cmap = matplotlib.colormaps["YlOrRd"].with_extremes(under=ZERO_BG)
    mappable = matplotlib.cm.ScalarMappable(norm=mcolors.Normalize(0, 1), cmap=cmap)
    dr = display_rows(d)
    backs = list(dict.fromkeys(r["block"] for r in dr if r["block"] != "Statistical methods"))
    if len(backs) != 6:
        raise ValueError("底座数变了，图的分面板要同步")
    name = paper_method_name()
    label = lambda r: (name + " (ours)") if r["method"] == main_table.OURS else r["method"]
    lab_ours = name + " (ours)"

    def ink(rgba) -> str:
        """格内数字的颜色：在白字与深字里取与底色对比度高的那一种。"""
        r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3])
        return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.205 else INK

    def heat(ax, rows, fs, xlabels=True, xrot=0, col_labels=None, xfs=None):
        """画热图的格子（未命中案数），行自上而下；格内写数，色深 = 未命中率。列头默认横排；面板窄时立排（xrot=90）。"""
        # In the small multiples, reserve space for the fractional method means.
        widths = (1.17, 0.84, 1.17, 0.65, 0.91, 1.26) if xrot else (1,) * 6
        starts = [sum(widths[:c]) + (0.3 if c == 5 else 0) for c in range(6)]
        centers = [x + w / 2 for x, w in zip(starts, widths)]
        for i, r in enumerate(rows):
            y = len(rows) - 1 - i
            for c, f in enumerate(fams + ["all"]):
                miss = denoms[c] - (sum(r["h1"].values()) if f == "all" else r["h1"][f])
                rgba = cmap(-1.0) if miss == 0 else cmap(miss / denoms[c])
                ax.add_patch(Rectangle((starts[c], y), widths[c], 1, facecolor=rgba, edgecolor="white", lw=1.0))
                ax.text(centers[c], y + 0.5, _f(miss), ha="center", va="center", fontsize=fs, color=ink(rgba))
        ax.set_xlim(0, UNITS)
        ax.set_ylim(0, len(rows))
        ax.set_xticks(centers)
        labels_to_show = (col_labels if col_labels is not None else head) if xlabels else []
        ax.set_xticklabels(labels_to_show, fontsize=xfs or fs, rotation=xrot)
        ax.set_yticks([len(rows) - 1 - i + 0.5 for i in range(len(rows))])
        ax.set_yticklabels([])                                                 # 行名由调用方按需写；不写就留空，不让刻度值露出来
        ax.tick_params(length=0, pad=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.plot([starts[5] - 0.15, starts[5] - 0.15], [0, len(rows)], color=RULE, lw=0.6)

    def top_line(fig, mm, H, x_mm, title, fs):
        """顶行：左边是标题，右边是色条（横放，刻度在上，指标名写在右端）。"""
        bar_w = 34.0
        bar_left = W_MM - 0.5 - (_text_w(CB_LABEL, FS) / PT_PER_MM + 0.04 * bar_w + bar_w)     # 色条 34 mm，右端接指标名，贴着图的右边缘
        cb = fig.colorbar(mappable, cax=mm(bar_left, H - 7.4, bar_w, 1.8), orientation="horizontal", ticks=[0, 0.5, 1])
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")
        cb.ax.xaxis.set_ticks_position("top")
        cb.ax.tick_params(labelsize=FS, length=2, pad=1.5)
        cb.outline.set_linewidth(0.5)
        cb.ax.text(1.04, 0.5, CB_LABEL, transform=cb.ax.transAxes, fontsize=FS, ha="left", va="center")
        fig.text(x_mm / W_MM, (H - 6.5) / H, title, fontsize=fs, fontweight="bold", ha="left", va="center")
        if x_mm + _text_w(title, fs, "bold") / PT_PER_MM > bar_left - 3.0:                 # 标题不许撞到色条
            raise ValueError(f"热图标题太长，撞到色条：{title}")

    def foot(fig, H, top_mm):
        """表下：列头之下是注（格内数、颜色、缩写的全名与各族案数）。"""
        step = FS * 1.22 / PT_PER_MM
        for k, line in enumerate(note_lines):
            fig.text(0.0, (top_mm - k * step) / H, line, fontsize=FS, color=NOTE_INK, ha="left", va="top")

    def single(rows, labels, title, fname, row_mm):
        """单面板热图（传统基线一张表 / 本方法各一行）：行名在左，两行清晰列头（短名 + 样本量），无底注。"""
        fs, n = FS_BIG, len(rows)
        left = max(_text_w(s, fs) for s in labels) / PT_PER_MM + 2.5
        head_mm, top = 2 * FS * 1.25 / PT_PER_MM + 2.4, 8.8
        table_mm = n * row_mm
        H = top + 0.6 + table_mm + head_mm + 0.8
        fig = plt.figure(figsize=(W_MM / 25.4, H / 25.4))

        def mm(x, y, w, h):
            return fig.add_axes([x / W_MM, y / H, w / W_MM, h / H])

        ax = mm(left, H - top - 0.6 - table_mm, W_MM - left - 1.0, table_mm)
        heat(ax, rows, fs, col_labels=single_head, xfs=FS)
        ax.set_yticklabels(labels, fontsize=fs)
        top_line(fig, mm, H, left, title, fs)
        _check_texts(fig, [ax])
        fig.savefig(FIG_DIR / fname, metadata={"CreationDate": None})
        plt.close(fig)

    # ① 传统基线：8 个统计方法，一张表
    stat = sorted([r for r in dr if r["block"] == "Statistical methods"], key=lambda r: sum(r["h1"].values()))   # 未命中多的在上
    single(stat, [r["method"] for r in stat], "Statistical baselines", FIG_STAT, 4.9)

    # ② LLM 基线：六个底座各一个小面板（2 行 × 3 列），每个面板 8 条基线；行名只在左列，列头只在下行且立排（面板窄，横排会挤在一起）
    base = [r for r in dr if r["block"] != "Statistical methods" and r["method"] != main_table.OURS]
    order = [r["method"] for r in base if r["block"] == backs[0]]                          # 行序 = MiniMax-M3 上的未命中数
    order = sorted(order, key=lambda m: sum(next(r for r in base if r["block"] == backs[0] and r["method"] == m)["h1"].values()))
    left = max(_text_w(m, FS) for m in order) / PT_PER_MM + 2.0
    wgap, panel_w = 2.6, (W_MM - left - 2 * 2.6 - 1.0) / 3
    table_mm, title_mm, top, gap = 8 * 5.0, FS / PT_PER_MM + 1.6, 9.6, 2.6
    head_mm = max(_text_w(h, FS) for h in head) / PT_PER_MM + 1.6                         # 列头立排：高度 = 最长的列头
    H = top + title_mm + table_mm + 2.0 + title_mm + table_mm + head_mm + gap + note_mm + 1.0
    for b in backs:                                                                       # 面板标题不许比面板宽
        if _text_w(b, FS, "bold") > panel_w * PT_PER_MM:
            raise ValueError(f"面板标题 {b} 比面板宽：{panel_w * PT_PER_MM:.0f} pt")
    fig = plt.figure(figsize=(W_MM / 25.4, H / 25.4))

    def mm(x, y, w, h):
        return fig.add_axes([x / W_MM, y / H, w / W_MM, h / H])

    y_rows = (H - top - title_mm - table_mm, H - top - title_mm - table_mm - 2.0 - title_mm - table_mm)
    panels = []
    for k, b in enumerate(backs):
        row, col = k // 3, k % 3
        rows = [next(r for r in base if r["block"] == b and r["method"] == m) for m in order]
        ax = mm(left + col * (panel_w + wgap), y_rows[row], panel_w, table_mm)
        panels.append(ax)
        heat(ax, rows, FS, xlabels=row == 1, xrot=90)
        if col == 0:
            ax.set_yticklabels([r["method"] for r in rows], fontsize=FS)
        ax.set_title(b, fontsize=FS, fontweight="bold", pad=1.6 * PT_PER_MM)
    top_line(fig, mm, H, left, "LLM baselines", FS)
    foot(fig, H, y_rows[1] - head_mm - gap)
    _check_texts(fig, panels)
    fig.savefig(FIG_DIR / FIG_LLM, metadata={"CreationDate": None})
    plt.close(fig)

    # ③ 本方法：六个底座各一行
    ours = [next(r for r in dr if r["block"] == b and r["method"] == main_table.OURS) for b in backs]
    single(ours, [r["block"] for r in ours], lab_ours, FIG_OURS, 5.3)

    # ④ 名次去向：统计方法 8 行 + 本方法（一个底座、跨遍均值）。颜色之外再加花纹，黑白打印可辨
    rows = stat + [r for r in dr if r["method"] == main_table.OURS and r["block"] == BACKBONE_FIG_ROWS]
    shades = ["#1B1F23", "#6E6E6E", "#A6A6A6", "#CFCFCF", "#E6E6E6", "#FFFFFF"]
    ours_shades = ["#005A8D", "#4D94C4", "#9AC4E2", "#C7DFEF", "#E2EFF7", "#FFFFFF"]
    hatches = [None, None, None, "xx", "///", "..."]
    texts = ["white", "white", "#1B1F23", "#1B1F23", "#1B1F23", "#1B1F23"]
    ours_texts = ["white", "white", "#0F293D", "#0F293D", "#0F293D", "#0F293D"]
    fig, ax = plt.subplots(figsize=(W_MM / 25.4, (len(rows) * 5.6 + 27) / 25.4))
    for i, r in enumerate(rows):
        left, is_ours = 0.0, r["method"] == main_table.OURS
        for k, col, ocol, h, tc, otc in zip(SEGMENTS, shades, ours_shades, hatches, texts, ours_texts):
            v = r["seg"][k]
            if v:
                ax.barh(len(rows) - 1 - i, v, left=left, height=0.72, facecolor=ocol if is_ours else col,
                        edgecolor="#005A8D" if is_ours else "#777777", lw=0.6, hatch=h)
                if v >= 9:
                    ax.text(left + v / 2, len(rows) - 1 - i, _f(v), ha="center", va="center", fontsize=FS,
                            color=otc if is_ours else tc, fontweight="bold" if is_ours else "normal",
                            bbox=None if not h else {"facecolor": "white", "edgecolor": "none", "pad": 0.6})
            left += v
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label(r) for r in rows][::-1], fontsize=FS)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0, d["n"])
    ax.set_xlabel("Mean cases per run", fontsize=FS)
    ax.tick_params(axis="x", labelsize=FS, length=2)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#777777", lw=0.5, hatch=h) for c, h in zip(shades, hatches)]
    # 2026-12-14 终审：原标签「Listed but absent」自相矛盾（「列出了」又「缺席」），改为「出了榜单但榜单里没有真因」
    ax.legend(handles, ["Rank 1", "Rank 2–3", "Rank 4–5", "Listed beyond rank 5", "Ranking without root cause", "No ranking"],
              loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=FS, frameon=False, handlelength=1.8, columnspacing=1.6)
    fig.subplots_adjust(left=0.245, right=0.99, top=0.99, bottom=0.27)
    fig.savefig(FIG_DIR / FIG_PLACE, metadata={"CreationDate": None})
    plt.close(fig)


def render_wrong_picks_figure(d: dict) -> None:
    """错案的第 1 名选了谁（fig-rq2-wrong-picks.pdf；2026-12-18 用户定的口径：每个方法只看错的 case，看它把谁排成了第一）。
    分两块、末行本方法：上块 = 统计方法 8 行（行序同热图，未命中多的在上）；下块 = BACKBONE_FIG_ROWS 上的 8 条 LLM 基线
    （行序同 LLM 热图；同日用户要求加画）；末行 = 本方法（BACKBONE_FIG_ROWS、主表逐格均值）。
    每条 = 该方法的 AC@1 未命中案数，按「错选成的服务」分段；有没出榜的另有「没出榜」一段（白底点纹）。
    颜色 = 服务所属的组（区块链网关沿用示意图里网关的橙色），花纹是颜色之外的第二通道，黑白打印可辨；同组的段相邻、组内按合计次数降序，
    两个网关排最前；够宽的段内写「服务 次数」，窄段只写次数，再窄不写；块名写在行名一栏，本方法那一行加蓝框、行名加粗。图内文字不小于 8 pt。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    hatch_lw = plt.rcParams["hatch.linewidth"]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.unicode_minus": False, "hatch.linewidth": 0.6})
    W_MM, FS = 137.5, 8                                                      # 与其它 RQ2 图同一口径：版心宽 390pt，图内文字 8 pt
    dr = display_rows(d)
    name = paper_method_name()
    lab_ours = name + " (ours)"
    stat = sorted([r for r in dr if r["block"] == "Statistical methods"], key=lambda r: sum(r["h1"].values()))   # 未命中多的在上
    llm = sorted([r for r in dr if r["block"] == BACKBONE_FIG_ROWS and r["method"] != main_table.OURS], key=lambda r: sum(r["h1"].values()))
    if len(stat) != 8 or len(llm) != 8:
        raise ValueError("统计方法或 LLM 基线不是 8 条，图的分块要同步")
    blocks = [("Statistical baselines", None, [(r["method"], d["pick_split"][r["method"]], r) for r in stat]),
              ("LLM baselines", BACKBONE_FIG_ROWS, [(r["method"], d["llm_split"][BACKBONE_FIG_ROWS][r["method"]], r) for r in llm])]
    rows = [row for _, _, rs in blocks for row in rs]                            # 先上块后下块，本方法接在下块之后
    ours_disp = next(r for r in dr if r["method"] == main_table.OURS and r["block"] == BACKBONE_FIG_ROWS)
    rows.append((lab_ours, d["ours_split"][BACKBONE_FIG_ROWS], ours_disp))
    pooled, x_max = Counter(), 150
    for lab, sp, r in rows:
        if sum(v for _, v in sp["wrong"]) + sp["no_output"] != d["n"] - sum(r["h1"].values()):
            raise ValueError(f"{lab} 的错选 + 没出榜与 AC@1 未命中数对不上")
        pooled.update(dict(sp["wrong"]))
    biz = ("auth-service", "enterprise-service", "warehouse-service", "logistics-service", "finance-service", "credit-service")
    mid = ("mysql", "redis", "nacos", "cluster-dns")
    style = {"blockchain-gateway": ("#E69F00", "\\\\"), "api-gateway": ("#56B4E9", "//"), "business": ("#009E73", None),
             "middleware": ("#CC79A7", None), "other": ("#B9BEC5", "xx"), "none": ("#FFFFFF", "..")}
    legend = (("blockchain-gateway", "Blockchain gateway"), ("api-gateway", "API gateway"), ("business", "Business services"),
              ("middleware", "Shared middleware"), ("other", "Other components"), ("none", "No ranking"))

    def group(s):
        if s in ("blockchain-gateway", "api-gateway"):
            return s
        return "business" if s in biz else "middleware" if s in mid else "other"

    # 段序：两个网关排最前，其后同组的段相邻、组内按合计次数降序——同色的段连在一起，一组的总长一眼可读
    order = [s for s in ("blockchain-gateway", "api-gateway") if pooled.get(s)]
    for g in ("business", "middleware", "other"):
        order += [s for s, _ in pooled.most_common() if s not in order and group(s) == g]

    def short(s):
        special = {"blockchain-gateway": "blockchain gateway", "api-gateway": "API gateway", "otel-collector": "collector",
                   "workload-runner": "workload", "cluster-dns": "DNS", "fisco-bcos": "chain", "fisco-node": "chain",
                   "redis": "Redis", "nacos": "Nacos"}
        return special.get(s, s.replace("-service", ""))

    n, n_stat, bar_mm = len(rows), len(blocks[0][2]), 5.6                       # 行高同名次去向图
    top_mm, head_mm, gap_mm, right_mm, bottom_mm, leg_mm, pad_pt = 1.2, 4.8, 2.8, 4.0, 23.2, 11.2, 3.5
    left_mm = max([_text_w(lab, FS, "bold" if lab == lab_ours else "normal") for lab, _, _ in rows]
                  + [_text_w(t, FS, "bold") for t, _, _ in blocks]) / PT_PER_MM + 2.0
    plot_mm = top_mm + head_mm + n_stat * bar_mm + gap_mm + head_mm + (n - n_stat) * bar_mm      # 坐标区的高：上块 8 行 + 间隙 + 下块与末行
    H = plot_mm + bottom_mm
    fig, ax = plt.subplots(figsize=(W_MM / 25.4, H / 25.4))
    plot_w = W_MM - left_mm - right_mm                                           # 横向 1 案 = plot_w / x_max 毫米
    ax.set_ylim(0, plot_mm / bar_mm)                                             # 纵向 1 个单位 = 1 行（bar_mm 毫米），向上为正

    def y_row(i):
        """第 i 行（0 = 最上）中心的纵坐标（单位 = 行）。"""
        mm_ = top_mm + head_mm + (i + 0.5) * bar_mm + (gap_mm + head_mm if i >= n_stat else 0)   # 距坐标区顶
        return (plot_mm - mm_) / bar_mm

    def y_head(b):
        """第 b 块块名中心的纵坐标：块名独占一行，在该块第一行的上方。"""
        mm_ = top_mm + head_mm / 2 + (head_mm + n_stat * bar_mm + gap_mm if b else 0)
        return (plot_mm - mm_) / bar_mm

    def seg_text(x0, v, y, txt, face, h):
        w = v * plot_w / x_max
        full = f"{txt} {_f(v)}"
        if _text_w(full, FS) / PT_PER_MM + 2.4 <= w:
            ax.text(x0 + v / 2, y, full, ha="center", va="center", fontsize=FS, color=INK,
                    bbox={"facecolor": face, "edgecolor": "none", "pad": 0.5} if h else None)
        elif w >= max(2.8, _text_w(_f(v), FS) / PT_PER_MM + 0.5):
            ax.text(x0 + v / 2, y, _f(v), ha="center", va="center", fontsize=FS, color=INK,
                    bbox={"facecolor": face, "edgecolor": "none", "pad": 0.4} if h else None)

    for i, (lab, sp, _) in enumerate(rows):
        y, x0, wrong = y_row(i), 0.0, dict(sp["wrong"])
        for s in order:
            v = wrong.get(s, 0)
            if not v:
                continue
            face, h = style[group(s)]
            ax.barh(y, v, left=x0, height=0.72, facecolor=face, edgecolor="white", lw=0.6, hatch=h)
            seg_text(x0, v, y, short(s), face, h)
            x0 += v
        if sp["no_output"]:
            v = sp["no_output"]
            ax.barh(y, v, left=x0, height=0.72, facecolor="white", edgecolor="#777777", lw=0.6, hatch="..")
            seg_text(x0, v, y, "no ranking", "white", "..")
            x0 += v
        if lab == lab_ours:
            ax.add_patch(Rectangle((0, y - 0.36), x0, 0.72, facecolor="none", edgecolor="#0072B2", lw=1.1))
    for b, (title, backbone, _) in enumerate(blocks):                          # 块名写在行名一栏（右端与行名对齐）；下块标明底座
        ax.annotate(title, xy=(0, y_head(b)), xycoords=("axes fraction", "data"), xytext=(-pad_pt, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=FS, fontweight="bold", annotation_clip=False)
        if backbone:
            ax.text(0, y_head(b), "on " + backbone, ha="left", va="center", fontsize=FS, color=NOTE_INK)
    ax.set_yticks([y_row(i) for i in range(n)])
    ax.set_yticklabels([lab for lab, _, _ in rows], fontsize=FS)               # 自上而下
    ax.get_yticklabels()[-1].set_fontweight("bold")                            # 末行（最下）是本方法
    ax.set_xlim(0, x_max)
    ax.set_xticks(range(0, x_max + 1, 25))
    ax.xaxis.grid(True, color="#E5E9EF", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Mean cases per run", fontsize=FS, labelpad=3)
    ax.tick_params(axis="x", labelsize=FS, length=2)
    ax.tick_params(axis="y", length=0, pad=pad_pt)
    for sp_ in ("top", "right", "left"):
        ax.spines[sp_].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor=style[k][0], edgecolor="#777777" if k == "none" else "white", lw=0.5, hatch=style[k][1])
               for k, _ in legend]
    ax.legend(handles, [t for _, t in legend], loc="upper center", bbox_to_anchor=(0.5, -leg_mm / plot_mm), ncol=3, fontsize=FS,
              frameon=False, handlelength=1.8, columnspacing=2.2, borderaxespad=0.0)   # 图例顶边固定在坐标区下方 leg_mm 毫米
    fig.subplots_adjust(left=left_mm / W_MM, right=(W_MM - right_mm) / W_MM, top=(H - top_mm) / H, bottom=bottom_mm / H)
    _check_texts(fig)
    fig.savefig(FIG_DIR / FIG_WRONG, metadata={"CreationDate": None})
    plt.close(fig)
    plt.rcParams["hatch.linewidth"] = hatch_lw                                  # rcParams 是全局的：画完恢复，免得影响后面画的图


def write(d: dict) -> None:
    OUT.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    for name, text in render(d).items():
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"[fault-family] 已写入 {(OUT / name).relative_to(ROOT)}")
    render_figures(d)
    for f in (FIG_STAT, FIG_LLM, FIG_OURS, FIG_PLACE):
        print(f"[fault-family] 已写入 {(FIG_DIR / f).relative_to(ROOT)}")
    render_wrong_picks_figure(d)
    print(f"[fault-family] 已写入 {(FIG_DIR / FIG_WRONG).relative_to(ROOT)}")


def check() -> int:
    d = build()
    bad = 0
    for name, text in render(d).items():
        p = OUT / name
        if not p.exists():
            print(f"[fault-family] 没有 {p.relative_to(ROOT)}：先跑 --write")
            bad += 1
        elif p.read_text(encoding="utf-8") != text:
            print(f"[fault-family] {name} 与按冻结材料算出的不一致：先跑 --write")
            bad += 1
        else:
            print(f"[fault-family] {name}：一致")
    print(f"[fault-family] {'全部一致' if not bad else str(bad) + ' 处不一致'}")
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
