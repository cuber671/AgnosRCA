"""论文指标冻结目录的锁（delta_rca；零 LLM / 零网络；真因只在重算时由评价侧读取，不打印）。

锁语义：
  1. 三级分类只认词表里的基座、方法；登记表每一条指向的运行都已冻结、内容指纹完好、142 案齐全。
  2. 冻结材料里只有重算必需的字段：没有事实表、提示词、扩展栏、模型原文、真因。
  3. numbers.json 里的数字与「从冻结材料重算」逐项相同；compute --check 与 collect --check 全过。
  4. 论文稿两张表里的数字都能唯一对到一次冻结运行，对不上的必须是登记表里登记过的缺口。
  5. v1 评价协议的名字归一（Pod 名 → 服务名）原样保留；运行时算法代码不得引用本目录。
  6. 主表数据记录 MAIN_RESULTS.md 与 LaTeX 主表由 main_table.py 按登记表生成、与磁盘上的文件一致；每格可追到登记项，
     百分比 = 案数 ÷ 142，多遍运行按逐次运行取均值后再换算。§6.1 Setup 里运行次数三句与统计基线出处一句同样由生成器出、正文逐句相同
     （2026-12-19 补写）；温度 0 一句对回传输层源码。
  7. 消融数据记录 ABLATION_RESULTS.md 与 LaTeX 消融表由 ablation_table.py 按登记表生成、与磁盘上的文件一致；每格可追到登记项，
     配对统计的每一对满足 Δ = 不一致对数之差，精确检验与各批结算用的 scipy 口径相同。
  8. 逐案成败文件（paper_results/cases/）与磁盘一致；矩阵每一列的命中数 = 从冻结材料重算的 AC@k；输出里不含任何真因服务名。
  9. RQ3 只比四种形态 × 四个指标：最低档的格子就是主表格子，24 对思考档的低档 = 主表同一遍运行、开思考那档 = 登记过的单遍运行；
     形态与底座的极差由这些格子算出；论文里引用的计数与派生量锁死；记录与附录表不过期，附录表一格只有一个数。
  10. 论文稿的图表按正文首次提及的顺序编号、每个标号都被引用；正文引用的 key 与 refs.bib 一一对应，条目带 year 与页码；
      数据集对比表里三个公开数据集的数字与各自论文的自述一致。
  11. 摘要 5~8 句、每句 ≤35 词、句长有长短变化（2026-12-19 句长节律批）。
依赖本机的 outputs/（不进版本库）与真因记录的检查，缺了就跳过并说明原因。
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.paper_results import ablation_table, case_matrix, collect, compute, main_table, paper_check   # noqa: E402

RUNTIME_DIRS = ("stage0_catalog", "stage1_nomination", "stage2_distill", "stage3_rerank")
RUNTIME_FILES = ("policy.py", "adapter.py")
FORBIDDEN = {"table_view", "prompt", "prompt_text", "gt_target", "gt", "branch_cells", "raw", "response", "table"}
# 「本机有没有源」的闸门：论文取数只读 outputs/paper_final_142（冻结材料）与 BARO 记录。
# 2026-12-19 改指：原来指的 outputs/eval-baseline-baro-142 已于 12-18 随旧评测目录清理，闸门不改的话锁论文数字的测试会在本机静默跳过。
HAVE_SOURCES = (ROOT / "outputs/paper_final_142").is_dir()
HAVE_GT = compute.BARO_RECORDS.exists()


def _files() -> list[Path]:
    return sorted((collect.HERE / "runs").rglob("*.json.gz"))


def _need_sources():
    if not (HAVE_SOURCES and HAVE_GT):
        pytest.skip("本机没有 outputs/ 源目录或真因记录，无法重算")


def test_classification_uses_the_declared_vocabulary():
    snaps = [collect.load_snapshot(str(p.relative_to(collect.RUNS))[: -len(".json.gz")]) for p in _files()]
    assert snaps, "runs/ 下没有冻结材料"
    for s in snaps:
        assert s["backbone"] in collect.BACKBONES and s["method"] in collect.METHODS, s["run"]
        assert collect.methods_family(s["method"]) == s["family"], s["run"]
        assert collect.rel_path(s).parts[:3] == (s["backbone"], s["method"], s["variant"]), s["run"]
        assert s["n"] == 142 and len({c["session_id"] for c in s["cases"]}) == 142, s["run"]


def test_frozen_material_carries_no_tables_prompts_or_ground_truth():
    allowed = {"session_id", "status", "ranking", "pool_services", "route", "enrichment", "usage", "llm_calls", "prompt_chars"}
    for p in _files():
        text = gzip.decompress(p.read_bytes()).decode("utf-8")
        assert "gt_target" not in text, p.name
        snap = json.loads(text)
        assert not (FORBIDDEN & set(snap)), (p.name, sorted(FORBIDDEN & set(snap)))
        for c in snap["cases"]:
            assert set(c) <= allowed, (p.name, sorted(set(c) - allowed))
            assert isinstance(c["ranking"], list) and all(isinstance(x, str) for x in c["ranking"])   # 有的方法给全量候选序；计分只看前 5


def test_v1_name_normalization_is_preserved():
    assert collect.strip_service("mysql-0") == "mysql"
    assert collect.strip_service("finance-service-65ccd7d489-tds4p") == "finance-service"
    assert collect.strip_service("api-gateway") == "api-gateway"           # 干净的服务名逐字节不变
    assert collect.strip_service("fisco-bcos") == "fisco-bcos"


def test_decoprca_is_a_known_llm_baseline():
    assert collect._parse_baseline_name("eval-baseline-decoprca-142") == ("decoprca", "minimax-m3", "default")
    assert collect.methods_family("decoprca") == "llm-baseline"


def test_pool_services_are_carried_into_snapshots(tmp_path, monkeypatch):
    """带候选池的基线（DecompRCA）：池随逐案榜单一起冻结，统一尺子才算得出池命中；没有池的记录不多出这个键。"""
    d = tmp_path / "outputs" / "eval-baseline-decoprca-142"
    d.mkdir(parents=True)
    recs = [{"session_id": "session-000001", "status": "OK", "ranking": ["svc-b", "svc-a"],
             "pool_services": ["svc-a", "svc-b", "svc-c"]},
            {"session_id": "session-000002", "status": "OK", "ranking": ["svc-a"]}]
    (d / "run_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    monkeypatch.setattr(collect, "ROOT", tmp_path)
    full, excluded = collect.scan_v1_baselines()
    assert full == [] and [e["run"] for e in excluded] == ["eval-baseline-decoprca-142"]
    assert excluded[0]["cases"] == [{"session_id": "session-000001", "status": "OK", "ranking": ["svc-b", "svc-a"],
                                     "pool_services": ["svc-a", "svc-b", "svc-c"]},
                                    {"session_id": "session-000002", "status": "OK", "ranking": ["svc-a"]}]


def test_ablation_runs_are_classified_by_their_declared_arm(tmp_path, monkeypatch):
    """delta_rca/outputs/ablation_* 也收：按运行配置里声明的消融臂归类（只认词表，认不出即报错）；
    没声明臂的运行照旧按第三层形态；不是全量 142 案的照旧不收。"""
    assert collect._delta_variant({"mode": "llm", "route_policy": "", "ablation": {"arm": "bare_table"}}) == "ablation-bare_table"
    assert collect._delta_variant({"mode": "rank_only"}) == "ablation-nofacts"
    assert collect._delta_variant({"mode": "llm", "route_policy": ""}) == "plain"
    with pytest.raises(ValueError, match="认不出消融臂"):
        collect._delta_variant({"mode": "llm", "ablation": {"arm": "nope"}})

    def run_dir(name, cfg, n, route=True, ranking=("svc-a", "svc-b")):
        d = tmp_path / "delta_rca/outputs" / name
        d.mkdir(parents=True)
        recs = [{"session_id": f"session-{i:06d}", "status": "OK", "ranking": list(ranking), "pool_services": ["svc-a", "svc-b"],
                 **({"route": "state_event"} if route else {})} for i in range(n)]
        (d / "run_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    s2 = "delta_rca/outputs/stage2_m3_x"
    run_dir("ablation_bare_x", {"mode": "llm", "model": "MiniMax-M3/none", "route_policy": "", "stage2_dir": s2,
                                "ablation": {"arm": "bare_table"}}, 142)
    run_dir("ablation_bare_x_smoke", {"mode": "llm", "model": "MiniMax-M3/none", "route_policy": "", "stage2_dir": s2,
                                      "ablation": {"arm": "bare_table"}}, 2)
    run_dir("ablation_nofacts_x", {"mode": "rank_only", "model": "rank_only", "stage2_dir": s2}, 142, route=False)
    run_dir("stage3_plain_x", {"mode": "llm", "model": "MiniMax-M3/none", "route_policy": "", "stage2_dir": s2}, 142,
            ranking=("svc-b", "svc-a"))                      # 内容不同，才不会被当成同内容的重复件合并
    monkeypatch.setattr(collect, "ROOT", tmp_path)
    full, excluded = collect.scan()                  # 与真实采集同一条路径：不是全量 142 案的在这里分到「未收录」
    got = {it["run"]: it for it in full}
    assert sorted(got) == ["ablation_bare_x", "ablation_nofacts_x", "stage3_plain_x"]
    assert got["ablation_bare_x"]["variant"] == "ablation-bare_table" and got["ablation_bare_x"]["backbone"] == "minimax-m3"
    assert "消融臂：裸表排序" in got["ablation_bare_x"]["note"]
    assert got["ablation_nofacts_x"]["variant"] == "ablation-nofacts" and got["ablation_nofacts_x"]["thinking"] == "off"
    assert got["stage3_plain_x"]["variant"] == "plain" and got["stage3_plain_x"]["note"] == ""
    assert [(e["run"], len(e["cases"])) for e in excluded] == [("ablation_bare_x_smoke", 2)]


def _pct_cells(text: str) -> list[tuple[str, str]]:
    return re.findall(r"(\d+(?:\.\d)?)（(\d+\.\d)%）", text)


def test_percentages_are_computed_from_counts_not_from_rounded_rates():
    """「案数（百分比）」里的百分比直接按案数 ÷ 该栏分母算。比率先取 4 位再乘 100 会二次取整：
    107/142 应是 75.4%，INDEX.md 曾显示 75.3%（全表 588 格里 30 格偏 0.1 个点）。
    INDEX.md 每格分母都是 142；论文格式表每行前 3 格是全量（分母 142），后面是有 / 无事件、读过 / 没读过分栏，
    分母各是那一栏的案数，单独核。"""
    _need_sources()
    bad = lambda cells, n: [(c, p) for c, p in cells if f"{100 * float(c) / n:.1f}" != p]
    index = _pct_cells((collect.HERE / "INDEX.md").read_text(encoding="utf-8"))
    lines = compute.markdown(json.loads(compute.NUMBERS.read_text(encoding="utf-8"))).splitlines()
    overall = [c for line in lines if line.startswith("| **") for c in _pct_cells(line)[:3]]
    assert index and overall
    assert not bad(index, 142), bad(index, 142)[:5]
    assert not bad(overall, 142), bad(overall, 142)[:5]
    nums = json.loads(compute.NUMBERS.read_text(encoding="utf-8"))
    slices = [(sc[k], sc["n"], f"{100 * sc[k] / sc['n']:.1f}")
              for e in nums["entries"].values() for sc in [e.get("by_route", {}).get("no_state_event"),
                                                            e.get("by_ledger", {}).get("没读过")] if sc
              for k in ("ac@1",) if sc["n"]]
    assert slices and all(pct in compute.markdown(nums) for _, _, pct in slices)       # 分栏的百分比按各自分母显示


def test_frozen_numbers_match_recomputation():
    _need_sources()
    if not compute.NUMBERS.exists():
        pytest.fail("没有 numbers.json：先跑 delta_rca/paper_results/compute.py --write")
    assert json.loads(compute.NUMBERS.read_text(encoding="utf-8")) == compute.compute_all()


def test_check_commands_pass(capsys):
    _need_sources()
    assert compute.check() == 0
    assert "全部一致" in capsys.readouterr().out
    assert collect.check() == 0
    assert "目录与源一致" in capsys.readouterr().out


def _md_rows(title: str, path: Path = main_table.RECORD) -> list:
    """数据记录里某个标题下面那张表的表体行（去掉粗体 / 斜体记号与只有标签的分块行）。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    for ln in lines[lines.index(title) + 2:]:
        if not ln.startswith("|"):
            break
        rows.append([x.strip().strip("*") for x in ln.strip("|").split("|")])
    return [r for r in rows[2:] if any(r[1:4] + r[5:8])]


def test_main_table_cells_trace_to_registry_and_frozen_numbers():
    """主表每一格 = 一个登记项（基线 / 正式）；多遍运行按逐次运行取均值，取一位小数后与 numbers.json 相同。"""
    _need_sources()
    d = main_table.build()
    roles = {e["key"]: e["role"] for e in compute.load_registry()["entries"]}
    cells = d["stat"] + [c for _, g in d["groups"] for c in g]
    assert len(d["stat"]) == 8 and [len(g) for _, g in d["groups"]] == [9] * 6 and d["n"] == 142
    assert all(roles[c.key] in ("基线", "正式") for c in cells)
    assert [c.method for c in cells if roles[c.key] == "正式"] == [main_table.OURS] * 6
    frozen = json.loads(compute.NUMBERS.read_text(encoding="utf-8"))["entries"]
    for c in cells:
        for j, k in enumerate(main_table.KEYS):
            assert c.mean[j] == sum(p[j] for p in c.per_run) / len(c.per_run)
            assert round(c.mean[j], 1) == frozen[c.key]["overall"][k]


def test_main_table_percent_is_count_over_142_using_unrounded_means():
    """记录里论文口径的每一格 = 案数核对表同一格 ÷ 142（一位小数）；多遍运行先按逐次运行取均值再换算——
    117.25 案是 82.6%，用取过一位小数的 117.2 会算成 82.5%。"""
    _need_sources()
    pct_rows = _md_rows("## 2. 主表（论文口径：百分比，%）")
    cnt_rows = _md_rows("## 3. 主表（案数核对；多遍运行给精确均值）")
    assert len(pct_rows) == len(cnt_rows) == 4 + 3 * 9            # 两栏并排：统计 4 行，每栏三个底座块
    for pr, cr in zip(pct_rows, cnt_rows):
        assert pr[0] == cr[0] and pr[4] == cr[4]
        for a, b in zip(pr[1:4] + pr[5:8], cr[1:4] + cr[5:8]):
            assert a == f"{100 * float(b) / 142:.1f}", (pr[0], a, b)
    assert main_table.pct(117.25, 142) == "82.6" and main_table.pct(117.2, 142) == "82.5"
    assert (main_table.cnt(117.25), main_table.cnt(132.0), main_table.cnt_int(106.5)) == ("117.25", "132", "107")


def test_main_table_files_are_fresh(capsys):
    """MAIN_RESULTS.md 与 LaTeX 预览 = 按登记表现在算出来的；认不出的档位直接报错。"""
    _need_sources()
    assert main_table.check() == 0
    table = main_table.TABLE_PAPER.read_text(encoding="utf-8")
    accuracy = r"\multicolumn{3}{c}{Accuracy (\%)}"
    header = next(line for line in table.splitlines() if accuracy in line)
    assert [s.strip() for s in header.removesuffix(r"\\").split("&")] == [
        "", accuracy, "", "", accuracy, ""]
    assert r"\cmidrule(lr){2-4}\cmidrule(lr){7-9}" in table
    assert table.count(r"\textbf{\sysname{}}") == 6
    assert "全部一致" in capsys.readouterr().out
    with pytest.raises(ValueError):
        main_table._tier("MiniMax-M3", "bogus")


def test_main_table_no_rank_rows_and_rerun_record_match():
    """没给出榜单的案从冻结记录逐案数出（只看榜单，不看运行状态）：mABC 没出榜 MiniMax-M3 1、GPT-5.6-Terra 1
    （都是到达调用上限）；M3.1-Flash 与 Qwen3.5-Flash 首遍没出榜的案补跑后全部出榜；别的 LLM 基线每底座至多 1 案；
    TraceRCA 空榜 84 = RQ2 正文。记录 §5.3（含补跑前后对照表）对这些数；重试细节只写入内部记录。"""
    _need_sources()
    d = main_table.build()
    by = {(name, c.method): c for name, g in d["groups"] for c in g}
    assert {b: by[(b, "mABC")].no_rank for b in [n for n, _ in d["groups"]]} == {
        "MiniMax-M3": {"STEP_CAP": 1, "other": 0}, "MiniMax-M3.1-Flash": {"STEP_CAP": 0, "other": 0},
        "DeepSeek-V4.1-Flash": {"STEP_CAP": 0, "other": 0}, "Qwen3.5-Plus": {"STEP_CAP": 0, "other": 0},
        "Qwen3.5-Flash": {"STEP_CAP": 0, "other": 0}, "GPT-5.6-Terra": {"STEP_CAP": 1, "other": 0}}
    assert by[("MiniMax-M3", "CoT prompting")].no_rank == {"STEP_CAP": 0, "other": 1}
    assert all(sum(c.no_rank.values()) <= 1 for (_, m), c in by.items())                          # 全部 LLM 基线与本方法
    assert all(c.no_rank == {"STEP_CAP": 0, "other": 0} for (_, m), c in by.items() if m == main_table.OURS)
    assert [c.method for c in d["stat"] if sum(c.no_rank.values())] == ["TraceRCA"] and d["stat"][5].no_rank == {"STEP_CAP": 0, "other": 84}
    dv = main_table._derived(d)
    assert "mabc_cap" not in dv
    assert [(r["block"], r["method"], r["STEP_CAP"], r["other"]) for r in dv["no_rank"]] == [
        ("统计方法", "TraceRCA", 0, 84), ("MiniMax-M3", "CoT prompting", 0, 1), ("MiniMax-M3", "mABC", 1, 0),
        ("GPT-5.6-Terra", "mABC", 1, 0)]
    # 补跑前后对照：首遍是手写常量（2026-12-14 用仓库外首遍备份重算核对），补跑后 = 主表那一格，且不低于首遍
    assert [(r["backbone"], r["first"], r["first_empty"], r["max_runs"], r["now"], r["now_empty"]) for r in dv["rerun"]] == [
        ("MiniMax-M3.1-Flash", [28, 49, 66], 61, 5, [54.0, 86.0, 114.0], 0),
        ("Qwen3.5-Flash", [9, 19, 27], 108, 6, [31.0, 82.0, 116.0], 0)]
    rec = main_table.RECORD.read_text(encoding="utf-8")
    for s in ("### 5.3 没给出榜单的案（榜单为空，计零分）", "| 统计方法 | TraceRCA | 1 | 0 | 84 |",
              "| MiniMax-M3 | mABC | 1 | 1 | 0 |",
              "| GPT-5.6-Terra | mABC | 1 | 1 | 0 |", main_table.RERUN_NOTE,
              "| MiniMax-M3.1-Flash | 首遍（补跑前） | 61 | 1 | 28（19.7%） | 49（34.5%） | 66（46.5%） |",
              "| MiniMax-M3.1-Flash | 补跑后（主表用的） | 0 | 5 | 54（38.0%） | 86（60.6%） | 114（80.3%） |",
              "| Qwen3.5-Flash | 首遍（补跑前） | 108 | 1 | 9（6.3%） | 19（13.4%） | 27（19.0%） |",
              "| Qwen3.5-Flash | 补跑后（主表用的） | 0 | 6 | 31（21.8%） | 82（57.7%） | 116（81.7%） |",
              "mABC 在 MiniMax-M3.1-Flash、Qwen3.5-Flash 两格登记为一遍，但其中首遍没出榜的案是补跑后并入的（§5.3）"):
        assert s in rec, s
    assert "| MiniMax-M3.1-Flash | mABC |" not in rec.split("### 5.3")[1].split("下表是补跑前后的对照")[0]
    # 论文只写最终结果（2026-12-14 用户裁定；2026-12-19 修订一处：遍数写进 Setup，由 setup_runs_tex 生成、
    # test_setup_run_sentences_are_generated_from_the_records 逐句锁）：主表表注只有单位与加粗规则这句读表说明，不写每格跑了几次；
    # 重试策略保留在内部记录。
    tex = (main_table.TABLE_PAPER.parents[1] / "main.tex").read_text(encoding="utf-8")      # delta_rca/paper/main.tex
    tab = main_table.TABLE_PAPER.read_text(encoding="utf-8")
    assert tab.count("\\caption{") == 1 and tab.split("\\caption{")[1].split("}\n")[0] == (
        "Main results on SCF-142. MRR is MRR@5; bold marks the best in each block.")
    setup = tex.split("\\label{sec:setup}")[1].split("\\subsection{RQ1")[0]
    assert "逐案查阅 72 案，其余 70 案" in rec
    assert "DecompRCA 取 6 种信号" in rec
    paper = " ".join(_paper_source().split())
    for phrase in ("61 and 108 cases", "During development we inspected", "retried", "a second attempt",
                   "eight signal types", "the same telemetry as", "a 40-minute baseline"):
        assert phrase not in paper
    for s in ("was run four times", "mean of two runs", "registered before launch", "completed all 142 cases",
              "one run per backbone"):
        assert s not in setup, s
    # 禁止歧义的逐遍表述，重试策略与聚合规则另行检查。
    for s in ("rerun", "call cap", "run again", "first run of each method", "mean of two runs",
              "one run each", "one run at each level", "one run per cell", "single runs", "averaged over four runs",
              "was run four times", "run-to-run variation"):
        assert s not in tex, s
    assert "deleting each seed path" not in tex and "uses it to stratify the results" not in tex


def test_setup_run_sentences_are_generated_from_the_records():
    """§6.1 Setup 里关于运行次数与基线出处的句子由 main_table.setup_runs_tex / setup_provenance_tex 按登记表生成，正文逐句相同
    （2026-12-19 评审预演后用户同意补写，修订 2026-12-14「Setup 不写遍数」；评审把主表读成「单次实验、没有重复」）：
    ①主结果对本方法：MiniMax-M3 / DeepSeek-V4.1-Flash / Qwen3.5-Plus 四遍取均值、其余三个底座单遍（句子不点名表 7，
    表 7 的首次提及留在 RQ1）；
    ②四遍间 AC@1 最多差 6 案（MiniMax-M3 逐遍 120 / 116 / 119 / 114），小于对最强基线的最小差值 30 案；
    ③LLM 基线每格单遍，多遍取均值的格只有 GPT-5.6-Terra 的 DecompRCA（两遍）；④八个统计基线都是已发表方法、跑原作者的代码。
    温度一句对回传输层源码：三个阶段都走 baselines/zeroshot 的 call_llm，请求体一律 temperature 0.0。
    mABC 补跑只在 MAIN_RESULTS.md §5.3 记录。"""
    _need_sources()
    d = main_table.build()
    assert main_table.setup_runs_tex(d) == [
        r"The main results of \sysname{} are the mean of four runs on MiniMax-M3, DeepSeek-V4.1-Flash, "
        r"and Qwen3.5-Plus and a single run on the other three backbones.",
        r"Across the four runs, top-1 hits for \sysname{} vary by at most 6 cases, below the smallest gap of 30 cases to the "
        r"strongest baseline.",
        r"We average two results for DecompRCA on GPT-5.6-Terra."]
    assert main_table.setup_provenance_tex(d) == (
        "We use the authors' implementations or packages for all eight statistical baselines.")
    setup = " ".join(_paper_source().split()).replace("~", " ").split("\\label{sec:setup}")[1].split("\\subsection{RQ1")[0]
    for s in (main_table.setup_runs_tex(d) + [main_table.setup_provenance_tex(d),
                                              r"\sysname{} sets temperature to 0 in all model calls"]):
        assert " ".join(s.split()).replace("~", " ") in setup, s
    assert [g[8].n_runs for _, g in d["groups"]] == [4, 1, 4, 4, 1, 1]
    assert [max(p[0] for p in g[8].per_run) - min(p[0] for p in g[8].per_run) for _, g in d["groups"]] == [6, 0, 2, 4, 0, 0]
    transport = (ROOT / "baselines/zeroshot/run_zeroshot.py").read_text(encoding="utf-8")
    assert set(re.findall(r'"temperature":\s*([0-9.]+)', transport)) == {"0.0"}
    for stage in ("stage0_catalog/run_stage0.py", "stage1_nomination/run_stage1.py", "stage3_rerank/run_stage3.py"):
        assert "run_zeroshot.call_llm(" in (ROOT / "delta_rca" / stage).read_text(encoding="utf-8"), stage


def test_ablation_exact_paired_test_matches_the_settlement_caliber():
    """双侧精确二项检验与此前各批结算用的 scipy.stats.binomtest 同口径——下面的期望值是当时 scipy 报的数
    （2026-12-13 另与 scipy 对拍 4900 组全一致）；并且对 b、c 对称。"""
    p = ablation_table.mcnemar_exact_p
    assert p(0, 0) == 1.0
    assert round(p(6, 15), 3) == 0.078 and round(p(2, 5), 3) == 0.453            # Qwen3.5-Flash 裸表 / 重读
    assert round(p(9, 28), 3) == 0.003 and round(p(3, 9), 3) == 0.146            # M3.1-Flash 原始序列直喂 / 重读
    assert round(p(11, 2), 3) == 0.022 and round(p(0, 6), 3) == 0.031            # Qwen3.5-Plus 第二遍重读 / GPT 第二遍重读
    assert all(p(b, c) == p(c, b) for b in range(15) for c in range(15))


def test_ablation_cells_and_pairs_trace_to_registry_and_frozen_numbers():
    """每个底座块 = 正式项 + 四个消融项；每对的 Δ = 不一致对数之差；均值取一位小数后与 numbers.json 相同。"""
    _need_sources()
    d, st = ablation_table.build(), None
    st = ablation_table.stats(d)
    assert [len(b["arms"]) for b in d["blocks"]] == [4] * 6 and d["n"] == 142
    roles = {e["key"]: e["role"] for e in compute.load_registry()["entries"]}
    frozen = json.loads(compute.NUMBERS.read_text(encoding="utf-8"))["entries"]
    for b in d["blocks"]:
        assert roles[b["full"].key] == "正式"
        for c in b["arms"]:
            assert roles[c.key] == "消融"
            r = st[(b["backbone"], c.label)]
            assert len(r["pairs"]) == r["n"] == c.n_runs * b["full"].n_runs
            assert r["delta_mean"] == pytest.approx(c.mean[0] - b["full"].mean[0])
            assert r["n_sig"] == sum(p["p"] < ablation_table.ALPHA for p in r["pairs"])
            assert all(p["delta"] == p["b"] - p["c"] for p in r["pairs"])
        for c in [b["full"]] + b["arms"]:
            assert all(round(m, 1) == frozen[c.key]["overall"][k] for m, k in zip(c.mean, ablation_table.KEYS))
    # 2026-12-13 更正过的两处（CATALOG 与登记表曾写成「全显著」「均不显著」）：变了要回头改那两处文字
    assert (st[("MiniMax-M3", "bare_table")]["n_sig"], st[("MiniMax-M3", "bare_table")]["n"]) == (7, 8)
    assert (st[("Qwen3.5-Plus", "reread")]["n_sig"], st[("Qwen3.5-Plus", "reread")]["n"]) == (1, 12)


def test_ablation_record_percent_is_count_over_142():
    """记录里消融表的百分比格 = 案数核对表同一格 ÷ 142（一位小数）。"""
    _need_sources()
    pct_rows = _md_rows("## 2. 消融表（论文口径：百分比，%）", ablation_table.RECORD)
    cnt_rows = _md_rows("## 3. 消融表（案数核对；多遍运行给精确均值）", ablation_table.RECORD)
    assert len(pct_rows) == len(cnt_rows) == 3 * 5                              # 两栏并排：每栏三个底座块 × 5 行
    for pr, cr in zip(pct_rows, cnt_rows):
        assert pr[0] == cr[0] and pr[4] == cr[4]
        for a, b in zip(pr[1:4] + pr[5:8], cr[1:4] + cr[5:8]):
            assert a == f"{100 * float(b) / 142:.1f}", (pr[0], a, b)


def test_ablation_files_are_fresh(capsys):
    """ABLATION_RESULTS.md 与 LaTeX 消融表 = 按登记表现在算出来的。"""
    _need_sources()
    assert ablation_table.check() == 0
    assert "全部一致" in capsys.readouterr().out


def test_case_matrix_columns_sum_to_recomputed_counts():
    """磁盘上的三张矩阵：142 行、只有 0 / 1；每一列（一次运行）的命中数 = 从冻结材料重算的 AC@k。"""
    _need_sources()
    d = case_matrix.build()
    gt = compute.load_gt()
    seen = main_table.inspected_as_of(compute.load_registry()["ledger_as_of"])
    assert len(d["cols"]) == 107 and len(d["sids"]) == d["n"] == 142                # 主表 72 次 + 消融 35 次
    for j, (k, name) in enumerate(zip(case_matrix.KS, case_matrix.MATRIX)):
        rows = list(csv.reader((case_matrix.OUT / name).read_text(encoding="utf-8").splitlines()))
        assert [r[0] for r in rows[1:]] == d["sids"] and rows[0][1:] == [c.name for c in d["cols"]]
        assert {v for r in rows[1:] for v in r[1:]} <= {"0", "1"}
        for i, c in enumerate(d["cols"], 1):
            want = compute.run_metrics(c.ref, gt, seen)["overall"][case_matrix.KEYS[j]]
            assert sum(int(r[i]) for r in rows[1:]) == want, (c.name, k)


def test_case_matrix_outputs_carry_no_ground_truth():
    """逐案成败文件只写案号与 0 / 1：任何真因服务名都不得出现在 cases/ 下的任何文件里。"""
    _need_sources()
    names = {collect.strip_service(v) for v in compute.load_gt().values()}
    assert names
    for name in case_matrix.FILES:
        text = (case_matrix.OUT / name).read_text(encoding="utf-8")
        leaked = sorted(n for n in names if n in text)
        assert not leaked, (name, leaked)
        assert "gt_target" not in text and "ranking" not in text
        # 索引里没进两张表的运行，逐案命中数 = 索引里对账过的 AC@1/3/5；连同两张表覆盖索引里的每一次全量运行
    d = case_matrix.build()
    index = json.loads((collect.HERE / "index.json").read_text(encoding="utf-8"))
    wanted = [r for r in index["runs"] if r["method"] != "active-rca"]          # Active-RCA（v1）不进逐案文件
    assert {c.ref for c in d["cols"]} | set(d["other_hits"]) == {r["ref"] for r in wanted}
    for r in d["others"]:
        h = d["other_hits"][r["ref"]]
        assert [sum(v[j] for v in h.values()) for j in range(3)] == [r["ac@1"], r["ac@3"], r["ac@5"]]
    assert len(d["cols"]) + len(d["others"]) == len(wanted) == 256               # 索引 275 次 − Active-RCA（v1）19 次


def test_case_matrix_files_are_fresh(capsys):
    _need_sources()
    assert case_matrix.check() == 0
    assert "全部一致" in capsys.readouterr().out


def test_every_baseline_run_reconciles_with_its_own_official_summary():
    _need_sources()
    full, _excluded = collect.scan()
    bad = [r["ref"] for r in collect.build_rows(full) if r["reconcile"] not in ("与官方一致", "无官方汇总")]
    assert not bad, bad


def test_paper_numbers_trace_to_frozen_runs_except_registered_gaps():
    _need_sources()
    _text, unresolved = paper_check.report(paper_check.check_paper())
    assert unresolved == []


def test_runtime_code_never_references_paper_results():
    offenders = []
    for d in RUNTIME_DIRS:
        for py in (ROOT / "delta_rca" / d).glob("*.py"):
            if "paper_results" in py.read_text(encoding="utf-8"):
                offenders.append(str(py.relative_to(ROOT)))
    for name in RUNTIME_FILES:
        if "paper_results" in (ROOT / "delta_rca" / name).read_text(encoding="utf-8"):
            offenders.append(f"delta_rca/{name}")
    assert not offenders, f"正式主线路径不得引用论文指标目录：{offenders}"


def test_case_matrix_mean_is_the_run_average_and_its_column_sums_match_the_main_table():
    """逐案平均矩阵：一个方法一列，值 = 各遍命中的平均；每列求和 = 主表该格的未取整均值 AC。"""
    d = case_matrix.build()
    ms, mh = case_matrix.methods(d), case_matrix.mean_hits(d, case_matrix.methods(d))
    for m in ms:                                            # 每列的值 = 该格各遍逐案命中的平均
        refs = [c.ref for c in d["cols"] if (c.part, c.block, c.method) == (m.part, m.block, m.key)]
        assert len(refs) == m.n_runs
        for s in d["sids"]:
            assert mh[m.ref][s] == tuple(sum(d["hits"][r][s][j] for r in refs) / len(refs) for j in range(3))
            assert all(0 <= v <= 1 for v in mh[m.ref][s])
    col = {m.block + "/" + m.name: i for i, m in enumerate(ms)}
    main = main_table.build()
    rows = list(csv.reader((case_matrix.OUT / "AC1_matrix_mean.csv").open(encoding="utf-8")))
    for name, g in main["groups"]:                         # 主表每一格的列和 = 该格的未取整均值 AC@1
        for cell in g:
            i = col[name + "/" + (case_matrix._base(type("C", (), {"kind": "baseline", "part": "main", "method": cell.method})())
                                  + (f"×{cell.n_runs}" if cell.n_runs > 1 else ""))]
            assert sum(float(r[i + 1]) for r in rows[1:]) == pytest.approx(cell.mean[0])   # 第 0 列是案号


def test_fault_family_hits_and_placement_reconcile_with_recomputed_counts():
    """按故障族的逐案数据：每一遍运行各族的 AC@1 / AC@5 命中数之和 = 从冻结材料重算的 AC；名次去向六段合计 142；
    图中所有方法均使用主表逐格均值。"""
    _need_sources()
    fault_family = pytest.importorskip("delta_rca.paper_results.fault_family")
    d = fault_family.build()
    gt = compute.load_gt()
    seen = main_table.inspected_as_of(fault_family.LEDGER_AS_OF)
    assert [f[2] for f in d["families"]] == [60, 48, 24, 6, 4] and sum(f[2] for f in d["families"]) == d["n"] == 142
    assert len(d["rows"]) == 62                                                 # 统计 8 + 六底座 × 9
    reg = {e["key"]: e for e in compute.load_registry()["entries"]}
    for r in d["rows"]:
        for i, ref in enumerate(reg[r["key"]]["runs"]):
            want = compute.run_metrics(ref, gt, seen)["overall"]
            assert sum(r["h1_runs"][i]) == want["ac@1"], (r["key"], i)
            assert sum(r["h5_runs"][i]) == want["ac@5"], (r["key"], i)
            assert sum(r["seg_runs"][i]) == 142, (r["key"], i)
            assert r["seg_runs"][i][0] == want["ac@1"] and sum(r["seg_runs"][i][:2]) == want["ac@3"], (r["key"], i)
    for m, pairs in d["top1"].items():
        assert sum(v for _, v in pairs) == 142 - d["rows"][[r["method"] for r in d["rows"]].index(m)]["seg"]["no output"]
    for r in fault_family.display_rows(d):
        assert list(r["h1"].values()) == pytest.approx([sum(v)/r["n_runs"] for v in zip(*r["h1_runs"])])
        assert list(r["h5"].values()) == pytest.approx([sum(v)/r["n_runs"] for v in zip(*r["h5_runs"])])
        assert list(r["seg"].values()) == pytest.approx([sum(v)/r["n_runs"] for v in zip(*r["seg_runs"])])
    assert len({r["block"] for r in fault_family.display_rows(d)}) == 7                   # 统计 + 六个底座


def test_fault_family_files_are_fresh(capsys):
    _need_sources()
    fault_family = pytest.importorskip("delta_rca.paper_results.fault_family")
    assert fault_family.check() == 0
    assert "全部一致" in capsys.readouterr().out


def test_rq2_gateway_sentences_match_first_picks_and_root_causes():
    """RQ2 里「两个网关很少是真因、却总被排第一」那几句与按故障族的逐案数据一致（2026-12-18 按用户要求补区块链架构层面的解读）。
    2026-12-19 按用户要求「图和文字同步调」：错案图只画错案，正文这几句改成同一口径，只数错选的第 1 名（记录 ⑪），全量口径的数仍在记录 ④：
    真因落在 api-gateway / blockchain-gateway 上的案数（记录 ⑨）；EasyRCA、CausalRCA 全选 api-gateway，错选 136 次，AC@1 命中数 = 它的真因案数；
    MicroRank 错选落在两个网关上的次数与错选总数；Nezha 错选 blockchain-gateway 的次数；BARO、PyRCA 是「每案都出榜」的方法里最不集中的
    （错选落在几个服务上、单个服务最多几次）；本方法六底座 blockchain-gateway 排第一的全量次数（记录 ⑩）与其中错选的次数范围。"""
    _need_sources()
    fault_family = pytest.importorskip("delta_rca.paper_results.fault_family")
    d = fault_family.build()
    rc = dict(d["root_cause"])
    assert sum(rc.values()) == 142 and len(rc) == 14
    assert (rc["api-gateway"], rc["blockchain-gateway"]) == (6, 12)
    rows = {r["method"]: r for r in d["rows"] if r["block"] == "Statistical methods"}
    ps = d["pick_split"]
    for m in ("EasyRCA", "CausalRCA"):
        assert d["top1"][m] == [("api-gateway", 142)]
        assert sum(rows[m]["h1_runs"][0]) == rc["api-gateway"]                    # 全选 api-gateway → 只对它真因的那 6 案
        assert ps[m]["wrong"] == [("api-gateway", 136)]                           # 正文「wrongly rank api-gateway first on 136 cases」
    mr, nz = dict(ps["MicroRank"]["wrong"]), dict(ps["Nezha"]["wrong"])
    assert (mr["blockchain-gateway"], mr["api-gateway"], sum(mr.values())) == (84, 44, 130)
    assert mr["blockchain-gateway"] + mr["api-gateway"] == 128                    # 正文「128 of its 130 incorrect first choices on the two gateways」
    assert nz["blockchain-gateway"] == 68                                       # 正文「Nezha wrongly picks blockchain-gateway in 68 cases」
    top = {m: dict(d["top1"][m]) for m in ("MicroRank", "Nezha")}
    assert (top["MicroRank"]["blockchain-gateway"], top["Nezha"]["blockchain-gateway"]) == (90, 71)   # 全量口径仍在记录 ④
    always = [m for m in ps if m != "TraceRCA"]                                  # 每案都出榜的七个统计方法
    share = {m: max(v for _, v in ps[m]["wrong"]) / sum(v for _, v in ps[m]["wrong"]) for m in always}
    assert sorted(always, key=lambda m: share[m])[:2] == ["BARO", "PyRCA"]        # 正文「BARO and PyRCA concentrate least」
    for m, n_dist, mx in (("BARO", 11, 19), ("PyRCA", 13, 16)):
        assert (len(ps[m]["wrong"]), max(v for _, v in ps[m]["wrong"])) == (n_dist, mx)
    assert len(d["ours_top1"]) == 6
    gateway = [dict(p).get("blockchain-gateway", 0) for p in d["ours_top1"].values()]
    gw_wrong = [dict(sp["wrong"]).get("blockchain-gateway", 0) for sp in d["ours_split"].values()]
    assert (min(gateway), max(gateway), min(gw_wrong), max(gw_wrong)) == (20, 25.75, 8, 13.75)
    flat = " ".join((main_table.TABLE_PAPER.parents[1] / "main.tex").read_text(encoding="utf-8").split())
    rq2 = flat.split(r"\label{sec:rq2}")[1].split(r"\subsection{RQ3")[0]
    for s in ("the API gateway is in six cases and the blockchain gateway in 12",
              r"MicroRank wrongly ranks \texttt{blockchain-gateway} first in 84 cases",
              r"ranks \texttt{blockchain-gateway} first in 20 to 25.75 cases per run, with 8 to 13.75 incorrect choices",
              "limiting CausalRCA and EasyRCA to six top-1 hits each",
              "MicroRank places 128 of its 130 incorrect first choices on the two gateways",
              r"Nezha wrongly picks \texttt{blockchain-gateway} in 68 cases",
              r"EasyRCA and CausalRCA wrongly rank \texttt{api-gateway} first on 136 cases",
              "BARO and PyRCA concentrate least among the methods that rank on every case: their incorrect first choices fall on 11 and 13 "
              "services, with at most 19 and 16 on any single service",
              "These counts cannot distinguish the effects of topology, traffic volume, and ranking ties"):
        assert s in rq2, s
    assert "avoids fixed-service bias" not in rq2


def test_rq2_tracerca_gate_sentences_match_the_record():
    """RQ2 里 TraceRCA 那三句（2026-12-18 按代码实际机制改写，并补一句对它公平的话）与记录 ⑪ 一致：
    没出榜 84 案（其中资源–运行时 41 案）、59.2% = 84 / 142；出了榜的 58 案里排对 22 案、排错 36 案；RQ2 里不再出现不准确的 Fisher 说法。"""
    _need_sources()
    fault_family = pytest.importorskip("delta_rca.paper_results.fault_family")
    sp = fault_family.build()["pick_split"]["TraceRCA"]
    assert sp["no_output"] == 84 and sp["no_output_family"]["Resource--runtime"] == 41
    assert (sp["right"], sum(v for _, v in sp["wrong"])) == (22, 36)
    assert sp["right"] + sum(v for _, v in sp["wrong"]) + sp["no_output"] == 142
    assert main_table.pct(sp["no_output"], 142) == "59.2"
    tex = (main_table.TABLE_PAPER.parents[1] / "main.tex").read_text(encoding="utf-8")
    flat = " ".join(l for l in tex.splitlines() if not l.lstrip().startswith("%"))        # 只看会印出来的文字，% 注释不算
    rq2 = flat.split(r"\label{sec:rq2}")[1].split(r"\subsection{RQ3")[0]
    for s in ("TraceRCA keeps a call attribute only when its deviation from a normal window exceeds a fixed threshold, "
              "set to the tool's default, and returns an empty ranking when none does.",
              "This happens on 84 cases (59.2\\%), including 41 resource--runtime cases, and counts as a miss.",
              "On the 58 cases where it returns a ranking, it places the root cause first on 22."):
        assert s in rq2, s
    assert "Fisher" not in rq2


def test_rq2_wrong_picks_figure_is_wired_in():
    """错案的第 1 名分布图（2026-12-18 用户定的口径：每个方法只看错的 case，看它把谁排成了第一）：
    图文件在、正文只嵌一次并在 RQ2 里被引用两处（统计基线一处、LLM 基线一处）；它替下了原来的表 rq2-rank1，正文里不再有那个表的标号；
    每条的长度 = 该方法的 AC@1 未命中数（错选 + 没出榜），统计方法与记录 ⑪ 同源；2026-12-19 加画的下块 = 展示底座上的 8 条 LLM 基线（记录 ⑫）。"""
    _need_sources()
    fault_family = pytest.importorskip("delta_rca.paper_results.fault_family")
    assert (fault_family.FIG_DIR / fault_family.FIG_WRONG).is_file()
    d = fault_family.build()
    ps = d["pick_split"]
    misses = {m: sum(v for _, v in ps[m]["wrong"]) + ps[m]["no_output"] for m in ps}
    assert (misses["TraceRCA"], misses["CausalRCA"], misses["EasyRCA"], misses["MicroRank"], misses["Nezha"]) == (120, 136, 136, 130, 127)
    assert sum(misses.values()) == sum(142 - sum(r["h1"].values()) for r in fault_family.display_rows(d)
                                       if r["block"] == "Statistical methods")
    assert len(d["llm_split"][fault_family.BACKBONE_FIG_ROWS]) == 8                        # 下块：展示底座上的 8 条 LLM 基线
    tex = (main_table.TABLE_PAPER.parents[1] / "main.tex").read_text(encoding="utf-8")
    assert tex.count(r"\includegraphics[width=\textwidth]{figures/" + fault_family.FIG_WRONG + "}") == 1
    assert tex.count(r"Fig.~\ref{fig:rq2-wrong}") == 2 and r"\label{fig:rq2-wrong}" in tex
    assert "tab:rq2-rank1" not in tex and "rq2-rank1-picks" not in tex


def test_rq2_llm_gateway_sentences_match_the_record():
    """RQ2 里「LLM 基线错的时候也最常错点区块链网关」那几句与记录 ⑫ 一致（2026-12-19 按用户要求把 LLM 基线加进错案图后补）：
    每条 LLM 基线的拆分合计 142、选对数 = 逐格平均 AC@1 命中数；展示底座上 8 条里以 blockchain-gateway 为错选最多服务的条数、
    各条错选它的次数范围、本方法的次数；六底座合计的错选总数、它占的百分比、它错选最多的条数。
    同日用户裁定如实写占比（进 RQ2 与局限性）：blockchain-gateway 在错选的第 1 名里的占比，展示底座上本方法最高、其余五个底座在基线范围内。"""
    _need_sources()
    fault_family = pytest.importorskip("delta_rca.paper_results.fault_family")
    d = fault_family.build()
    ls, p = d["llm_split"], d["llm_pool"]
    assert len(ls) == 6 and p["n"] == 48
    for b, ms in ls.items():
        assert len(ms) == 8
        for m, sp in ms.items():
            assert sp["right"] + sum(v for _, v in sp["wrong"]) + sp["no_output"] == 142
            disp = next(r for r in fault_family.display_rows(d) if r["block"] == b and r["method"] == m)
            assert sp["right"] == sum(disp["h1"].values())
    top = ls[fault_family.BACKBONE_FIG_ROWS]
    assert sum(1 for sp in top.values() if sp["wrong"][0][0] == "blockchain-gateway") == 6
    gw = [dict(sp["wrong"]).get("blockchain-gateway", 0) for sp in top.values()]
    assert (min(gw), max(gw)) == (12, 54)
    assert dict(d["ours_split"][fault_family.BACKBONE_FIG_ROWS]["wrong"])["blockchain-gateway"] == 13.25
    total = sum(v for ms in ls.values() for sp in ms.values() for _, v in sp["wrong"])
    assert (total, p["wrong"], p["blockchain-gateway"], p["api-gateway"]) == (4320.5, 4320.5, 1225, 527)
    assert (p["gw_top"], p["gw_pct"], p["most_picked"]) == (33, "28.4", "blockchain-gateway") and main_table.pct(1225, 4320.5) == p["gw_pct"]
    # 占比（2026-12-19 用户裁定如实写，进 RQ2 与局限性）：blockchain-gateway 在错选的第 1 名里的占比 = 错选它的次数 ÷ 错选总数。
    # 展示底座上本方法（13.25 / 24.75）高于全部 8 条基线；其余五个底座都在基线的最小~最大之间；真因落在它身上的案数 12 / 142 = 8.5%
    gs, b0 = d["gw_share"], fault_family.BACKBONE_FIG_ROWS
    on, od = gs[b0]["ours"]
    llm0 = {m: n / t for m, (n, t) in gs[b0]["llm"].items()}
    assert (on, od) == (13.25, 24.75) and on / od > max(llm0.values())
    assert (min(llm0, key=llm0.get), max(llm0, key=llm0.get)) == ("DecompRCA", "MicroRCA-Agent")
    assert [main_table.pct(n, t) for n, t in (gs[b0]["llm"]["DecompRCA"], gs[b0]["llm"]["MicroRCA-Agent"])] == ["16.2", "48.6"]
    rest = [gs[b]["ours"] for b in gs if b != b0]
    assert len(rest) == 5
    lo, hi = min(rest, key=lambda x: x[0] / x[1]), max(rest, key=lambda x: x[0] / x[1])
    assert (main_table.pct(*lo), main_table.pct(*hi)) == ("25.0", "46.4")              # 正文「25.0% to 46.4%」
    for b in gs:
        if b != b0:
            s = [n / t for n, t in gs[b]["llm"].values()]
            n, t = gs[b]["ours"]
            assert min(s) < n / t < max(s), b
    assert main_table.pct(on, od) == "53.5" and main_table.pct(dict(d["root_cause"])["blockchain-gateway"], 142) == "8.5"
    tex = (main_table.TABLE_PAPER.parents[1] / "main.tex").read_text(encoding="utf-8")
    flat = " ".join(l for l in tex.splitlines() if not l.lstrip().startswith("%"))        # 只看会印出来的文字，% 注释不算
    rq2 = flat.split(r"\label{sec:rq2}")[1].split(r"\subsection{RQ3")[0]
    for s in ("The blockchain gateway is the most frequent incorrect first choice across the LLM baselines",
              "it accounts for 12 to 54 incorrect first choices per baseline (the top error for six of the eight baselines)",
              r"compared with 13.25 of 24.75 incorrect first choices per run (53.5\%) for \sysname{}.",
              r"accounts for 28.4\% of incorrect first choices across the LLM baselines",
              "the most frequent incorrect first choice in 33 of 48 combinations",
              r"The corresponding shares for the LLM baselines range from 16.2\% to 48.6\%",
              "On the other five backbones, the share of \\sysname{} is 25.0\\% to 46.4\\% and stays within the range of the baselines"):
        assert s in rq2, s
    # 分开报告错误首选数及其占比，避免由占比推断网关位置的因果效应。
    for s in (r"The blockchain gateway is the root cause in 12 of the 142 cases (8.5\%).",
              r"It accounts for 25.0\% to 53.5\% of the incorrect first choices of \sysname{} across the six backbones",
              "On MiniMax-M3, that share is the highest among the LLM-based methods",
              "The concentration of errors alone cannot establish a causal effect of gateway position",
              "The blockchain gateway remains a frequent incorrect first choice"):
        assert s in flat, s


def test_ablation_loss_decomposition_closes_and_files_are_fresh(capsys):
    """消融的损失分解：只有「去掉一环」的三行进图（重读不进）；每格 损失 = 掉出前三 + 进了前三没点准，且损失 = 完整 AC@1 − 本行 AC@1；
    记录与论文消融表不过期。"""
    _need_sources()
    ablation_figs = pytest.importorskip("delta_rca.paper_results.ablation_figs")
    d, st, rows = ablation_figs.build_all()
    backs = [b["backbone"] for b in d["blocks"]]
    assert len(rows) == 3 * len(backs) == 18 and {r["arm"] for r in rows} == set(ablation_figs.REMOVALS)
    assert ablation_figs.REREAD not in {r["arm"] for r in rows}
    for b in d["blocks"]:
        for a in b["arms"]:
            if a.label not in ablation_figs.REMOVALS:
                continue
            r = next(q for q in rows if q["backbone"] == b["backbone"] and q["arm"] == a.label)
            assert r["loss"] == b["full"].mean[0] - a.mean[0]
            assert r["out3"] == b["full"].mean[1] - a.mean[1]
            assert abs(r["out3"] + r["not_first"] - r["loss"]) < 1e-9
            assert r["out3"] >= 0
            s = st[(b["backbone"], a.label)]
            assert (r["lo"], r["hi"], r["n_sig"], r["n_pairs"]) == (-s["delta_hi"], -s["delta_lo"], s["n_sig"], s["n"])
    n_pairs = {k: sum(st[(b["backbone"], k)]["n"] for b in d["blocks"]) for k in ("nofacts", "raw_feed", "bare_table", "reread")}
    assert n_pairs == {"nofacts": 15, "raw_feed": 15, "bare_table": 27, "reread": 41}
    assert ablation_figs.check() == 0
    assert "全部一致" in capsys.readouterr().out


def test_ablation_second_read_is_paired_with_the_run_it_starts_from(capsys):
    """重读的配对（2026-12-14 用户裁定）：每一遍重读只跟它出发的那一遍完整方法配对；其余完整方法各遍相对它的差 = 基线波动；
    记录不过期。与完整方法每一遍两两全配的旧口径（41 对）仍由 ablation_table.paired 给出，存档在记录 ④。"""
    _need_sources()
    ablation_figs = pytest.importorskip("delta_rca.paper_results.ablation_figs")
    d, st, _rows = ablation_figs.build_all()
    mr = ablation_figs.matched(d)
    assert [m["start"] for m in mr.values()] == [119, 114, 113, 107, 110, 111]                     # 各底座重读出发自哪一遍（AC@1 案数）
    assert [m["others"] for m in mr.values()] == [[1, -3, -5], [], [-1, 0, 1], [1, -3, 0], [], []]
    assert [[p["delta"] for p in m["pairs"]] for m in mr.values()] == [[2, -1, -4], [-6], [-1, 0, 0], [3, 6, 4], [-3], [2, -6, 0]]
    assert [m["n_sig"] for m in mr.values()] == [0, 0, 0, 0, 0, 1]
    assert [round(m["delta_mean"], 2) for m in mr.values()] == [-1.0, -6.0, -0.33, 4.33, -3.0, -1.33]
    assert {k: sum(m[k] for m in mr.values()) for k in ("n", "neg", "pos", "tie", "n_sig")} == {
        "n": 14, "neg": 6, "pos": 5, "tie": 3, "n_sig": 1}
    for b in d["blocks"]:
        f, m = b["full"], mr[b["backbone"]]
        a = next(x for x in b["arms"] if x.label == ablation_figs.REREAD)
        assert {r.seed for r in a.runs} == {m["start_run"]} and len(f.runs) == len(m["others"]) + 1
        assert all(p["base_run"] == m["start_run"] and p["delta"] == p["b"] - p["c"] for p in m["pairs"])
        assert [r.ac[0] - m["start"] for r in f.runs if r.name != m["start_run"]] == m["others"]
    assert sum(st[(b["backbone"], ablation_figs.REREAD)]["n"] for b in d["blocks"]) == 41
    rec = (ablation_figs.OUT / ablation_figs.RECORD).read_text(encoding="utf-8")
    assert "## ② 重读的配对（差值 = 重读那一遍 − 它出发的完整方法那一遍，案数）" in rec
    assert "## ④ 重读与完整方法每一遍两两全配" in rec and rec.count("`ablation_reread_") == 14 + 41
    assert ablation_figs.check() == 0
    assert "全部一致" in capsys.readouterr().out


def test_rq3_four_forms_four_metrics_and_files_are_fresh(capsys):
    """RQ3 只比四种形态、四个指标：最低档的格子 = 主表格子；24 对思考档的低档 = 主表同一遍运行、开思考那档 = 登记过的单遍运行且与索引一致，
    差值 = 开思考 − 最低档；形态与底座的极差由这些格子算出，比较范围里没有其余四条基线；论文里引用的计数与派生量锁死；
    记录与附录表不过期，附录表一格一个数。"""
    _need_sources()
    rq3 = pytest.importorskip("delta_rca.paper_results.rq3")
    d, m = rq3.build(), main_table.build()
    M = rq3.METRICS
    assert [f for f, _ in rq3.THINK_FORMS] == d["forms"] == ["Zero-shot", "Few-shot", "CoT prompting", "ReAct"]
    assert M == ("ac@1", "ac@3", "ac@5", "mrr@5") and d["backs"] == [g[0] for g in m["groups"]]
    cells = {(name, c.method): c for name, g in m["groups"] for c in g}
    for b in d["backs"]:
        for f in d["forms"]:
            x, c = d["low"][(b, f)], cells[(b, f)]
            assert (x["ac@1"], x["ac@3"], x["ac@5"], x["mrr@5"], x["key"]) == (*c.mean, c.mrr, c.key)
    for r in d["by_backbone"]:                                                # 固定底座：比四种形态
        for k in M:
            v = [d["low"][(r["backbone"], f)][k] for f in d["forms"]]
            assert r["vals"][k] == v and r["span"][k]["spread"] == max(v) - min(v)
    for r in d["by_form"]:                                                    # 固定形态：比六个底座
        for k in M:
            v = [d["low"][(b, r["form"])][k] for b in d["backs"]]
            assert r["vals"][k] == v and r["span"][k]["spread"] == max(v) - min(v)
    reg = {e["key"]: e for e in compute.load_registry()["entries"]}
    nums = json.loads(compute.NUMBERS.read_text(encoding="utf-8"))["entries"]
    index = {r["ref"]: r for r in json.loads((collect.HERE / "index.json").read_text(encoding="utf-8"))["runs"]}
    assert len(d["pairs"]) == len(d["forms"]) * len(d["backs"]) == 24
    for p in d["pairs"]:
        c = cells[(p["backbone"], p["form"])]
        assert p["low_key"] == c.key and p["low_run"] in c.runs and [p["low"][k] for k in M] == [*c.mean, c.mrr]
        assert reg[p["high_key"]]["runs"] == [p["high_run"]] and p["high_run"] not in c.runs
        o = nums[p["high_key"]]["overall"]
        assert p["high"] == {k: float(o[k]) for k in M} and o["n"] == d["n"]
        assert [index[p["high_run"]][k] for k in rq3.AC] == [p["high"][k] for k in rq3.AC]
        assert p["delta"] == {k: round(p["high"][k] - p["low"][k], 3) if k == "mrr@5" else int(p["high"][k] - p["low"][k]) for k in M}
        assert rq3.level_en(p["backbone"], p["level_low"]) != rq3.level_en(p["backbone"], p["level_high"])
    # 正文引用的数（RQ3_RESULTS.md §3、§4、§5）
    assert {k: d["form_range"][k] for k in rq3.AC} == {
        "ac@1": {"lo": (23.0, "GPT-5.6-Terra"), "hi": (49.0, "Qwen3.5-Plus")},
        "ac@3": {"lo": (16.0, "MiniMax-M3"), "hi": (51.0, "Qwen3.5-Plus")},
        "ac@5": {"lo": (8.0, "GPT-5.6-Terra"), "hi": (29.0, "Qwen3.5-Plus")}}
    assert {k: d["back_range"][k] for k in rq3.AC} == {
        "ac@1": {"lo": (39.0, "ReAct"), "hi": (51.0, "CoT prompting")},
        "ac@3": {"lo": (22.0, "Zero-shot"), "hi": (49.0, "Few-shot")},
        "ac@5": {"lo": (15.0, "Zero-shot"), "hi": (31.0, "Few-shot")}}
    assert (d["form_range"]["mrr@5"]["lo"][0], d["form_range"]["mrr@5"]["hi"][0]) == pytest.approx((0.109, 0.326))
    assert (d["back_range"]["mrr@5"]["lo"][0], d["back_range"]["mrr@5"]["hi"][0]) == pytest.approx((0.179, 0.305))
    assert d["n_best"] == {"Zero-shot": 3, "Few-shot": 1, "CoT prompting": 0, "ReAct": 2}
    assert {k: (t["down"], t["flat"], t["up"]) for k, t in d["tally"].items()} == {
        "ac@1": (16, 2, 6), "ac@3": (11, 1, 12), "ac@5": (9, 0, 15), "mrr@5": (13, 0, 11)}
    assert (d["tally"]["ac@1"]["lo"], d["tally"]["ac@1"]["hi"]) == (-17, 17)
    # 正文：24 对的平均变化（单个组合最大到 17 / 29 / 22 案，平均接近 0）
    assert d["mean_delta"] == pytest.approx({"ac@1": -2.625, "ac@3": 2.5, "ac@5": 46 / 24, "mrr@5": -0.062 / 24})
    assert d["mean_delta"] == pytest.approx({k: sum(p["delta"][k] for p in d["pairs"]) / 24 for k in M})
    # 正文小表 tab:rq3-factors：三个因素各自的最大变化。形态与底座取最低档下的最大极差，思考档取差值的最大绝对值
    for name, v in {"Method form": {"ac@1": 49.0, "ac@3": 51.0, "ac@5": 29.0, "mrr@5": 0.326},
                    "Backbone": {"ac@1": 51.0, "ac@3": 49.0, "ac@5": 31.0, "mrr@5": 0.305},
                    "Thinking level": {"ac@1": 17.0, "ac@3": 29.0, "ac@5": 22.0, "mrr@5": 0.133}}.items():
        assert d["factor_max"][name] == pytest.approx(v)
    for k in M:
        assert d["factor_max"]["Method form"][k] == d["form_range"][k]["hi"][0]
        assert d["factor_max"]["Backbone"][k] == d["back_range"][k]["hi"][0]
        assert d["factor_max"]["Thinking level"][k] == max(abs(d["tally"][k]["lo"]), abs(d["tally"][k]["hi"]))
    # 正文结尾两句：开思考一行四个指标都是最小；与另两个因素的比值在 AC@5 上最小（15.5 对 20.4、21.8）
    assert all(d["factor_max"]["Thinking level"][k] < min(d["factor_max"]["Method form"][k], d["factor_max"]["Backbone"][k]) for k in M)
    for k, r in {"ac@1": (17 / 49, 17 / 51), "ac@3": (29 / 51, 29 / 49), "ac@5": (22 / 29, 22 / 31),
                 "mrr@5": (0.133 / 0.326, 0.133 / 0.305)}.items():
        assert d["ratio"][k] == pytest.approx(r)
    assert [max(d["ratio"], key=lambda k: d["ratio"][k][j]) for j in (0, 1)] == ["ac@5", "ac@5"]      # 比值最大 = 差距最小
    assert main_table.pp(d["factor_max"]["Thinking level"]["ac@5"], d["n"]) == "15.5"
    # 正文小表：3 行 × 4 列，一格一个数（AC 一位小数的百分点，MRR@5 三位小数），表注写明三个因素的算法与单位
    factors = rq3.render_factor_table(d)
    frows = [ln for ln in factors.splitlines() if "&" in ln and not ln.startswith("Factor varied")]
    assert [ln.split(" & ")[0] for ln in frows] == ["Method form", "Backbone", "Thinking level"]
    for ln in frows:
        cs = [x.strip() for x in ln.rstrip("\\ ").split("&")]
        assert len(cs) == 5 and all(re.fullmatch(r"\d+\.\d+", x) and len(x.split(".")[1]) == (3 if i == 3 else 1)
                                    for i, x in enumerate(cs[1:]))
    assert ("Method form & 34.5 & 35.9 & 20.4 & 0.326" in factors and "Backbone & 35.9 & 34.5 & 21.8 & 0.305" in factors
            and "Thinking level & 12.0 & 20.4 & 15.5 & 0.133" in factors)
    # 题注 = 标题 + 必要的一句说明（2026-12-19 用户裁定：题注只保留标题和必要的说明，必须简洁紧凑；这里只留单位）；
    # 「最大变化」对三个因素各怎么算仍在 RQ3 正文
    assert (r"\caption{Largest change in each metric under each factor. AC@$k$ in percentage points; "
            r"MRR@5 in absolute differences.}"
            in factors) and r"\label{tab:rq3-factors}" in factors
    tex = (rq3.PAPER / "main.tex").read_text(encoding="utf-8")
    flat = " ".join(tex.split())                      # 正文按空白摊平再找，不受换行位置影响
    # 五条口径的措辞按用户 2026-12-14 改稿同步（意思不变：只换了 of/across、is given/are 等词）
    assert all(s in flat for s in ("largest spread across the four forms on one backbone", "across the six backbones for one form",
                                   "across the 24 form--backbone pairs",
                                   "a maximum rather than a typical shift"))
    assert tex.count(r"\input{tables/rq3-factors}") == 1 and "Table~\\ref{tab:rq3-factors}" in tex
    z = d["tally_form"]["Zero-shot"]
    assert ((z["ac@1"]["down"], z["ac@1"]["flat"], z["ac@1"]["up"]), (z["ac@3"]["up"], z["ac@3"]["flat"]),
            (z["ac@5"]["up"], z["ac@5"]["down"])) == ((4, 1, 1), (5, 1), (6, 0))
    c = d["tally_form"]["CoT prompting"]["ac@1"]
    assert (c["down"], c["flat"], c["up"]) == (5, 1, 0)
    assert sum(all(p["delta"][k] <= 0 for k in M) for p in d["pairs"] if p["form"] == "CoT prompting") == 4
    assert {k: d["top"][k] for k in rq3.AC} == {"ac@1": 83.0, "ac@3": 109.0, "ac@5": 120.0} and d["top"]["mrr@5"] == pytest.approx(0.638)
    assert min(v["ac@1"] for v in d["ours"].values()) > max(p["high"]["ac@1"] for p in d["pairs"])
    # 比较范围：形态与底座两节里不出现其余四条基线（它们只在主表里）
    rec = rq3.render_record(d)
    assert "重复跑" not in rec and "波动" not in rec                             # 每个方法只用一个数，不讨论重复跑之间的波动
    assert ("- 24 对的平均变化（开思考 − 最低档）：AC@1 -2.6 案（-1.8 个百分点）；AC@3 +2.5 案（+1.8 个百分点）；"
            "AC@5 +1.9 案（+1.3 个百分点）；MRR@5 -0.003。") in rec
    for name in ("mABC", "MicroRCA-Agent", "TrioXpert", "DecompRCA"):
        assert name not in rec[:rec.index("## 5. ③")] and name not in d["forms"]
    # 附录表：一格一个数；最低档、开思考各一列，不写「最低档 → 开思考」
    think = rq3.render_think_table(d)
    rows = [ln for ln in think.splitlines() if "&" in ln and "multicolumn" not in ln and not ln.startswith("Backbone")]
    assert len(rows) == 24 and think.count("Low & High") == 4 and r"$\to$" not in think
    for ln in rows:
        cs = [x.strip() for x in ln.rstrip("\\ ").split("&")]
        assert len(cs) == 10 and all(re.fullmatch(r"\d+\.\d+", x) and len(x.split(".")[1]) == (3 if i >= 6 else 1)
                                      for i, x in enumerate(cs[2:]))
    assert rq3.check() == 0
    assert "全部一致" in capsys.readouterr().out


def test_abstract_numbers_match_the_records():
    """实证研究批 1：核对摘要的网关误判、方法效果和第 7 节的两项消融。"""
    from delta_rca.paper_results import fault_family
    _need_sources()
    d = main_table.build()
    ours = [g[8].mean[0] for _, g in d["groups"]]
    margins = [r["ac@1"]["margin"] for r in main_table._derived(d)["per"]]
    a = ablation_table.build()
    steps = {label: [arm.mean[0] for b in a["blocks"] for arm in b["arms"] if arm.label == label]
             for label in ("nofacts", "raw_feed")}
    assert all(len(hits) == 6 for hits in steps.values())
    def span(label):
        return " to ".join(main_table.pct(f(steps[label]), a["n"]) + r"\%" for f in (min, max))
    flat = " ".join(_paper_source().split())
    abstract = flat.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    assert len(d["stat"]) == 8 and len(d["groups"]) == 6
    pool = fault_family.build()["llm_pool"]
    assert pool["most_picked"] == "blockchain-gateway"
    assert f"the most frequent incorrect first choice in {pool['gw_top']} of {pool['n']}" in abstract
    intro = flat.split(r"\section{Introduction}")[1].split(r"\section{Background")[0]
    assert "eight statistical baselines and eight" in intro
    for s in (f"reaches {main_table.pct(min(ours), d['n'])}\\% to {main_table.pct(max(ours), d['n'])}\\% top-1 accuracy on six backbones",
              f"leads the strongest of 16 baselines by {main_table.pp(min(margins), d['n'])} to {main_table.pp(max(margins), d['n'])} "
              "percentage points"):
        assert s in abstract, s
    ablation = flat.split(r"\label{sec:ablation}")[1].split(r"\section{Discussion}")[0]
    assert f"Without LLM ranking, AC@1 drops to {span('nofacts')}" in ablation
    assert f"Without measurement, it drops to {span('raw_feed')}" in ablation
    assert "AC@" not in abstract                                               # 摘要不新建缩写；AC@1 在引言首次定义
    body = "\n".join(l for l in abstract.splitlines() if not l.lstrip().startswith("%")) if "\n" in abstract else abstract
    assert "\\cite" not in body and "\\ref" not in body
    assert "\\todo{" not in flat


def test_manuscript_limits_ablation_claims():
    """图 10 只解释净变化，二次判读的显著配对数与讨论一致。"""
    text = " ".join(_paper_source().split())
    section = text.split(r"\label{sec:ablation}")[1]
    assert "These totals do not identify which individual cases moved" in section
    assert "Only one pair is statistically significant" in section
    assert "two significant pairs" not in section
    assert "Neither experiment tests a higher thinking level" in section
    assert "a verdict can be reproduced from the saved facts table alone" not in text


def test_abstract_sentences_vary_in_length():
    """2026-12-19 句长节律批引入。摘要 5~8 句、每句至多 35 词，句长有变化，去注释后计数。"""
    tex = (main_table.TABLE_PAPER.parents[1] / "main.tex").read_text(encoding="utf-8")      # delta_rca/paper/main.tex
    raw = tex.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    body = " ".join(l for l in raw.splitlines() if not l.lstrip().startswith("%"))
    from delta_rca.paper_results.fault_family import paper_method_name
    plain = re.sub(r"\s+", " ", body.replace("\\sysname{}", paper_method_name()).replace("\\%", "%")).strip()
    assert "\\" not in plain                                                     # 摘要里除 \sysname{} 与 \% 外不该有别的宏
    lens = [len(s.split()) for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", plain) if s]
    assert 5 <= len(lens) <= 8, lens
    assert max(lens) <= 35 and min(lens) <= 15, lens
    assert statistics.pstdev(lens) / statistics.mean(lens) >= 0.25, lens       # 句长标准差/均值；拆之前是 0.04


def _paper_source() -> str:
    """论文稿全文：展开 \\input{tables/...}，去掉 % 注释（图表环境与图注都留着）。"""
    paper = main_table.TABLE_PAPER.parents[1]                      # delta_rca/paper
    tex = (paper / "main.tex").read_text(encoding="utf-8")

    def repl(m: re.Match) -> str:
        p = paper / (m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex")
        return p.read_text(encoding="utf-8") if p.is_file() else m.group(0)

    tex = re.sub(r"\\input\{([^}]+)\}", repl, tex)
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())


def test_floats_are_mentioned_in_the_order_they_are_numbered():
    """图表的出场顺序 = 正文首次提及的顺序（2026-12-14 终审批）：图按图、表按表，正文里第一次 \\ref 的先后与源码里 \\label 的先后一致
    （LaTeX 按源码顺序编号），并且每个图、表标号都在正文里被引用过。附录表可以被正文提前引用，不参与排序。
    此前出过的两处：表 2 正文从未引用；表 10 的表注先引了图 10，图 9 才在后面出现。"""
    src = _paper_source()
    main_part = src.split("\\appendix")[0]
    for prefix in ("fig:", "tab:"):
        defined = re.findall(r"\\label\{(" + prefix + r"[^}]+)\}", src)
        assert len(defined) == len(set(defined)), prefix
        first: dict[str, int] = {}
        for m in re.finditer(r"\\ref\{(" + prefix + r"[^}]+)\}", src):
            first.setdefault(m.group(1), m.start())
        assert set(defined) == set(first), (prefix, "unreferenced" if set(defined) - set(first) else "undefined")
        in_main = [k for k in defined if k in re.findall(r"\\label\{(" + prefix + r"[^}]+)\}", main_part)]
        assert [k for k, _ in sorted(first.items(), key=lambda kv: kv[1]) if k in in_main] == in_main, prefix


def test_float_captions_are_title_plus_at_most_one_short_note():
    """图表题注 = 标题 + 必要时至多一句短说明（2026-12-19 用户裁定：「图注和标注都只保留标题和必要的说明，且必须简洁紧凑」；
    取代 2026-12-14 的「标题 + 一两句读图说明」——图里已经标了的〔图例、坐标轴、颜色条、行列名〕和正文已经讲了的怎么读，题注不再重复）：
    每个 figure / table 环境里只有一个 \\caption；第一句是不超过 16 个词的标题；全题注不超过 2 句、24 词，以句号结尾；
    题注仍不写实验过程（每格跑几次、取平均之类，v8.19 不变）。"""
    src = _paper_source()
    envs = re.findall(r"\\begin\{(figure|table)\}(.*?)\\end\{\1\}", src, flags=re.S)
    assert len(envs) >= 20
    with_note = 0
    for kind, body in envs:
        caps = re.findall(r"\\caption\{", body)
        assert len(caps) == 1, kind
        cap = " ".join(body.split("\\caption{")[1].split("}\n")[0].split())
        assert cap.endswith(".") and cap == cap.strip(), cap
        sentences = re.split(r"(?<=\.)\s+(?=[A-Z])", cap)
        assert 1 <= len(sentences) <= 2, cap                              # 标题 + 至多一句说明
        assert len(sentences[0].split()) <= 16, cap                     # 第一句是标题
        assert len(cap.split()) <= 24, cap
        for s in ("averaged", "per run", "runs were", "single run", "repeated", "two runs", "three runs", "four runs"):
            assert s not in cap.lower(), (s, cap)
        with_note += len(sentences) > 1
    assert with_note >= 5                                                 # 说明按需给：只有解码必需的才留（缩写、单位、加粗、展示的是哪个底座）


def test_equations_are_numbered_and_referred_back():
    """展示公式都编号，正文至少回指一次（2026-12-14 用户裁定：「三个公式正文记得回指」）：每个 equation 环境带
    eq: 标号，且该标号在公式之后被 \\eqref 或 \\ref 过。"""
    src = _paper_source()
    envs = re.findall(r"\\begin\{(equation\*?)\}(.*?)\\end\{\1\}", src, flags=re.S)
    assert len(envs) == 3 and all(kind == "equation" for kind, _ in envs)
    for _, body in envs:
        labels = re.findall(r"\\label\{(eq:[^}]+)\}", body)
        assert len(labels) == 1, body
        after = src[src.index(body) + len(body):]
        assert re.search(r"\\(?:eqref|ref)\{" + re.escape(labels[0]) + r"\}", after), labels[0]


def test_citations_match_the_bibliography():
    """正文（含表格）引用的 key 与 refs.bib 一一对应：没有漏引、没有死条目；条目字段齐全——都有 year，会议论文除不编页码的会议外
    都有 pages，网页类条目都带访问日期（2026-12-14 终审核对批：补了 16 条页码、5 条 year；两条未被引用的条目当时归档到
    paper/notes/，同日整理目录时删除）。"""
    paper = main_table.TABLE_PAPER.parents[1]                      # delta_rca/paper
    src = _paper_source()
    bib = (paper / "refs.bib").read_text(encoding="utf-8")
    entries = re.findall(r"@(\w+)\{([^,\s]+),(.*?)\n\}", bib, flags=re.S)
    keys = [k for _, k, _ in entries]
    assert len(keys) == len(set(keys))
    cited: set[str] = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", src):
        cited |= {k.strip() for k in m.group(1).split(",")}
    assert cited == set(keys), sorted(cited ^ set(keys))
    unpaginated = {"yao2023react", "xu2025openrca", "muhammad2026decomprca"}   # ICLR ×2 与 NeurIPS 数据集轨不编页码
    for typ, key, body in entries:
        fields = set(re.findall(r"^\s*(\w+)\s*=\s*\{", body, flags=re.M))
        assert "year" in fields, key
        if typ.lower() == "inproceedings" and key not in unpaginated:
            assert "pages" in fields, key
        if typ.lower() == "misc":
            assert "accessed" in body and "howpublished" in fields, key


def test_dataset_comparison_table_matches_the_cited_papers():
    """表 tab:dataset-compare 里三个公开数据集的数字取自各论文自述，锁住防回漂（2026-12-19 引用核对批）。
    OpenRCA：335 案、真实故障、M+L+T、只标根因；RCAEval：735 案、注入、11 种故障（摘要）；
    LEMMA-RCA：故障类型 35 = 原文 Table 2 四个子集之和（Product Review 4 + Cloud Computing 6 + SWaT 16 + WADI 9；arXiv v3 与
    CIKM'26 录用版 v5 相同）——此前写的 40 在原文任何版本里都找不到，已改；原文不报总案数，Cases 栏为「---」。"""
    src = _paper_source()
    assert r"\label{tab:dataset-compare}" in src
    rows = {m.group(1): (m.group(2), tuple(c.strip() for c in m.group(3).split("&")))
            for m in re.finditer(r"^(OpenRCA|RCAEval|LEMMA-RCA)~\\cite\{([^}]+)\} &(.*?)\\\\$", src, flags=re.M)}
    # 行：引用的 key，以及 域 / 案数 / 来源 / 模态 / 故障类型 / 链 / 真因标注
    expect = {
        "OpenRCA": ("xu2025openrca", ("enterprise software", "335", "real-world", "M+L+T", "---", "none", "outcome labels")),
        "RCAEval": ("pham2025rcaeval", ("microservices", "735", "injected", "M+L+T", "11", "none", "root-cause labels")),
        "LEMMA-RCA": ("zheng2025lemma", ("IT + OT water systems", "---", "real-world", "M+L", "35", "none", "root-cause labels")),
    }
    assert rows == expect


def test_review_counts_follow_display_and_ablation_conventions():
    """图与表共用逐格运行均值。区分漏报、错选和排名净差。"""
    _need_sources()
    from delta_rca.paper_results import ablation_figs, fault_family

    text = " ".join(_paper_source().split())
    d = fault_family.build()
    assert "we average counts over the same runs as" in text
    rows = [row for row in fault_family.display_rows(d) if row["method"] == main_table.OURS]
    assert len(rows) == 6
    family = "External--blockchain"
    assert max(r["h1"][family] for r in rows) == 3
    assert {r["h5"][family] for r in rows} == {3.75, 4, 5}
    assert "in at most three of the six blockchain fault cases" in text
    assert "Mean top-5 hits range from 3.75 to 5" in text
    m3 = next(r["seg"] for r in rows if r["block"] == "MiniMax-M3")
    assert (m3["rank 1"], m3["rank 2-3"], m3["listed but absent"]) == (117.25, 14.75, 6.75)
    assert "117.25 top-1 hits" in text and "second or third in 14.75 cases, and omits it in 6.75 cases" in text
    empty = sum(v["no_output"] for block in d["llm_split"].values() for v in block.values())
    assert empty == 3 and d["llm_pool"]["wrong"] + empty == 4323.5
    assert "An empty ranking counts as a top-1 miss but contributes no first choice" in text
    _, stats, losses = ablation_figs.build_all()
    raw = next(r for r in losses if r["arm"] == "raw_feed" and r["backbone"] == "Qwen3.5-Flash")
    assert (raw["loss"], raw["out3"], raw["not_first"]) == (33, 38, -5)
    assert "five fewer cases at ranks 2--3" in text
    assert [stats[b, "bare_table"]["n"] for b, _, _ in main_table.BLOCKS] == [8, 1, 8, 8, 1, 1]
    assert "two-sided exact McNemar test" in text and ablation_table.ALPHA == 0.05
    conclusion = text.split(r"\label{sec:conclusion}")[1]
    assert r"AC@1 reached 75.0\% to 82.6\%" in conclusion and "21.1 to 33.3 percentage points" in conclusion


def test_scf_window_alert_and_label_summary():
    """从只读告警包与评价标签独立核对 §4.4 和 §5 的数据摘要。"""
    from collections import Counter
    from datetime import datetime
    import yaml

    _need_sources()
    records = sorted((ROOT / "data/ground-truth").glob("session-*__*/ground_truth.json"))
    if not records:
        pytest.skip("缺离线标签")
    gt = compute.load_gt()
    durations, sizes, early = [], [], 0
    directed, effects = Counter(), Counter()
    for path in records:
        sid = path.parent.name.split("__")[0]
        label = json.loads(path.read_text())
        bundle = json.loads((ROOT / "data/sessions" / sid / f"{sid}.alert-bundle.json").read_text())
        window = bundle["observation_window"]
        start, end = (datetime.fromisoformat(window[k]) for k in ("start", "end"))
        injection = datetime.fromisoformat(label["timeline"]["injected_at"])
        assert start < injection < end
        durations.append((end - start).total_seconds())
        sizes.append(len(bundle["alerts"]))
        early += sum(datetime.fromisoformat(x["fired_at"]) < injection for x in bundle["alerts"])
        effects[label["verification"]["effect_status"]] += 1
        fault = label["grading"]["fault_type"]
        if fault.startswith("fisco_"):
            assert gt[sid] == "fisco-bcos"
        if "->" in label["root_cause"]["entity"]:
            directed[fault, gt[sid]] += 1
    inventory = yaml.safe_load((ROOT / "configs/inventories/gen3-supply-chain-finance.yaml").read_text())["members"]
    assert len(inventory) == 18 and sum(m.get("candidate", True) for m in inventory) == 17
    assert len(records) == 142 and len(set(gt.values())) == 14
    assert (min(durations), max(durations), round(statistics.mean(durations))) == (180, 425, 224)
    assert (sum(sizes), min(sizes), max(sizes), early) == (3099, 10, 53, 1426)
    assert statistics.quantiles(sizes, n=4, method="inclusive") == [16, 19, 27]
    assert effects == {"confirmed": 140, "no_effect": 2}
    assert directed == {("mysql_network_partition", svc): 2 for svc in
                        ("credit-service", "finance-service", "warehouse-service")} | {
                            ("fisco_rpc_partition_all", "fisco-bcos"): 2,
                            ("nacos_network_partition_all", "nacos"): 2}
    text = " ".join(_paper_source().split())
    for claim in ("180 to 425 seconds in length (mean 224 seconds)", "3{,}099 alerts, of which 1{,}426",
                  "a median of 19, and quartiles of 16 and 27", "The effect check confirmed 140 injections",
                  "six service-to-MySQL partitions", "the caller is the scoring target", "of which 17 are eligible candidates"):
        assert claim in text
