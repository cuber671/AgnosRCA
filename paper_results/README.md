# 实验结果目录（`delta_rca/paper_results/`）

仓库里已有的全部实验结果都收在这里，按 **基座模型 → 方法 → 变体** 分类，用同一把尺子重算、与各自的官方汇总对账。
写进论文的每个数字都要能在这里追到一次具体的运行。

## 目录内容

| 文件 | 谁维护 | 内容 |
|---|---|---|
| `INDEX.md` / `index.json` | `collect.py --write` 生成 | 全部全量运行的索引：分类、AC@1/3/5、MRR@5、对账结果、来源路径 |
| `runs/<基座>/<方法>/<变体>/<运行名>.json.gz` | `collect.py --write` 生成 | 每次运行的最小冻结材料：配置 + 逐案榜单 + 内容指纹。运行名 = 原始输出目录名 |
| `registry.yaml` | 人 | 登记表：论文引用的每个指标 = 哪几次运行、什么角色；`paper_gaps` 登记论文稿里对不上运行的行 |
| `numbers.json` | `compute.py --write` 生成 | 登记项的冻结数字，不许手改 |
| `PAPER_CHECK.md` | `paper_check.py` 生成 | 论文稿两张表的数字 ↔ 冻结运行 的逐行对账 |
| `MAIN_RESULTS.md` | `main_table.py --write` 生成 | **主实验数据记录**（写论文时查这一份）：六底座主表（论文口径百分比 + 案数核对）、每格出处、派生量、没给出榜单的案（§5.3，按终态分；含 mABC 两个底座补跑前后的对照）、口径说明 |
| `ABLATION_RESULTS.md` | `ablation_table.py --write` 生成 | **消融数据记录**（写论文时查这一份）：六底座 × 四行消融（百分比 + 案数核对）、ΔAC@1 与逐案配对检验、每格出处、派生量、口径说明 |
| `cases/` | `case_matrix.py --write` 生成 | **逐案成败**：三张命中矩阵（AC@1/3/5，行 = 案号，列 = 每一次运行）、逐案计数表、各方法的失败案号清单（主表与消融各一份；`CASE_OUTCOMES_OTHER.md` 是索引里没进两张表的其余运行；合计覆盖全部 256 次全量运行，不含 Active-RCA（v1）的 19 次）；`AC{1,3,5}_matrix_mean.csv`、`CASE_VIEW.md`、`AC1_heatmap.png`（**最终口径**：一个方法一列、只含主表与消融表，多遍的取逐案平均；`CASE_VIEW.md` 是 AC@1 / AC@3 / AC@5 各一节的按案表）。只有案号与 0/1，不写真因、不写预测 |
| `collect.py` | — | 采集、分类、对账、写索引 |
| `compute.py` | — | 重算登记项、核对、出论文格式的表 |
| `paper_check.py` | — | 读 `paper/main.tex` 的表格，逐行到冻结运行里找 |
| `main_table.py` | — | 按登记表出主表的数据记录与 LaTeX 表（`paper/notes/_main_table_six_backbones_preview.tex`）；每格与 `numbers.json` 核对；另从冻结记录逐案数出没给出榜单的案（只看榜单，不看运行状态）；论文主表 `delta_rca/paper/tables/main.tex` 的题注只有一句标题（2026-12-14 用户裁定：图表题注只用标题，说明文字进正文），运行次数与补跑只记在本目录、不进论文 |
| `ablation_table.py` | — | 按登记表出消融的数据记录与 LaTeX 表（`paper/notes/_ablation_table_six_backbones_preview.tex`）；配对统计从冻结的逐案榜单算 |
| `case_matrix.py` | — | 按冻结的逐案榜单出 `cases/` 下的逐案成败文件；每列命中数与重算的 AC 核对 |
| `fault_family.py` | — | 按故障族切主表与消融的格子：记录 `fault_family/FAULT_FAMILY.md`、RQ2 三张热图、名次去向图，以及错案第 1 名分布图（`fig-rq2-wrong-picks.pdf`，上块统计方法、下块 LLM 基线、末行本方法；2026-12-18 替下原来的「排第一选了谁」表） |
| `ablation_figs.py` | — | 消融的损失分解与重读配对：记录 `ablation_detail/ABLATION_DETAIL.md`、消融表、损失分解柱状图，以及重读的配对差值散点图（带基线波动区间；2026-12-14 起重读只跟它出发的那一遍完整方法配对） |
| `rq3.py` | — | RQ3（方法形态 / 底座 / 思考档；只比四种形态 × 四个指标）：记录 `RQ3_RESULTS.md`、正文影响幅度表（三个因素各自让每个指标最多变多少，3 行 × 4 列）、思考档两档的精确表（`tables/rq3-thinking.tex`；论文已于 2026-12-14 去掉附录，此表留给单独成文的附录）、最低档取值图与开思考净变化图 |

## 收了什么

| 来源 | 目录 | 读法 |
|---|---|---|
| v1 基线（统计方法与 LLM 基线） | `outputs/eval-baseline-*`、`outputs/paper_final_142/` | 榜单字段 `ranking` / `final_top5` / `top5`；名字按 v1 评价协议去掉 Pod 后缀；重跑追加的重复记录以后来的为准。记录里带 `pool_services` 的（DecompRCA）把候选池一并冻结，统一尺子给出池命中 |
| Active-RCA（v1） | `outputs/eval-ours-*`、`eval-gpt56*`、`eval-claude*` | 与 v1 打分器同规则：`ranked_candidates` 的假设编号 → `a1_package` 里的实体 → 去 Pod 后缀 → 去重 |
| delta_rca（本方法） | `delta_rca/outputs/stage3_*`、`delta_rca/outputs/ablation_*` | 记录里的 `ranking`；`ablation_*` 是消融运行，按运行配置里声明的消融臂归类 |

- 只收**全量 142 案**的运行；冒烟、探针、部分运行不收，列在 `INDEX.md` 文末。
- 同内容的重复件（例如 `paper_final_142/` 里的副本）合并成一份，其余路径记为别名。

## 三级分类

- **基座模型**：无底座（统计方法）、MiniMax-M3、MiniMax-M3.1-Flash、DeepSeek-V4.1-Flash、Qwen3.5-Plus / Flash / A3B、Qwen3.7-Plus、GPT-5.6-Terra、GPT-5.6-Luna、Claude Haiku 5.5。词表在 `collect.py` 的 `BACKBONES`；目录名里认不出的记号直接报错，不猜。
- **方法**：统计方法 8 个；LLM 基线 10 个（zero-shot、CoT、ReAct、mABC、MicroRCA-Agent、TrioXpert、few-shot、LATS-RCA、RCLAgent、DecompRCA）；Active-RCA（v1）；delta_rca。
- **变体**：LLM 基线按思考档（默认 / 开 / 显式关 / 低档 / max_tokens 上限 / 压到渠道最低档 / 同配置第 2 遍）；Active-RCA 保留目录名里的记号（`a2en` = EN 载体，`gapoff` = 关缺口门，`en2` = 第 2 遍）；delta_rca 按第三层形态（`heuristic` 零 LLM 排序、`plain` 只给事实表、`route-<策略>`、`probed`、`menu`、`two-step-<模式>`、回复格式变体）；消融运行记为 `ablation-<臂>`，臂只认 `collect.py` 里 `ABLATION_ARMS` 的词表（`nofacts` / `reread` / `raw_feed` / `bare_table` / `always_append` / `model_select` / `verdict_edge`），取自运行配置的 `ablation.arm`，`mode=rank_only` 的零 LLM 出榜归 `nofacts`，认不出的臂直接报错。

## 怎么用

```bash
# 新运行落盘后：重新采集（写 runs/ 与索引），核对目录与源一致
.venv/bin/python delta_rca/paper_results/collect.py --write
.venv/bin/python delta_rca/paper_results/collect.py --check

# 在 registry.yaml 里登记要写进论文的指标（或把新运行并进已有条目），重算并冻结数字
.venv/bin/python delta_rca/paper_results/compute.py --write
.venv/bin/python delta_rca/paper_results/compute.py --check

# 论文稿数字对账
.venv/bin/python delta_rca/paper_results/paper_check.py

# 主实验数据记录与 LaTeX 主表（登记表变了之后重出；--check 核对是否过期）
.venv/bin/python delta_rca/paper_results/main_table.py --write
.venv/bin/python delta_rca/paper_results/main_table.py --check

# 消融数据记录与 LaTeX 消融表（同上）
.venv/bin/python delta_rca/paper_results/ablation_table.py --write
.venv/bin/python delta_rca/paper_results/ablation_table.py --check

# 逐案成败文件（同上）
.venv/bin/python delta_rca/paper_results/case_matrix.py --write
.venv/bin/python delta_rca/paper_results/case_matrix.py --check

# 全部锁
.venv/bin/python -m pytest delta_rca/tests/test_paper_results.py
```

## 口径

- AC@k = 真因在最终榜单前 k 名的案数（分母 142）；MRR@5 = 命中名次倒数的均值，未命中计 0。与 delta_rca 日常评价同一份代码。
- delta_rca 的运行另给结构分栏（有 / 无状态事件）与台账分栏（读过 / 没读过，按 `ledger_as_of` 那一天的台账切）。
- 多次运行取均值（AC 一位小数，MRR 三位小数）。
- 主表（`MAIN_RESULTS.md`）里多遍运行的百分比按**未取整**的逐次运行均值换算。`numbers.json` 的均值只存到 0.1（117.25 记作 117.2），
  直接拿它换算会把 82.6% 算成 82.5%，所以 `main_table.py` 自己按逐次运行重取均值，再与 `numbers.json` 核对到 0.1。

## 纪律

- 论文正文引用的数字必须出自 `numbers.json`；`compute.py --check`、`collect.py --check`、`paper_check.py` 与单测是同一道核对。
- 六底座主表引用的数字以 `MAIN_RESULTS.md` 为准：它由 `main_table.py` 从登记表生成，`--check` 与单测锁住不过期，不手改。
- 消融的数字与显著性以 `ABLATION_RESULTS.md` 为准，同样由脚本生成并上锁。多遍运行的配对统计**不折算成一个「显著 / 不显著」标签**，
  报 p 的范围和显著的配对数（p < 0.05 的对数 / 总对数）——2026-12-13 核对时发现消融目录里三处手写的显著性结论说过头
  （M3 裸表「八次全显著」实为 7/8、Qwen3.5-Plus 重读「均不显著」实为 1/12 显著、GPT 重读漏了一对显著为负），已更正并入了单测。
  重读另有一套口径（2026-12-14 用户裁定）：每一遍重读只跟它出发的那一遍完整方法配对，论文图 10 用它（`ABLATION_DETAIL.md` ②③）；两两全配的 41 对存档在同一份记录的 ④，`ABLATION_RESULTS.md` 里的重读显著性仍是全配口径。
- **`cases/` 是给写作阶段用的**：逐案成败会把案号和成败对上，方法开发期间不要把它读进上下文（已读案台账）；逐案读过就要按台账记为已读。生成它不需要人看逐案内容——每列命中数与重算的 AC 核对、输出里不含真因服务名，都有单测。
- **数据记录只放数据**：表格、派生量的表、每格出处、口径事实。不做分析、不下结论、不给写法建议——分析和总结是写作阶段的事（2026-12-13 用户裁定：「你只需要整理数据即可 分析和总结是写作的时候需要的」）。
- 论文稿里对不上任何运行的行，必须登记在 `registry.yaml` 的 `paper_gaps` 里并写明原因，否则单测失败。
- 运行时算法代码不得引用本目录（单测锁定）。
