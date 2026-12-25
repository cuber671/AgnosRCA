# AGENTS.md — delta_rca 工作区须知

> 本文件由 `/init` 生成并随仓库维护（2026-12-21），只描述 `delta_rca/` 子项目。
> 父目录 `../AGENTS.md` 同时生效：它管全仓库共享事项（Active-RCA 主线、数据集、A2 线、PAPER_STYLE、共享数据环境只读等）。
> 注意 `paper_results/` 文档里引用的「AGENTS.md 硬性纪律 6」指**父目录** `../AGENTS.md` 第 6 条（单次 LLM 运行约 ±5 案随机波动，规则须跨多 run 验证），不要在本文件重新编号。

## 仓库定位与隔离

`delta_rca`（论文名 AgnosRCA）是下一代三层 RCA 实验线，与现役 Active-RCA 物理隔离：

- 只读复用父目录的 `.venv/`、`data/`、归档 `outputs/`，以及 `baselines/`（例如第一层 B 路只读复用 `baselines/baro`）。
- **不修改**父目录现役方法代码（`../src/active_rca/`、`../scripts/`）、`../outputs/` 终稿数据与 `../baselines/`；任务明确要求时按批次记录说明后再动。
- git 根在父目录（`..`）。`git status` 会列出大量父目录用户侧改动；只 `git add` 自己本批的文件，不 revert / clean / 覆盖别人的改动。
- **当前工作树有大量未提交改动（2026-12-21 核）**：`delta_rca/README.md`、`adapter.py`、`policy.py`、三层代码与测试多文件已修改；`ablations/`、`paper/`、`paper_results/`、`archive/` 下部分内容仍是未跟踪文件。动手前先看 `git status -- delta_rca`，不要假设 HEAD 就是当前代码。
- 数据集 **SCF-142**（142 案）：`../data/sessions/` 与 `../data/ground-truth/` 只读；运行时 GT 盲。

## 现役方法与基线（先核对，再引用）

以上口径截至 2026-12-12；**以代码、`paper_results/registry.yaml`、`ablations/CATALOG.md` 的最新记录为准**。

- 三层管线：第一层多路召回（A 语义 + B 统计 + C 拓扑标签）→ 第二层双窗差分、补盲、「只摆事实」表 → 第三层一次过堂 LLM 排榜。第 0 步目录自动合成可选。
- 现役正式方法：`run_stage3.py --mode llm`，**不给 `--route-policy` 时默认为 `model_select`**（`routing.DEFAULT_ROUTE_POLICY`）。每案 2 次调用：先看 9 列裸核表由模型点名要哪些附加栏，装栏后按判决段与判读原则出榜。
- 正式适配器/目录：`configs/gen3_adapter_synth_v8.yaml`（第 0 步 v8 合成目录）；手写 `configs/gen3_adapter.yaml` 仍是代码默认适配器与对照参照。正式 M3 第二层输入为 `stage2_m3_synth_v8_kmax10`，候选池上限 `policy.Guardrails.k_max = 10`。
- 现役 M3 基线：不思考 × 142 案四跑 AC@1 **120 / 116 / 119 / 114**（均值 **117.25**），冻结项 `v8_m3_mm_modelselect_kmax10`。其它底座以 `registry.yaml` 为准。
- 历史策略 `structured_multimodal` 已移出策略表，按名取用即报错（留档 `archive/legacy_route_policy.py`）；`--route-policy ''` 是只有核心 9 列、每案 1 次调用的早期归档复现开关。`probed_llm` / `menu_llm` 仍是保留的 LLM 模式，**不是主方法**。
- 提示词、路由、取数、判读原则一改，旧的冻结数字就不可再复现：按 README 惯例重立预注册、重冻 `ablations/inputs_*_current.json`，并如实入档。

## 目录速览

| 目录 | 职责 |
|---|---|
| `configs/` + `adapter.py` | 外部系统接入适配器（系统事实只进 YAML；换系统只换 YAML） |
| `stage0_catalog/` | 可选的第 0 步「目录自动合成」；每条表达式在真实系统验证后入库；正式产物已冻结为 `configs/gen3_adapter_synth_v8.yaml` |
| `stage1_nomination/` | 第一层：A 语义榜 + B 统计榜 + C 拓扑标签，合并出候选池 `K_nom` |
| `stage2_distill/` | 第二层：双窗差分、通用补盲、事实表（零 LLM、GT 盲） |
| `stage3_rerank/` | 第三层：提示词/取数/路由/探针与 `run_stage3.py` 驱动（现役主方法一次过堂） |
| `ablations/` | 只放消融专用模块与驱动（`CATALOG.md` 总表、`inputs_*_current.json` 冻结清单）；**主线不得导入** |
| `eval/` | 离线评价、预检、已读台账；**只有这里与 `paper_results/` 可读 GT** |
| `paper_results/` | 实验数据冻结与论文引用数字（`registry.yaml`、`numbers.json`、`MAIN_RESULTS.md`、`ABLATION_RESULTS.md`、`INDEX.md`、`cases/`） |
| `paper/` | 当前论文 LaTeX（`main.tex`、`main.pdf`、`tables/`、`figures/`、`notes/style_guide.md`） |
| `tests/` | 可执行规格（unit + `tests/archive/`）；改代码前先读相关测试与静态锁 |
| `archive/` | 已下线实验线、历史提示词与策略；历史归档不在现役管线，不要接回主线 |
| `outputs/` | 本线全部运行产物（被 `.gitignore` 忽略；**当前工作区缺失/为空**，见「已知坑」） |
| `slides/`、`docs/` | 汇报图与审稿文档；不是权威口径 |

## 权威文档与查数入口

- `README.md`：本线唯一总账，按时间顺序记录（约 5 千行）。**最新口径看文首「当前口径速览」及日期补注（2026-12-10 / 12-12 补注会覆盖旧正文），再看文末最近批次**；旧节数字只作历史，不要直接当现役。
- `paper_results/registry.yaml` + `numbers.json`：论文引用数字的唯一来源；流程见 `paper_results/README.md`。`MAIN_RESULTS.md` / `ABLATION_RESULTS.md` / `INDEX.md` / `index.json` / `cases/` / `runs/` 是生成物，不手改。
- `ablations/CATALOG.md`：现役消融总表与设计说明；`ablations/inputs_*_current.json` 是冻结输入清单（消融与复现用）。
- `paper/README.md`：编译命令、目录约定、引用与题注锁；英文写作规范以 `paper/notes/style_guide.md` 为准（中文工作区文档沿用父 AGENTS 的 PAPER_STYLE）。
- `../Active-RCA总规范_v1.0.md`、`contracts/` 管父仓库 Active-RCA 主线，**不直接管辖** `delta_rca`。
- 代码行为以 `tests/` 为可执行规格：静态锁、提示词指纹与冻结清单优先于散落注释。

## 硬性纪律

1. **代码只摆事实，因果判断交给模型。** 零统计门槛、零手调权重、零门控。工程预算只允许 `policy.py` 里的正整数护栏；算法层浮点字面量仅白名单中的数学单位元（见 `tests/test_adapter_and_generalization.py`）。已删的统计门槛、倍率、判决词、权重、分档、门控及旧标识符不得回潮；不要为了「看起来更准」重新引入阈值或打分器。
2. **通用原理，不写案级优化。** 不得按案号、服务名、系统名或某案签名写谓词/阈值/分支；修法须能从通用机制解释，多案签名或单源规则。设计时看过真因/错案（含集合级分析）须在 README 如实标注「测试集知情」，并按规定预注册新跑；逐案阅读另记台账。
3. **运行时 GT 盲。** `stage0_catalog/`、`stage1_nomination/`、`stage2_distill/`、`stage3_rerank/`、`policy.py`、`adapter.py` 不得读取 GT、评价台账或 `paper_results/`，不得自带案号/系统名/目录信号名；系统事实只进 `configs/*.yaml` 与适配器读取逻辑。GT 只在 `eval/`、`paper_results/`、离线分析与测试里出现。
4. **已读案台账是过程过拟合的披露单源。** `eval/inspected_cases.py` 的 `_LEDGER` / `SET_LEVEL_AUDITS` / `LAST_UPDATED`：逐案读过某案的材料（表、模型输出、探针、真因等）就追加日期、批次、案号；只看汇总数字不算，但集合级 GT 分析要记 `SET_LEVEL_AUDITS`。只增不减；评价某次旧运行按当时 `as_of` 切「读过 / 没读过」，通用性看「没读过」。运行时代码不得 import 该模块（静态锁）。**跑批日志只读汇总行**（如 `[stage3] 完成`），别让终端带出逐案榜首；误看要如实记账。
5. **真实 LLM 跑批先预注册、须用户授权。** 跑前写死目的、输入/配置、对照、判据、预测、预算上限；冒烟只抽台账已读案；跑后不为结果改代码或提示词；要改就另起预注册。失败案重试规则先披露，`--resume` 只补失败槽，最后按 142/142 OK 核对。没授权不花钱。
6. **测试先行、单变量、每批一提交。** 行为/规则改动先写/改单测锁语义；先零 LLM 预检/对账，再小批冒烟，再全量。提交信息中文并注明批次；只 add 本批文件。改提示词/表/路由/取数后按 README 惯例重冻清单与指纹（`ablations/frozen_inputs.py` 与 `tests/test_frozen_inputs.py` 会拒绝过期清单）。
7. **fail-fast。** 缺字段、形状不对、未知适配器字段/策略名、过期冻结清单、指纹不符、越界输出都直接报错并指路，不静默兜底；复现旧归档须显式开关，不默认放宽契约。
8. **消融目录隔离。** `ablations/` 只放消融实现与驱动，主线（`stage0_catalog`、`stage1_nomination`、`stage2_distill`、`stage3_rerank`、`policy.py`、`adapter.py`）不得引用它（锁在 `tests/test_ablations_dir.py`）；合法入口是 `eval/` 或驱动参数。被正式版采纳的部件移回主线单源。
9. **模型可见文本纪律。** 提示词与表格为纯 ASCII 英文事实措辞；不带案号、系统名、GT、判决词（`tests/test_facts_table.py`、`test_stage0_catalog.py` 等锁住）。同一判读原则只留一个单源，多处拼装复用；改词必须同步指纹与冻结输入。
10. **论文数字不手抄。** 正文/表格引用的数字必须能追到 `paper_results/` 冻结运行；数据记录与 LaTeX 表由生成器出（`main_table.py`、`ablation_table.py`、`rq3.py`、`fault_family.py`、`ablation_figs.py`、`case_matrix.py`），改后 `--write` 再 `--check`。引用元数据查 Crossref / OpenAlex / PMLR 原始记录，不凭记忆。图表按首次提及顺序编号、每个标号被引用、题注受单测锁（`tests/test_paper_results.py`）。
11. **共享数据环境只读。** Prometheus（`localhost:19090`）、ES 只读；不重采、不改 collector 配置、不改 `../data/` 与 GT。API key 在父目录 `.env`，不打印到日志/回复。

## 常用命令

若 DSH 运行在 Windows 侧（当前会话如此），仓库位于 WSL（`OldUbuntu`）内；Windows PowerShell 没有 git / `.venv`，需要：

```powershell
wsl -d OldUbuntu -- bash -lc 'cd /home/llm_rca/RCA/Active-RCA/delta_rca && <命令>'
```

在 WSL 内（或在仓库根执行）时：

```bash
# 单元测试（当前目录 = delta_rca；或从仓库根用 .venv/bin/python -m pytest delta_rca/tests）
../.venv/bin/python -m pytest tests
../.venv/bin/python -m pytest tests/test_xxx.py      # 焦点测试，不接管道、保留退出码

# 以下命令以仓库根（delta_rca 的父目录）为当前目录；先清本地代理
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  no_proxy='*' NO_PROXY='*' .venv/bin/python delta_rca/stage1_nomination/run_stage1.py \
  --out delta_rca/outputs/stage1_m3_<tag> --stat-dump delta_rca/outputs/stat_baro_full --workers 2

# 第一层 B 路转储（零 LLM，需 Prometheus 在线）
.venv/bin/python delta_rca/stage1_nomination/statistical.py --out delta_rca/outputs/stat_baro_full

# 第二层（零 LLM；读 Prom/ES 只读）
.venv/bin/python delta_rca/stage2_distill/run_stage2.py \
  --stage1-dir delta_rca/outputs/stage1_m3_<tag> \
  --out delta_rca/outputs/stage2_m3_<tag> \
  --adapter delta_rca/configs/gen3_adapter_synth_v8.yaml \
  --telemetry-cache delta_rca/outputs/stage2_telemetry_cache --workers 2

# 第三层正式主方法（付费；= --mode llm + 默认 model_select，每案 2 次调用）
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
  no_proxy='*' NO_PROXY='*' .venv/bin/python delta_rca/stage3_rerank/run_stage3.py \
  --stage2-dir delta_rca/outputs/stage2_m3_synth_v8_kmax10 \
  --adapter delta_rca/configs/gen3_adapter_synth_v8.yaml \
  --out delta_rca/outputs/stage3_<tag> --mode llm \
  --model MiniMax-M3 --effort none --workers 3

# 离线评价（可读 GT，只在评价侧；例：第二层/第三层/第一层）
.venv/bin/python delta_rca/eval/stage2_eval.py --run delta_rca/outputs/stage2_m3_<tag>
.venv/bin/python delta_rca/eval/stage3_offline_scan.py --run 1.0:delta_rca/outputs/stage2_m3_<tag>   # 标签:第二层产物目录
.venv/bin/python delta_rca/eval/stage1_recall.py --run delta_rca/outputs/stage1_m3_<tag>

# 消融零 LLM 对账（不发送、不落盘）
.venv/bin/python delta_rca/ablations/run_ablation.py \
  --inputs delta_rca/ablations/inputs_current.json --arm full --dry-run

# 论文数据冻结与核对（改数据或登记后；全部通过再改论文）
.venv/bin/python delta_rca/paper_results/collect.py --check
.venv/bin/python delta_rca/paper_results/compute.py --check
.venv/bin/python delta_rca/paper_results/paper_check.py        # 注意：目前只对账父目录 v1 的 paper/main.tex
.venv/bin/python delta_rca/paper_results/main_table.py --check
.venv/bin/python delta_rca/paper_results/ablation_table.py --check
.venv/bin/python delta_rca/paper_results/case_matrix.py --check
.venv/bin/python delta_rca/paper_results/fault_family.py --check
.venv/bin/python delta_rca/paper_results/ablation_figs.py --check
.venv/bin/python delta_rca/paper_results/rq3.py --check

# 论文编译（TinyTeX；中间文件不入库）
cd delta_rca/paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

`--out` 必须在 `delta_rca/outputs/` 下；`--mode` 必须显式给（`llm` 会调用 LLM，需授权）。真实跑批前先核对第一层/第二层产物存在、适配器与冻结清单/指纹未漂移。

## 已知坑与当前状态（2026-12-21 实测）

- **`delta_rca/outputs/` 当前缺失/为空**（被 `.gitignore` 忽略，未随仓库分发）。测试实测 **473 项：467 passed / 5 skipped / 1 failed**，唯一失败是 `tests/test_paper_results.py::test_check_commands_pass`（`collect.py --check` 报索引 275 次运行、现重算 44 次）。这是数据面缺失，不是本批回归。**不要盲目跑 `collect.py --write`**：那会用不完整的源覆盖冻结索引；先恢复/取得完整源运行目录，或先向用户确认。
- **README 是 5 千行编年史**：同一条结论常被后续日期补注推翻；查口径先看文首「当前口径速览」+ 12-10/12-12 补注与文末最新节，例如 `--route-policy` 默认值、池上限、正式目录都以 2026-12-12 之后的节为准。
- **工作树有用户侧未提交改动**：父目录 `AGENTS.md`、`baselines/*` 与 `delta_rca/` 大量文件；`ablations/`、`paper/`、`paper_results/` 等未跟踪。提交批次前只挑本批文件，别 `git add -A`。
- **本地代理常死**：真实 LLM 调用的 SSL `UNEXPECTED_EOF` 多半是 `127.0.0.1:7892` 代理未启动；按上面命令清代理直连。第一层并发 >2 易 429；Qwen 端点并发过高也会 429；GPT-5.6-Terra 中转曾出现 `insufficient_user_quota`（跑批前查余额）与协议误判（报 `unsupported reasoning effort` 时需检查 `ACTIVE_RCA_LLM_PROTOCOL=openai`）。失败只补失败槽，不整批重跑。
- **不要为看进度读逐案日志**：只取 `[stage3] 完成` 等汇总行；终端意外带出案级榜首/名次要按台账记录。
- **`paper_results/` 的 `INDEX.md` 等是生成物**：手改必被 `--check` 与单测打回；`cases/` 逐案成败只应在写作阶段导入上下文，开发期不要读。
- **测试/README 数字会漂移**：例如 README 末节记的通过数与当前实测不同；以本次 `pytest` 输出与 `--check` 为准，别把环境性失败当代码回归。
- **数据集换代/产出缺失会让派生锁变红**：先确认是数据面变化还是代码变更，再决定重冻/重跑；不要在旧数字上硬凑。
