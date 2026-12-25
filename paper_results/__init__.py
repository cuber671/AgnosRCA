"""论文指标冻结目录（delta_rca/paper_results；2026-12-10 用户新增）。

仓库里已有的全部实验结果都收在这里，按 **基座模型 → 方法 → 变体** 分类，统一重算、统一对账。写进论文的每个数字都要能在这里
追到一次具体的运行。

  collect.py      采集：读四类来源（v1 基线、Active-RCA v1、paper_final_142、delta_rca），取出逐案最终榜单，归到三级分类下；
                  --write 写 runs/ 并生成 INDEX.md / index.json；--check 核对目录与源一致。只收全量 142 案的运行。
  runs/           runs/<基座>/<方法>/<变体>/<运行名>.json.gz：每次运行的最小冻结材料（配置 + 逐案榜单 + 内容指纹）。
                  运行名 = 原始输出目录名。不含事实表、提示词、真因。
  INDEX.md        全部运行的索引：分类、AC@1/3/5、MRR@5、与该运行自己官方汇总的对账结果、来源路径。
  registry.yaml   登记表（人维护）：论文里引用的每个指标 = 哪几次运行、什么角色；另有 paper_gaps（论文稿里对不上运行的行）。
  numbers.json    冻结的登记项数字，只由 compute.py --write 生成。
  compute.py      从 runs/ 重算登记项并与 numbers.json 逐项核对（--check）；输出论文格式的表（--markdown）。
  paper_check.py  论文稿（paper/main.tex）两张表里的数字 ↔ 冻结运行的自动对账，报告写在 PAPER_CHECK.md。

约定：
  - 指标算法单源在 delta_rca/eval/stage3_route_eval.py（_score / score_slices），这里不另写尺子；v1 的名字归一
    （Pod 名 → 服务名）与 Active-RCA 的「候选编号 → 假设实体」重建照 v1 打分器（scripts/run_eval_30.py::score）的规则；
  - 真因只在重算时由评价侧读取（delta_rca.eval.common.BARO_RECORDS），不落进本目录；
  - 脚本只输出集合级数字，不打印逐案案号与真因；
  - 运行时算法代码（stage0_catalog / stage1_nomination / stage2_distill / stage3_rerank、policy.py、adapter.py）不得引用本目录
    （锁在 tests/test_paper_results.py）。
"""
