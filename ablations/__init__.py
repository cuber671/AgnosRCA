"""消融模块的存放目录（delta_rca/ablations；2026-12-10 用户新增）。

只放「为消融实验而存在」的模块：单变量关掉 / 换掉正式路径里某个部件的对照实现（如单分支路由、
按行去重口径、去掉某栏、换行序），与对照实验的驱动入口。约定：

- 每个消融模块自带模块头说明：消融什么、与正式路径差在哪、对应的批次记录在 README 哪一节；
- 与正式路径同一套纪律：GT 盲、零系统硬编码、零业务阈值、fail-fast、浮点与秒数不回流代码；
- **正式主线路径不得导入本目录**（运行时算法代码 stage0_catalog / stage1_nomination / stage2_distill /
  stage3_rerank 与 policy.py / adapter.py 出现对 `delta_rca.ablations` 的任何引用即触发单测失败，
  锁在 tests/test_ablations_dir.py）；消融入口只允许从 eval/ 侧脚本或驱动参数显式进入；
- 消融模块的实测结论照常写进 README 批次记录；被正式版采纳的部件移出本目录、留在正式路径单源里。
"""
