# 消融数据（六底座 × 四行消融；写论文时查这一份）

> 数字全部由 `ablation_table.py` 从登记表 `registry.yaml` 重算得出，与 `numbers.json` 逐格核对；**不要手改**——改表先改登记表或脚本，再跑 `--write`（`--check` 核对是否过期）。
> 分母 142 案；登记项 131 条；台账截至 2026-12-10。主表见 `MAIN_RESULTS.md`。

## 1. 怎么读

- 对照 = 同一底座上的完整方法（主表里我们的方法那一格）。每个底座块 5 行：完整方法 + 四行消融。
- Δ = 消融臂 − 完整方法；负 = 去掉后变差。重读是加法，Δ 为正表示重读更高。
- 百分比 = 案数 ÷ 分母，一位小数；百分点 = 两个百分比之差；多遍运行先按逐次运行取均值再换算。
- 配对统计：消融臂的每一遍与完整方法的每一遍两两配对，逐案比 AC@1，不一致的案上做双侧精确检验。单对给一个 p；多对给 p 的范围和显著的配对数（p < 0.05 的对数 / 总对数），不折算成一个「显著 / 不显著」的标签。
- 消融表不做「最优加粗」；完整方法一行加粗行名作参照。

四行消融各动的是什么：

- **去模型读表判读（零 LLM）**：检验「判读」这一环——零 LLM，直接用上游分数出榜。
- **原始序列直喂**：检验「测量」这一环——去代码测量，原始监控序列直接给模型。
- **裸表排序**：检验「读法」这一环——去判读脚手架（判决段 + 判读原则）。
- **重读（带第一遍答案）**：检验「重读」这一环——带第一遍答案把同一份材料再读一遍。

## 2. 消融表（论文口径：百分比，%）

| 变体 | AC@1 | AC@3 | AC@5 | 变体 | AC@1 | AC@3 | AC@5 |
|---|--:|--:|--:|---|--:|--:|--:|
| *MiniMax-M3* | | | | *Qwen3.5-Plus* | | | |
| **完整方法（我们的方法）** | 82.6 | 93.0 | 95.2 | **完整方法（我们的方法）** | 75.0 | 90.0 | 94.0 |
| 去模型读表判读（零 LLM） | 53.5 | 70.4 | 82.4 | 去模型读表判读（零 LLM） | 52.1 | 70.4 | 82.4 |
| 原始序列直喂 | 61.3 | 79.6 | 85.9 | 原始序列直喂 | 57.7 | 79.6 | 88.7 |
| 裸表排序 | 71.5 | 87.3 | 94.0 | 裸表排序 | 72.9 | 85.2 | 92.6 |
| 重读（带第一遍答案） | 83.1 | 91.5 | 95.1 | 重读（带第一遍答案） | 78.4 | 91.8 | 94.4 |
| *MiniMax-M3.1-Flash* | | | | *Qwen3.5-Flash* | | | |
| **完整方法（我们的方法）** | 80.3 | 90.8 | 93.0 | **完整方法（我们的方法）** | 77.5 | 90.1 | 93.7 |
| 去模型读表判读（零 LLM） | 52.8 | 71.1 | 81.0 | 去模型读表判读（零 LLM） | 52.1 | 70.4 | 80.3 |
| 原始序列直喂 | 66.9 | 83.8 | 86.6 | 原始序列直喂 | 54.2 | 63.4 | 78.2 |
| 裸表排序 | 63.4 | 85.9 | 95.1 | 裸表排序 | 71.1 | 85.9 | 89.4 |
| 重读（带第一遍答案） | 76.1 | 90.8 | 95.1 | 重读（带第一遍答案） | 75.4 | 88.7 | 93.7 |
| *DeepSeek-V4.1-Flash* | | | | *GPT-5.6-Terra* | | | |
| **完整方法（我们的方法）** | 79.6 | 92.1 | 96.0 | **完整方法（我们的方法）** | 78.2 | 90.1 | 95.1 |
| 去模型读表判读（零 LLM） | 52.1 | 71.1 | 81.7 | 去模型读表判读（零 LLM） | 52.1 | 69.7 | 80.3 |
| 原始序列直喂 | 64.1 | 82.4 | 87.3 | 原始序列直喂 | 67.6 | 86.6 | 88.0 |
| 裸表排序 | 74.6 | 86.6 | 91.9 | 裸表排序 | 63.4 | 85.9 | 92.3 |
| 重读（带第一遍答案） | 79.3 | 92.3 | 95.8 | 重读（带第一遍答案） | 77.2 | 89.9 | 95.1 |

## 3. 消融表（案数核对；多遍运行给精确均值）

| 变体 | AC@1 | AC@3 | AC@5 | 变体 | AC@1 | AC@3 | AC@5 |
|---|--:|--:|--:|---|--:|--:|--:|
| *MiniMax-M3* | | | | *Qwen3.5-Plus* | | | |
| **完整方法（我们的方法）** | 117.25 | 132 | 135.25 | **完整方法（我们的方法）** | 106.5 | 127.75 | 133.5 |
| 去模型读表判读（零 LLM） | 76 | 100 | 117 | 去模型读表判读（零 LLM） | 74 | 100 | 117 |
| 原始序列直喂 | 87 | 113 | 122 | 原始序列直喂 | 82 | 113 | 126 |
| 裸表排序 | 101.5 | 124 | 133.5 | 裸表排序 | 103.5 | 121 | 131.5 |
| 重读（带第一遍答案） | 118 | 130 | 135 | 重读（带第一遍答案） | 111.33 | 130.33 | 134 |
| *MiniMax-M3.1-Flash* | | | | *Qwen3.5-Flash* | | | |
| **完整方法（我们的方法）** | 114 | 129 | 132 | **完整方法（我们的方法）** | 110 | 128 | 133 |
| 去模型读表判读（零 LLM） | 75 | 101 | 115 | 去模型读表判读（零 LLM） | 74 | 100 | 114 |
| 原始序列直喂 | 95 | 119 | 123 | 原始序列直喂 | 77 | 90 | 111 |
| 裸表排序 | 90 | 122 | 135 | 裸表排序 | 101 | 122 | 127 |
| 重读（带第一遍答案） | 108 | 129 | 135 | 重读（带第一遍答案） | 107 | 126 | 133 |
| *DeepSeek-V4.1-Flash* | | | | *GPT-5.6-Terra* | | | |
| **完整方法（我们的方法）** | 113 | 130.75 | 136.25 | **完整方法（我们的方法）** | 111 | 128 | 135 |
| 去模型读表判读（零 LLM） | 74 | 101 | 116 | 去模型读表判读（零 LLM） | 74 | 99 | 114 |
| 原始序列直喂 | 91 | 117 | 124 | 原始序列直喂 | 96 | 123 | 125 |
| 裸表排序 | 106 | 123 | 130.5 | 裸表排序 | 90 | 122 | 131 |
| 重读（带第一遍答案） | 112.67 | 131 | 136 | 重读（带第一遍答案） | 109.67 | 127.67 | 135 |

## 4. ΔAC@1 与配对检验

ΔAC@1（百分点；消融臂 − 完整方法，按两边的均值算）：

| 底座 | 去模型读表判读（零 LLM） | 原始序列直喂 | 裸表排序 | 重读（带第一遍答案） |
|---|--:|--:|--:|--:|
| MiniMax-M3 | -29.0 | -21.3 | -11.1 | +0.5 |
| MiniMax-M3.1-Flash | -27.5 | -13.4 | -16.9 | -4.2 |
| DeepSeek-V4.1-Flash | -27.5 | -15.5 | -4.9 | -0.2 |
| Qwen3.5-Plus | -22.9 | -17.3 | -2.1 | +3.4 |
| Qwen3.5-Flash | -25.4 | -23.2 | -6.3 | -2.1 |
| GPT-5.6-Terra | -26.1 | -10.6 | -14.8 | -0.9 |

配对 p（单对一个数；多对给范围）：

| 底座 | 去模型读表判读（零 LLM） | 原始序列直喂 | 裸表排序 | 重读（带第一遍答案） |
|---|--:|--:|--:|--:|
| MiniMax-M3 | <0.001 | <0.001 | <0.001–0.090 | 0.118–1.000 |
| MiniMax-M3.1-Flash | <0.001 | 0.003 | <0.001 | 0.146 |
| DeepSeek-V4.1-Flash | <0.001 | <0.001–0.001 | 0.134–0.286 | 0.500–1.000 |
| Qwen3.5-Plus | <0.001 | <0.001–0.001 | 0.265–1.000 | 0.022–0.791 |
| Qwen3.5-Flash | <0.001 | <0.001 | 0.078 | 0.453 |
| GPT-5.6-Terra | <0.001 | 0.028 | <0.001 | 0.031–1.000 |

显著的配对数（p < 0.05 的对数 / 总对数）：

| 底座 | 去模型读表判读（零 LLM） | 原始序列直喂 | 裸表排序 | 重读（带第一遍答案） |
|---|--:|--:|--:|--:|
| MiniMax-M3 | 4 / 4 | 4 / 4 | 7 / 8 | 0 / 12 |
| MiniMax-M3.1-Flash | 1 / 1 | 1 / 1 | 1 / 1 | 0 / 1 |
| DeepSeek-V4.1-Flash | 4 / 4 | 4 / 4 | 0 / 8 | 0 / 12 |
| Qwen3.5-Plus | 4 / 4 | 4 / 4 | 0 / 8 | 1 / 12 |
| Qwen3.5-Flash | 1 / 1 | 1 / 1 | 0 / 1 | 0 / 1 |
| GPT-5.6-Terra | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 3 |

逐底座逐臂的明细：

| 底座 | 消融臂 | 臂 AC@1 | 完整 AC@1 | Δ（案数） | 逐对 Δ 范围（案数） | 配对数 | 负 / 正 / 平 | 显著对数 | p 范围 |
|---|---|--:|--:|--:|---|--:|---|--:|---|
| MiniMax-M3 | 去模型读表判读（零 LLM） | 76 | 117.25 | -41.25 | -44~-38 | 4 | 4 / 0 / 0 | 4 | <0.001 |
| MiniMax-M3 | 原始序列直喂 | 87 | 117.25 | -30.25 | -33~-27 | 4 | 4 / 0 / 0 | 4 | <0.001 |
| MiniMax-M3 | 裸表排序 | 101.5 | 117.25 | -15.75 | -20~-11 | 8 | 8 / 0 / 0 | 7 | <0.001–0.090 |
| MiniMax-M3 | 重读（带第一遍答案） | 118 | 117.25 | +0.75 | -5~7 | 12 | 5 / 7 / 0 | 0 | 0.118–1.000 |
| MiniMax-M3.1-Flash | 去模型读表判读（零 LLM） | 75 | 114 | -39 | -39 | 1 | 1 / 0 / 0 | 1 | <0.001 |
| MiniMax-M3.1-Flash | 原始序列直喂 | 95 | 114 | -19 | -19 | 1 | 1 / 0 / 0 | 1 | 0.003 |
| MiniMax-M3.1-Flash | 裸表排序 | 90 | 114 | -24 | -24 | 1 | 1 / 0 / 0 | 1 | <0.001 |
| MiniMax-M3.1-Flash | 重读（带第一遍答案） | 108 | 114 | -6 | -6 | 1 | 1 / 0 / 0 | 0 | 0.146 |
| DeepSeek-V4.1-Flash | 去模型读表判读（零 LLM） | 74 | 113 | -39 | -40~-38 | 4 | 4 / 0 / 0 | 4 | <0.001 |
| DeepSeek-V4.1-Flash | 原始序列直喂 | 91 | 113 | -22 | -23~-21 | 4 | 4 / 0 / 0 | 4 | <0.001–0.001 |
| DeepSeek-V4.1-Flash | 裸表排序 | 106 | 113 | -7 | -8~-6 | 8 | 8 / 0 / 0 | 0 | 0.134–0.286 |
| DeepSeek-V4.1-Flash | 重读（带第一遍答案） | 112.67 | 113 | -0.33 | -2~1 | 12 | 5 / 2 / 5 | 0 | 0.500–1.000 |
| Qwen3.5-Plus | 去模型读表判读（零 LLM） | 74 | 106.5 | -32.5 | -34~-30 | 4 | 4 / 0 / 0 | 4 | <0.001 |
| Qwen3.5-Plus | 原始序列直喂 | 82 | 106.5 | -24.5 | -26~-22 | 4 | 4 / 0 / 0 | 4 | <0.001–0.001 |
| Qwen3.5-Plus | 裸表排序 | 103.5 | 106.5 | -3 | -7~2 | 8 | 7 / 1 / 0 | 0 | 0.265–1.000 |
| Qwen3.5-Plus | 重读（带第一遍答案） | 111.33 | 106.5 | +4.83 | 2~9 | 12 | 0 / 12 / 0 | 1 | 0.022–0.791 |
| Qwen3.5-Flash | 去模型读表判读（零 LLM） | 74 | 110 | -36 | -36 | 1 | 1 / 0 / 0 | 1 | <0.001 |
| Qwen3.5-Flash | 原始序列直喂 | 77 | 110 | -33 | -33 | 1 | 1 / 0 / 0 | 1 | <0.001 |
| Qwen3.5-Flash | 裸表排序 | 101 | 110 | -9 | -9 | 1 | 1 / 0 / 0 | 0 | 0.078 |
| Qwen3.5-Flash | 重读（带第一遍答案） | 107 | 110 | -3 | -3 | 1 | 1 / 0 / 0 | 0 | 0.453 |
| GPT-5.6-Terra | 去模型读表判读（零 LLM） | 74 | 111 | -37 | -37 | 1 | 1 / 0 / 0 | 1 | <0.001 |
| GPT-5.6-Terra | 原始序列直喂 | 96 | 111 | -15 | -15 | 1 | 1 / 0 / 0 | 1 | 0.028 |
| GPT-5.6-Terra | 裸表排序 | 90 | 111 | -21 | -21 | 1 | 1 / 0 / 0 | 1 | <0.001 |
| GPT-5.6-Terra | 重读（带第一遍答案） | 109.67 | 111 | -1.33 | -6~2 | 3 | 1 / 1 / 1 | 1 | 0.031–1.000 |

「Δ（案数）」与「逐对 Δ 范围」的区别：前者按两边的均值算（多遍时带小数），后者是每一对实际的案数之差。

## 5. 每格出处

| 底座 | 格 | 登记项 | 遍数 | 档位 | AC@1 逐遍 | 复用了什么 | 运行目录 |
|---|---|---|--:|---|---|---|---|
| MiniMax-M3 | 完整方法（我们的方法） | `v8_m3_mm_modelselect_kmax10` | 4 | 不思考 | 120 / 116 / 119 / 114 | — | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10`、`stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r2`、`stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3`、`stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r4` |
| MiniMax-M3 | 去模型读表判读（零 LLM） | `ablation_nofacts` | 1 | 不思考 | 76 | — | `ablation_nofacts_ms4_m3` |
| MiniMax-M3 | 原始序列直喂 | `ablation_raw_feed` | 1 | 不思考 | 87 | `delta_rca/outputs/stage2_telemetry_cache` | `ablation_rawfeed_ms4_m3` |
| MiniMax-M3 | 裸表排序 | `ablation_bare_table` | 2 | 不思考 | 103 / 100 | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3` | `ablation_baretable_ms4_m3`、`ablation_bare_table_ms4_m3_r2` |
| MiniMax-M3 | 重读（带第一遍答案） | `ablation_reread` | 3 | 不思考 | 121 / 118 / 115 | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3` | `ablation_reread_ms4_m3`、`ablation_reread_ms4_m3_r2`、`ablation_reread_ms4_m3_r3` |
| MiniMax-M3.1-Flash | 完整方法（我们的方法） | `v8_m31flash_mm_modelselect_kmax10` | 1 | 低档 | 114 | — | `stage3_m31flash_synth_v8_multimodal_v9_modelselect_kmax10` |
| MiniMax-M3.1-Flash | 去模型读表判读（零 LLM） | `ablation_nofacts_m31flash` | 1 | 不思考 | 75 | — | `ablation_nofacts_m31flash_ms4` |
| MiniMax-M3.1-Flash | 原始序列直喂 | `ablation_raw_feed_m31flash` | 1 | 低档 | 95 | `delta_rca/outputs/stage2_telemetry_cache_synth_v8` | `ablation_raw_feed_m31flash_ms4` |
| MiniMax-M3.1-Flash | 裸表排序 | `ablation_bare_table_m31flash` | 1 | 低档 | 90 | `stage3_m31flash_synth_v8_multimodal_v9_modelselect_kmax10` | `ablation_bare_table_m31flash_ms4` |
| MiniMax-M3.1-Flash | 重读（带第一遍答案） | `ablation_reread_m31flash` | 1 | 低档 | 108 | `stage3_m31flash_synth_v8_multimodal_v9_modelselect_kmax10` | `ablation_reread_m31flash_ms4` |
| DeepSeek-V4.1-Flash | 完整方法（我们的方法） | `v8_ds_flash_mm_modelselect_kmax10` | 4 | 不思考 | 112 / 113 / 113 / 114 | — | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10`、`stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2`、`stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r3`、`stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r4` |
| DeepSeek-V4.1-Flash | 去模型读表判读（零 LLM） | `ablation_nofacts_ds` | 1 | 不思考 | 74 | — | `ablation_nofacts_ds_ms4` |
| DeepSeek-V4.1-Flash | 原始序列直喂 | `ablation_raw_feed_ds` | 1 | 不思考 | 91 | `delta_rca/outputs/stage2_telemetry_cache_synth_v8` | `ablation_rawfeed_ds_ms4` |
| DeepSeek-V4.1-Flash | 裸表排序 | `ablation_bare_table_ds` | 2 | 不思考 | 106 / 106 | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2` | `ablation_bare_table_ds_ms4`、`ablation_bare_table_ds_ms4_r2` |
| DeepSeek-V4.1-Flash | 重读（带第一遍答案） | `ablation_reread_ds` | 3 | 不思考 | 112 / 113 / 113 | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2` | `ablation_reread_ds_ms4`、`ablation_reread_ds_ms4_r2`、`ablation_reread_ds_ms4_r3` |
| Qwen3.5-Plus | 完整方法（我们的方法） | `v8_qwen_plus_mm_modelselect_kmax10` | 4 | 不思考 | 108 / 104 / 107 / 107 | — | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10`、`stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r2`、`stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3`、`stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r4` |
| Qwen3.5-Plus | 去模型读表判读（零 LLM） | `ablation_nofacts_qwen` | 1 | 不思考 | 74 | — | `ablation_nofacts_qwen_ms4` |
| Qwen3.5-Plus | 原始序列直喂 | `ablation_raw_feed_qwen` | 1 | 不思考 | 82 | `delta_rca/outputs/stage2_telemetry_cache_synth_v8` | `ablation_rawfeed_qwen_ms4` |
| Qwen3.5-Plus | 裸表排序 | `ablation_bare_table_qwen` | 2 | 不思考 | 101 / 106 | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3` | `ablation_bare_table_qwen_ms4`、`ablation_bare_table_qwen_ms4_r2` |
| Qwen3.5-Plus | 重读（带第一遍答案） | `ablation_reread_qwen` | 3 | 不思考 | 110 / 113 / 111 | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3` | `ablation_reread_qwen_ms4`、`ablation_reread_qwen_ms4_r2`、`ablation_reread_qwen_ms4_r3` |
| Qwen3.5-Flash | 完整方法（我们的方法） | `v8_qwen35flash_mm_modelselect_kmax10` | 1 | 不思考 | 110 | — | `stage3_qwen35flash_synth_v8_multimodal_v9_modelselect_kmax10` |
| Qwen3.5-Flash | 去模型读表判读（零 LLM） | `ablation_nofacts_qwen35flash` | 1 | 不思考 | 74 | — | `ablation_nofacts_qwen35flash_ms4` |
| Qwen3.5-Flash | 原始序列直喂 | `ablation_raw_feed_qwen35flash` | 1 | 不思考 | 77 | `delta_rca/outputs/stage2_telemetry_cache_synth_v8` | `ablation_raw_feed_qwen35flash_ms4` |
| Qwen3.5-Flash | 裸表排序 | `ablation_bare_table_qwen35flash` | 1 | 不思考 | 101 | `stage3_qwen35flash_synth_v8_multimodal_v9_modelselect_kmax10` | `ablation_bare_table_qwen35flash_ms4` |
| Qwen3.5-Flash | 重读（带第一遍答案） | `ablation_reread_qwen35flash` | 1 | 不思考 | 107 | `stage3_qwen35flash_synth_v8_multimodal_v9_modelselect_kmax10` | `ablation_reread_qwen35flash_ms4` |
| GPT-5.6-Terra | 完整方法（我们的方法） | `v8_gpt_terra_mm_modelselect_kmax10` | 1 | suppress 档 | 111 | — | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` |
| GPT-5.6-Terra | 去模型读表判读（零 LLM） | `ablation_nofacts_gpt56` | 1 | 不思考 | 74 | — | `ablation_nofacts_gpt56_ms4` |
| GPT-5.6-Terra | 原始序列直喂 | `ablation_raw_feed_gpt56` | 1 | suppress 档 | 96 | `delta_rca/outputs/stage2_telemetry_cache_synth_v8` | `ablation_rawfeed_gpt56_ms4` |
| GPT-5.6-Terra | 裸表排序 | `ablation_bare_table_gpt56` | 1 | suppress 档 | 90 | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` | `ablation_bare_table_gpt56_ms4` |
| GPT-5.6-Terra | 重读（带第一遍答案） | `ablation_reread_gpt56` | 3 | suppress 档 | 113 / 105 / 111 | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` | `ablation_reread_gpt56_ms4`、`ablation_reread_gpt56_ms4_r2`、`ablation_reread_gpt56_ms4_r3` |

## 6. 派生量（每行消融跨六个底座的汇总）

按未取整的案数算、最后才取一位小数。「显著对数」= p < 0.05 的配对数。

| 消融臂 | 检验的环节 | ΔAC@1 范围（百分点） | 六底座均值 Δ | 配对合计（负 / 正 / 平） | 显著对数 | p 范围 | 各底座的显著配对数 |
|---|---|--:|--:|---|--:|---|---|
| 去模型读表判读（零 LLM） | 判读 | -29.0 ~ -22.9 | -26.4 | 15 / 0 / 0（共 15 对） | 15 | <0.001 | MiniMax-M3 4/4、MiniMax-M3.1-Flash 1/1、DeepSeek-V4.1-Flash 4/4、Qwen3.5-Plus 4/4、Qwen3.5-Flash 1/1、GPT-5.6-Terra 1/1 |
| 原始序列直喂 | 测量 | -23.2 ~ -10.6 | -16.9 | 15 / 0 / 0（共 15 对） | 15 | <0.001–0.028 | MiniMax-M3 4/4、MiniMax-M3.1-Flash 1/1、DeepSeek-V4.1-Flash 4/4、Qwen3.5-Plus 4/4、Qwen3.5-Flash 1/1、GPT-5.6-Terra 1/1 |
| 裸表排序 | 读法 | -16.9 ~ -2.1 | -9.4 | 26 / 1 / 0（共 27 对） | 9 | <0.001–1.000 | MiniMax-M3 7/8、MiniMax-M3.1-Flash 1/1、DeepSeek-V4.1-Flash 0/8、Qwen3.5-Plus 0/8、Qwen3.5-Flash 0/1、GPT-5.6-Terra 1/1 |
| 重读（带第一遍答案） | 重读 | -4.2 ~ +3.4 | -0.6 | 13 / 22 / 6（共 41 对） | 2 | 0.022–1.000 | MiniMax-M3 0/12、MiniMax-M3.1-Flash 0/1、DeepSeek-V4.1-Flash 0/12、Qwen3.5-Plus 1/12、Qwen3.5-Flash 0/1、GPT-5.6-Terra 1/3 |

## 7. 口径事实

- 完整方法的遍数：MiniMax-M3 4 遍、MiniMax-M3.1-Flash 1 遍、DeepSeek-V4.1-Flash 4 遍、Qwen3.5-Plus 4 遍、Qwen3.5-Flash 1 遍、GPT-5.6-Terra 1 遍。
- **去模型读表判读（零 LLM）**的遍数：MiniMax-M3 1 遍、MiniMax-M3.1-Flash 1 遍、DeepSeek-V4.1-Flash 1 遍、Qwen3.5-Plus 1 遍、Qwen3.5-Flash 1 遍、GPT-5.6-Terra 1 遍。
- **原始序列直喂**的遍数：MiniMax-M3 1 遍、MiniMax-M3.1-Flash 1 遍、DeepSeek-V4.1-Flash 1 遍、Qwen3.5-Plus 1 遍、Qwen3.5-Flash 1 遍、GPT-5.6-Terra 1 遍。
- **裸表排序**的遍数：MiniMax-M3 2 遍、MiniMax-M3.1-Flash 1 遍、DeepSeek-V4.1-Flash 2 遍、Qwen3.5-Plus 2 遍、Qwen3.5-Flash 1 遍、GPT-5.6-Terra 1 遍。
- **重读（带第一遍答案）**的遍数：MiniMax-M3 3 遍、MiniMax-M3.1-Flash 1 遍、DeepSeek-V4.1-Flash 3 遍、Qwen3.5-Plus 3 遍、Qwen3.5-Flash 1 遍、GPT-5.6-Terra 3 遍。
- 遍数不一（1~3 遍），表里都取均值；配对数因此随底座不同（单遍对单遍只有 1 对，三遍对四遍有 12 对）。单次运行有 ±5 案的随机波动（AGENTS.md 硬性纪律 6）。
- 原始序列直喂臂读的缓存：`delta_rca/outputs/stage2_telemetry_cache`（MiniMax-M3）；`delta_rca/outputs/stage2_telemetry_cache_synth_v8`（MiniMax-M3.1-Flash、DeepSeek-V4.1-Flash、Qwen3.5-Plus、Qwen3.5-Flash、GPT-5.6-Terra）。
- 裸表与重读两臂复用某一次正式运行的产物：裸表用它的表，重读用它的第一遍答案（各遍复用了哪一次见第 5 节），所以这两臂的遍与遍之间只有模型判读那一步不同。
- 重读是加法不是减法：Δ 为正表示重读比完整方法高。
- 只有这四行进了最终消融表（用户 2026-12-11/12 逐行确认）；其余实验臂（选栏、不分流等）留档在 `delta_rca/ablations/CATALOG.md`，不入表。

**没做的**：

- 只对 AC@1 做了配对检验；AC@3 / AC@5 只有均值。
- 表里没有显著性星号；p 与显著配对数在第 4 节的矩阵里。

## 8. 相关文件

- LaTeX 表与排版预览：`paper/notes/_ablation_table_six_backbones_preview.{tex,pdf}`（第 1 页消融表，第 2 页 Δ、p 与显著配对数的矩阵）。
- 生成器：`delta_rca/paper_results/ablation_table.py`（本文件与 LaTeX 表都由它出）；主表见 `MAIN_RESULTS.md`。
- 消融目录（机制读数、逐批结算、留档的实验臂）：`delta_rca/ablations/CATALOG.md`。
