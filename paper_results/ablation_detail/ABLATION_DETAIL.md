# 消融的损失分解与重读配对（142 案；2026-12-13）

数据记录，只有表与口径事实。来源：`ablation_table.build()`（登记表 + 冻结材料），本文件 `--write` 重算。

口径事实：

- 完整方法与各消融臂的 AC@1 / AC@3 都是逐次运行取均值（不取整），所以带小数。
- 损失 = 完整方法 AC@1 − 本行 AC@1（正 = 去掉后变差）。
- 损失分解（恒等式，逐行核对相加相等）：掉出前三 = 完整 AC@3 − 本行 AC@3；进了前三没点准 = 完整 (AC@1 − AC@3) − 本行 (AC@1 − AC@3)。
- 「逐对差值范围」= 本行每一遍与完整方法每一遍两两配对的损失（案数）的最小~最大；「显著」= 双侧精确检验 p < 0.05 的配对数 / 配对数。
- 重读不进本分解：它是加法（带第一遍答案再读一遍），差值为正表示重读更高。
- 重读的配对（2026-12-14 用户裁定）：每一遍重读只跟它出发的那一遍完整方法配对，差值 = 重读那一遍 − 出发那一遍；「其余各遍相对它的差」= 同一个方法重复跑时，其余几遍落在出发那一遍的哪里（基线波动）。两两全配的旧口径存档在 ④。

## ① 前三行消融的 AC@1 损失分解（案数）

| 底座 | 消融 | 本行 AC@1 | 本行 AC@3 | 损失 | 其中：掉出前三 | 其中：进了前三没点准 | 逐对差值范围 | 显著对数 |
|---|---|--:|--:|--:|--:|--:|---|---|
| MiniMax-M3 | 去模型读表判读（零 LLM） | 76 | 100 | 41.25 | 32 | 9.25 | 38~44 | 4 / 4 |
| MiniMax-M3 | 原始序列直喂 | 87 | 113 | 30.25 | 19 | 11.25 | 27~33 | 4 / 4 |
| MiniMax-M3 | 裸表排序 | 101.5 | 124 | 15.75 | 8 | 7.75 | 11~20 | 7 / 8 |
| MiniMax-M3.1-Flash | 去模型读表判读（零 LLM） | 75 | 101 | 39 | 28 | 11 | 39~39 | 1 / 1 |
| MiniMax-M3.1-Flash | 原始序列直喂 | 95 | 119 | 19 | 10 | 9 | 19~19 | 1 / 1 |
| MiniMax-M3.1-Flash | 裸表排序 | 90 | 122 | 24 | 7 | 17 | 24~24 | 1 / 1 |
| DeepSeek-V4.1-Flash | 去模型读表判读（零 LLM） | 74 | 101 | 39 | 29.75 | 9.25 | 38~40 | 4 / 4 |
| DeepSeek-V4.1-Flash | 原始序列直喂 | 91 | 117 | 22 | 13.75 | 8.25 | 21~23 | 4 / 4 |
| DeepSeek-V4.1-Flash | 裸表排序 | 106 | 123 | 7 | 7.75 | -0.75 | 6~8 | 0 / 8 |
| Qwen3.5-Plus | 去模型读表判读（零 LLM） | 74 | 100 | 32.5 | 27.75 | 4.75 | 30~34 | 4 / 4 |
| Qwen3.5-Plus | 原始序列直喂 | 82 | 113 | 24.5 | 14.75 | 9.75 | 22~26 | 4 / 4 |
| Qwen3.5-Plus | 裸表排序 | 103.5 | 121 | 3 | 6.75 | -3.75 | -2~7 | 0 / 8 |
| Qwen3.5-Flash | 去模型读表判读（零 LLM） | 74 | 100 | 36 | 28 | 8 | 36~36 | 1 / 1 |
| Qwen3.5-Flash | 原始序列直喂 | 77 | 90 | 33 | 38 | -5 | 33~33 | 1 / 1 |
| Qwen3.5-Flash | 裸表排序 | 101 | 122 | 9 | 6 | 3 | 9~9 | 0 / 1 |
| GPT-5.6-Terra | 去模型读表判读（零 LLM） | 74 | 99 | 37 | 29 | 8 | 37~37 | 1 / 1 |
| GPT-5.6-Terra | 原始序列直喂 | 96 | 123 | 15 | 5 | 10 | 15~15 | 1 / 1 |
| GPT-5.6-Terra | 裸表排序 | 90 | 122 | 21 | 6 | 15 | 21~21 | 1 / 1 |

## ② 重读的配对（差值 = 重读那一遍 − 它出发的完整方法那一遍，案数）

| 底座 | 重读运行 | 出发的完整方法运行 | 差值 | p |
|---|---|---|--:|--:|
| MiniMax-M3 | `ablation_reread_ms4_m3` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3` | +2 | 0.774 |
| MiniMax-M3 | `ablation_reread_ms4_m3_r2` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3` | -1 | 1.000 |
| MiniMax-M3 | `ablation_reread_ms4_m3_r3` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3` | -4 | 0.388 |
| MiniMax-M3.1-Flash | `ablation_reread_m31flash_ms4` | `stage3_m31flash_synth_v8_multimodal_v9_modelselect_kmax10` | -6 | 0.146 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2` | -1 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4_r2` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2` | 0 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4_r3` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2` | 0 | 1.000 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3` | +3 | 0.607 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4_r2` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3` | +6 | 0.146 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4_r3` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3` | +4 | 0.424 |
| Qwen3.5-Flash | `ablation_reread_qwen35flash_ms4` | `stage3_qwen35flash_synth_v8_multimodal_v9_modelselect_kmax10` | -3 | 0.453 |
| GPT-5.6-Terra | `ablation_reread_gpt56_ms4` | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` | +2 | 0.727 |
| GPT-5.6-Terra | `ablation_reread_gpt56_ms4_r2` | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` | -6 | 0.031 |
| GPT-5.6-Terra | `ablation_reread_gpt56_ms4_r3` | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` | 0 | 1.000 |

## ③ 重读按底座汇总（相对出发的那一遍）

| 底座 | 完整 AC@1（逐遍） | 出发的那一遍 | 重读 AC@1（逐遍） | 其余各遍相对出发那一遍的差 | 重读各遍相对出发那一遍的差 | 平均变化 | 配对数 | 负 / 正 / 平 | 显著对数 |
|---|---|--:|---|---|---|--:|--:|---|---|
| MiniMax-M3 | 120 / 116 / 119 / 114 | 119 | 121 / 118 / 115 | +1 / -3 / -5 | +2 / -1 / -4 | -1.00 | 3 | 2 / 1 / 0 | 0 / 3 |
| MiniMax-M3.1-Flash | 114 | 114 | 108 | （无） | -6 | -6.00 | 1 | 1 / 0 / 0 | 0 / 1 |
| DeepSeek-V4.1-Flash | 112 / 113 / 113 / 114 | 113 | 112 / 113 / 113 | -1 / 0 / +1 | -1 / 0 / 0 | -0.33 | 3 | 1 / 0 / 2 | 0 / 3 |
| Qwen3.5-Plus | 108 / 104 / 107 / 107 | 107 | 110 / 113 / 111 | +1 / -3 / 0 | +3 / +6 / +4 | +4.33 | 3 | 0 / 3 / 0 | 0 / 3 |
| Qwen3.5-Flash | 110 | 110 | 107 | （无） | -3 | -3.00 | 1 | 1 / 0 / 0 | 0 / 1 |
| GPT-5.6-Terra | 111 | 111 | 113 / 105 / 111 | （无） | +2 / -6 / 0 | -1.33 | 3 | 1 / 1 / 1 | 1 / 3 |
| 合计 | | | | | | | 14 | 6 / 5 / 3 | 1 / 14 |

合计差值范围：-6~+6；平均变化按底座：-6.00~+4.33。

## ④ 重读与完整方法每一遍两两全配（2026-12-14 之前的口径；存档，论文不用）

| 底座 | 重读运行 | 完整方法运行 | 差值 | p |
|---|---|---|--:|--:|
| MiniMax-M3 | `ablation_reread_ms4_m3` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10` | +1 | 1.000 |
| MiniMax-M3 | `ablation_reread_ms4_m3` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r2` | +5 | 0.302 |
| MiniMax-M3 | `ablation_reread_ms4_m3` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3` | +2 | 0.774 |
| MiniMax-M3 | `ablation_reread_ms4_m3` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r4` | +7 | 0.118 |
| MiniMax-M3 | `ablation_reread_ms4_m3_r2` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10` | -2 | 0.791 |
| MiniMax-M3 | `ablation_reread_ms4_m3_r2` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r2` | +2 | 0.774 |
| MiniMax-M3 | `ablation_reread_ms4_m3_r2` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3` | -1 | 1.000 |
| MiniMax-M3 | `ablation_reread_ms4_m3_r2` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r4` | +4 | 0.454 |
| MiniMax-M3 | `ablation_reread_ms4_m3_r3` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10` | -5 | 0.359 |
| MiniMax-M3 | `ablation_reread_ms4_m3_r3` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r2` | -1 | 1.000 |
| MiniMax-M3 | `ablation_reread_ms4_m3_r3` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3` | -4 | 0.388 |
| MiniMax-M3 | `ablation_reread_ms4_m3_r3` | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r4` | +1 | 1.000 |
| MiniMax-M3.1-Flash | `ablation_reread_m31flash_ms4` | `stage3_m31flash_synth_v8_multimodal_v9_modelselect_kmax10` | -6 | 0.146 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10` | 0 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2` | -1 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r3` | -1 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r4` | -2 | 0.500 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4_r2` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10` | +1 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4_r2` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2` | 0 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4_r2` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r3` | 0 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4_r2` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r4` | -1 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4_r3` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10` | +1 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4_r3` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2` | 0 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4_r3` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r3` | 0 | 1.000 |
| DeepSeek-V4.1-Flash | `ablation_reread_ds_ms4_r3` | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r4` | -1 | 1.000 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10` | +2 | 0.791 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r2` | +6 | 0.210 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3` | +3 | 0.607 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r4` | +3 | 0.581 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4_r2` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10` | +5 | 0.227 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4_r2` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r2` | +9 | 0.022 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4_r2` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3` | +6 | 0.146 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4_r2` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r4` | +6 | 0.180 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4_r3` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10` | +3 | 0.629 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4_r3` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r2` | +7 | 0.118 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4_r3` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3` | +4 | 0.424 |
| Qwen3.5-Plus | `ablation_reread_qwen_ms4_r3` | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r4` | +4 | 0.454 |
| Qwen3.5-Flash | `ablation_reread_qwen35flash_ms4` | `stage3_qwen35flash_synth_v8_multimodal_v9_modelselect_kmax10` | -3 | 0.453 |
| GPT-5.6-Terra | `ablation_reread_gpt56_ms4` | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` | +2 | 0.727 |
| GPT-5.6-Terra | `ablation_reread_gpt56_ms4_r2` | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` | -6 | 0.031 |
| GPT-5.6-Terra | `ablation_reread_gpt56_ms4_r3` | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` | 0 | 1.000 |

