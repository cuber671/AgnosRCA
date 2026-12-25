# 主实验数据（六底座主表；写论文时查这一份）

> 数字全部由 `main_table.py` 从登记表 `registry.yaml` 重算得出，与 `numbers.json` 逐格核对；**不要手改**——改表先改登记表或脚本，再跑 `--write`（`--check` 核对是否过期）。
> 分母 142 案；登记项 131 条；台账截至 2026-12-10。

## 1. 怎么读

- 结构：统计方法 8 条只列一次（不调 LLM，与底座无关）；六个底座各一块，每块 8 条 LLM 基线加我们的方法，三个指标 AC@1 / AC@3 / AC@5。左右两栏方法顺序相同，同一行可以横着比一个方法跨底座的表现。
- 第 2 节是论文口径（百分比，一位小数）；第 3 节是案数核对表（多遍运行给精确均值）。
- **粗体** = 该块该指标最优；次优不标。
- 百分比 = 案数 ÷ 分母；多遍运行先按逐次运行取均值再换算百分比（不先用取过一位小数的均值）。

## 2. 主表（论文口径：百分比，%）

| 方法 | AC@1 | AC@3 | AC@5 | 方法 | AC@1 | AC@3 | AC@5 |
|---|--:|--:|--:|---|--:|--:|--:|
| *统计方法（不调 LLM，与底座无关，只列一次）* | | | | | | | |
| BARO | 28.9 | **62.0** | **70.4** | EasyRCA | 4.2 | 15.5 | 15.5 |
| PyRCA | **45.1** | 59.9 | 64.8 | TraceRCA | 15.5 | 22.5 | 25.4 |
| CausalRCA | 4.2 | 26.8 | 46.5 | Nezha | 10.6 | 42.3 | 61.3 |
| MicroRank | 8.5 | 23.9 | 23.9 | RCD | 9.2 | 25.4 | 51.4 |
| *MiniMax-M3* | | | | *Qwen3.5-Plus* | | | |
| Zero-shot | 49.3 | 64.1 | 75.4 | Zero-shot | 41.5 | 59.2 | 71.8 |
| CoT prompting | 28.9 | 61.3 | 81.7 | CoT prompting | 17.6 | 49.3 | 78.9 |
| Few-shot | 43.0 | 72.5 | 83.1 | Few-shot | 14.8 | 38.0 | 61.3 |
| ReAct | 39.4 | 69.7 | 80.3 | ReAct | 49.3 | 73.9 | 81.7 |
| mABC | 35.2 | 61.3 | 77.5 | mABC | 36.6 | 69.0 | 82.4 |
| MicroRCA-Agent | 21.8 | 51.4 | 69.0 | MicroRCA-Agent | 14.8 | 43.0 | 59.2 |
| TrioXpert | 37.3 | 61.3 | 73.2 | TrioXpert | 36.6 | 65.5 | 79.6 |
| DecompRCA | 47.9 | 71.8 | 76.8 | DecompRCA | 48.6 | 75.4 | 78.2 |
| **delta_rca (ours)** | **82.6** | **93.0** | **95.2** | **delta_rca (ours)** | **75.0** | **90.0** | **94.0** |
| *MiniMax-M3.1-Flash* | | | | *Qwen3.5-Flash* | | | |
| Zero-shot | 47.2 | 64.8 | 78.2 | Zero-shot | 26.8 | 50.7 | 67.6 |
| CoT prompting | 26.1 | 48.6 | 68.3 | CoT prompting | 10.6 | 45.1 | 73.2 |
| Few-shot | 34.5 | 64.1 | 76.8 | Few-shot | 34.5 | 54.2 | 74.6 |
| ReAct | 45.1 | 70.4 | 79.6 | ReAct | 23.2 | 66.2 | 76.8 |
| mABC | 38.0 | 60.6 | 80.3 | mABC | 21.8 | 57.7 | 81.7 |
| MicroRCA-Agent | 25.4 | 49.3 | 64.8 | MicroRCA-Agent | 32.4 | 55.6 | 69.0 |
| TrioXpert | 38.7 | 59.9 | 72.5 | TrioXpert | 30.3 | 62.0 | 72.5 |
| DecompRCA | 44.4 | 73.2 | 76.1 | DecompRCA | 45.1 | 72.5 | 76.8 |
| **delta_rca (ours)** | **80.3** | **90.8** | **93.0** | **delta_rca (ours)** | **77.5** | **90.1** | **93.7** |
| *DeepSeek-V4.1-Flash* | | | | *GPT-5.6-Terra* | | | |
| Zero-shot | 58.5 | 66.2 | 75.4 | Zero-shot | 35.9 | 54.2 | 77.5 |
| CoT prompting | 46.5 | 73.2 | 84.5 | CoT prompting | 35.2 | 61.3 | 80.3 |
| Few-shot | 47.2 | 55.6 | 71.8 | Few-shot | 34.5 | 69.0 | 83.1 |
| ReAct | 39.4 | 52.8 | 70.4 | ReAct | 50.7 | 76.1 | 83.1 |
| mABC | 51.4 | 77.5 | 84.5 | mABC | 46.5 | 73.9 | 83.1 |
| MicroRCA-Agent | 26.1 | 47.2 | 60.6 | MicroRCA-Agent | 41.5 | 58.5 | 70.4 |
| TrioXpert | 31.7 | 64.8 | 79.6 | TrioXpert | 40.1 | 63.4 | 74.6 |
| DecompRCA | 47.2 | 73.2 | 76.8 | DecompRCA | 36.3 | 64.4 | 76.1 |
| **delta_rca (ours)** | **79.6** | **92.1** | **96.0** | **delta_rca (ours)** | **78.2** | **90.1** | **95.1** |

## 3. 主表（案数核对；多遍运行给精确均值）

| 方法 | AC@1 | AC@3 | AC@5 | 方法 | AC@1 | AC@3 | AC@5 |
|---|--:|--:|--:|---|--:|--:|--:|
| *统计方法（不调 LLM，与底座无关，只列一次）* | | | | | | | |
| BARO | 41 | **88** | **100** | EasyRCA | 6 | 22 | 22 |
| PyRCA | **64** | 85 | 92 | TraceRCA | 22 | 32 | 36 |
| CausalRCA | 6 | 38 | 66 | Nezha | 15 | 60 | 87 |
| MicroRank | 12 | 34 | 34 | RCD | 13 | 36 | 73 |
| *MiniMax-M3* | | | | *Qwen3.5-Plus* | | | |
| Zero-shot | 70 | 91 | 107 | Zero-shot | 59 | 84 | 102 |
| CoT prompting | 41 | 87 | 116 | CoT prompting | 25 | 70 | 112 |
| Few-shot | 61 | 103 | 118 | Few-shot | 21 | 54 | 87 |
| ReAct | 56 | 99 | 114 | ReAct | 70 | 105 | 116 |
| mABC | 50 | 87 | 110 | mABC | 52 | 98 | 117 |
| MicroRCA-Agent | 31 | 73 | 98 | MicroRCA-Agent | 21 | 61 | 84 |
| TrioXpert | 53 | 87 | 104 | TrioXpert | 52 | 93 | 113 |
| DecompRCA | 68 | 102 | 109 | DecompRCA | 69 | 107 | 111 |
| **delta_rca (ours)** | **117.25** | **132** | **135.25** | **delta_rca (ours)** | **106.5** | **127.75** | **133.5** |
| *MiniMax-M3.1-Flash* | | | | *Qwen3.5-Flash* | | | |
| Zero-shot | 67 | 92 | 111 | Zero-shot | 38 | 72 | 96 |
| CoT prompting | 37 | 69 | 97 | CoT prompting | 15 | 64 | 104 |
| Few-shot | 49 | 91 | 109 | Few-shot | 49 | 77 | 106 |
| ReAct | 64 | 100 | 113 | ReAct | 33 | 94 | 109 |
| mABC | 54 | 86 | 114 | mABC | 31 | 82 | 116 |
| MicroRCA-Agent | 36 | 70 | 92 | MicroRCA-Agent | 46 | 79 | 98 |
| TrioXpert | 55 | 85 | 103 | TrioXpert | 43 | 88 | 103 |
| DecompRCA | 63 | 104 | 108 | DecompRCA | 64 | 103 | 109 |
| **delta_rca (ours)** | **114** | **129** | **132** | **delta_rca (ours)** | **110** | **128** | **133** |
| *DeepSeek-V4.1-Flash* | | | | *GPT-5.6-Terra* | | | |
| Zero-shot | 83 | 94 | 107 | Zero-shot | 51 | 77 | 110 |
| CoT prompting | 66 | 104 | 120 | CoT prompting | 50 | 87 | 114 |
| Few-shot | 67 | 79 | 102 | Few-shot | 49 | 98 | 118 |
| ReAct | 56 | 75 | 100 | ReAct | 72 | 108 | 118 |
| mABC | 73 | 110 | 120 | mABC | 66 | 105 | 118 |
| MicroRCA-Agent | 37 | 67 | 86 | MicroRCA-Agent | 59 | 83 | 100 |
| TrioXpert | 45 | 92 | 113 | TrioXpert | 57 | 90 | 106 |
| DecompRCA | 67 | 104 | 109 | DecompRCA | 51.5 | 91.5 | 108 |
| **delta_rca (ours)** | **113** | **130.75** | **136.25** | **delta_rca (ours)** | **111** | **128** | **135** |

整数案数口径（此前整理数据时用）按四舍五入：例如 MiniMax-M3 上我们的方法 117.25 对应 117。

## 4. 每格出处

| 块 | 方法 | 登记项 | 遍数 | 档位 | AC@1 逐遍 | MRR@5 | 运行目录 |
|---|---|---|--:|---|---|--:|---|
| 统计方法 | BARO | `baseline_stat_baro` | 1 | — | 41 | 0.453 | `eval-baseline-baro-142` |
| 统计方法 | PyRCA | `baseline_stat_pyrca` | 1 | — | 64 | 0.525 | `eval-baseline-pyrca-142` |
| 统计方法 | CausalRCA | `baseline_stat_causalrca` | 1 | — | 6 | 0.189 | `eval-baseline-causalrca-142` |
| 统计方法 | MicroRank | `baseline_stat_microrank` | 1 | — | 12 | 0.143 | `eval-baseline-microrank-142` |
| 统计方法 | EasyRCA | `baseline_stat_easyrca` | 1 | — | 6 | 0.096 | `eval-baseline-easyrca-142` |
| 统计方法 | TraceRCA | `baseline_stat_tracerca` | 1 | — | 22 | 0.191 | `eval-baseline-tracerca-142` |
| 统计方法 | Nezha | `baseline_stat_nezha` | 1 | — | 15 | 0.286 | `eval-baseline-nezha-142` |
| 统计方法 | RCD | `baseline_stat_rcd` | 1 | — | 13 | 0.214 | `eval-baseline-rcd-142` |
| MiniMax-M3 | Zero-shot | `baseline_m3_zeroshot` | 1 | 不思考 | 70 | 0.587 | `eval-baseline-zeroshot` |
| MiniMax-M3 | CoT prompting | `baseline_m3_cot` | 1 | 不思考 | 41 | 0.478 | `eval-baseline-cot-142` |
| MiniMax-M3 | Few-shot | `think_m3_fewshot_low` | 1 | 不思考 | 61 | 0.587 | `eval-baseline-fewshot-m3off-142` |
| MiniMax-M3 | ReAct | `baseline_m3_react` | 1 | 不思考 | 56 | 0.551 | `eval-baseline-react-142` |
| MiniMax-M3 | mABC | `baseline_m3_mabc` | 1 | 不思考 | 50 | 0.500 | `eval-baseline-mabc-142` |
| MiniMax-M3 | MicroRCA-Agent | `baseline_m3_microrca_agent` | 1 | 不思考 | 31 | 0.385 | `eval-baseline-microrca-agent-142` |
| MiniMax-M3 | TrioXpert | `baseline_m3_trioxpert` | 1 | 不思考 | 53 | 0.505 | `eval-baseline-trioxpert` |
| MiniMax-M3 | DecompRCA | `baseline_m3_decoprca` | 1 | 不思考 | 68 | 0.603 | `eval-baseline-decoprca-142` |
| MiniMax-M3 | delta_rca (ours) | `v8_m3_mm_modelselect_kmax10` | 4 | 不思考 | 120 / 116 / 119 / 114 | 0.879 | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10`、`stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r2`、`stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3`、`stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r4` |
| MiniMax-M3.1-Flash | Zero-shot | `baseline_m3_1_flash_zeroshot_low` | 1 | 低档 | 67 | 0.583 | `eval-baseline-zeroshot-m31flow-142` |
| MiniMax-M3.1-Flash | CoT prompting | `think_m3_1_flash_cot_low` | 1 | 低档 | 37 | 0.402 | `eval-baseline-cot-m31flow-142` |
| MiniMax-M3.1-Flash | Few-shot | `think_m3_1_flash_fewshot_low` | 1 | 低档 | 49 | 0.513 | `eval-baseline-fewshot-m31flow-142` |
| MiniMax-M3.1-Flash | ReAct | `think_m3_1_flash_react_low` | 1 | 低档 | 64 | 0.577 | `eval-baseline-react-m31flow-142` |
| MiniMax-M3.1-Flash | mABC | `baseline_m3_1_flash_mabc_low` | 1 | 低档 | 54 | 0.520 | `eval-baseline-mabc-m31flow-142` |
| MiniMax-M3.1-Flash | MicroRCA-Agent | `baseline_m3_1_flash_microrca_agent_low` | 1 | 低档 | 36 | 0.390 | `eval-baseline-microrca-agent-m31flow-142` |
| MiniMax-M3.1-Flash | TrioXpert | `baseline_m3_1_flash_trioxpert_low` | 1 | 低档 | 55 | 0.508 | `eval-baseline-trioxpert-m31flow-142` |
| MiniMax-M3.1-Flash | DecompRCA | `baseline_m31flash_decoprca` | 1 | 低档 | 63 | 0.580 | `eval-baseline-decoprca-m31flash-low-142` |
| MiniMax-M3.1-Flash | delta_rca (ours) | `v8_m31flash_mm_modelselect_kmax10` | 1 | 低档 | 114 | 0.855 | `stage3_m31flash_synth_v8_multimodal_v9_modelselect_kmax10` |
| DeepSeek-V4.1-Flash | Zero-shot | `baseline_ds_zeroshot` | 1 | 不思考 | 83 | 0.637 | `eval-baseline-zeroshot-dsflash-142` |
| DeepSeek-V4.1-Flash | CoT prompting | `baseline_dsflash_cot` | 1 | 不思考 | 66 | 0.610 | `eval-baseline-cot-dsflash-142` |
| DeepSeek-V4.1-Flash | Few-shot | `think_dsflash_fewshot_low` | 1 | 不思考 | 67 | 0.545 | `eval-baseline-fewshot-dsflash-142` |
| DeepSeek-V4.1-Flash | ReAct | `baseline_dsflash_react` | 1 | 不思考 | 56 | 0.493 | `eval-baseline-react-dsflash-142` |
| DeepSeek-V4.1-Flash | mABC | `baseline_dsflash_mabc` | 1 | 不思考 | 73 | 0.652 | `eval-baseline-mabc-dsflash-142` |
| DeepSeek-V4.1-Flash | MicroRCA-Agent | `baseline_dsflash_microrca_agent` | 1 | 不思考 | 37 | 0.376 | `eval-baseline-microrca-agent-dsflash-142` |
| DeepSeek-V4.1-Flash | TrioXpert | `baseline_dsflash_trioxpert` | 1 | 不思考 | 45 | 0.491 | `eval-baseline-trioxpert-dsflash-142` |
| DeepSeek-V4.1-Flash | DecompRCA | `baseline_dsflash_decoprca` | 1 | 不思考 | 67 | 0.598 | `eval-baseline-decoprca-dsflash-142` |
| DeepSeek-V4.1-Flash | delta_rca (ours) | `v8_ds_flash_mm_modelselect_kmax10` | 4 | 不思考 | 112 / 113 / 113 / 114 | 0.864 | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10`、`stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2`、`stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r3`、`stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r4` |
| Qwen3.5-Plus | Zero-shot | `baseline_qwen_zeroshot` | 1 | 不思考 | 59 | 0.523 | `eval-baseline-zeroshot-qwen35plus-142` |
| Qwen3.5-Plus | CoT prompting | `baseline_qwen_cot` | 1 | 不思考 | 25 | 0.373 | `eval-baseline-cot-qwen35plus-142` |
| Qwen3.5-Plus | Few-shot | `baseline_qwen_fewshot` | 1 | 不思考 | 21 | 0.295 | `eval-baseline-fewshot-qwen35plus-142` |
| Qwen3.5-Plus | ReAct | `baseline_qwen_react` | 1 | 不思考 | 70 | 0.621 | `eval-baseline-react-qwen35plus-142` |
| Qwen3.5-Plus | mABC | `baseline_qwen_mabc` | 1 | 不思考 | 52 | 0.549 | `eval-baseline-mabc-qwen35plus-142` |
| Qwen3.5-Plus | MicroRCA-Agent | `baseline_qwen_microrca` | 1 | 不思考 | 21 | 0.304 | `eval-baseline-mra-qwen35plus-142` |
| Qwen3.5-Plus | TrioXpert | `baseline_qwen_trioxpert` | 1 | 不思考 | 52 | 0.518 | `eval-baseline-trioxpert-qwen35plus-142` |
| Qwen3.5-Plus | DecompRCA | `baseline_qwen35plus_decoprca` | 1 | 不思考 | 69 | 0.611 | `eval-baseline-decoprca-qwen35plus-142` |
| Qwen3.5-Plus | delta_rca (ours) | `v8_qwen_plus_mm_modelselect_kmax10` | 4 | 不思考 | 108 / 104 / 107 / 107 | 0.824 | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10`、`stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r2`、`stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3`、`stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r4` |
| Qwen3.5-Flash | Zero-shot | `baseline_qwen35flash_zeroshot` | 1 | 不思考 | 38 | 0.407 | `eval-baseline-zeroshot-qwen35flash-142` |
| Qwen3.5-Flash | CoT prompting | `baseline_qwen35flash_cot` | 1 | 不思考 | 15 | 0.305 | `eval-baseline-cot-qwen35flash-142` |
| Qwen3.5-Flash | Few-shot | `baseline_qwen35flash_fewshot` | 1 | 不思考 | 49 | 0.476 | `eval-baseline-fewshot-qwen35flash-142` |
| Qwen3.5-Flash | ReAct | `baseline_qwen35flash_react` | 1 | 不思考 | 33 | 0.455 | `eval-baseline-react-qwen35flash-142` |
| Qwen3.5-Flash | mABC | `baseline_qwen35flash_mabc` | 1 | 不思考 | 31 | 0.427 | `eval-baseline-mabc-qwen35flash-142` |
| Qwen3.5-Flash | MicroRCA-Agent | `baseline_qwen35flash_microrca_agent` | 1 | 不思考 | 46 | 0.456 | `eval-baseline-mra-qwen35flash-142` |
| Qwen3.5-Flash | TrioXpert | `baseline_qwen35flash_trioxpert` | 1 | 不思考 | 43 | 0.463 | `eval-baseline-trioxpert-qwen35flash-142` |
| Qwen3.5-Flash | DecompRCA | `baseline_qwen35flash_decoprca` | 1 | 不思考 | 64 | 0.590 | `eval-baseline-decoprca-qwen35flash-142` |
| Qwen3.5-Flash | delta_rca (ours) | `v8_qwen35flash_mm_modelselect_kmax10` | 1 | 不思考 | 110 | 0.836 | `stage3_qwen35flash_synth_v8_multimodal_v9_modelselect_kmax10` |
| GPT-5.6-Terra | Zero-shot | `baseline_gpt_zeroshot` | 1 | suppress 档 | 51 | 0.492 | `eval-baseline-zeroshot-terra-suppress` |
| GPT-5.6-Terra | CoT prompting | `baseline_terra_cot` | 1 | suppress 档 | 50 | 0.508 | `eval-baseline-cot-terra-suppress` |
| GPT-5.6-Terra | Few-shot | `think_terra_fewshot_low` | 1 | suppress 档 | 49 | 0.539 | `eval-baseline-fewshot-terra-suppress` |
| GPT-5.6-Terra | ReAct | `baseline_terra_react` | 1 | suppress 档 | 72 | 0.634 | `eval-baseline-react-terra-suppress` |
| GPT-5.6-Terra | mABC | `baseline_terra_mabc` | 1 | suppress 档（第 3 遍） | 66 | 0.610 | `eval-baseline-mabc-terra-suppress3` |
| GPT-5.6-Terra | MicroRCA-Agent | `baseline_terra_microrca_agent` | 1 | 默认档 | 59 | 0.511 | `eval-baseline-microrca-agent-terra-142` |
| GPT-5.6-Terra | TrioXpert | `baseline_terra_trioxpert` | 1 | 默认档 | 57 | 0.529 | `eval-baseline-trioxpert-terra-142` |
| GPT-5.6-Terra | DecompRCA | `baseline_terra_decoprca` | 2 | suppress 档、suppress 档（第 2 遍） | 50 / 53 | 0.515 | `eval-baseline-decoprca-terra-suppress`、`eval-baseline-decoprca-terra-suppress2-142` |
| GPT-5.6-Terra | delta_rca (ours) | `v8_gpt_terra_mm_modelselect_kmax10` | 1 | suppress 档 | 111 | 0.847 | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` |

## 5. 派生量（由上面的表算出）

全部由上面的表算出，按未取整的案数算、最后才取一位小数（百分点 = 两个百分比之差）。六块 × 三指标共 18 格，我们的方法在其中 18 格为块内最优。

### 5.1 每个底座上：我们的方法对该指标上最强的基线

| 底座 | 我们的方法 AC@1 | 最强基线（AC@1） | 其 AC@1 | AC@1 差值 | AC@3 差值 | AC@5 差值 |
|---|--:|---|--:|--:|--:|--:|
| MiniMax-M3 | 82.6 | Zero-shot | 49.3 | +33.3 | +20.4 | +12.1 |
| MiniMax-M3.1-Flash | 80.3 | Zero-shot | 47.2 | +33.1 | +17.6 | +12.7 |
| DeepSeek-V4.1-Flash | 79.6 | Zero-shot | 58.5 | +21.1 | +14.6 | +11.4 |
| Qwen3.5-Plus | 75.0 | ReAct | 49.3 | +25.7 | +14.6 | +11.6 |
| Qwen3.5-Flash | 77.5 | DecompRCA | 45.1 | +32.4 | +17.6 | +12.0 |
| GPT-5.6-Terra | 78.2 | ReAct | 50.7 | +27.5 | +14.1 | +12.0 |

AC@3 / AC@5 的差值各对该指标上最强的基线算，所以与 AC@1 那列的最强基线不一定是同一条。

### 5.2 每个方法跨六个底座的 AC@1（均值、最低、最高、极差）

| 方法 | 六底座均值 | 最低 | 最高 | 极差（百分点） |
|---|--:|--:|--:|--:|
| Zero-shot | 43.2 | 26.8 | 58.5 | 31.7 |
| CoT prompting | 27.5 | 10.6 | 46.5 | 35.9 |
| Few-shot | 34.7 | 14.8 | 47.2 | 32.4 |
| ReAct | 41.2 | 23.2 | 50.7 | 27.5 |
| mABC | 38.3 | 21.8 | 51.4 | 29.6 |
| MicroRCA-Agent | 27.0 | 14.8 | 41.5 | 26.8 |
| TrioXpert | 35.8 | 30.3 | 40.1 | 9.9 |
| DecompRCA | 44.9 | 36.3 | 48.6 | 12.3 |
| delta_rca (ours) | 78.8 | 75.0 | 82.6 | 7.6 |

### 5.3 没给出榜单的案（榜单为空，计零分）

从冻结材料逐案数出来的：榜单为空即算，不看运行状态（TraceRCA 的空榜案运行状态都是 OK）。LLM 基线再按终态分成「到达调用上限」与其余；多遍运行的格按遍累加。只列非零的格。

| 块 | 方法 | 遍数 | 到达调用上限 | 其余 |
|---|---|--:|--:|--:|
| 统计方法 | TraceRCA | 1 | 0 | 84 |
| MiniMax-M3 | CoT prompting | 1 | 0 | 1 |
| MiniMax-M3 | mABC | 1 | 1 | 0 |
| GPT-5.6-Terra | mABC | 1 | 1 | 0 |

mABC 在 MiniMax-M3.1-Flash 与 Qwen3.5-Flash 上首遍没出榜的案补跑过（2026-12-13~14，用户裁定）：只补跑没出榜的案，已出榜的案不动；出榜的那一遍覆盖首遍记录、取首次出榜，不是多遍择优。补跑后两个底座都没有空榜案，所以上表里没有这两行。首遍原样备份在仓库外 `/home/llm_rca/RCA/_mabc_m31flash_rerun_12013/`；下表是补跑前后的对照。

| 底座 | 运行 | 没出榜的案 | 每案最多跑几遍 | AC@1 | AC@3 | AC@5 |
|---|---|--:|--:|---|---|---|
| MiniMax-M3.1-Flash | 首遍（补跑前） | 61 | 1 | 28（19.7%） | 49（34.5%） | 66（46.5%） |
| MiniMax-M3.1-Flash | 补跑后（主表用的） | 0 | 5 | 54（38.0%） | 86（60.6%） | 114（80.3%） |
| Qwen3.5-Flash | 首遍（补跑前） | 108 | 1 | 9（6.3%） | 19（13.4%） | 27（19.0%） |
| Qwen3.5-Flash | 补跑后（主表用的） | 0 | 6 | 31（21.8%） | 82（57.7%） | 116（81.7%） |

## 6. 口径事实

**思考档位**（每个基线与本方法在同一底座上尽量同档）：

- MiniMax-M3：整块 9 行都是不思考。
- MiniMax-M3.1-Flash：整块 9 行都是低档。
- DeepSeek-V4.1-Flash：整块 9 行都是不思考。
- Qwen3.5-Plus：整块 9 行都是不思考。
- Qwen3.5-Flash：整块 9 行都是不思考。
- GPT-5.6-Terra：suppress 档（7 行）；例外：MicroRCA-Agent 为默认档；TrioXpert 为默认档。
- MiniMax-M3、DeepSeek-V4.1-Flash、Qwen3.5-Plus、Qwen3.5-Flash 的默认档就是不思考，表里统一记作「不思考」。
- MiniMax-M3.1-Flash 的思考关不掉，低档就是它允许的最低档；其中 TrioXpert 低档那遍没有官方汇总可对账（按逐案记录重算）。
- GPT-5.6-Terra 经中转，suppress 档仍余少量思考 token，与其余底座口径不同（详见 `delta_rca/ablations/CATALOG.md` 的 GPT 节）；MicroRCA-Agent 与 TrioXpert 在 GPT 上只有默认档运行。
- GPT 列 mABC 登记的是 suppress 三遍里的第 3 遍，ReAct 登记的是两遍里的第 1 遍（2026-12-13 用户裁定维持现状，不改多遍均值）。
- mABC 的空榜案补跑（2026-12-13~14，用户裁定）：MiniMax-M3.1-Flash 首遍 61 案到达调用上限、Qwen3.5-Flash 首遍 108 案到达调用上限；只补跑没出榜的案（已出榜的案不动），出榜的那一遍覆盖首遍记录、取首次出榜，不是多遍择优；帽值不变（20 步 / 60 调用）。M3.1-Flash 补跑四遍后全部出榜（每案最多 5 遍）；Qwen3.5-Flash 补跑四遍后仍空榜 1 案（session-000067，五遍都到上限），用户再裁定跑第 6 遍后出榜，每案最多跑 6 遍。这与主表其余单遍基线口径不同（没出榜的案被多给了几次机会，只会抬高 mABC 的分）。

**运行次数**：

- MiniMax-M3：我们的方法 4 遍（AC@1 逐遍 120 / 116 / 119 / 114）。
- MiniMax-M3.1-Flash：我们的方法 1 遍。
- DeepSeek-V4.1-Flash：我们的方法 4 遍（AC@1 逐遍 112 / 113 / 113 / 114）。
- Qwen3.5-Plus：我们的方法 4 遍（AC@1 逐遍 108 / 104 / 107 / 107）。
- Qwen3.5-Flash：我们的方法 1 遍。
- GPT-5.6-Terra：我们的方法 1 遍。
- LLM 基线都是单遍，例外：GPT-5.6-Terra 的 DecompRCA（2 遍）；mABC 在 MiniMax-M3.1-Flash、Qwen3.5-Flash 两格登记为一遍，但其中首遍没出榜的案是补跑后并入的（§5.3），与其余单遍基线口径不同；单次运行有 ±5 案的随机波动（AGENTS.md 硬性纪律 6）。
- 正文仅报告最终统计口径，基线配置、重试和开发期查阅明细保留在内部记录。
- PyRCA 以依赖图、CPU 和内存做回归假设检验。DecompRCA 取 6 种信号（CPU、限流、内存、重启、存活、HTTP p95），前窗 40 分钟，检索上限 15 条指标。以 decoprca_adapter.SIGNALS 为准。
- 截至 2026-12-10 的开发台账，逐案查阅 72 案，其余 70 案也参与过集合统计，不是独立测试集。
- MiniMax-M3 的原始序列消融有 1 案首答无效，重试后有效。mABC 的重试见 §5.3。
- 论文 §6.1 运行次数说明（由 setup_runs_tex 生成）
  - The main results of \sysname{} are the mean of four runs on MiniMax-M3, DeepSeek-V4.1-Flash, and Qwen3.5-Plus and a single run on the other three backbones.
  - Across the four runs, top-1 hits for \sysname{} vary by at most 6 cases, below the smallest gap of 30 cases to the strongest baseline.
  - We average two results for DecompRCA on GPT-5.6-Terra.
- 消融结果见 delta_rca/ablations/CATALOG.md。分组配对区间见 paper/notes/review_statistics.md。

## 7. 相关文件

- LaTeX 表与排版预览：`paper/notes/_main_table_six_backbones_preview.{tex,pdf}`（第 1 页百分比，第 2 页整数案数）。
- 生成器：`delta_rca/paper_results/main_table.py`（本文件与 LaTeX 表都由它出）。
- 登记表 `registry.yaml`、冻结数字 `numbers.json`、索引 `INDEX.md`、对账 `PAPER_CHECK.md`（都在本目录）。
