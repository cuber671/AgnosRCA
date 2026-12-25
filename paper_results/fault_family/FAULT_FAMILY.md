# 按故障族的逐案数据（142 案；2026-12-13）

数据记录，只有表与口径事实。来源：登记表里主表的每一次运行，从冻结材料重算（`fault_family.py --write`）。

口径事实：

- 案数 142；故障族案数 Resource--runtime 60、Dependency 48、Context--config. 24、External--blockchain 6、Database--trans. 4（与论文数据集章的故障族表相同）。
- 「命中数」= 最终榜单第 1 名（AC@1）或前 5 名内（AC@5）是真因的案数；多遍运行取逐遍命中数的均值。
- 「名次去向」六段互斥、每行合计 142：rank 1 / rank 2-3 / rank 4-5 / 第 5 名之后仍在榜 / 榜非空但真因不在榜 / no output（整条榜为空）。
- 「第 1 名选了谁」是预测侧的计数（只统计非空榜），不写真因。
- 「真因落在各服务上的案数」（⑨）是评价侧的汇总：按服务合计 142 案，不列逐案；⑩ 是本方法的预测侧计数，口径同 ④。
- ⑪⑫ 是评价侧的对错拆分（⑪ 统计方法与本方法，⑫ LLM 基线）：选对 / 选错〔按错选成的服务计〕/ 没出榜，都只列汇总计数；⑫ 末尾另有六底座合计与 blockchain-gateway 在错选里的占比（本方法逐底座，LLM 基线取最小~最大）。
- 热图画的是 AC@1 的未命中案数 = 族内案数 − 命中数（本记录只列命中数，未命中数由出图脚本相减）。

## ① 各故障族的 AC@1 命中数

| 块 | 方法 | 遍数 | 登记项 | Resource--runtime (60) | Dependency (48) | Context--config. (24) | External--blockchain (6) | Database--trans. (4) | 合计 |
|---|---|--:|---|---:---:---:---:---:---:
| Statistical methods | BARO | 1 | `baseline_stat_baro` | 23 | 6 | 11 | 0 | 1 | 41 |
| Statistical methods | PyRCA | 1 | `baseline_stat_pyrca` | 38 | 17 | 9 | 0 | 0 | 64 |
| Statistical methods | CausalRCA | 1 | `baseline_stat_causalrca` | 0 | 6 | 0 | 0 | 0 | 6 |
| Statistical methods | MicroRank | 1 | `baseline_stat_microrank` | 6 | 5 | 1 | 0 | 0 | 12 |
| Statistical methods | EasyRCA | 1 | `baseline_stat_easyrca` | 0 | 6 | 0 | 0 | 0 | 6 |
| Statistical methods | TraceRCA | 1 | `baseline_stat_tracerca` | 10 | 8 | 4 | 0 | 0 | 22 |
| Statistical methods | Nezha | 1 | `baseline_stat_nezha` | 7 | 4 | 4 | 0 | 0 | 15 |
| Statistical methods | RCD | 1 | `baseline_stat_rcd` | 11 | 1 | 1 | 0 | 0 | 13 |
| MiniMax-M3 | Zero-shot | 1 | `baseline_m3_zeroshot` | 31 | 26 | 12 | 0 | 1 | 70 |
| MiniMax-M3 | CoT prompting | 1 | `baseline_m3_cot` | 24 | 11 | 6 | 0 | 0 | 41 |
| MiniMax-M3 | Few-shot | 1 | `think_m3_fewshot_low` | 28 | 18 | 14 | 0 | 1 | 61 |
| MiniMax-M3 | ReAct | 1 | `baseline_m3_react` | 33 | 15 | 8 | 0 | 0 | 56 |
| MiniMax-M3 | mABC | 1 | `baseline_m3_mabc` | 19 | 16 | 12 | 0 | 3 | 50 |
| MiniMax-M3 | MicroRCA-Agent | 1 | `baseline_m3_microrca_agent` | 18 | 8 | 5 | 0 | 0 | 31 |
| MiniMax-M3 | TrioXpert | 1 | `baseline_m3_trioxpert` | 31 | 10 | 11 | 0 | 1 | 53 |
| MiniMax-M3 | DecompRCA | 1 | `baseline_m3_decoprca` | 39 | 14 | 15 | 0 | 0 | 68 |
| MiniMax-M3 | delta_rca | 4 | `v8_m3_mm_modelselect_kmax10` | 53.25 | 41.75 | 18.25 | 0.25 | 3.75 | 117.25 |
| MiniMax-M3.1-Flash | Zero-shot | 1 | `baseline_m3_1_flash_zeroshot_low` | 31 | 20 | 15 | 0 | 1 | 67 |
| MiniMax-M3.1-Flash | CoT prompting | 1 | `think_m3_1_flash_cot_low` | 20 | 10 | 7 | 0 | 0 | 37 |
| MiniMax-M3.1-Flash | Few-shot | 1 | `think_m3_1_flash_fewshot_low` | 25 | 10 | 13 | 0 | 1 | 49 |
| MiniMax-M3.1-Flash | ReAct | 1 | `think_m3_1_flash_react_low` | 35 | 15 | 14 | 0 | 0 | 64 |
| MiniMax-M3.1-Flash | mABC | 1 | `baseline_m3_1_flash_mabc_low` | 25 | 16 | 10 | 0 | 3 | 54 |
| MiniMax-M3.1-Flash | MicroRCA-Agent | 1 | `baseline_m3_1_flash_microrca_agent_low` | 18 | 11 | 6 | 0 | 1 | 36 |
| MiniMax-M3.1-Flash | TrioXpert | 1 | `baseline_m3_1_flash_trioxpert_low` | 32 | 11 | 11 | 0 | 1 | 55 |
| MiniMax-M3.1-Flash | DecompRCA | 1 | `baseline_m31flash_decoprca` | 37 | 14 | 12 | 0 | 0 | 63 |
| MiniMax-M3.1-Flash | delta_rca | 1 | `v8_m31flash_mm_modelselect_kmax10` | 54 | 37 | 17 | 2 | 4 | 114 |
| DeepSeek-V4.1-Flash | Zero-shot | 1 | `baseline_ds_zeroshot` | 38 | 28 | 16 | 0 | 1 | 83 |
| DeepSeek-V4.1-Flash | CoT prompting | 1 | `baseline_dsflash_cot` | 33 | 17 | 14 | 1 | 1 | 66 |
| DeepSeek-V4.1-Flash | Few-shot | 1 | `think_dsflash_fewshot_low` | 31 | 21 | 12 | 0 | 3 | 67 |
| DeepSeek-V4.1-Flash | ReAct | 1 | `baseline_dsflash_react` | 30 | 14 | 12 | 0 | 0 | 56 |
| DeepSeek-V4.1-Flash | mABC | 1 | `baseline_dsflash_mabc` | 35 | 22 | 15 | 0 | 1 | 73 |
| DeepSeek-V4.1-Flash | MicroRCA-Agent | 1 | `baseline_dsflash_microrca_agent` | 17 | 13 | 7 | 0 | 0 | 37 |
| DeepSeek-V4.1-Flash | TrioXpert | 1 | `baseline_dsflash_trioxpert` | 26 | 7 | 11 | 0 | 1 | 45 |
| DeepSeek-V4.1-Flash | DecompRCA | 1 | `baseline_dsflash_decoprca` | 38 | 15 | 13 | 0 | 1 | 67 |
| DeepSeek-V4.1-Flash | delta_rca | 4 | `v8_ds_flash_mm_modelselect_kmax10` | 54.75 | 35 | 19.25 | 0 | 4 | 113 |
| Qwen3.5-Plus | Zero-shot | 1 | `baseline_qwen_zeroshot` | 23 | 23 | 11 | 0 | 2 | 59 |
| Qwen3.5-Plus | CoT prompting | 1 | `baseline_qwen_cot` | 14 | 6 | 2 | 1 | 2 | 25 |
| Qwen3.5-Plus | Few-shot | 1 | `baseline_qwen_fewshot` | 8 | 8 | 5 | 0 | 0 | 21 |
| Qwen3.5-Plus | ReAct | 1 | `baseline_qwen_react` | 35 | 21 | 12 | 0 | 2 | 70 |
| Qwen3.5-Plus | mABC | 1 | `baseline_qwen_mabc` | 24 | 14 | 12 | 0 | 2 | 52 |
| Qwen3.5-Plus | MicroRCA-Agent | 1 | `baseline_qwen_microrca` | 8 | 8 | 5 | 0 | 0 | 21 |
| Qwen3.5-Plus | TrioXpert | 1 | `baseline_qwen_trioxpert` | 28 | 12 | 11 | 0 | 1 | 52 |
| Qwen3.5-Plus | DecompRCA | 1 | `baseline_qwen35plus_decoprca` | 40 | 15 | 13 | 0 | 1 | 69 |
| Qwen3.5-Plus | delta_rca | 4 | `v8_qwen_plus_mm_modelselect_kmax10` | 51.5 | 30.5 | 17.5 | 3 | 4 | 106.5 |
| Qwen3.5-Flash | Zero-shot | 1 | `baseline_qwen35flash_zeroshot` | 13 | 13 | 8 | 0 | 4 | 38 |
| Qwen3.5-Flash | CoT prompting | 1 | `baseline_qwen35flash_cot` | 9 | 4 | 0 | 0 | 2 | 15 |
| Qwen3.5-Flash | Few-shot | 1 | `baseline_qwen35flash_fewshot` | 13 | 24 | 11 | 0 | 1 | 49 |
| Qwen3.5-Flash | ReAct | 1 | `baseline_qwen35flash_react` | 15 | 10 | 6 | 0 | 2 | 33 |
| Qwen3.5-Flash | mABC | 1 | `baseline_qwen35flash_mabc` | 10 | 12 | 5 | 0 | 4 | 31 |
| Qwen3.5-Flash | MicroRCA-Agent | 1 | `baseline_qwen35flash_microrca_agent` | 21 | 15 | 10 | 0 | 0 | 46 |
| Qwen3.5-Flash | TrioXpert | 1 | `baseline_qwen35flash_trioxpert` | 19 | 9 | 14 | 0 | 1 | 43 |
| Qwen3.5-Flash | DecompRCA | 1 | `baseline_qwen35flash_decoprca` | 38 | 14 | 12 | 0 | 0 | 64 |
| Qwen3.5-Flash | delta_rca | 1 | `v8_qwen35flash_mm_modelselect_kmax10` | 53 | 33 | 17 | 3 | 4 | 110 |
| GPT-5.6-Terra | Zero-shot | 1 | `baseline_gpt_zeroshot` | 26 | 15 | 10 | 0 | 0 | 51 |
| GPT-5.6-Terra | CoT prompting | 1 | `baseline_terra_cot` | 29 | 10 | 9 | 2 | 0 | 50 |
| GPT-5.6-Terra | Few-shot | 1 | `think_terra_fewshot_low` | 26 | 15 | 8 | 0 | 0 | 49 |
| GPT-5.6-Terra | ReAct | 1 | `baseline_terra_react` | 32 | 22 | 17 | 0 | 1 | 72 |
| GPT-5.6-Terra | mABC | 1 | `baseline_terra_mabc` | 32 | 16 | 15 | 0 | 3 | 66 |
| GPT-5.6-Terra | MicroRCA-Agent | 1 | `baseline_terra_microrca_agent` | 23 | 25 | 11 | 0 | 0 | 59 |
| GPT-5.6-Terra | TrioXpert | 1 | `baseline_terra_trioxpert` | 33 | 12 | 10 | 0 | 2 | 57 |
| GPT-5.6-Terra | DecompRCA | 2 | `baseline_terra_decoprca` | 28.5 | 11 | 11.5 | 0 | 0.5 | 51.5 |
| GPT-5.6-Terra | delta_rca | 1 | `v8_gpt_terra_mm_modelselect_kmax10` | 49 | 38 | 18 | 3 | 3 | 111 |

## ② 各故障族的 AC@5 命中数

| 块 | 方法 | 遍数 | 登记项 | Resource--runtime (60) | Dependency (48) | Context--config. (24) | External--blockchain (6) | Database--trans. (4) | 合计 |
|---|---|--:|---|---:---:---:---:---:---:
| Statistical methods | BARO | 1 | `baseline_stat_baro` | 59 | 26 | 14 | 0 | 1 | 100 |
| Statistical methods | PyRCA | 1 | `baseline_stat_pyrca` | 51 | 27 | 14 | 0 | 0 | 92 |
| Statistical methods | CausalRCA | 1 | `baseline_stat_causalrca` | 36 | 22 | 8 | 0 | 0 | 66 |
| Statistical methods | MicroRank | 1 | `baseline_stat_microrank` | 12 | 16 | 6 | 0 | 0 | 34 |
| Statistical methods | EasyRCA | 1 | `baseline_stat_easyrca` | 12 | 8 | 2 | 0 | 0 | 22 |
| Statistical methods | TraceRCA | 1 | `baseline_stat_tracerca` | 14 | 15 | 7 | 0 | 0 | 36 |
| Statistical methods | Nezha | 1 | `baseline_stat_nezha` | 41 | 27 | 19 | 0 | 0 | 87 |
| Statistical methods | RCD | 1 | `baseline_stat_rcd` | 40 | 21 | 12 | 0 | 0 | 73 |
| MiniMax-M3 | Zero-shot | 1 | `baseline_m3_zeroshot` | 47 | 38 | 20 | 0 | 2 | 107 |
| MiniMax-M3 | CoT prompting | 1 | `baseline_m3_cot` | 51 | 38 | 18 | 5 | 4 | 116 |
| MiniMax-M3 | Few-shot | 1 | `think_m3_fewshot_low` | 52 | 41 | 21 | 0 | 4 | 118 |
| MiniMax-M3 | ReAct | 1 | `baseline_m3_react` | 53 | 39 | 21 | 1 | 0 | 114 |
| MiniMax-M3 | mABC | 1 | `baseline_m3_mabc` | 53 | 34 | 19 | 0 | 4 | 110 |
| MiniMax-M3 | MicroRCA-Agent | 1 | `baseline_m3_microrca_agent` | 47 | 30 | 18 | 0 | 3 | 98 |
| MiniMax-M3 | TrioXpert | 1 | `baseline_m3_trioxpert` | 51 | 32 | 19 | 0 | 2 | 104 |
| MiniMax-M3 | DecompRCA | 1 | `baseline_m3_decoprca` | 57 | 34 | 17 | 0 | 1 | 109 |
| MiniMax-M3 | delta_rca | 4 | `v8_m3_mm_modelselect_kmax10` | 59.75 | 46.75 | 21 | 3.75 | 4 | 135.25 |
| MiniMax-M3.1-Flash | Zero-shot | 1 | `baseline_m3_1_flash_zeroshot_low` | 50 | 40 | 19 | 0 | 2 | 111 |
| MiniMax-M3.1-Flash | CoT prompting | 1 | `think_m3_1_flash_cot_low` | 45 | 29 | 14 | 5 | 4 | 97 |
| MiniMax-M3.1-Flash | Few-shot | 1 | `think_m3_1_flash_fewshot_low` | 46 | 39 | 20 | 0 | 4 | 109 |
| MiniMax-M3.1-Flash | ReAct | 1 | `think_m3_1_flash_react_low` | 52 | 39 | 20 | 1 | 1 | 113 |
| MiniMax-M3.1-Flash | mABC | 1 | `baseline_m3_1_flash_mabc_low` | 52 | 37 | 21 | 0 | 4 | 114 |
| MiniMax-M3.1-Flash | MicroRCA-Agent | 1 | `baseline_m3_1_flash_microrca_agent_low` | 41 | 31 | 18 | 0 | 2 | 92 |
| MiniMax-M3.1-Flash | TrioXpert | 1 | `baseline_m3_1_flash_trioxpert_low` | 51 | 32 | 17 | 0 | 3 | 103 |
| MiniMax-M3.1-Flash | DecompRCA | 1 | `baseline_m31flash_decoprca` | 57 | 33 | 17 | 0 | 1 | 108 |
| MiniMax-M3.1-Flash | delta_rca | 1 | `v8_m31flash_mm_modelselect_kmax10` | 60 | 44 | 20 | 4 | 4 | 132 |
| DeepSeek-V4.1-Flash | Zero-shot | 1 | `baseline_ds_zeroshot` | 49 | 38 | 18 | 0 | 2 | 107 |
| DeepSeek-V4.1-Flash | CoT prompting | 1 | `baseline_dsflash_cot` | 53 | 39 | 20 | 4 | 4 | 120 |
| DeepSeek-V4.1-Flash | Few-shot | 1 | `think_dsflash_fewshot_low` | 48 | 34 | 17 | 0 | 3 | 102 |
| DeepSeek-V4.1-Flash | ReAct | 1 | `baseline_dsflash_react` | 45 | 36 | 19 | 0 | 0 | 100 |
| DeepSeek-V4.1-Flash | mABC | 1 | `baseline_dsflash_mabc` | 56 | 40 | 20 | 0 | 4 | 120 |
| DeepSeek-V4.1-Flash | MicroRCA-Agent | 1 | `baseline_dsflash_microrca_agent` | 42 | 28 | 16 | 0 | 0 | 86 |
| DeepSeek-V4.1-Flash | TrioXpert | 1 | `baseline_dsflash_trioxpert` | 54 | 37 | 20 | 0 | 2 | 113 |
| DeepSeek-V4.1-Flash | DecompRCA | 1 | `baseline_dsflash_decoprca` | 57 | 34 | 17 | 0 | 1 | 109 |
| DeepSeek-V4.1-Flash | delta_rca | 4 | `v8_ds_flash_mm_modelselect_kmax10` | 60 | 46.25 | 22 | 4 | 4 | 136.25 |
| Qwen3.5-Plus | Zero-shot | 1 | `baseline_qwen_zeroshot` | 45 | 36 | 19 | 0 | 2 | 102 |
| Qwen3.5-Plus | CoT prompting | 1 | `baseline_qwen_cot` | 52 | 36 | 17 | 3 | 4 | 112 |
| Qwen3.5-Plus | Few-shot | 1 | `baseline_qwen_fewshot` | 38 | 31 | 16 | 0 | 2 | 87 |
| Qwen3.5-Plus | ReAct | 1 | `baseline_qwen_react` | 55 | 36 | 22 | 0 | 3 | 116 |
| Qwen3.5-Plus | mABC | 1 | `baseline_qwen_mabc` | 54 | 37 | 22 | 0 | 4 | 117 |
| Qwen3.5-Plus | MicroRCA-Agent | 1 | `baseline_qwen_microrca` | 40 | 25 | 19 | 0 | 0 | 84 |
| Qwen3.5-Plus | TrioXpert | 1 | `baseline_qwen_trioxpert` | 54 | 37 | 19 | 0 | 3 | 113 |
| Qwen3.5-Plus | DecompRCA | 1 | `baseline_qwen35plus_decoprca` | 57 | 36 | 17 | 0 | 1 | 111 |
| Qwen3.5-Plus | delta_rca | 4 | `v8_qwen_plus_mm_modelselect_kmax10` | 60 | 43.5 | 22 | 4 | 4 | 133.5 |
| Qwen3.5-Flash | Zero-shot | 1 | `baseline_qwen35flash_zeroshot` | 41 | 34 | 17 | 0 | 4 | 96 |
| Qwen3.5-Flash | CoT prompting | 1 | `baseline_qwen35flash_cot` | 45 | 34 | 19 | 2 | 4 | 104 |
| Qwen3.5-Flash | Few-shot | 1 | `baseline_qwen35flash_fewshot` | 47 | 37 | 19 | 0 | 3 | 106 |
| Qwen3.5-Flash | ReAct | 1 | `baseline_qwen35flash_react` | 51 | 35 | 20 | 0 | 3 | 109 |
| Qwen3.5-Flash | mABC | 1 | `baseline_qwen35flash_mabc` | 56 | 39 | 17 | 0 | 4 | 116 |
| Qwen3.5-Flash | MicroRCA-Agent | 1 | `baseline_qwen35flash_microrca_agent` | 44 | 33 | 21 | 0 | 0 | 98 |
| Qwen3.5-Flash | TrioXpert | 1 | `baseline_qwen35flash_trioxpert` | 51 | 31 | 19 | 0 | 2 | 103 |
| Qwen3.5-Flash | DecompRCA | 1 | `baseline_qwen35flash_decoprca` | 57 | 34 | 17 | 0 | 1 | 109 |
| Qwen3.5-Flash | delta_rca | 1 | `v8_qwen35flash_mm_modelselect_kmax10` | 60 | 44 | 21 | 4 | 4 | 133 |
| GPT-5.6-Terra | Zero-shot | 1 | `baseline_gpt_zeroshot` | 48 | 40 | 18 | 0 | 4 | 110 |
| GPT-5.6-Terra | CoT prompting | 1 | `baseline_terra_cot` | 49 | 36 | 19 | 6 | 4 | 114 |
| GPT-5.6-Terra | Few-shot | 1 | `think_terra_fewshot_low` | 54 | 39 | 21 | 0 | 4 | 118 |
| GPT-5.6-Terra | ReAct | 1 | `baseline_terra_react` | 50 | 39 | 22 | 3 | 4 | 118 |
| GPT-5.6-Terra | mABC | 1 | `baseline_terra_mabc` | 53 | 40 | 21 | 0 | 4 | 118 |
| GPT-5.6-Terra | MicroRCA-Agent | 1 | `baseline_terra_microrca_agent` | 45 | 35 | 20 | 0 | 0 | 100 |
| GPT-5.6-Terra | TrioXpert | 1 | `baseline_terra_trioxpert` | 52 | 31 | 20 | 0 | 3 | 106 |
| GPT-5.6-Terra | DecompRCA | 2 | `baseline_terra_decoprca` | 56 | 34 | 16.5 | 0 | 1.5 | 108 |
| GPT-5.6-Terra | delta_rca | 1 | `v8_gpt_terra_mm_modelselect_kmax10` | 60 | 47 | 20 | 5 | 3 | 135 |

## ③ 真因名次去向（案数）

| 块 | 方法 | 遍数 | 登记项 | rank 1 | rank 2-3 | rank 4-5 | listed beyond rank 5 | listed but absent | no output |
|---|---|--:|---|---:---:---:---:---:---:
| Statistical methods | BARO | 1 | `baseline_stat_baro` | 41 | 47 | 12 | 0 | 42 | 0 |
| Statistical methods | PyRCA | 1 | `baseline_stat_pyrca` | 64 | 21 | 7 | 0 | 50 | 0 |
| Statistical methods | CausalRCA | 1 | `baseline_stat_causalrca` | 6 | 32 | 28 | 0 | 76 | 0 |
| Statistical methods | MicroRank | 1 | `baseline_stat_microrank` | 12 | 22 | 0 | 0 | 108 | 0 |
| Statistical methods | EasyRCA | 1 | `baseline_stat_easyrca` | 6 | 16 | 0 | 0 | 120 | 0 |
| Statistical methods | TraceRCA | 1 | `baseline_stat_tracerca` | 22 | 10 | 4 | 7 | 15 | 84 |
| Statistical methods | Nezha | 1 | `baseline_stat_nezha` | 15 | 45 | 27 | 0 | 55 | 0 |
| Statistical methods | RCD | 1 | `baseline_stat_rcd` | 13 | 23 | 37 | 0 | 69 | 0 |
| MiniMax-M3 | Zero-shot | 1 | `baseline_m3_zeroshot` | 70 | 21 | 16 | 0 | 35 | 0 |
| MiniMax-M3 | CoT prompting | 1 | `baseline_m3_cot` | 41 | 46 | 29 | 0 | 25 | 1 |
| MiniMax-M3 | Few-shot | 1 | `think_m3_fewshot_low` | 61 | 42 | 15 | 0 | 24 | 0 |
| MiniMax-M3 | ReAct | 1 | `baseline_m3_react` | 56 | 43 | 15 | 0 | 28 | 0 |
| MiniMax-M3 | mABC | 1 | `baseline_m3_mabc` | 50 | 37 | 23 | 0 | 31 | 1 |
| MiniMax-M3 | MicroRCA-Agent | 1 | `baseline_m3_microrca_agent` | 31 | 42 | 25 | 0 | 44 | 0 |
| MiniMax-M3 | TrioXpert | 1 | `baseline_m3_trioxpert` | 53 | 34 | 17 | 0 | 38 | 0 |
| MiniMax-M3 | DecompRCA | 1 | `baseline_m3_decoprca` | 68 | 34 | 7 | 5 | 28 | 0 |
| MiniMax-M3 | delta_rca | 4 | `v8_m3_mm_modelselect_kmax10` | 117.25 | 14.75 | 3.25 | 0 | 6.75 | 0 |
| MiniMax-M3.1-Flash | Zero-shot | 1 | `baseline_m3_1_flash_zeroshot_low` | 67 | 25 | 19 | 0 | 31 | 0 |
| MiniMax-M3.1-Flash | CoT prompting | 1 | `think_m3_1_flash_cot_low` | 37 | 32 | 28 | 0 | 45 | 0 |
| MiniMax-M3.1-Flash | Few-shot | 1 | `think_m3_1_flash_fewshot_low` | 49 | 42 | 18 | 0 | 33 | 0 |
| MiniMax-M3.1-Flash | ReAct | 1 | `think_m3_1_flash_react_low` | 64 | 36 | 13 | 0 | 29 | 0 |
| MiniMax-M3.1-Flash | mABC | 1 | `baseline_m3_1_flash_mabc_low` | 54 | 32 | 28 | 0 | 28 | 0 |
| MiniMax-M3.1-Flash | MicroRCA-Agent | 1 | `baseline_m3_1_flash_microrca_agent_low` | 36 | 34 | 22 | 0 | 50 | 0 |
| MiniMax-M3.1-Flash | TrioXpert | 1 | `baseline_m3_1_flash_trioxpert_low` | 55 | 30 | 18 | 0 | 39 | 0 |
| MiniMax-M3.1-Flash | DecompRCA | 1 | `baseline_m31flash_decoprca` | 63 | 41 | 4 | 6 | 28 | 0 |
| MiniMax-M3.1-Flash | delta_rca | 1 | `v8_m31flash_mm_modelselect_kmax10` | 114 | 15 | 3 | 0 | 10 | 0 |
| DeepSeek-V4.1-Flash | Zero-shot | 1 | `baseline_ds_zeroshot` | 83 | 11 | 13 | 0 | 35 | 0 |
| DeepSeek-V4.1-Flash | CoT prompting | 1 | `baseline_dsflash_cot` | 66 | 38 | 16 | 0 | 22 | 0 |
| DeepSeek-V4.1-Flash | Few-shot | 1 | `think_dsflash_fewshot_low` | 67 | 12 | 23 | 0 | 40 | 0 |
| DeepSeek-V4.1-Flash | ReAct | 1 | `baseline_dsflash_react` | 56 | 19 | 25 | 0 | 42 | 0 |
| DeepSeek-V4.1-Flash | mABC | 1 | `baseline_dsflash_mabc` | 73 | 37 | 10 | 0 | 22 | 0 |
| DeepSeek-V4.1-Flash | MicroRCA-Agent | 1 | `baseline_dsflash_microrca_agent` | 37 | 30 | 19 | 0 | 56 | 0 |
| DeepSeek-V4.1-Flash | TrioXpert | 1 | `baseline_dsflash_trioxpert` | 45 | 47 | 21 | 0 | 29 | 0 |
| DeepSeek-V4.1-Flash | DecompRCA | 1 | `baseline_dsflash_decoprca` | 67 | 37 | 5 | 5 | 28 | 0 |
| DeepSeek-V4.1-Flash | delta_rca | 4 | `v8_ds_flash_mm_modelselect_kmax10` | 113 | 17.75 | 5.5 | 0 | 5.75 | 0 |
| Qwen3.5-Plus | Zero-shot | 1 | `baseline_qwen_zeroshot` | 59 | 25 | 18 | 0 | 40 | 0 |
| Qwen3.5-Plus | CoT prompting | 1 | `baseline_qwen_cot` | 25 | 45 | 42 | 0 | 30 | 0 |
| Qwen3.5-Plus | Few-shot | 1 | `baseline_qwen_fewshot` | 21 | 33 | 33 | 0 | 55 | 0 |
| Qwen3.5-Plus | ReAct | 1 | `baseline_qwen_react` | 70 | 35 | 11 | 0 | 26 | 0 |
| Qwen3.5-Plus | mABC | 1 | `baseline_qwen_mabc` | 52 | 46 | 19 | 0 | 25 | 0 |
| Qwen3.5-Plus | MicroRCA-Agent | 1 | `baseline_qwen_microrca` | 21 | 40 | 23 | 0 | 58 | 0 |
| Qwen3.5-Plus | TrioXpert | 1 | `baseline_qwen_trioxpert` | 52 | 41 | 20 | 0 | 29 | 0 |
| Qwen3.5-Plus | DecompRCA | 1 | `baseline_qwen35plus_decoprca` | 69 | 38 | 4 | 3 | 28 | 0 |
| Qwen3.5-Plus | delta_rca | 4 | `v8_qwen_plus_mm_modelselect_kmax10` | 106.5 | 21.25 | 5.75 | 0 | 8.5 | 0 |
| Qwen3.5-Flash | Zero-shot | 1 | `baseline_qwen35flash_zeroshot` | 38 | 34 | 24 | 0 | 46 | 0 |
| Qwen3.5-Flash | CoT prompting | 1 | `baseline_qwen35flash_cot` | 15 | 49 | 40 | 0 | 38 | 0 |
| Qwen3.5-Flash | Few-shot | 1 | `baseline_qwen35flash_fewshot` | 49 | 28 | 29 | 0 | 36 | 0 |
| Qwen3.5-Flash | ReAct | 1 | `baseline_qwen35flash_react` | 33 | 61 | 15 | 0 | 33 | 0 |
| Qwen3.5-Flash | mABC | 1 | `baseline_qwen35flash_mabc` | 31 | 51 | 34 | 0 | 26 | 0 |
| Qwen3.5-Flash | MicroRCA-Agent | 1 | `baseline_qwen35flash_microrca_agent` | 46 | 33 | 19 | 0 | 44 | 0 |
| Qwen3.5-Flash | TrioXpert | 1 | `baseline_qwen35flash_trioxpert` | 43 | 45 | 15 | 0 | 39 | 0 |
| Qwen3.5-Flash | DecompRCA | 1 | `baseline_qwen35flash_decoprca` | 64 | 39 | 6 | 5 | 28 | 0 |
| Qwen3.5-Flash | delta_rca | 1 | `v8_qwen35flash_mm_modelselect_kmax10` | 110 | 18 | 5 | 0 | 9 | 0 |
| GPT-5.6-Terra | Zero-shot | 1 | `baseline_gpt_zeroshot` | 51 | 26 | 33 | 0 | 32 | 0 |
| GPT-5.6-Terra | CoT prompting | 1 | `baseline_terra_cot` | 50 | 37 | 27 | 0 | 28 | 0 |
| GPT-5.6-Terra | Few-shot | 1 | `think_terra_fewshot_low` | 49 | 49 | 20 | 0 | 24 | 0 |
| GPT-5.6-Terra | ReAct | 1 | `baseline_terra_react` | 72 | 36 | 10 | 0 | 24 | 0 |
| GPT-5.6-Terra | mABC | 1 | `baseline_terra_mabc` | 66 | 39 | 13 | 0 | 23 | 1 |
| GPT-5.6-Terra | MicroRCA-Agent | 1 | `baseline_terra_microrca_agent` | 59 | 24 | 17 | 0 | 42 | 0 |
| GPT-5.6-Terra | TrioXpert | 1 | `baseline_terra_trioxpert` | 57 | 33 | 16 | 0 | 36 | 0 |
| GPT-5.6-Terra | DecompRCA | 2 | `baseline_terra_decoprca` | 51.5 | 40 | 16.5 | 6 | 28 | 0 |
| GPT-5.6-Terra | delta_rca | 1 | `v8_gpt_terra_mm_modelselect_kmax10` | 111 | 17 | 7 | 0 | 7 | 0 |

## ④ 统计方法的「第 1 名选了谁」（次）

| 方法 | 第 1 名的选择（降序） | 榜非空的案数 |
|---|---|---:|
| BARO | warehouse-service 27、finance-service 23、credit-service 19、blockchain-gateway 19、auth-service 17、redis 10、logistics-service 10、otel-collector 8、enterprise-service 5、mysql 3、nacos 1 | 142 |
| PyRCA | finance-service 22、enterprise-service 18、warehouse-service 17、credit-service 16、api-gateway 15、auth-service 13、nacos 10、blockchain-gateway 8、logistics-service 7、redis 7、otel-collector 4、fisco-node 2、mysql 2、workload-runner 1 | 142 |
| CausalRCA | api-gateway 142 | 142 |
| MicroRank | blockchain-gateway 90、api-gateway 49、credit-service 3 | 142 |
| EasyRCA | api-gateway 142 | 142 |
| TraceRCA | finance-service 14、auth-service 13、credit-service 10、blockchain-gateway 9、enterprise-service 5、warehouse-service 4、logistics-service 3 | 58 |
| Nezha | blockchain-gateway 71、warehouse-service 31、credit-service 13、finance-service 13、enterprise-service 7、auth-service 5、frontend 2 | 142 |
| RCD | nacos 36、redis 28、enterprise-service 15、workload-runner 15、credit-service 10、warehouse-service 10、finance-service 8、auth-service 6、otel-collector 5、logistics-service 4、api-gateway 3、blockchain-gateway 2 | 142 |

## ⑤ 图里展示的命中数：每个方法取主表逐格均值（统计方法 + 六个底座）

| 方法 | Resource--runtime (60) AC@1 | Dependency (48) AC@1 | Context--config. (24) AC@1 | External--blockchain (6) AC@1 | Database--trans. (4) AC@1 | 合计 AC@1 | Resource--runtime AC@5 | Dependency AC@5 | Context--config. AC@5 | External--blockchain AC@5 | Database--trans. AC@5 | 合计 AC@5 |
|---|---:---:---:---:---:---:---:---:---:---:---:---:
| BARO | 23 | 6 | 11 | 0 | 1 | 41 | 59 | 26 | 14 | 0 | 1 | 100 |
| PyRCA | 38 | 17 | 9 | 0 | 0 | 64 | 51 | 27 | 14 | 0 | 0 | 92 |
| CausalRCA | 0 | 6 | 0 | 0 | 0 | 6 | 36 | 22 | 8 | 0 | 0 | 66 |
| MicroRank | 6 | 5 | 1 | 0 | 0 | 12 | 12 | 16 | 6 | 0 | 0 | 34 |
| EasyRCA | 0 | 6 | 0 | 0 | 0 | 6 | 12 | 8 | 2 | 0 | 0 | 22 |
| TraceRCA | 10 | 8 | 4 | 0 | 0 | 22 | 14 | 15 | 7 | 0 | 0 | 36 |
| Nezha | 7 | 4 | 4 | 0 | 0 | 15 | 41 | 27 | 19 | 0 | 0 | 87 |
| RCD | 11 | 1 | 1 | 0 | 0 | 13 | 40 | 21 | 12 | 0 | 0 | 73 |
| Zero-shot | 31 | 26 | 12 | 0 | 1 | 70 | 47 | 38 | 20 | 0 | 2 | 107 |
| CoT prompting | 24 | 11 | 6 | 0 | 0 | 41 | 51 | 38 | 18 | 5 | 4 | 116 |
| Few-shot | 28 | 18 | 14 | 0 | 1 | 61 | 52 | 41 | 21 | 0 | 4 | 118 |
| ReAct | 33 | 15 | 8 | 0 | 0 | 56 | 53 | 39 | 21 | 1 | 0 | 114 |
| mABC | 19 | 16 | 12 | 0 | 3 | 50 | 53 | 34 | 19 | 0 | 4 | 110 |
| MicroRCA-Agent | 18 | 8 | 5 | 0 | 0 | 31 | 47 | 30 | 18 | 0 | 3 | 98 |
| TrioXpert | 31 | 10 | 11 | 0 | 1 | 53 | 51 | 32 | 19 | 0 | 2 | 104 |
| DecompRCA | 39 | 14 | 15 | 0 | 0 | 68 | 57 | 34 | 17 | 0 | 1 | 109 |
| delta_rca | 53.25 | 41.75 | 18.25 | 0.25 | 3.75 | 117.25 | 59.75 | 46.75 | 21 | 3.75 | 4 | 135.25 |
| Zero-shot | 31 | 20 | 15 | 0 | 1 | 67 | 50 | 40 | 19 | 0 | 2 | 111 |
| CoT prompting | 20 | 10 | 7 | 0 | 0 | 37 | 45 | 29 | 14 | 5 | 4 | 97 |
| Few-shot | 25 | 10 | 13 | 0 | 1 | 49 | 46 | 39 | 20 | 0 | 4 | 109 |
| ReAct | 35 | 15 | 14 | 0 | 0 | 64 | 52 | 39 | 20 | 1 | 1 | 113 |
| mABC | 25 | 16 | 10 | 0 | 3 | 54 | 52 | 37 | 21 | 0 | 4 | 114 |
| MicroRCA-Agent | 18 | 11 | 6 | 0 | 1 | 36 | 41 | 31 | 18 | 0 | 2 | 92 |
| TrioXpert | 32 | 11 | 11 | 0 | 1 | 55 | 51 | 32 | 17 | 0 | 3 | 103 |
| DecompRCA | 37 | 14 | 12 | 0 | 0 | 63 | 57 | 33 | 17 | 0 | 1 | 108 |
| delta_rca | 54 | 37 | 17 | 2 | 4 | 114 | 60 | 44 | 20 | 4 | 4 | 132 |
| Zero-shot | 38 | 28 | 16 | 0 | 1 | 83 | 49 | 38 | 18 | 0 | 2 | 107 |
| CoT prompting | 33 | 17 | 14 | 1 | 1 | 66 | 53 | 39 | 20 | 4 | 4 | 120 |
| Few-shot | 31 | 21 | 12 | 0 | 3 | 67 | 48 | 34 | 17 | 0 | 3 | 102 |
| ReAct | 30 | 14 | 12 | 0 | 0 | 56 | 45 | 36 | 19 | 0 | 0 | 100 |
| mABC | 35 | 22 | 15 | 0 | 1 | 73 | 56 | 40 | 20 | 0 | 4 | 120 |
| MicroRCA-Agent | 17 | 13 | 7 | 0 | 0 | 37 | 42 | 28 | 16 | 0 | 0 | 86 |
| TrioXpert | 26 | 7 | 11 | 0 | 1 | 45 | 54 | 37 | 20 | 0 | 2 | 113 |
| DecompRCA | 38 | 15 | 13 | 0 | 1 | 67 | 57 | 34 | 17 | 0 | 1 | 109 |
| delta_rca | 54.75 | 35 | 19.25 | 0 | 4 | 113 | 60 | 46.25 | 22 | 4 | 4 | 136.25 |
| Zero-shot | 23 | 23 | 11 | 0 | 2 | 59 | 45 | 36 | 19 | 0 | 2 | 102 |
| CoT prompting | 14 | 6 | 2 | 1 | 2 | 25 | 52 | 36 | 17 | 3 | 4 | 112 |
| Few-shot | 8 | 8 | 5 | 0 | 0 | 21 | 38 | 31 | 16 | 0 | 2 | 87 |
| ReAct | 35 | 21 | 12 | 0 | 2 | 70 | 55 | 36 | 22 | 0 | 3 | 116 |
| mABC | 24 | 14 | 12 | 0 | 2 | 52 | 54 | 37 | 22 | 0 | 4 | 117 |
| MicroRCA-Agent | 8 | 8 | 5 | 0 | 0 | 21 | 40 | 25 | 19 | 0 | 0 | 84 |
| TrioXpert | 28 | 12 | 11 | 0 | 1 | 52 | 54 | 37 | 19 | 0 | 3 | 113 |
| DecompRCA | 40 | 15 | 13 | 0 | 1 | 69 | 57 | 36 | 17 | 0 | 1 | 111 |
| delta_rca | 51.5 | 30.5 | 17.5 | 3 | 4 | 106.5 | 60 | 43.5 | 22 | 4 | 4 | 133.5 |
| Zero-shot | 13 | 13 | 8 | 0 | 4 | 38 | 41 | 34 | 17 | 0 | 4 | 96 |
| CoT prompting | 9 | 4 | 0 | 0 | 2 | 15 | 45 | 34 | 19 | 2 | 4 | 104 |
| Few-shot | 13 | 24 | 11 | 0 | 1 | 49 | 47 | 37 | 19 | 0 | 3 | 106 |
| ReAct | 15 | 10 | 6 | 0 | 2 | 33 | 51 | 35 | 20 | 0 | 3 | 109 |
| mABC | 10 | 12 | 5 | 0 | 4 | 31 | 56 | 39 | 17 | 0 | 4 | 116 |
| MicroRCA-Agent | 21 | 15 | 10 | 0 | 0 | 46 | 44 | 33 | 21 | 0 | 0 | 98 |
| TrioXpert | 19 | 9 | 14 | 0 | 1 | 43 | 51 | 31 | 19 | 0 | 2 | 103 |
| DecompRCA | 38 | 14 | 12 | 0 | 0 | 64 | 57 | 34 | 17 | 0 | 1 | 109 |
| delta_rca | 53 | 33 | 17 | 3 | 4 | 110 | 60 | 44 | 21 | 4 | 4 | 133 |
| Zero-shot | 26 | 15 | 10 | 0 | 0 | 51 | 48 | 40 | 18 | 0 | 4 | 110 |
| CoT prompting | 29 | 10 | 9 | 2 | 0 | 50 | 49 | 36 | 19 | 6 | 4 | 114 |
| Few-shot | 26 | 15 | 8 | 0 | 0 | 49 | 54 | 39 | 21 | 0 | 4 | 118 |
| ReAct | 32 | 22 | 17 | 0 | 1 | 72 | 50 | 39 | 22 | 3 | 4 | 118 |
| mABC | 32 | 16 | 15 | 0 | 3 | 66 | 53 | 40 | 21 | 0 | 4 | 118 |
| MicroRCA-Agent | 23 | 25 | 11 | 0 | 0 | 59 | 45 | 35 | 20 | 0 | 0 | 100 |
| TrioXpert | 33 | 12 | 10 | 0 | 2 | 57 | 52 | 31 | 20 | 0 | 3 | 106 |
| DecompRCA | 28.5 | 11 | 11.5 | 0 | 0.5 | 51.5 | 56 | 34 | 16.5 | 0 | 1.5 | 108 |
| delta_rca | 49 | 38 | 18 | 3 | 3 | 111 | 60 | 47 | 20 | 5 | 3 | 135 |

## ⑥ 真因名次去向：每个方法取主表逐格均值（案数）

| 方法 | rank 1 | rank 2-3 | rank 4-5 | listed beyond rank 5 | listed but absent | no output |
|---|---:---:---:---:---:---:
| BARO | 41 | 47 | 12 | 0 | 42 | 0 |
| PyRCA | 64 | 21 | 7 | 0 | 50 | 0 |
| CausalRCA | 6 | 32 | 28 | 0 | 76 | 0 |
| MicroRank | 12 | 22 | 0 | 0 | 108 | 0 |
| EasyRCA | 6 | 16 | 0 | 0 | 120 | 0 |
| TraceRCA | 22 | 10 | 4 | 7 | 15 | 84 |
| Nezha | 15 | 45 | 27 | 0 | 55 | 0 |
| RCD | 13 | 23 | 37 | 0 | 69 | 0 |
| Zero-shot | 70 | 21 | 16 | 0 | 35 | 0 |
| CoT prompting | 41 | 46 | 29 | 0 | 25 | 1 |
| Few-shot | 61 | 42 | 15 | 0 | 24 | 0 |
| ReAct | 56 | 43 | 15 | 0 | 28 | 0 |
| mABC | 50 | 37 | 23 | 0 | 31 | 1 |
| MicroRCA-Agent | 31 | 42 | 25 | 0 | 44 | 0 |
| TrioXpert | 53 | 34 | 17 | 0 | 38 | 0 |
| DecompRCA | 68 | 34 | 7 | 5 | 28 | 0 |
| delta_rca | 117.25 | 14.75 | 3.25 | 0 | 6.75 | 0 |
| Zero-shot | 67 | 25 | 19 | 0 | 31 | 0 |
| CoT prompting | 37 | 32 | 28 | 0 | 45 | 0 |
| Few-shot | 49 | 42 | 18 | 0 | 33 | 0 |
| ReAct | 64 | 36 | 13 | 0 | 29 | 0 |
| mABC | 54 | 32 | 28 | 0 | 28 | 0 |
| MicroRCA-Agent | 36 | 34 | 22 | 0 | 50 | 0 |
| TrioXpert | 55 | 30 | 18 | 0 | 39 | 0 |
| DecompRCA | 63 | 41 | 4 | 6 | 28 | 0 |
| delta_rca | 114 | 15 | 3 | 0 | 10 | 0 |
| Zero-shot | 83 | 11 | 13 | 0 | 35 | 0 |
| CoT prompting | 66 | 38 | 16 | 0 | 22 | 0 |
| Few-shot | 67 | 12 | 23 | 0 | 40 | 0 |
| ReAct | 56 | 19 | 25 | 0 | 42 | 0 |
| mABC | 73 | 37 | 10 | 0 | 22 | 0 |
| MicroRCA-Agent | 37 | 30 | 19 | 0 | 56 | 0 |
| TrioXpert | 45 | 47 | 21 | 0 | 29 | 0 |
| DecompRCA | 67 | 37 | 5 | 5 | 28 | 0 |
| delta_rca | 113 | 17.75 | 5.5 | 0 | 5.75 | 0 |
| Zero-shot | 59 | 25 | 18 | 0 | 40 | 0 |
| CoT prompting | 25 | 45 | 42 | 0 | 30 | 0 |
| Few-shot | 21 | 33 | 33 | 0 | 55 | 0 |
| ReAct | 70 | 35 | 11 | 0 | 26 | 0 |
| mABC | 52 | 46 | 19 | 0 | 25 | 0 |
| MicroRCA-Agent | 21 | 40 | 23 | 0 | 58 | 0 |
| TrioXpert | 52 | 41 | 20 | 0 | 29 | 0 |
| DecompRCA | 69 | 38 | 4 | 3 | 28 | 0 |
| delta_rca | 106.5 | 21.25 | 5.75 | 0 | 8.5 | 0 |
| Zero-shot | 38 | 34 | 24 | 0 | 46 | 0 |
| CoT prompting | 15 | 49 | 40 | 0 | 38 | 0 |
| Few-shot | 49 | 28 | 29 | 0 | 36 | 0 |
| ReAct | 33 | 61 | 15 | 0 | 33 | 0 |
| mABC | 31 | 51 | 34 | 0 | 26 | 0 |
| MicroRCA-Agent | 46 | 33 | 19 | 0 | 44 | 0 |
| TrioXpert | 43 | 45 | 15 | 0 | 39 | 0 |
| DecompRCA | 64 | 39 | 6 | 5 | 28 | 0 |
| delta_rca | 110 | 18 | 5 | 0 | 9 | 0 |
| Zero-shot | 51 | 26 | 33 | 0 | 32 | 0 |
| CoT prompting | 50 | 37 | 27 | 0 | 28 | 0 |
| Few-shot | 49 | 49 | 20 | 0 | 24 | 0 |
| ReAct | 72 | 36 | 10 | 0 | 24 | 0 |
| mABC | 66 | 39 | 13 | 0 | 23 | 1 |
| MicroRCA-Agent | 59 | 24 | 17 | 0 | 42 | 0 |
| TrioXpert | 57 | 33 | 16 | 0 | 36 | 0 |
| DecompRCA | 51.5 | 40 | 16.5 | 6 | 28 | 0 |
| delta_rca | 111 | 17 | 7 | 0 | 7 | 0 |

## ⑦ 跨底座范围（主表逐格均值；6 个底座上的最小~最大命中数）

| 故障族 | 案数 | 本方法 AC@1 | 本方法 AC@5 | LLM 基线里最强者的 AC@1（逐底座取最强再取范围） | 同左 AC@5 |
|---|--:|---|---|---|---|
| Resource--runtime | 60 | 49.0~54.75 | 59.75~60.0 | 33.0~40.0 | 56.0~57.0 |
| Dependency | 48 | 30.5~41.75 | 43.5~47.0 | 20.0~28.0 | 37.0~41.0 |
| Context--configuration | 24 | 17.0~19.25 | 20.0~22.0 | 13.0~17.0 | 20.0~22.0 |
| External--blockchain | 6 | 0.0~3.0 | 3.75~5.0 | 0.0~2.0 | 2.0~6.0 |
| Database--transaction | 4 | 3.0~4.0 | 3.0~4.0 | 2.0~4.0 | 4.0~4.0 |

## ⑧ 多遍运行的逐遍 AC@1 命中数（按族）

| 块 | 方法 | 登记项 | Resource--runtime | Dependency | Context--configuration | External--blockchain | Database--transaction | 合计 |
|---|---|---|---:---:---:---:---:---:
| MiniMax-M3 | delta_rca 第 1 遍 | `v8_m3_mm_modelselect_kmax10` | 54 | 45 | 18 | 0 | 3 | 120 |
| MiniMax-M3 | delta_rca 第 2 遍 | `v8_m3_mm_modelselect_kmax10` | 54 | 41 | 17 | 0 | 4 | 116 |
| MiniMax-M3 | delta_rca 第 3 遍 | `v8_m3_mm_modelselect_kmax10` | 54 | 41 | 19 | 1 | 4 | 119 |
| MiniMax-M3 | delta_rca 第 4 遍 | `v8_m3_mm_modelselect_kmax10` | 51 | 40 | 19 | 0 | 4 | 114 |
| DeepSeek-V4.1-Flash | delta_rca 第 1 遍 | `v8_ds_flash_mm_modelselect_kmax10` | 54 | 35 | 19 | 0 | 4 | 112 |
| DeepSeek-V4.1-Flash | delta_rca 第 2 遍 | `v8_ds_flash_mm_modelselect_kmax10` | 55 | 35 | 19 | 0 | 4 | 113 |
| DeepSeek-V4.1-Flash | delta_rca 第 3 遍 | `v8_ds_flash_mm_modelselect_kmax10` | 55 | 35 | 19 | 0 | 4 | 113 |
| DeepSeek-V4.1-Flash | delta_rca 第 4 遍 | `v8_ds_flash_mm_modelselect_kmax10` | 55 | 35 | 20 | 0 | 4 | 114 |
| Qwen3.5-Plus | delta_rca 第 1 遍 | `v8_qwen_plus_mm_modelselect_kmax10` | 52 | 32 | 17 | 3 | 4 | 108 |
| Qwen3.5-Plus | delta_rca 第 2 遍 | `v8_qwen_plus_mm_modelselect_kmax10` | 51 | 29 | 17 | 3 | 4 | 104 |
| Qwen3.5-Plus | delta_rca 第 3 遍 | `v8_qwen_plus_mm_modelselect_kmax10` | 51 | 31 | 18 | 3 | 4 | 107 |
| Qwen3.5-Plus | delta_rca 第 4 遍 | `v8_qwen_plus_mm_modelselect_kmax10` | 52 | 30 | 18 | 3 | 4 | 107 |
| GPT-5.6-Terra | DecompRCA 第 1 遍 | `baseline_terra_decoprca` | 27 | 11 | 11 | 0 | 1 | 50 |
| GPT-5.6-Terra | DecompRCA 第 2 遍 | `baseline_terra_decoprca` | 30 | 11 | 12 | 0 | 0 | 53 |

## ⑨ 真因落在各服务上的案数（评价侧，按服务汇总）

| 服务 | 案数 |
|---|--:|
| finance-service | 30 |
| credit-service | 24 |
| warehouse-service | 20 |
| auth-service | 20 |
| blockchain-gateway | 12 |
| mysql | 8 |
| api-gateway | 6 |
| fisco-bcos | 6 |
| enterprise-service | 4 |
| logistics-service | 4 |
| cluster-dns | 2 |
| otel-collector | 2 |
| redis | 2 |
| nacos | 2 |
| 合计 | 142 |

## ⑩ 本方法的「第 1 名选了谁」（主表逐格均值；按底座；只统计非空榜）

| 底座 | 第 1 名的选择（降序） | 不同服务数 | blockchain-gateway | api-gateway | 榜非空的案数 |
|---|---|--:|--:|--:|--:|
| MiniMax-M3 | finance-service 27.25、blockchain-gateway 25.0、warehouse-service 23.0、credit-service 21.75、auth-service 16.75、mysql 7.25、api-gateway 5.75、enterprise-service 5.75、logistics-service 4.25、redis 2.0、otel-collector 1.75、nacos 0.75、fisco-bcos 0.25、workload-runner 0.25、fisco-node 0.25 | 15 | 25.0 | 5.75 | 142.0 |
| MiniMax-M3.1-Flash | blockchain-gateway 25.0、finance-service 24.0、credit-service 24.0、warehouse-service 20.0、auth-service 17.0、mysql 8.0、api-gateway 6.0、enterprise-service 5.0、logistics-service 3.0、fisco-bcos 3.0、redis 3.0、otel-collector 2.0、nacos 1.0、fisco-node 1.0 | 14 | 25.0 | 6.0 | 142.0 |
| DeepSeek-V4.1-Flash | finance-service 27.0、warehouse-service 25.25、credit-service 25.0、blockchain-gateway 22.75、auth-service 16.75、enterprise-service 6.25、mysql 6.0、logistics-service 4.0、api-gateway 3.0、otel-collector 2.0、redis 2.0、nacos 2.0 | 12 | 22.75 | 3.0 | 142.0 |
| Qwen3.5-Plus | blockchain-gateway 25.75、warehouse-service 25.0、finance-service 22.0、credit-service 20.75、auth-service 18.25、mysql 9.75、logistics-service 4.75、enterprise-service 4.5、fisco-bcos 3.75、redis 2.0、otel-collector 1.75、nacos 1.75、api-gateway 1.25、fisco-node 0.75 | 14 | 25.75 | 1.25 | 142.0 |
| Qwen3.5-Flash | warehouse-service 26.0、credit-service 25.0、finance-service 22.0、blockchain-gateway 20.0、auth-service 15.0、mysql 9.0、logistics-service 7.0、nacos 5.0、enterprise-service 4.0、fisco-bcos 3.0、otel-collector 2.0、redis 2.0、api-gateway 2.0 | 13 | 20.0 | 2.0 | 142.0 |
| GPT-5.6-Terra | blockchain-gateway 23.0、finance-service 22.0、warehouse-service 22.0、credit-service 20.0、auth-service 17.0、mysql 11.0、logistics-service 8.0、api-gateway 7.0、enterprise-service 3.0、fisco-bcos 3.0、redis 3.0、otel-collector 2.0、fisco-node 1.0 | 13 | 23.0 | 7.0 | 142.0 |

## ⑪ 第 1 名的对错拆分（评价侧：选对 / 选错 / 没出榜；选错的按错选成的服务计，只列汇总计数）

| 方法 | 选对 | 选错 | 没出榜 | 没出榜按故障族 | 错选成的服务（降序） |
|---|--:|--:|--:|---|---|
| BARO | 41 | 101 | 0 |  | warehouse-service 19、finance-service 16、blockchain-gateway 15、auth-service 11、credit-service 10、redis 9、logistics-service 8、otel-collector 7、enterprise-service 4、mysql 1、nacos 1 |
| PyRCA | 64 | 78 | 0 |  | enterprise-service 16、api-gateway 11、nacos 9、auth-service 8、warehouse-service 8、finance-service 6、redis 5、blockchain-gateway 4、logistics-service 3、credit-service 3、fisco-node 2、otel-collector 2、workload-runner 1 |
| CausalRCA | 6 | 136 | 0 |  | api-gateway 136 |
| MicroRank | 12 | 130 | 0 |  | blockchain-gateway 84、api-gateway 44、credit-service 2 |
| EasyRCA | 6 | 136 | 0 |  | api-gateway 136 |
| TraceRCA | 22 | 36 | 84 | Resource--runtime 41、Dependency 25、Context--configuration 15、External--blockchain 1、Database--transaction 2 | auth-service 9、blockchain-gateway 8、finance-service 7、credit-service 5、enterprise-service 3、logistics-service 3、warehouse-service 1 |
| Nezha | 15 | 127 | 0 |  | blockchain-gateway 68、warehouse-service 27、finance-service 10、credit-service 9、enterprise-service 6、auth-service 5、frontend 2 |
| RCD | 13 | 129 | 0 |  | nacos 36、redis 28、enterprise-service 15、workload-runner 15、warehouse-service 8、credit-service 6、otel-collector 5、auth-service 4、logistics-service 4、api-gateway 3、finance-service 3、blockchain-gateway 2 |

本方法（主表逐格均值；按底座）：

| 底座 | 选对 | 选错 | 没出榜 | 错选成的服务（降序） |
|---|--:|--:|--:|---|
| MiniMax-M3 | 117.25 | 24.75 | 0.0 | blockchain-gateway 13.25、warehouse-service 4.25、auth-service 2.5、enterprise-service 2.0、api-gateway 0.75、logistics-service 0.5、credit-service 0.25、mysql 0.25、nacos 0.25、workload-runner 0.25、finance-service 0.25、fisco-node 0.25 |
| MiniMax-M3.1-Flash | 114.0 | 28.0 | 0.0 | blockchain-gateway 13.0、auth-service 3.0、warehouse-service 3.0、mysql 2.0、credit-service 2.0、enterprise-service 1.0、fisco-node 1.0、api-gateway 1.0、redis 1.0、fisco-bcos 1.0 |
| DeepSeek-V4.1-Flash | 113.0 | 29.0 | 0.0 | blockchain-gateway 11.75、warehouse-service 6.0、credit-service 3.0、enterprise-service 2.25、auth-service 2.0、nacos 2.0、finance-service 1.0、api-gateway 1.0 |
| Qwen3.5-Plus | 106.5 | 35.5 | 0.0 | blockchain-gateway 13.75、warehouse-service 7.0、auth-service 3.5、mysql 3.25、nacos 1.75、logistics-service 1.75、credit-service 1.5、enterprise-service 1.25、fisco-bcos 0.75、fisco-node 0.75、finance-service 0.25 |
| Qwen3.5-Flash | 110.0 | 32.0 | 0.0 | warehouse-service 8.0、blockchain-gateway 8.0、nacos 4.0、auth-service 3.0、credit-service 3.0、logistics-service 3.0、mysql 2.0、enterprise-service 1.0 |
| GPT-5.6-Terra | 111.0 | 31.0 | 0.0 | blockchain-gateway 13.0、logistics-service 4.0、mysql 4.0、warehouse-service 3.0、finance-service 2.0、api-gateway 2.0、credit-service 1.0、fisco-node 1.0、redis 1.0 |

## ⑫ LLM 基线第 1 名的对错拆分（评价侧：选对 / 选错 / 没出榜；主表逐格均值；按底座；口径同 ⑪）

| 底座 | 方法 | 选对 | 选错 | 没出榜 | 错选成的服务（降序） |
|---|---|--:|--:|--:|---|
| MiniMax-M3 | Zero-shot | 70.0 | 72.0 | 0.0 | blockchain-gateway 24.0、credit-service 14.0、redis 10.0、warehouse-service 10.0、logistics-service 6.0、mysql 3.0、api-gateway 2.0、finance-service 2.0、auth-service 1.0 |
| MiniMax-M3 | CoT prompting | 41.0 | 100.0 | 1.0 | redis 30.0、blockchain-gateway 29.0、mysql 10.0、fisco-node 8.0、cluster-dns 7.0、credit-service 6.0、finance-service 3.0、auth-service 2.0、warehouse-service 2.0、fisco-bcos 2.0、nacos 1.0 |
| MiniMax-M3 | Few-shot | 61.0 | 81.0 | 0.0 | blockchain-gateway 31.0、mysql 14.0、credit-service 11.0、redis 10.0、warehouse-service 6.0、finance-service 5.0、nacos 2.0、otel-collector 1.0、auth-service 1.0 |
| MiniMax-M3 | ReAct | 56.0 | 86.0 | 0.0 | blockchain-gateway 30.0、finance-service 15.0、credit-service 15.0、auth-service 10.0、api-gateway 5.0、logistics-service 3.0、warehouse-service 3.0、mysql 3.0、enterprise-service 1.0、redis 1.0 |
| MiniMax-M3 | mABC | 50.0 | 91.0 | 1.0 | blockchain-gateway 24.0、mysql 19.0、warehouse-service 16.0、credit-service 14.0、finance-service 6.0、logistics-service 6.0、auth-service 4.0、nacos 1.0、redis 1.0 |
| MiniMax-M3 | MicroRCA-Agent | 31.0 | 111.0 | 0.0 | blockchain-gateway 54.0、api-gateway 23.0、auth-service 15.0、credit-service 12.0、finance-service 4.0、mysql 3.0 |
| MiniMax-M3 | TrioXpert | 53.0 | 89.0 | 0.0 | blockchain-gateway 18.0、api-gateway 12.0、warehouse-service 10.0、auth-service 10.0、finance-service 7.0、credit-service 7.0、enterprise-service 6.0、nacos 5.0、mysql 5.0、fisco-node 4.0、otel-collector 2.0、redis 2.0、logistics-service 1.0 |
| MiniMax-M3 | DecompRCA | 68.0 | 74.0 | 0.0 | finance-service 13.0、auth-service 12.0、blockchain-gateway 12.0、credit-service 9.0、enterprise-service 8.0、warehouse-service 6.0、api-gateway 4.0、logistics-service 4.0、nacos 2.0、fisco-node 1.0、otel-collector 1.0、redis 1.0、mysql 1.0 |
| MiniMax-M3.1-Flash | Zero-shot | 67.0 | 75.0 | 0.0 | blockchain-gateway 27.0、redis 13.0、credit-service 8.0、finance-service 8.0、mysql 6.0、logistics-service 6.0、warehouse-service 4.0、api-gateway 2.0、nacos 1.0 |
| MiniMax-M3.1-Flash | CoT prompting | 37.0 | 105.0 | 0.0 | blockchain-gateway 37.0、fisco-node 17.0、redis 14.0、cluster-dns 13.0、mysql 9.0、workload-runner 4.0、warehouse-service 3.0、auth-service 2.0、finance-service 2.0、logistics-service 1.0、fisco-bcos 1.0、credit-service 1.0、nacos 1.0 |
| MiniMax-M3.1-Flash | Few-shot | 49.0 | 93.0 | 0.0 | blockchain-gateway 50.0、redis 14.0、mysql 10.0、credit-service 6.0、finance-service 5.0、warehouse-service 3.0、auth-service 2.0、api-gateway 2.0、nacos 1.0 |
| MiniMax-M3.1-Flash | ReAct | 64.0 | 78.0 | 0.0 | blockchain-gateway 36.0、credit-service 20.0、auth-service 8.0、finance-service 4.0、mysql 4.0、warehouse-service 4.0、logistics-service 1.0、redis 1.0 |
| MiniMax-M3.1-Flash | mABC | 54.0 | 88.0 | 0.0 | blockchain-gateway 29.0、mysql 16.0、warehouse-service 15.0、credit-service 12.0、logistics-service 9.0、auth-service 3.0、finance-service 2.0、enterprise-service 1.0、redis 1.0 |
| MiniMax-M3.1-Flash | MicroRCA-Agent | 36.0 | 106.0 | 0.0 | api-gateway 93.0、blockchain-gateway 5.0、mysql 3.0、nacos 2.0、credit-service 1.0、finance-service 1.0、warehouse-service 1.0 |
| MiniMax-M3.1-Flash | TrioXpert | 55.0 | 87.0 | 0.0 | blockchain-gateway 17.0、api-gateway 11.0、credit-service 11.0、auth-service 10.0、warehouse-service 8.0、finance-service 7.0、enterprise-service 7.0、mysql 5.0、fisco-node 4.0、nacos 3.0、redis 2.0、workload-runner 1.0、otel-collector 1.0 |
| MiniMax-M3.1-Flash | DecompRCA | 63.0 | 79.0 | 0.0 | blockchain-gateway 15.0、finance-service 12.0、auth-service 10.0、credit-service 10.0、warehouse-service 8.0、enterprise-service 6.0、api-gateway 5.0、logistics-service 5.0、nacos 3.0、mysql 2.0、fisco-node 1.0、otel-collector 1.0、redis 1.0 |
| DeepSeek-V4.1-Flash | Zero-shot | 83.0 | 59.0 | 0.0 | blockchain-gateway 19.0、redis 14.0、mysql 7.0、finance-service 6.0、warehouse-service 5.0、logistics-service 3.0、credit-service 3.0、otel-collector 1.0、auth-service 1.0 |
| DeepSeek-V4.1-Flash | CoT prompting | 66.0 | 76.0 | 0.0 | blockchain-gateway 25.0、redis 13.0、mysql 11.0、finance-service 7.0、warehouse-service 5.0、fisco-node 4.0、nacos 3.0、credit-service 3.0、auth-service 2.0、fisco-bcos 1.0、logistics-service 1.0、cluster-dns 1.0 |
| DeepSeek-V4.1-Flash | Few-shot | 67.0 | 75.0 | 0.0 | credit-service 21.0、blockchain-gateway 16.0、mysql 9.0、redis 8.0、logistics-service 5.0、finance-service 5.0、warehouse-service 5.0、api-gateway 3.0、auth-service 2.0、nacos 1.0 |
| DeepSeek-V4.1-Flash | ReAct | 56.0 | 86.0 | 0.0 | blockchain-gateway 37.0、finance-service 14.0、auth-service 12.0、credit-service 9.0、warehouse-service 6.0、mysql 5.0、enterprise-service 2.0、redis 1.0 |
| DeepSeek-V4.1-Flash | mABC | 73.0 | 69.0 | 0.0 | blockchain-gateway 25.0、mysql 16.0、credit-service 10.0、warehouse-service 8.0、finance-service 4.0、auth-service 3.0、redis 3.0 |
| DeepSeek-V4.1-Flash | MicroRCA-Agent | 37.0 | 105.0 | 0.0 | api-gateway 89.0、blockchain-gateway 7.0、credit-service 4.0、finance-service 3.0、logistics-service 1.0、warehouse-service 1.0 |
| DeepSeek-V4.1-Flash | TrioXpert | 45.0 | 97.0 | 0.0 | blockchain-gateway 21.0、credit-service 19.0、finance-service 15.0、warehouse-service 13.0、auth-service 9.0、api-gateway 6.0、mysql 5.0、enterprise-service 4.0、fisco-node 3.0、logistics-service 1.0、redis 1.0 |
| DeepSeek-V4.1-Flash | DecompRCA | 67.0 | 75.0 | 0.0 | auth-service 14.0、finance-service 12.0、blockchain-gateway 10.0、credit-service 9.0、enterprise-service 7.0、logistics-service 7.0、warehouse-service 7.0、api-gateway 3.0、otel-collector 2.0、fisco-node 1.0、redis 1.0、mysql 1.0、nacos 1.0 |
| Qwen3.5-Plus | Zero-shot | 59.0 | 83.0 | 0.0 | blockchain-gateway 25.0、credit-service 17.0、redis 15.0、mysql 10.0、finance-service 5.0、api-gateway 3.0、warehouse-service 3.0、logistics-service 3.0、auth-service 2.0 |
| Qwen3.5-Plus | CoT prompting | 25.0 | 117.0 | 0.0 | blockchain-gateway 45.0、fisco-bcos 25.0、redis 17.0、mysql 14.0、finance-service 5.0、warehouse-service 4.0、auth-service 3.0、cluster-dns 2.0、nacos 1.0、logistics-service 1.0 |
| Qwen3.5-Plus | Few-shot | 21.0 | 121.0 | 0.0 | credit-service 54.0、api-gateway 20.0、logistics-service 14.0、finance-service 12.0、blockchain-gateway 7.0、auth-service 5.0、mysql 4.0、warehouse-service 3.0、redis 2.0 |
| Qwen3.5-Plus | ReAct | 70.0 | 72.0 | 0.0 | blockchain-gateway 31.0、redis 11.0、mysql 11.0、credit-service 6.0、auth-service 4.0、finance-service 4.0、warehouse-service 4.0、nacos 1.0 |
| Qwen3.5-Plus | mABC | 52.0 | 90.0 | 0.0 | blockchain-gateway 32.0、mysql 30.0、redis 8.0、warehouse-service 4.0、auth-service 4.0、finance-service 4.0、nacos 4.0、credit-service 3.0、api-gateway 1.0 |
| Qwen3.5-Plus | MicroRCA-Agent | 21.0 | 121.0 | 0.0 | api-gateway 105.0、mysql 7.0、nacos 3.0、finance-service 2.0、redis 1.0、blockchain-gateway 1.0、credit-service 1.0、warehouse-service 1.0 |
| Qwen3.5-Plus | TrioXpert | 52.0 | 90.0 | 0.0 | blockchain-gateway 19.0、auth-service 11.0、mysql 10.0、warehouse-service 10.0、finance-service 9.0、credit-service 8.0、api-gateway 7.0、enterprise-service 7.0、nacos 4.0、fisco-node 3.0、redis 2.0 |
| Qwen3.5-Plus | DecompRCA | 69.0 | 73.0 | 0.0 | finance-service 13.0、blockchain-gateway 12.0、auth-service 11.0、credit-service 9.0、enterprise-service 7.0、warehouse-service 7.0、logistics-service 6.0、api-gateway 3.0、fisco-node 1.0、otel-collector 1.0、redis 1.0、mysql 1.0、nacos 1.0 |
| Qwen3.5-Flash | Zero-shot | 38.0 | 104.0 | 0.0 | blockchain-gateway 43.0、redis 17.0、mysql 17.0、credit-service 8.0、warehouse-service 7.0、logistics-service 7.0、nacos 2.0、finance-service 2.0、auth-service 1.0 |
| Qwen3.5-Flash | CoT prompting | 15.0 | 127.0 | 0.0 | blockchain-gateway 42.0、fisco-node 30.0、redis 18.0、fisco-bcos 18.0、mysql 17.0、warehouse-service 2.0 |
| Qwen3.5-Flash | Few-shot | 49.0 | 93.0 | 0.0 | credit-service 35.0、blockchain-gateway 18.0、mysql 10.0、logistics-service 8.0、api-gateway 7.0、redis 5.0、finance-service 5.0、warehouse-service 3.0、auth-service 1.0、enterprise-service 1.0 |
| Qwen3.5-Flash | ReAct | 33.0 | 109.0 | 0.0 | blockchain-gateway 56.0、mysql 21.0、finance-service 7.0、redis 6.0、auth-service 6.0、nacos 4.0、warehouse-service 4.0、credit-service 4.0、fisco-node 1.0 |
| Qwen3.5-Flash | mABC | 31.0 | 111.0 | 0.0 | blockchain-gateway 41.0、mysql 26.0、api-gateway 17.0、warehouse-service 5.0、credit-service 5.0、redis 5.0、nacos 4.0、auth-service 4.0、finance-service 2.0、enterprise-service 1.0、logistics-service 1.0 |
| Qwen3.5-Flash | MicroRCA-Agent | 46.0 | 96.0 | 0.0 | credit-service 29.0、blockchain-gateway 23.0、api-gateway 17.0、finance-service 13.0、nacos 10.0、mysql 2.0、warehouse-service 1.0、logistics-service 1.0 |
| Qwen3.5-Flash | TrioXpert | 43.0 | 99.0 | 0.0 | warehouse-service 17.0、api-gateway 16.0、credit-service 16.0、blockchain-gateway 16.0、finance-service 15.0、auth-service 8.0、enterprise-service 5.0、mysql 4.0、nacos 1.0、logistics-service 1.0 |
| Qwen3.5-Flash | DecompRCA | 64.0 | 78.0 | 0.0 | blockchain-gateway 14.0、auth-service 12.0、finance-service 12.0、enterprise-service 10.0、credit-service 10.0、warehouse-service 9.0、logistics-service 4.0、api-gateway 2.0、nacos 2.0、fisco-node 1.0、otel-collector 1.0、redis 1.0 |
| GPT-5.6-Terra | Zero-shot | 51.0 | 91.0 | 0.0 | blockchain-gateway 36.0、redis 16.0、finance-service 13.0、mysql 9.0、warehouse-service 6.0、credit-service 5.0、auth-service 3.0、logistics-service 2.0、nacos 1.0 |
| GPT-5.6-Terra | CoT prompting | 50.0 | 92.0 | 0.0 | redis 17.0、blockchain-gateway 15.0、fisco-node 15.0、cluster-dns 12.0、mysql 11.0、fisco-bcos 5.0、auth-service 4.0、finance-service 4.0、nacos 3.0、warehouse-service 3.0、credit-service 3.0 |
| GPT-5.6-Terra | Few-shot | 49.0 | 93.0 | 0.0 | blockchain-gateway 43.0、redis 17.0、finance-service 11.0、mysql 7.0、auth-service 5.0、warehouse-service 5.0、credit-service 3.0、nacos 2.0 |
| GPT-5.6-Terra | ReAct | 72.0 | 70.0 | 0.0 | blockchain-gateway 28.0、mysql 12.0、credit-service 8.0、warehouse-service 6.0、finance-service 5.0、auth-service 4.0、redis 3.0、nacos 1.0、api-gateway 1.0、fisco-node 1.0、fisco-bcos 1.0 |
| GPT-5.6-Terra | mABC | 66.0 | 75.0 | 1.0 | blockchain-gateway 35.0、mysql 24.0、credit-service 4.0、redis 3.0、auth-service 3.0、warehouse-service 3.0、nacos 2.0、finance-service 1.0 |
| GPT-5.6-Terra | MicroRCA-Agent | 59.0 | 83.0 | 0.0 | api-gateway 55.0、blockchain-gateway 11.0、mysql 5.0、auth-service 4.0、nacos 3.0、finance-service 2.0、warehouse-service 2.0、credit-service 1.0 |
| GPT-5.6-Terra | TrioXpert | 57.0 | 85.0 | 0.0 | blockchain-gateway 20.0、auth-service 10.0、credit-service 9.0、finance-service 9.0、warehouse-service 9.0、api-gateway 7.0、enterprise-service 7.0、mysql 5.0、nacos 4.0、otel-collector 2.0、redis 2.0、fisco-node 1.0 |
| GPT-5.6-Terra | DecompRCA | 51.5 | 90.5 | 0.0 | credit-service 16.0、blockchain-gateway 14.0、finance-service 13.5、auth-service 13.0、logistics-service 7.0、api-gateway 6.0、warehouse-service 6.0、enterprise-service 3.5、mysql 3.5、fisco-node 2.5、nacos 2.0、redis 1.5、otel-collector 1.0、workload-runner 1.0 |

六底座合计（48 条 = 6 个底座 × 每个底座 8 条基线）：选错的第 1 名共 4320.5 次，其中 blockchain-gateway 1225.0 次（28.4%）、api-gateway 527.0 次；错选最多的服务是 blockchain-gateway；blockchain-gateway 是该条基线错选最多的服务（并列也算）的有 33 条。

blockchain-gateway 在「错选的第 1 名」里的占比（= 该服务被错选的次数 ÷ 该条方法的错选总数；本方法逐底座，LLM 基线取最小~最大）：

| 底座 | 本方法：错选 blockchain-gateway / 错选总数（占比） | LLM 基线占比最小~最大 | 本方法占比与基线范围 |
|---|---|---|---|
| MiniMax-M3 | 13.25 / 24.75（53.5%） | 16.2%（DecompRCA） ~ 48.6%（MicroRCA-Agent） | 高于全部基线 |
| MiniMax-M3.1-Flash | 13.0 / 28.0（46.4%） | 4.7%（MicroRCA-Agent） ~ 53.8%（Few-shot） | 在基线范围内 |
| DeepSeek-V4.1-Flash | 11.75 / 29.0（40.5%） | 6.7%（MicroRCA-Agent） ~ 43.0%（ReAct） | 在基线范围内 |
| Qwen3.5-Plus | 13.75 / 35.5（38.7%） | 0.8%（MicroRCA-Agent） ~ 43.1%（ReAct） | 在基线范围内 |
| Qwen3.5-Flash | 8.0 / 32.0（25.0%） | 16.2%（TrioXpert） ~ 51.4%（ReAct） | 在基线范围内 |
| GPT-5.6-Terra | 13.0 / 31.0（41.9%） | 13.3%（MicroRCA-Agent） ~ 46.7%（mABC） | 在基线范围内 |

本方法六底座的占比：25.0%（Qwen3.5-Flash）~ 53.5%（MiniMax-M3）；高于全部 LLM 基线的底座 1 个、在基线范围内的 5 个、低于全部基线的 0 个；真因落在 blockchain-gateway 上的案数 12 / 142 = 8.5%。
