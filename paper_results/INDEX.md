# 实验结果索引（自动生成，勿手改；`collect.py --write` 重写）

全量 142 案的运行 **275** 次，按 **基座模型 → 方法 → 变体** 排列；未收录（冒烟 / 探针 / 部分运行）97 个，见文末。

口径：AC@k = 真因在最终榜单前 k 名的案数（分母 142）；MRR@5 = 命中名次倒数的均值（未命中计 0）。所有方法用同一把尺子重算；「对账」列是重算结果与该运行自己官方汇总的比较。

## 无底座（统计 / 非 LLM 方法）

### 统计方法（非 LLM）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| BARO | — | `eval-baseline-baro-142` | 41（28.9%） | 88（62.0%） | 100（70.4%） | 0.453 | 与官方一致 | `outputs/eval-baseline-baro-142（另 1 处副本）` |
| PyRCA | — | `eval-baseline-pyrca-142` | 64（45.1%） | 85（59.9%） | 92（64.8%） | 0.525 | 与官方一致 | `outputs/eval-baseline-pyrca-142（另 1 处副本）` |
| CausalRCA | — | `eval-baseline-causalrca-142` | 6（4.2%） | 38（26.8%） | 66（46.5%） | 0.189 | 与官方一致 | `outputs/eval-baseline-causalrca-142（另 1 处副本）` |
| MicroRank | — | `eval-baseline-microrank-142` | 12（8.5%） | 34（23.9%） | 34（23.9%） | 0.143 | 与官方一致 | `outputs/eval-baseline-microrank-142（另 1 处副本）` |
| EasyRCA | — | `eval-baseline-easyrca-142` | 6（4.2%） | 22（15.5%） | 22（15.5%） | 0.096 | 与官方一致 | `outputs/eval-baseline-easyrca-142（另 1 处副本）` |
| TraceRCA | — | `eval-baseline-tracerca-142` | 22（15.5%） | 32（22.5%） | 36（25.4%） | 0.191 | 与官方一致 | `outputs/eval-baseline-tracerca-142（另 1 处副本）` |
| Nezha | — | `eval-baseline-nezha-142` | 15（10.6%） | 60（42.3%） | 87（61.3%） | 0.286 | 与官方一致 | `outputs/eval-baseline-nezha-142（另 1 处副本）` |
| RCD | — | `eval-baseline-rcd-142` | 13（9.2%） | 36（25.4%） | 73（51.4%） | 0.214 | 与官方一致 | `outputs/eval-baseline-rcd-142（另 1 处副本）` |

## MiniMax-M3

### LLM 基线

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| zero-shot | 默认 | `eval-baseline-zeroshot` | 70（49.3%） | 91（64.1%） | 107（75.4%） | 0.587 | 与官方一致 | `outputs/eval-baseline-zeroshot` |
| zero-shot | 开思考 | `eval-baseline-zeroshot-m3think-142` | 70（49.3%） | 105（73.9%） | 120（84.5%） | 0.622 | 与官方一致 | `outputs/eval-baseline-zeroshot-m3think-142` |
| CoT prompting | 默认 | `eval-baseline-cot-142` | 41（28.9%） | 87（61.3%） | 116（81.7%） | 0.478 | 与官方一致 | `outputs/eval-baseline-cot-142（另 1 处副本）` |
| CoT prompting | 开思考 | `eval-baseline-cot-m3think-142` | 36（25.4%） | 66（46.5%） | 94（66.2%） | 0.388 | 与官方一致 | `outputs/eval-baseline-cot-m3think-142（另 1 处副本）` |
| ReAct | 默认 | `eval-baseline-react-142` | 56（39.4%） | 99（69.7%） | 114（80.3%） | 0.551 | 与官方一致 | `outputs/eval-baseline-react-142（另 1 处副本）` |
| ReAct | 显式关思考 | `eval-baseline-react-m3off-142` | 56（39.4%） | 102（71.8%） | 113（79.6%） | 0.553 | 与官方一致 | `outputs/eval-baseline-react-m3off-142` |
| ReAct | 开思考 | `eval-baseline-react-m3think-142` | 53（37.3%） | 101（71.1%） | 118（83.1%） | 0.552 | 与官方一致 | `outputs/eval-baseline-react-m3think-142（另 1 处副本）` |
| mABC | 默认 | `eval-baseline-mabc-142` | 50（35.2%） | 87（61.3%） | 110（77.5%） | 0.500 | 与官方一致 | `outputs/eval-baseline-mabc-142（另 1 处副本）` |
| MicroRCA-Agent | 默认 | `eval-baseline-microrca-agent-142` | 31（21.8%） | 73（51.4%） | 98（69.0%） | 0.385 | 与官方一致 | `outputs/eval-baseline-microrca-agent-142（另 1 处副本）` |
| TrioXpert | 默认 | `eval-baseline-trioxpert` | 53（37.3%） | 87（61.3%） | 104（73.2%） | 0.505 | 与官方一致 | `outputs/eval-baseline-trioxpert（另 1 处副本）` |
| few-shot | 显式关思考 | `eval-baseline-fewshot-m3off-142` | 61（43.0%） | 103（72.5%） | 118（83.1%） | 0.587 | 与官方一致 | `outputs/eval-baseline-fewshot-m3off-142（另 1 处副本）` |
| few-shot | 开思考 | `eval-baseline-fewshot-m3on-142` | 52（36.6%） | 99（69.7%） | 117（82.4%） | 0.551 | 与官方一致 | `outputs/eval-baseline-fewshot-m3on-142（另 1 处副本）` |
| LATS-RCA | 默认 | `eval-baseline-lats-rca-142` | 55（38.7%） | 91（64.1%） | 113（79.6%） | 0.532 | 与官方一致 | `outputs/eval-baseline-lats-rca-142` |
| DecompRCA | 默认 | `eval-baseline-decoprca-142` | 68（47.9%） | 102（71.8%） | 109（76.8%） | 0.603 | 与官方一致 | `outputs/eval-baseline-decoprca-142` |

### Active-RCA（v1）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Active-RCA | a2en | `eval-ours-m3-a2en-142` | 74（52.1%） | 115（81.0%） | 129（90.8%） | 0.672 | 与官方一致 | `outputs/eval-ours-m3-a2en-142` |
| Active-RCA | a2en-gapoff | `eval-ours-m3-a2en-gapoff-142` | 81（57.0%） | 116（81.7%） | 129（90.8%） | 0.700 | 与官方一致 | `outputs/eval-ours-m3-a2en-gapoff-142` |
| Active-RCA | a2en-gapon-tdy | `eval-ours-m3-a2en-gapon-tdy-142` | 74（52.1%） | 115（81.0%） | 129（90.8%） | 0.669 | 无官方汇总 | `outputs/eval-ours-m3-a2en-gapon-tdy-142` |

### delta_rca（本方法）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| delta_rca | ablation-always_append | `ablation_alwaysappend_current_m3` | 112（78.9%） | 133（93.7%） | 136（95.8%） | 0.861 | 无官方汇总 | `delta_rca/outputs/ablation_alwaysappend_current_m3` |
| delta_rca | ablation-always_append | `ablation_alwaysappend_v8verdict_m3` | 106（74.6%） | 128（90.1%） | 136（95.8%） | 0.830 | 无官方汇总 | `delta_rca/outputs/ablation_alwaysappend_v8verdict_m3` |
| delta_rca | ablation-bare_table | `ablation_bare_table_ms4_m3_r2` | 100（70.4%） | 123（86.6%） | 133（93.7%） | 0.794 | 无官方汇总 | `delta_rca/outputs/ablation_bare_table_ms4_m3_r2` |
| delta_rca | ablation-bare_table | `ablation_baretable_kmax10_m3` | 100（70.4%） | 128（90.1%） | 133（93.7%） | 0.801 | 无官方汇总 | `delta_rca/outputs/ablation_baretable_kmax10_m3` |
| delta_rca | ablation-bare_table | `ablation_baretable_ms4_m3` | 103（72.5%） | 125（88.0%） | 134（94.4%） | 0.807 | 无官方汇总 | `delta_rca/outputs/ablation_baretable_ms4_m3` |
| delta_rca | ablation-model_select | `ablation_modelselect_current_m3` | 118（83.1%） | 135（95.1%） | 136（95.8%） | 0.887 | 无官方汇总 | `delta_rca/outputs/ablation_modelselect_current_m3` |
| delta_rca | ablation-model_select | `ablation_modelselect_current_m3_r2` | 117（82.4%） | 135（95.1%） | 136（95.8%） | 0.883 | 无官方汇总 | `delta_rca/outputs/ablation_modelselect_current_m3_r2` |
| delta_rca | ablation-nofacts | `ablation_nofacts_current_m3` | 76（53.5%） | 100（70.4%） | 117（82.4%） | 0.635 | 无官方汇总 | `delta_rca/outputs/ablation_nofacts_current_m3` |
| delta_rca | ablation-nofacts | `ablation_nofacts_ms4_m3` | 76（53.5%） | 100（70.4%） | 117（82.4%） | 0.635 | 无官方汇总 | `delta_rca/outputs/ablation_nofacts_ms4_m3` |
| delta_rca | ablation-raw_feed | `ablation_rawfeed_current_m3` | 89（62.7%） | 116（81.7%） | 124（87.3%） | 0.729 | 无官方汇总 | `delta_rca/outputs/ablation_rawfeed_current_m3` |
| delta_rca | ablation-raw_feed | `ablation_rawfeed_ms4_m3` | 87（61.3%） | 113（79.6%） | 122（85.9%） | 0.712 | 无官方汇总 | `delta_rca/outputs/ablation_rawfeed_ms4_m3` |
| delta_rca | ablation-raw_feed | `ablation_rawfeed_v8verdict_m3` | 93（65.5%） | 115（81.0%） | 124（87.3%） | 0.741 | 无官方汇总 | `delta_rca/outputs/ablation_rawfeed_v8verdict_m3` |
| delta_rca | ablation-reread | `ablation_reread_current_m3` | 118（83.1%） | 131（92.3%） | 136（95.8%） | 0.882 | 无官方汇总 | `delta_rca/outputs/ablation_reread_current_m3` |
| delta_rca | ablation-reread | `ablation_reread_ms4_m3` | 121（85.2%） | 131（92.3%） | 136（95.8%） | 0.893 | 无官方汇总 | `delta_rca/outputs/ablation_reread_ms4_m3` |
| delta_rca | ablation-reread | `ablation_reread_ms4_m3_r2` | 118（83.1%） | 130（91.5%） | 135（95.1%） | 0.877 | 无官方汇总 | `delta_rca/outputs/ablation_reread_ms4_m3_r2` |
| delta_rca | ablation-reread | `ablation_reread_ms4_m3_r3` | 115（81.0%） | 129（90.8%） | 134（94.4%） | 0.865 | 无官方汇总 | `delta_rca/outputs/ablation_reread_ms4_m3_r3` |
| delta_rca | ablation-reread | `ablation_reread_v8verdict_m3` | 113（79.6%） | 131（92.3%） | 137（96.5%） | 0.864 | 无官方汇总 | `delta_rca/outputs/ablation_reread_v8verdict_m3` |
| delta_rca | ablation-verdict_edge | `ablation_verdictedge_kmax10_m3` | 122（85.9%） | 134（94.4%） | 135（95.1%） | 0.898 | 无官方汇总 | `delta_rca/outputs/ablation_verdictedge_kmax10_m3` |
| delta_rca | call-errors | `stage3_m3_callerr_llm` | 105（73.9%） | 127（89.4%） | 133（93.7%） | 0.821 | 无官方汇总 | `delta_rca/outputs/stage3_m3_callerr_llm` |
| delta_rca | heuristic | `stage3_heuristic` | 105（73.9%） | 129（90.8%） | 135（95.1%） | 0.826 | 无官方汇总 | `delta_rca/outputs/stage3_heuristic` |
| delta_rca | heuristic | `stage3_m3_gen_v2_heur` | 110（77.5%） | 127（89.4%） | 132（93.0%） | 0.837 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v2_heur` |
| delta_rca | heuristic | `stage3_m3_gen_v2_s07_heur` | 109（76.8%） | 129（90.8%） | 132（93.0%） | 0.837 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v2_s07_heur` |
| delta_rca | heuristic | `stage3_m3_gen_v2_s13_heur` | 109（76.8%） | 130（91.5%） | 134（94.4%） | 0.838 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v2_s13_heur` |
| delta_rca | heuristic | `stage3_m3_gen_v2_singlepromo_heur` | 110（77.5%） | 126（88.7%） | 132（93.0%） | 0.836 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v2_singlepromo_heur` |
| delta_rca | heuristic | `stage3_stage2_m3_gen_heur` | 109（76.8%） | 126（88.7%） | 132（93.0%） | 0.833 | 无官方汇总 | `delta_rca/outputs/stage3_stage2_m3_gen_heur` |
| delta_rca | heuristic | `stage3_stage2_m3_gen_s07_heur` | 108（76.1%） | 129（90.8%） | 133（93.7%） | 0.835 | 无官方汇总 | `delta_rca/outputs/stage3_stage2_m3_gen_s07_heur` |
| delta_rca | heuristic | `stage3_stage2_m3_gen_s13_heur` | 109（76.8%） | 130（91.5%） | 134（94.4%） | 0.837 | 无官方汇总 | `delta_rca/outputs/stage3_stage2_m3_gen_s13_heur` |
| delta_rca | menu | `stage3_m3_gen_rt2_menu` | 95（66.9%） | 121（85.2%） | 125（88.0%） | 0.756 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_rt2_menu` |
| delta_rca | plain | `ablation_nocols_current_m3` | 112（78.9%） | 131（92.3%） | 133（93.7%） | 0.853 | 无官方汇总 | `delta_rca/outputs/ablation_nocols_current_m3` |
| delta_rca | plain | `ablation_nocols_current_m3_r2` | 112（78.9%） | 132（93.0%） | 134（94.4%） | 0.855 | 无官方汇总 | `delta_rca/outputs/ablation_nocols_current_m3_r2` |
| delta_rca | plain | `stage3_m3_fulltel_v9_llm` | 99（69.7%） | 124（87.3%） | 133（93.7%） | 0.791 | 无官方汇总 | `delta_rca/outputs/stage3_m3_fulltel_v9_llm` |
| delta_rca | plain | `stage3_m3_gen_final_check` | 98（69.0%） | 125（88.0%） | 130（91.5%） | 0.785 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_final_check` |
| delta_rca | plain | `stage3_m3_gen_llm` | 107（75.4%） | 127（89.4%） | 133（93.7%） | 0.827 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_llm` |
| delta_rca | plain | `stage3_m3_gen_rt2_llm` | 96（67.6%） | 121（85.2%） | 130（91.5%） | 0.772 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_rt2_llm` |
| delta_rca | plain | `stage3_m3_gen_v3_llm` | 56（39.4%） | 99（69.7%） | 117（82.4%） | 0.553 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v3_llm` |
| delta_rca | plain | `stage3_m3_gen_v4_llm` | 69（48.6%） | 107（75.4%） | 124（87.3%） | 0.632 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v4_llm` |
| delta_rca | plain | `stage3_m3_gen_v4p_llm` | 105（73.9%） | 114（80.3%） | 127（89.4%） | 0.787 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v4p_llm` |
| delta_rca | plain | `stage3_m3_gen_v4t_callee` | 99（69.7%） | 118（83.1%） | 128（90.1%） | 0.775 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v4t_callee` |
| delta_rca | plain | `stage3_m3_gen_v6_llm` | 100（70.4%） | 122（85.9%） | 129（90.8%） | 0.781 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v6_llm` |
| delta_rca | plain | `stage3_m3_gen_v8_llm` | 109（76.8%） | 127（89.4%） | 132（93.0%） | 0.835 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v8_llm` |
| delta_rca | plain | `stage3_m3_gen_v9_llm` | 101（71.1%） | 124（87.3%） | 132（93.0%） | 0.799 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v9_llm` |
| delta_rca | plain | `stage3_m3_gen_v9_llm_r2` | 102（71.8%） | 127（89.4%） | 133（93.7%） | 0.808 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v9_llm_r2` |
| delta_rca | plain | `stage3_m3_listwise` | 92（64.8%） | 114（80.3%） | 126（88.7%） | 0.734 | 无官方汇总 | `delta_rca/outputs/stage3_m3_listwise` |
| delta_rca | plain | `stage3_m3_listwise_v2` | 104（73.2%） | 129（90.8%） | 135（95.1%） | 0.822 | 无官方汇总 | `delta_rca/outputs/stage3_m3_listwise_v2` |
| delta_rca | plain | `stage3_m3_synth_v9_llm` | 99（69.7%） | 122（85.9%） | 130（91.5%） | 0.783 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v9_llm` |
| delta_rca | plain | `stage3_m3_v2_alpha` | 104（73.2%） | 125（88.0%） | 136（95.8%） | 0.820 | 无官方汇总 | `delta_rca/outputs/stage3_m3_v2_alpha` |
| delta_rca | plain | `stage3_m3_v2_think` | 106（74.6%） | 129（90.8%） | 136（95.8%） | 0.833 | 无官方汇总 | `delta_rca/outputs/stage3_m3_v2_think` |
| delta_rca | plain-listwise_causal | `stage3_m3_gen_v4r_causal` | 83（58.5%） | 118（83.1%） | 123（86.6%） | 0.705 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v4r_causal` |
| delta_rca | plain-listwise_check | `stage3_m3_check_llm` | 102（71.8%） | 126（88.7%） | 133（93.7%） | 0.810 | 无官方汇总 | `delta_rca/outputs/stage3_m3_check_llm` |
| delta_rca | probed | `stage3_m3_gen_probed` | 107（75.4%） | 127（89.4%） | 131（92.3%） | 0.822 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_probed` |
| delta_rca | probed | `stage3_m3_gen_v3_probed` | 68（47.9%） | 105（73.9%） | 121（85.2%） | 0.621 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v3_probed` |
| delta_rca | probed | `stage3_m3_gen_v4p_probed` | 93（65.5%） | 117（82.4%） | 124（87.3%） | 0.742 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v4p_probed` |
| delta_rca | probed | `stage3_m3_gen_v4q_probed` | 99（69.7%） | 116（81.7%） | 125（88.0%） | 0.765 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v4q_probed` |
| delta_rca | route-model_select | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10` | 120（84.5%） | 133（93.7%） | 135（95.1%） | 0.892 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10` |
| delta_rca | route-model_select | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r2` | 116（81.7%） | 133（93.7%） | 136（95.8%） | 0.875 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r2` |
| delta_rca | route-model_select | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3` | 119（83.8%） | 131（92.3%） | 135（95.1%） | 0.884 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3` |
| delta_rca | route-model_select | `stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r4` | 114（80.3%） | 131（92.3%） | 135（95.1%） | 0.863 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r4` |
| delta_rca | route-structured_multimodal | `ablation_repoolA_v8verdict_m3` | 117（82.4%） | 135（95.1%） | 136（95.8%） | 0.883 | 无官方汇总 | `delta_rca/outputs/ablation_repoolA_v8verdict_m3` |
| delta_rca | route-structured_multimodal | `ablation_repoolB_v8verdict_m3` | 116（81.7%） | 134（94.4%） | 137（96.5%） | 0.879 | 无官方汇总 | `delta_rca/outputs/ablation_repoolB_v8verdict_m3` |
| delta_rca | route-structured_multimodal | `stage3_m3_fulltel_multimodal_v9_llm` | 111（78.2%） | 127（89.4%） | 134（94.4%） | 0.847 | 无官方汇总 | `delta_rca/outputs/stage3_m3_fulltel_multimodal_v9_llm` |
| delta_rca | route-structured_multimodal | `stage3_m3_fulltel_multimodal_v9_llm_r2` | 108（76.1%） | 132（93.0%） | 137（96.5%） | 0.844 | 无官方汇总 | `delta_rca/outputs/stage3_m3_fulltel_multimodal_v9_llm_r2` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_multimodal_v9_llm` | 96（67.6%） | 125（88.0%） | 133（93.7%） | 0.783 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_multimodal_v9_llm` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v2r_multimodal_v9_llm` | 97（68.3%） | 121（85.2%） | 128（90.1%） | 0.770 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v2r_multimodal_v9_llm` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v5_multimodal_v9_llm` | 100（70.4%） | 123（86.6%） | 131（92.3%） | 0.792 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v5_multimodal_v9_llm` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v5mr_multimodal_v9_llm` | 106（74.6%） | 125（88.0%） | 128（90.1%） | 0.815 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v5mr_multimodal_v9_llm` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v6_multimodal_v9_llm` | 104（73.2%） | 128（90.1%） | 132（93.0%） | 0.819 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v6_multimodal_v9_llm` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v7_multimodal_v9_llm` | 108（76.1%） | 129（90.8%） | 134（94.4%） | 0.838 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v7_multimodal_v9_llm` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v8_multimodal_v9_llm` | 113（79.6%） | 133（93.7%） | 134（94.4%） | 0.866 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_llm` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v8_multimodal_v9_llm_r2` | 113（79.6%） | 132（93.0%） | 134（94.4%） | 0.861 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_llm_r2` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v8_multimodal_v9_llm_valclock` | 112（78.9%） | 129（90.8%） | 134（94.4%） | 0.854 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_llm_valclock` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v8_multimodal_v9_llm_valclock_r2` | 111（78.2%） | 128（90.1%） | 133（93.7%） | 0.846 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_llm_valclock_r2` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v8_multimodal_v9_verdict_llm` | 113（79.6%） | 134（94.4%） | 136（95.8%） | 0.869 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdict_llm` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v8_multimodal_v9_verdict_llm_kmax10` | 113（79.6%） | 132（93.0%） | 136（95.8%） | 0.867 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdict_llm_kmax10` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v8_multimodal_v9_verdict_llm_kmax10_r2` | 118（83.1%） | 134（94.4%） | 136（95.8%） | 0.890 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdict_llm_kmax10_r2` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v8_multimodal_v9_verdict_llm_r2` | 117（82.4%） | 135（95.1%） | 137（96.5%） | 0.887 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdict_llm_r2` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v8_multimodal_v9_verdictedge_kmax10` | 119（83.8%） | 134（94.4%） | 136（95.8%） | 0.893 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdictedge_kmax10` |
| delta_rca | route-structured_multimodal | `stage3_m3_synth_v8_multimodal_v9_verdictedge_kmax10_r2` | 117（82.4%） | 135（95.1%） | 136（95.8%） | 0.884 | 无官方汇总 | `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdictedge_kmax10_r2` |
| delta_rca | selective-plain | `stage3_m3_gen_sel_llm` | 110（77.5%） | 129（90.8%） | 133（93.7%） | 0.840 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_sel_llm` |
| delta_rca | selective-probed | `stage3_m3_gen_cont_sel_probed` | 114（80.3%） | 132（93.0%） | 135（95.1%） | 0.864 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_cont_sel_probed` |
| delta_rca | selective-probed | `stage3_m3_gen_reason_sel_probed` | 113（79.6%） | 130（91.5%） | 132（93.0%） | 0.855 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_reason_sel_probed` |
| delta_rca | selective-probed | `stage3_m3_gen_sel_probed` | 113（79.6%） | 131（92.3%） | 134（94.4%） | 0.859 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_sel_probed` |
| delta_rca | two-step-causal_fine | `stage3_m3_gen_v5_causal_fine` | 80（56.3%） | 112（78.9%） | 120（84.5%） | 0.686 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v5_causal_fine` |
| delta_rca | two-step-fine | `stage3_m3_gen_v4v_fine` | 94（66.2%） | 114（80.3%） | 127（89.4%） | 0.741 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v4v_fine` |
| delta_rca | two-step-fine | `stage3_m3_gen_v5_fine` | 96（67.6%） | 113（79.6%） | 130（91.5%） | 0.758 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v5_fine` |
| delta_rca | two-step-fine_menu | `stage3_m3_gen_rt3_finemenu` | 90（63.4%） | 120（84.5%） | 126（88.7%） | 0.739 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_rt3_finemenu` |
| delta_rca | two-step-fine_menu | `stage3_m3_gen_rt3_finemenu_v2` | 93（65.5%） | 118（83.1%） | 126（88.7%） | 0.745 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_rt3_finemenu_v2` |
| delta_rca | two-step-hypo_fine | `stage3_m3_gen_v4w_hypo_fine` | 97（68.3%） | 120（84.5%） | 127（89.4%） | 0.769 | 无官方汇总 | `delta_rca/outputs/stage3_m3_gen_v4w_hypo_fine` |

## MiniMax-M3.1-Flash

### LLM 基线

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| zero-shot | 默认 | `eval-baseline-zeroshot-m31f-142` | 72（50.7%） | 101（71.1%） | 115（81.0%） | 0.622 | 与官方一致 | `outputs/eval-baseline-zeroshot-m31f-142` |
| zero-shot | 低档 | `eval-baseline-zeroshot-m31flow-142` | 67（47.2%） | 92（64.8%） | 111（78.2%） | 0.583 | 与官方一致 | `outputs/eval-baseline-zeroshot-m31flow-142` |
| zero-shot | 同配置第 2 遍 | `eval-baseline-zeroshot-m31f2-142` | 77（54.2%） | 102（71.8%） | 117（82.4%） | 0.647 | 与官方一致 | `outputs/eval-baseline-zeroshot-m31f2-142` |
| CoT prompting | 低档 | `eval-baseline-cot-m31flow-142` | 37（26.1%） | 69（48.6%） | 97（68.3%） | 0.402 | 与官方一致 | `outputs/eval-baseline-cot-m31flow-142（另 1 处副本）` |
| CoT prompting | max_tokens 上限 | `eval-baseline-cot-m31fmax-142` | 30（21.1%） | 59（41.5%） | 81（57.0%） | 0.335 | 无官方汇总 | `outputs/eval-baseline-cot-m31fmax-142（另 1 处副本）` |
| ReAct | 默认 | `eval-baseline-react-m31f-142` | 56（39.4%） | 95（66.9%） | 114（80.3%） | 0.544 | 与官方一致 | `outputs/eval-baseline-react-m31f-142（另 1 处副本）` |
| ReAct | 低档 | `eval-baseline-react-m31flow-142` | 64（45.1%） | 100（70.4%） | 113（79.6%） | 0.577 | 与官方一致 | `outputs/eval-baseline-react-m31flow-142（另 1 处副本）` |
| mABC | 默认 | `eval-baseline-mabc-m31flash-142` | 32（22.5%） | 59（41.5%） | 67（47.2%） | 0.323 | 与官方一致 | `outputs/eval-baseline-mabc-m31flash-142（另 1 处副本）` |
| mABC | 低档 | `eval-baseline-mabc-m31flow-142` | 54（38.0%） | 86（60.6%） | 114（80.3%） | 0.520 | 与官方一致 | `outputs/eval-baseline-mabc-m31flow-142` |
| MicroRCA-Agent | 默认 | `eval-baseline-microrca-agent-m31flash` | 30（21.1%） | 64（45.1%） | 93（65.5%） | 0.361 | 与官方一致 | `outputs/eval-baseline-microrca-agent-m31flash（另 1 处副本）` |
| MicroRCA-Agent | 低档 | `eval-baseline-microrca-agent-m31flow-142` | 36（25.4%） | 70（49.3%） | 92（64.8%） | 0.390 | 与官方一致 | `outputs/eval-baseline-microrca-agent-m31flow-142` |
| TrioXpert | 默认 | `eval-baseline-trioxpert-m31flash-142` | 57（40.1%） | 88（62.0%） | 108（76.1%） | 0.527 | 与官方一致 | `outputs/eval-baseline-trioxpert-m31flash-142（另 1 处副本）` |
| TrioXpert | 低档 | `eval-baseline-trioxpert-m31flow-142` | 55（38.7%） | 85（59.9%） | 103（72.5%） | 0.508 | 无官方汇总 | `outputs/eval-baseline-trioxpert-m31flow-142` |
| few-shot | 低档 | `eval-baseline-fewshot-m31flow-142` | 49（34.5%） | 91（64.1%） | 109（76.8%） | 0.513 | 与官方一致 | `outputs/eval-baseline-fewshot-m31flow-142（另 1 处副本）` |
| few-shot | max_tokens 上限 | `eval-baseline-fewshot-m31fmax-142` | 51（35.9%） | 97（68.3%） | 115（81.0%） | 0.542 | 与官方一致 | `outputs/eval-baseline-fewshot-m31fmax-142（另 1 处副本）` |
| DecompRCA | 低档 | `eval-baseline-decoprca-m31flash-low-142` | 63（44.4%） | 104（73.2%） | 108（76.1%） | 0.580 | 与官方一致 | `outputs/eval-baseline-decoprca-m31flash-low-142` |

### Active-RCA（v1）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Active-RCA | a2en | `eval-ours-m31flash-a2en-142` | 64（45.1%） | 112（78.9%） | 124（87.3%） | 0.618 | 与官方一致 | `outputs/eval-ours-m31flash-a2en-142` |
| Active-RCA | low | `eval-ours-m31flash-low142` | 68（47.9%） | 108（76.1%） | 116（81.7%） | 0.615 | 与官方一致 | `outputs/eval-ours-m31flash-low142` |
| Active-RCA | lowen | `eval-ours-m31flash-lowen-142` | 61（43.0%） | 105（73.9%） | 113（79.6%） | 0.578 | 与官方一致 | `outputs/eval-ours-m31flash-lowen-142` |
| Active-RCA | lowen2 | `eval-ours-m31flash-lowen2-142` | 70（49.3%） | 110（77.5%） | 118（83.1%） | 0.632 | 与官方一致 | `outputs/eval-ours-m31flash-lowen2-142` |
| Active-RCA | lowen3 | `eval-ours-m31flash-lowen3-142` | 68（47.9%） | 107（75.4%） | 117（82.4%） | 0.613 | 与官方一致 | `outputs/eval-ours-m31flash-lowen3-142` |

### delta_rca（本方法）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| delta_rca | ablation-bare_table | `ablation_bare_table_m31flash_ms4` | 90（63.4%） | 122（85.9%） | 135（95.1%） | 0.757 | 无官方汇总 | `delta_rca/outputs/ablation_bare_table_m31flash_ms4` |
| delta_rca | ablation-nofacts | `ablation_nofacts_m31flash_ms4` | 75（52.8%） | 101（71.1%） | 115（81.0%） | 0.626 | 无官方汇总 | `delta_rca/outputs/ablation_nofacts_m31flash_ms4` |
| delta_rca | ablation-raw_feed | `ablation_raw_feed_m31flash_ms4` | 95（66.9%） | 119（83.8%） | 123（86.6%） | 0.753 | 无官方汇总 | `delta_rca/outputs/ablation_raw_feed_m31flash_ms4` |
| delta_rca | ablation-reread | `ablation_reread_m31flash_ms4` | 108（76.1%） | 129（90.8%） | 135（95.1%） | 0.838 | 无官方汇总 | `delta_rca/outputs/ablation_reread_m31flash_ms4` |
| delta_rca | route-model_select | `stage3_m31flash_synth_v8_multimodal_v9_modelselect_kmax10` | 114（80.3%） | 129（90.8%） | 132（93.0%） | 0.855 | 无官方汇总 | `delta_rca/outputs/stage3_m31flash_synth_v8_multimodal_v9_modelselect_kmax10` |

## DeepSeek-V4.1-Flash

### LLM 基线

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| zero-shot | 默认 | `eval-baseline-zeroshot-dsflash-142` | 83（58.5%） | 94（66.2%） | 107（75.4%） | 0.637 | 与官方一致 | `outputs/eval-baseline-zeroshot-dsflash-142` |
| zero-shot | 开思考 | `eval-baseline-zeroshot-dsflash-think-142` | 70（49.3%） | 109（76.8%） | 119（83.8%） | 0.628 | 与官方一致 | `outputs/eval-baseline-zeroshot-dsflash-think-142` |
| CoT prompting | 默认 | `eval-baseline-cot-dsflash-142` | 66（46.5%） | 104（73.2%） | 120（84.5%） | 0.610 | 与官方一致 | `outputs/eval-baseline-cot-dsflash-142（另 1 处副本）` |
| CoT prompting | 开思考 | `eval-baseline-cot-dsflash-think-142` | 63（44.4%） | 98（69.0%） | 115（81.0%） | 0.580 | 与官方一致 | `outputs/eval-baseline-cot-dsflash-think-142（另 1 处副本）` |
| ReAct | 默认 | `eval-baseline-react-dsflash-142` | 56（39.4%） | 75（52.8%） | 100（70.4%） | 0.493 | 与官方一致 | `outputs/eval-baseline-react-dsflash-142（另 1 处副本）` |
| ReAct | 显式关思考 | `eval-baseline-react-dsoff-142` | 60（42.3%） | 81（57.0%） | 102（71.8%） | 0.513 | 与官方一致 | `outputs/eval-baseline-react-dsoff-142` |
| ReAct | 开思考 | `eval-baseline-react-dsflash-think-142` | 66（46.5%） | 90（63.4%） | 109（76.8%） | 0.569 | 与官方一致 | `outputs/eval-baseline-react-dsflash-think-142（另 1 处副本）` |
| mABC | 默认 | `eval-baseline-mabc-dsflash-142` | 73（51.4%） | 110（77.5%） | 120（84.5%） | 0.652 | 与官方一致 | `outputs/eval-baseline-mabc-dsflash-142（另 1 处副本）` |
| MicroRCA-Agent | 默认 | `eval-baseline-microrca-agent-dsflash-142` | 37（26.1%） | 67（47.2%） | 86（60.6%） | 0.376 | 与官方一致 | `outputs/eval-baseline-microrca-agent-dsflash-142（另 1 处副本）` |
| TrioXpert | 默认 | `eval-baseline-trioxpert-dsflash-142` | 45（31.7%） | 92（64.8%） | 113（79.6%） | 0.491 | 与官方一致 | `outputs/eval-baseline-trioxpert-dsflash-142（另 1 处副本）` |
| few-shot | 默认 | `eval-baseline-fewshot-dsflash-142` | 67（47.2%） | 79（55.6%） | 102（71.8%） | 0.545 | 与官方一致 | `outputs/eval-baseline-fewshot-dsflash-142（另 1 处副本）` |
| few-shot | 开思考 | `eval-baseline-fewshot-dsflash-think-142` | 65（45.8%） | 108（76.1%） | 120（84.5%） | 0.619 | 与官方一致 | `outputs/eval-baseline-fewshot-dsflash-think-142（另 1 处副本）` |
| DecompRCA | 默认 | `eval-baseline-decoprca-dsflash-142` | 67（47.2%） | 104（73.2%） | 109（76.8%） | 0.598 | 与官方一致 | `outputs/eval-baseline-decoprca-dsflash-142` |

### Active-RCA（v1）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Active-RCA | a2en | `eval-ours-dsflash-a2en-142` | 78（54.9%） | 116（81.7%） | 131（92.3%） | 0.693 | 与官方一致 | `outputs/eval-ours-dsflash-a2en-142` |
| Active-RCA | a2en-gapoff | `eval-ours-dsflash-a2en-gapoff-142` | 88（62.0%） | 122（85.9%） | 128（90.1%） | 0.736 | 与官方一致 | `outputs/eval-ours-dsflash-a2en-gapoff-142` |
| Active-RCA | default | `eval-ours-dsflash-142` | 85（59.9%） | 113（79.6%） | 130（91.5%） | 0.714 | 与官方一致 | `outputs/eval-ours-dsflash-142` |

### delta_rca（本方法）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| delta_rca | ablation-bare_table | `ablation_bare_table_ds_ms4` | 106（74.6%） | 123（86.6%） | 130（91.5%） | 0.811 | 无官方汇总 | `delta_rca/outputs/ablation_bare_table_ds_ms4` |
| delta_rca | ablation-bare_table | `ablation_bare_table_ds_ms4_r2` | 106（74.6%） | 123（86.6%） | 131（92.3%） | 0.812 | 无官方汇总 | `delta_rca/outputs/ablation_bare_table_ds_ms4_r2` |
| delta_rca | ablation-nofacts | `ablation_nofacts_ds_ms4` | 74（52.1%） | 101（71.1%） | 116（81.7%） | 0.625 | 无官方汇总 | `delta_rca/outputs/ablation_nofacts_ds_ms4` |
| delta_rca | ablation-raw_feed | `ablation_rawfeed_ds_ms4` | 91（64.1%） | 117（82.4%） | 124（87.3%） | 0.737 | 无官方汇总 | `delta_rca/outputs/ablation_rawfeed_ds_ms4` |
| delta_rca | ablation-reread | `ablation_reread_ds_ms4` | 112（78.9%） | 131（92.3%） | 136（95.8%） | 0.863 | 无官方汇总 | `delta_rca/outputs/ablation_reread_ds_ms4` |
| delta_rca | ablation-reread | `ablation_reread_ds_ms4_r2` | 113（79.6%） | 131（92.3%） | 136（95.8%） | 0.866 | 无官方汇总 | `delta_rca/outputs/ablation_reread_ds_ms4_r2` |
| delta_rca | ablation-reread | `ablation_reread_ds_ms4_r3` | 113（79.6%） | 131（92.3%） | 136（95.8%） | 0.866 | 无官方汇总 | `delta_rca/outputs/ablation_reread_ds_ms4_r3` |
| delta_rca | heuristic | `stage3_ds_gen_heur` | 109（76.8%） | 128（90.1%） | 133（93.7%） | 0.838 | 无官方汇总 | `delta_rca/outputs/stage3_ds_gen_heur` |
| delta_rca | heuristic | `stage3_ds_gen_v2_heur` | 112（78.9%） | 129（90.8%） | 134（94.4%） | 0.851 | 无官方汇总 | `delta_rca/outputs/stage3_ds_gen_v2_heur` |
| delta_rca | heuristic | `stage3_ds_gen_v2_s07_heur` | 112（78.9%） | 132（93.0%） | 135（95.1%） | 0.856 | 无官方汇总 | `delta_rca/outputs/stage3_ds_gen_v2_s07_heur` |
| delta_rca | heuristic | `stage3_ds_gen_v2_s13_heur` | 110（77.5%） | 130（91.5%） | 135（95.1%） | 0.848 | 无官方汇总 | `delta_rca/outputs/stage3_ds_gen_v2_s13_heur` |
| delta_rca | heuristic | `stage3_ds_gen_v2_singlepromo_heur` | 112（78.9%） | 128（90.1%） | 134（94.4%） | 0.849 | 无官方汇总 | `delta_rca/outputs/stage3_ds_gen_v2_singlepromo_heur` |
| delta_rca | heuristic | `stage3_ds_heuristic` | 102（71.8%） | 131（92.3%） | 136（95.8%） | 0.818 | 无官方汇总 | `delta_rca/outputs/stage3_ds_heuristic` |
| delta_rca | plain | `stage3_ds_fulltel_v9_llm` | 97（68.3%） | 127（89.4%） | 133（93.7%） | 0.788 | 无官方汇总 | `delta_rca/outputs/stage3_ds_fulltel_v9_llm` |
| delta_rca | plain | `stage3_ds_gen_v9_llm` | 97（68.3%） | 126（88.7%） | 131（92.3%） | 0.781 | 无官方汇总 | `delta_rca/outputs/stage3_ds_gen_v9_llm` |
| delta_rca | plain | `stage3_ds_v2` | 108（76.1%） | 126（88.7%） | 135（95.1%） | 0.833 | 无官方汇总 | `delta_rca/outputs/stage3_ds_v2` |
| delta_rca | route-model_select | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10` | 112（78.9%） | 131（92.3%） | 137（96.5%） | 0.862 | 无官方汇总 | `delta_rca/outputs/stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10` |
| delta_rca | route-model_select | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2` | 113（79.6%） | 131（92.3%） | 136（95.8%） | 0.865 | 无官方汇总 | `delta_rca/outputs/stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r2` |
| delta_rca | route-model_select | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r3` | 113（79.6%） | 130（91.5%） | 136（95.8%） | 0.863 | 无官方汇总 | `delta_rca/outputs/stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r3` |
| delta_rca | route-model_select | `stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r4` | 114（80.3%） | 131（92.3%） | 136（95.8%） | 0.868 | 无官方汇总 | `delta_rca/outputs/stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_r4` |
| delta_rca | route-structured_multimodal | `stage3_ds_synth_v4_ds_multimodal_v9_llm` | 93（65.5%） | 121（85.2%） | 128（90.1%） | 0.755 | 无官方汇总 | `delta_rca/outputs/stage3_ds_synth_v4_ds_multimodal_v9_llm` |
| delta_rca | route-structured_multimodal | `stage3_ds_synth_v5_multimodal_v9_llm` | 96（67.6%） | 123（86.6%） | 127（89.4%） | 0.767 | 无官方汇总 | `delta_rca/outputs/stage3_ds_synth_v5_multimodal_v9_llm` |
| delta_rca | route-structured_multimodal | `stage3_ds_synth_v5w1_multimodal_v9_llm` | 96（67.6%） | 125（88.0%） | 132（93.0%） | 0.782 | 无官方汇总 | `delta_rca/outputs/stage3_ds_synth_v5w1_multimodal_v9_llm` |
| delta_rca | selective-plain | `stage3_ds_gen_sel_llm` | 111（78.2%） | 130（91.5%） | 135（95.1%） | 0.848 | 无官方汇总 | `delta_rca/outputs/stage3_ds_gen_sel_llm` |
| delta_rca | selective-probed | `stage3_ds_gen_cont_sel_probed` | 111（78.2%） | 131（92.3%） | 135（95.1%） | 0.852 | 无官方汇总 | `delta_rca/outputs/stage3_ds_gen_cont_sel_probed` |
| delta_rca | selective-probed | `stage3_ds_gen_reason_sel_probed` | 115（81.0%） | 133（93.7%） | 134（94.4%） | 0.867 | 无官方汇总 | `delta_rca/outputs/stage3_ds_gen_reason_sel_probed` |
| delta_rca | selective-probed | `stage3_ds_gen_sel_probed` | 112（78.9%） | 133（93.7%） | 134（94.4%） | 0.855 | 无官方汇总 | `delta_rca/outputs/stage3_ds_gen_sel_probed` |

## Qwen3.5-Plus

### LLM 基线

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| zero-shot | 默认 | `eval-baseline-zeroshot-qwen35plus-142` | 59（41.5%） | 84（59.2%） | 102（71.8%） | 0.523 | 与官方一致 | `outputs/eval-baseline-zeroshot-qwen35plus-142` |
| zero-shot | 开思考 | `eval-baseline-zeroshot-qwen35plus-think-142` | 47（33.1%） | 93（65.5%） | 113（79.6%） | 0.507 | 与官方一致 | `outputs/eval-baseline-zeroshot-qwen35plus-think-142` |
| CoT prompting | 默认 | `eval-baseline-cot-qwen35plus-142` | 25（17.6%） | 70（49.3%） | 112（78.9%） | 0.373 | 与官方一致 | `outputs/eval-baseline-cot-qwen35plus-142` |
| CoT prompting | 开思考 | `eval-baseline-cot-qwen35plus-think-142` | 22（15.5%） | 94（66.2%） | 116（81.7%） | 0.405 | 与官方一致 | `outputs/eval-baseline-cot-qwen35plus-think-142` |
| ReAct | 默认 | `eval-baseline-react-qwen35plus-142` | 70（49.3%） | 105（73.9%） | 116（81.7%） | 0.621 | 与官方一致 | `outputs/eval-baseline-react-qwen35plus-142` |
| ReAct | 开思考 | `eval-baseline-react-qwen35plus-think-142` | 68（47.9%） | 99（69.7%） | 113（79.6%） | 0.593 | 与官方一致 | `outputs/eval-baseline-react-qwen35plus-think-142` |
| mABC | 默认 | `eval-baseline-mabc-qwen35plus-142` | 52（36.6%） | 98（69.0%） | 117（82.4%） | 0.549 | 与官方一致 | `outputs/eval-baseline-mabc-qwen35plus-142` |
| MicroRCA-Agent | 默认 | `eval-baseline-mra-qwen35plus-142` | 21（14.8%） | 61（43.0%） | 84（59.2%） | 0.304 | 与官方一致 | `outputs/eval-baseline-mra-qwen35plus-142` |
| TrioXpert | 默认 | `eval-baseline-trioxpert-qwen35plus-142` | 52（36.6%） | 93（65.5%） | 113（79.6%） | 0.518 | 与官方一致 | `outputs/eval-baseline-trioxpert-qwen35plus-142` |
| few-shot | 默认 | `eval-baseline-fewshot-qwen35plus-142` | 21（14.8%） | 54（38.0%） | 87（61.3%） | 0.295 | 与官方一致 | `outputs/eval-baseline-fewshot-qwen35plus-142` |
| few-shot | 开思考 | `eval-baseline-fewshot-qwen35plus-think-142` | 38（26.8%） | 78（54.9%） | 104（73.2%） | 0.428 | 与官方一致 | `outputs/eval-baseline-fewshot-qwen35plus-think-142` |
| DecompRCA | 默认 | `eval-baseline-decoprca-qwen35plus-142` | 69（48.6%） | 107（75.4%） | 111（78.2%） | 0.611 | 与官方一致 | `outputs/eval-baseline-decoprca-qwen35plus-142` |

### Active-RCA（v1）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Active-RCA | default | `eval-ours-qwen35plus-142` | 54（38.0%） | 108（76.1%） | 114（80.3%） | 0.565 | 与官方一致 | `outputs/eval-ours-qwen35plus-142` |

### delta_rca（本方法）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| delta_rca | ablation-bare_table | `ablation_bare_table_qwen_ms4` | 101（71.1%） | 119（83.8%） | 132（93.0%） | 0.790 | 无官方汇总 | `delta_rca/outputs/ablation_bare_table_qwen_ms4` |
| delta_rca | ablation-bare_table | `ablation_bare_table_qwen_ms4_r2` | 106（74.6%） | 123（86.6%） | 131（92.3%） | 0.813 | 无官方汇总 | `delta_rca/outputs/ablation_bare_table_qwen_ms4_r2` |
| delta_rca | ablation-nofacts | `ablation_nofacts_qwen_ms4` | 74（52.1%） | 100（70.4%） | 117（82.4%） | 0.626 | 无官方汇总 | `delta_rca/outputs/ablation_nofacts_qwen_ms4` |
| delta_rca | ablation-raw_feed | `ablation_rawfeed_qwen_ms4` | 82（57.7%） | 113（79.6%） | 126（88.7%） | 0.704 | 无官方汇总 | `delta_rca/outputs/ablation_rawfeed_qwen_ms4` |
| delta_rca | ablation-reread | `ablation_reread_qwen_ms4` | 110（77.5%） | 130（91.5%） | 134（94.4%） | 0.840 | 无官方汇总 | `delta_rca/outputs/ablation_reread_qwen_ms4` |
| delta_rca | ablation-reread | `ablation_reread_qwen_ms4_r2` | 113（79.6%） | 131（92.3%） | 134（94.4%） | 0.850 | 无官方汇总 | `delta_rca/outputs/ablation_reread_qwen_ms4_r2` |
| delta_rca | ablation-reread | `ablation_reread_qwen_ms4_r3` | 111（78.2%） | 130（91.5%） | 134（94.4%） | 0.844 | 无官方汇总 | `delta_rca/outputs/ablation_reread_qwen_ms4_r3` |
| delta_rca | heuristic | `stage3_qwen_gen_heur` | 103（72.5%） | 126（88.7%） | 133（93.7%） | 0.814 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_gen_heur` |
| delta_rca | heuristic | `stage3_qwen_gen_v2_heur` | 106（74.6%） | 127（89.4%） | 134（94.4%） | 0.826 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_gen_v2_heur` |
| delta_rca | heuristic | `stage3_qwen_gen_v2_s07_heur` | 108（76.1%） | 130（91.5%） | 134（94.4%） | 0.835 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_gen_v2_s07_heur` |
| delta_rca | heuristic | `stage3_qwen_gen_v2_s13_heur` | 106（74.6%） | 126（88.7%） | 134（94.4%） | 0.826 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_gen_v2_s13_heur` |
| delta_rca | heuristic | `stage3_qwen_gen_v2_singlepromo_heur` | 106（74.6%） | 126（88.7%） | 134（94.4%） | 0.825 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_gen_v2_singlepromo_heur` |
| delta_rca | heuristic | `stage3_qwen_heuristic` | 97（68.3%） | 128（90.1%） | 133（93.7%） | 0.791 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_heuristic` |
| delta_rca | plain | `stage3_qwen_fulltel_v9_llm` | 102（71.8%） | 125（88.0%） | 130（91.5%） | 0.803 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_fulltel_v9_llm` |
| delta_rca | plain | `stage3_qwen_v2` | 103（72.5%） | 127（89.4%） | 134（94.4%） | 0.811 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_v2` |
| delta_rca | route-model_select | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10` | 108（76.1%） | 130（91.5%） | 134（94.4%） | 0.836 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10` |
| delta_rca | route-model_select | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r2` | 104（73.2%） | 126（88.7%） | 133（93.7%） | 0.810 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r2` |
| delta_rca | route-model_select | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3` | 107（75.4%） | 128（90.1%） | 133（93.7%） | 0.823 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r3` |
| delta_rca | route-model_select | `stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r4` | 107（75.4%） | 127（89.4%） | 134（94.4%） | 0.827 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_r4` |
| delta_rca | selective-plain | `stage3_qwen_gen_sel_llm` | 108（76.1%） | 130（91.5%） | 133（93.7%） | 0.835 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_gen_sel_llm` |
| delta_rca | selective-probed | `stage3_qwen_gen_cont_sel_probed` | 111（78.2%） | 133（93.7%） | 134（94.4%） | 0.854 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_gen_cont_sel_probed` |
| delta_rca | selective-probed | `stage3_qwen_gen_reason_sel_probed` | 106（74.6%） | 128（90.1%） | 132（93.0%） | 0.820 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_gen_reason_sel_probed` |
| delta_rca | selective-probed | `stage3_qwen_gen_sel_probed` | 106（74.6%） | 128（90.1%） | 131（92.3%） | 0.818 | 无官方汇总 | `delta_rca/outputs/stage3_qwen_gen_sel_probed` |

## Qwen3.5-Flash

### LLM 基线

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| zero-shot | 默认 | `eval-baseline-zeroshot-qwen35flash-142` | 38（26.8%） | 72（50.7%） | 96（67.6%） | 0.407 | 与官方一致 | `outputs/eval-baseline-zeroshot-qwen35flash-142` |
| zero-shot | 开思考 | `eval-baseline-zeroshot-qwen35flash-think-142` | 31（21.8%） | 75（52.8%） | 105（73.9%） | 0.408 | 与官方一致 | `outputs/eval-baseline-zeroshot-qwen35flash-think-142` |
| CoT prompting | 默认 | `eval-baseline-cot-qwen35flash-142` | 15（10.6%） | 64（45.1%） | 104（73.2%） | 0.305 | 与官方一致 | `outputs/eval-baseline-cot-qwen35flash-142` |
| CoT prompting | 开思考 | `eval-baseline-cot-qwen35flash-think-142` | 11（7.7%） | 71（50.0%） | 113（79.6%） | 0.315 | 与官方一致 | `outputs/eval-baseline-cot-qwen35flash-think-142` |
| ReAct | 默认 | `eval-baseline-react-qwen35flash-142` | 33（23.2%） | 94（66.2%） | 109（76.8%） | 0.455 | 与官方一致 | `outputs/eval-baseline-react-qwen35flash-142` |
| ReAct | 开思考 | `eval-baseline-react-qwen35flash-think-142` | 34（23.9%） | 71（50.0%） | 96（67.6%） | 0.390 | 与官方一致 | `outputs/eval-baseline-react-qwen35flash-think-142` |
| mABC | 默认 | `eval-baseline-mabc-qwen35flash-142` | 31（21.8%） | 82（57.7%） | 116（81.7%） | 0.427 | 与官方一致 | `outputs/eval-baseline-mabc-qwen35flash-142` |
| MicroRCA-Agent | 默认 | `eval-baseline-mra-qwen35flash-142` | 46（32.4%） | 79（55.6%） | 98（69.0%） | 0.456 | 与官方一致 | `outputs/eval-baseline-mra-qwen35flash-142` |
| TrioXpert | 默认 | `eval-baseline-trioxpert-qwen35flash-142` | 43（30.3%） | 88（62.0%） | 103（72.5%） | 0.463 | 与官方一致 | `outputs/eval-baseline-trioxpert-qwen35flash-142` |
| few-shot | 默认 | `eval-baseline-fewshot-qwen35flash-142` | 49（34.5%） | 77（54.2%） | 106（74.6%） | 0.476 | 与官方一致 | `outputs/eval-baseline-fewshot-qwen35flash-142` |
| few-shot | 开思考 | `eval-baseline-fewshot-qwen35flash-think-142` | 32（22.5%） | 74（52.1%） | 107（75.4%） | 0.413 | 与官方一致 | `outputs/eval-baseline-fewshot-qwen35flash-think-142` |
| DecompRCA | 默认 | `eval-baseline-decoprca-qwen35flash-142` | 64（45.1%） | 103（72.5%） | 109（76.8%） | 0.590 | 与官方一致 | `outputs/eval-baseline-decoprca-qwen35flash-142` |

### Active-RCA（v1）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Active-RCA | default | `eval-ours-qwen35flash-142` | 45（31.7%） | 101（71.1%） | 125（88.0%） | 0.520 | 与官方一致 | `outputs/eval-ours-qwen35flash-142` |

### delta_rca（本方法）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| delta_rca | ablation-bare_table | `ablation_bare_table_qwen35flash_ms4` | 101（71.1%） | 122（85.9%） | 127（89.4%） | 0.785 | 无官方汇总 | `delta_rca/outputs/ablation_bare_table_qwen35flash_ms4` |
| delta_rca | ablation-nofacts | `ablation_nofacts_qwen35flash_ms4` | 74（52.1%） | 100（70.4%） | 114（80.3%） | 0.621 | 无官方汇总 | `delta_rca/outputs/ablation_nofacts_qwen35flash_ms4` |
| delta_rca | ablation-raw_feed | `ablation_raw_feed_qwen35flash_ms4` | 77（54.2%） | 90（63.4%） | 111（78.2%） | 0.617 | 无官方汇总 | `delta_rca/outputs/ablation_raw_feed_qwen35flash_ms4` |
| delta_rca | ablation-reread | `ablation_reread_qwen35flash_ms4` | 107（75.4%） | 126（88.7%） | 133（93.7%） | 0.824 | 无官方汇总 | `delta_rca/outputs/ablation_reread_qwen35flash_ms4` |
| delta_rca | route-model_select | `stage3_qwen35flash_synth_v8_multimodal_v9_modelselect_kmax10` | 110（77.5%） | 128（90.1%） | 133（93.7%） | 0.836 | 无官方汇总 | `delta_rca/outputs/stage3_qwen35flash_synth_v8_multimodal_v9_modelselect_kmax10` |

## Qwen3.5-A3B

### LLM 基线

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| zero-shot | 默认 | `eval-baseline-zeroshot-qwen35a3b-142` | 34（23.9%） | 69（48.6%） | 98（69.0%） | 0.397 | 与官方一致 | `outputs/eval-baseline-zeroshot-qwen35a3b-142` |
| zero-shot | 开思考 | `eval-baseline-zeroshot-qwen35a3b-think-142` | 31（21.8%） | 76（53.5%） | 103（72.5%） | 0.398 | 与官方一致 | `outputs/eval-baseline-zeroshot-qwen35a3b-think-142` |
| CoT prompting | 默认 | `eval-baseline-cot-qwen35a3b-142` | 14（9.9%） | 63（44.4%） | 106（74.6%） | 0.308 | 与官方一致 | `outputs/eval-baseline-cot-qwen35a3b-142` |
| CoT prompting | 开思考 | `eval-baseline-cot-qwen35a3b-think-142` | 15（10.6%） | 68（47.9%） | 113（79.6%） | 0.328 | 与官方一致 | `outputs/eval-baseline-cot-qwen35a3b-think-142` |
| ReAct | 默认 | `eval-baseline-react-qwen35a3b-142` | 42（29.6%） | 86（60.6%） | 108（76.1%） | 0.469 | 与官方一致 | `outputs/eval-baseline-react-qwen35a3b-142` |
| mABC | 默认 | `eval-baseline-mabc-qwen35a3b-142` | 7（4.9%） | 22（15.5%） | 31（21.8%） | 0.110 | 与官方一致 | `outputs/eval-baseline-mabc-qwen35a3b-142` |
| MicroRCA-Agent | 默认 | `eval-baseline-mra-qwen35a3b-142` | 46（32.4%） | 77（54.2%） | 102（71.8%） | 0.461 | 与官方一致 | `outputs/eval-baseline-mra-qwen35a3b-142` |
| TrioXpert | 默认 | `eval-baseline-trioxpert-qwen35a3b-142` | 51（35.9%） | 91（64.1%） | 103（72.5%） | 0.501 | 与官方一致 | `outputs/eval-baseline-trioxpert-qwen35a3b-142` |
| few-shot | 默认 | `eval-baseline-fewshot-qwen35a3b-142` | 58（40.8%） | 78（54.9%） | 103（72.5%） | 0.504 | 与官方一致 | `outputs/eval-baseline-fewshot-qwen35a3b-142` |

## Qwen3.7-Plus

### LLM 基线

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| CoT prompting | 默认 | `eval-baseline-cot-qwen37plus-142` | 20（14.1%） | 83（58.5%） | 116（81.7%） | 0.386 | 与官方一致 | `outputs/eval-baseline-cot-qwen37plus-142` |

## GPT-5.6-Terra

### LLM 基线

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| zero-shot | 默认 | `eval-baseline-zeroshot-terra` | 49（34.5%） | 77（54.2%） | 112（78.9%） | 0.486 | 与官方一致 | `outputs/eval-baseline-zeroshot-terra` |
| zero-shot | 压到渠道最低档 | `eval-baseline-zeroshot-terra-suppress` | 51（35.9%） | 77（54.2%） | 110（77.5%） | 0.492 | 与官方一致 | `outputs/eval-baseline-zeroshot-terra-suppress` |
| CoT prompting | 默认 | `eval-baseline-cot-terra` | 50（35.2%） | 85（59.9%） | 108（76.1%） | 0.495 | 与官方一致 | `outputs/eval-baseline-cot-terra（另 1 处副本）` |
| CoT prompting | 压到渠道最低档 | `eval-baseline-cot-terra-suppress` | 50（35.2%） | 87（61.3%） | 114（80.3%） | 0.508 | 与官方一致 | `outputs/eval-baseline-cot-terra-suppress（另 1 处副本）` |
| ReAct | 默认 | `eval-baseline-react-terra` | 79（55.6%） | 96（67.6%） | 112（78.9%） | 0.638 | 与官方一致 | `outputs/eval-baseline-react-terra（另 1 处副本）` |
| ReAct | 压到渠道最低档 | `eval-baseline-react-terra-suppress` | 72（50.7%） | 108（76.1%） | 118（83.1%） | 0.634 | 与官方一致 | `outputs/eval-baseline-react-terra-suppress` |
| ReAct | 压到渠道最低档（第 2 遍） | `eval-baseline-react-terra-suppress2` | 73（51.4%） | 101（71.1%） | 109（76.8%） | 0.618 | 与官方一致 | `outputs/eval-baseline-react-terra-suppress2（另 1 处副本）` |
| mABC | 压到渠道最低档 | `eval-baseline-mabc-terra-suppress` | 65（45.8%） | 110（77.5%） | 121（85.2%） | 0.618 | 与官方一致 | `outputs/eval-baseline-mabc-terra-suppress` |
| mABC | 压到渠道最低档（第 2 遍） | `eval-baseline-mabc-terra-suppress2` | 63（44.4%） | 108（76.1%） | 120（84.5%） | 0.605 | 与官方一致 | `outputs/eval-baseline-mabc-terra-suppress2` |
| mABC | 压到渠道最低档（第 3 遍） | `eval-baseline-mabc-terra-suppress3` | 66（46.5%） | 105（73.9%） | 118（83.1%） | 0.610 | 与官方一致 | `outputs/eval-baseline-mabc-terra-suppress3（另 1 处副本）` |
| MicroRCA-Agent | 默认 | `eval-baseline-microrca-agent-terra-142` | 59（41.5%） | 83（58.5%） | 100（70.4%） | 0.511 | 与官方一致 | `outputs/eval-baseline-microrca-agent-terra-142（另 1 处副本）` |
| TrioXpert | 默认 | `eval-baseline-trioxpert-terra-142` | 57（40.1%） | 90（63.4%） | 106（74.6%） | 0.529 | 与官方一致 | `outputs/eval-baseline-trioxpert-terra-142（另 1 处副本）` |
| few-shot | 默认 | `eval-baseline-fewshot-terra` | 41（28.9%） | 93（65.5%） | 116（81.7%） | 0.499 | 与官方一致 | `outputs/eval-baseline-fewshot-terra（另 1 处副本）` |
| few-shot | 压到渠道最低档 | `eval-baseline-fewshot-terra-suppress` | 49（34.5%） | 98（69.0%） | 118（83.1%） | 0.539 | 与官方一致 | `outputs/eval-baseline-fewshot-terra-suppress（另 1 处副本）` |
| DecompRCA | 压到渠道最低档 | `eval-baseline-decoprca-terra-suppress` | 50（35.2%） | 90（63.4%） | 106（74.6%） | 0.501 | 与官方一致 | `outputs/eval-baseline-decoprca-terra-suppress` |
| DecompRCA | 压到渠道最低档（第 2 遍） | `eval-baseline-decoprca-terra-suppress2-142` | 53（37.3%） | 93（65.5%） | 110（77.5%） | 0.528 | 与官方一致 | `outputs/eval-baseline-decoprca-terra-suppress2-142` |

### Active-RCA（v1）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Active-RCA | a2en-gapoff | `eval-ours-terra-a2en-gapoff-142` | 73（51.4%） | 112（78.9%） | 119（83.8%） | 0.646 | 与官方一致 | `outputs/eval-ours-terra-a2en-gapoff-142` |
| Active-RCA | en | `eval-gpt56terra-en-142` | 82（57.7%） | 113（79.6%） | 116（81.7%） | 0.678 | 与官方一致 | `outputs/eval-gpt56terra-en-142` |
| Active-RCA | en2 | `eval-gpt56terra-en2-142` | 78（54.9%） | 113（79.6%） | 120（84.5%） | 0.671 | 与官方一致 | `outputs/eval-gpt56terra-en2-142` |

### delta_rca（本方法）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| delta_rca | ablation-bare_table | `ablation_bare_table_gpt56_ms4` | 90（63.4%） | 122（85.9%） | 131（92.3%） | 0.747 | 无官方汇总 | `delta_rca/outputs/ablation_bare_table_gpt56_ms4` |
| delta_rca | ablation-nofacts | `ablation_nofacts_gpt56_ms4` | 74（52.1%） | 99（69.7%） | 114（80.3%） | 0.619 | 无官方汇总 | `delta_rca/outputs/ablation_nofacts_gpt56_ms4` |
| delta_rca | ablation-raw_feed | `ablation_rawfeed_gpt56_ms4` | 96（67.6%） | 123（86.6%） | 125（88.0%） | 0.769 | 无官方汇总 | `delta_rca/outputs/ablation_rawfeed_gpt56_ms4` |
| delta_rca | ablation-reread | `ablation_reread_gpt56_ms4` | 113（79.6%） | 128（90.1%） | 135（95.1%） | 0.852 | 无官方汇总 | `delta_rca/outputs/ablation_reread_gpt56_ms4` |
| delta_rca | ablation-reread | `ablation_reread_gpt56_ms4_r2` | 105（73.9%） | 126（88.7%） | 135（95.1%） | 0.818 | 无官方汇总 | `delta_rca/outputs/ablation_reread_gpt56_ms4_r2` |
| delta_rca | ablation-reread | `ablation_reread_gpt56_ms4_r3` | 111（78.2%） | 129（90.8%） | 135（95.1%） | 0.847 | 无官方汇总 | `delta_rca/outputs/ablation_reread_gpt56_ms4_r3` |
| delta_rca | route-model_select | `stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` | 111（78.2%） | 128（90.1%） | 135（95.1%） | 0.847 | 无官方汇总 | `delta_rca/outputs/stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10` |

## GPT-5.6-Luna

### LLM 基线

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| few-shot | 默认 | `eval-baseline-fewshot-luna` | 57（40.1%） | 95（66.9%） | 116（81.7%） | 0.557 | 与官方一致 | `outputs/eval-baseline-fewshot-luna` |

### Active-RCA（v1）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Active-RCA | en | `eval-gpt56luna-en-142` | 54（38.0%） | 102（71.8%） | 115（81.0%） | 0.553 | 与官方一致 | `outputs/eval-gpt56luna-en-142` |
| Active-RCA | en-thinkoff | `eval-gpt56luna-en-thinkoff-142` | 55（38.7%） | 106（74.6%） | 118（83.1%） | 0.563 | 与官方一致 | `outputs/eval-gpt56luna-en-thinkoff-142` |

## Claude Haiku 5.5

### Active-RCA（v1）

| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |
|---|---|---|---|---|---|---|---|---|
| Active-RCA | en | `eval-claudehaiku55-en-142` | 43（30.3%） | 95（66.9%） | 114（80.3%） | 0.490 | 与官方一致 | `outputs/eval-claudehaiku55-en-142` |

## 未收录（不是全量 142 案：冒烟 / 探针 / 部分运行 / 对照子集）

| 目录 | 案数 |
|---|---|
| `delta_rca/outputs/ablation_alwaysappend_current_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_alwaysappend_v8verdict_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_bare_table_ds_ms4_smoke` | 2 |
| `delta_rca/outputs/ablation_bare_table_m31flash_ms4_smoke` | 2 |
| `delta_rca/outputs/ablation_bare_table_ms4_m3_r2_smoke` | 2 |
| `delta_rca/outputs/ablation_baretable_kmax10_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_baretable_ms4_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_modelselect_current_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_noa_kmax10_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_nocols_current_m3_r2_smoke` | 2 |
| `delta_rca/outputs/ablation_nocols_current_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_raw_feed_ds_ms4_smoke` | 2 |
| `delta_rca/outputs/ablation_raw_feed_m31flash_ms4_smoke` | 2 |
| `delta_rca/outputs/ablation_rawfeed_current_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_rawfeed_ms4_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_rawfeed_v8verdict_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_repoolA_v8verdict_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_repoolB_v8verdict_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_reread_current_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_reread_ds_ms4_smoke` | 2 |
| `delta_rca/outputs/ablation_reread_m31flash_ms4_smoke` | 2 |
| `delta_rca/outputs/ablation_reread_ms4_m3_r2_smoke` | 2 |
| `delta_rca/outputs/ablation_reread_ms4_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_reread_v8verdict_m3_smoke` | 2 |
| `delta_rca/outputs/ablation_smoke_formal_r34_pre` | 2 |
| `delta_rca/outputs/ablation_verdictedge_kmax10_m3_smoke` | 2 |
| `delta_rca/outputs/stage3_ab52_m3_llm` | 52 |
| `delta_rca/outputs/stage3_ab52_m3_probed` | 52 |
| `delta_rca/outputs/stage3_ab52_m3_probed_v2` | 52 |
| `delta_rca/outputs/stage3_ds_synth_v8_multimodal_v9_modelselect_kmax10_smoke` | 2 |
| `delta_rca/outputs/stage3_gpt56_synth_v8_multimodal_v9_modelselect_kmax10_smoke` | 2 |
| `delta_rca/outputs/stage3_m3_callerr_smoke` | 20 |
| `delta_rca/outputs/stage3_m3_check` | 2 |
| `delta_rca/outputs/stage3_m3_check_smoke` | 20 |
| `delta_rca/outputs/stage3_m3_fulltel_multimodal_smoke` | 20 |
| `delta_rca/outputs/stage3_m3_gen_v4w_hypo_smoke` | 6 |
| `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_smoke` | 2 |
| `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdict_llm_kmax10_smoke` | 2 |
| `delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdictedge_kmax10_smoke` | 2 |
| `delta_rca/outputs/stage3_m3_synth_v9_smoke` | 20 |
| `delta_rca/outputs/stage3_qwen_synth_v8_multimodal_v9_modelselect_kmax10_smoke` | 2 |
| `outputs/eval-baseline-cot-dsflash-smoke` | 1 |
| `outputs/eval-baseline-cot-dsflash-smoke-nothink` | 1 |
| `outputs/eval-baseline-cot-dsflash-think-smoke` | 2 |
| `outputs/eval-baseline-cot-m31f-142` | 3 |
| `outputs/eval-baseline-cot-m3think-smoke` | 2 |
| `outputs/eval-baseline-cot-qwen35a3b-smoke` | 1 |
| `outputs/eval-baseline-cot-terra-suppress-probe` | 4 |
| `outputs/eval-baseline-fewshot-luna-probe` | 4 |
| `outputs/eval-baseline-fewshot-qwen35plus-smoke` | 1 |
| `outputs/eval-baseline-fewshot-terra-probe` | 4 |
| `outputs/eval-baseline-fewshot-terra-suppress-probe` | 4 |
| `outputs/eval-baseline-mabc-dsflash-smoke` | 2 |
| `outputs/eval-baseline-mabc-m31flash-probe` | 3 |
| `outputs/eval-baseline-mabc-m31flash-smoke2` | 1 |
| `outputs/eval-baseline-mabc-qwen35plus-smoke-nothink` | 1 |
| `outputs/eval-baseline-mabc-terra-suppress-probe` | 4 |
| `outputs/eval-baseline-rclagent-v142k1-smoke` | 3 |
| `outputs/eval-baseline-rclagent-v142k3-smoke` | 3 |
| `outputs/eval-baseline-react-dsflash-smoke` | 2 |
| `outputs/eval-baseline-react-dsflash-think-smoke` | 2 |
| `outputs/eval-baseline-react-m3think-smoke` | 2 |
| `outputs/eval-baseline-react-qwen35plus-smoke-nothink` | 1 |
| `outputs/eval-baseline-react-terra-probe` | 4 |
| `outputs/eval-baseline-react-terra-suppress-probe` | 4 |
| `outputs/eval-baseline-react-terra-suppress3` | 16 |
| `outputs/eval-baseline-trioxpert-qwen35plus-smoke` | 1 |
| `outputs/eval-baseline-trioxpert-qwen35plus-smoke2` | 3 |
| `outputs/eval-baseline-trioxpert-qwen35plus-smoke3` | 1 |
| `outputs/eval-baseline-trioxpert-terra-probe` | 4 |
| `outputs/eval-baseline-zeroshot-dsflash-smoke-nothink` | 2 |
| `outputs/eval-baseline-zeroshot-dsflash-smoke-think` | 2 |
| `outputs/eval-baseline-zeroshot-m3think-smoke` | 2 |
| `outputs/eval-baseline-zeroshot-qwen35a3b-smoke` | 1 |
| `outputs/eval-baseline-zeroshot-terra-suppress-probe` | 4 |
| `outputs/eval-baseline-zeroshot-terra-think-probe` | 4 |
| `outputs/eval-claudehaiku55-en-smoke1` | 4 |
| `outputs/eval-gpt56luna-en-smoke1` | 4 |
| `outputs/eval-gpt56terra-en-diag8` | 8 |
| `outputs/eval-ours-dsflash-smoke` | 2 |
| `outputs/eval-ours-m3-a2en-142_a1rej137-backup` | 1 |
| `outputs/eval-ours-m3-a2en-142_gapoff38-backup` | 38 |
| `outputs/eval-ours-m3-a2en-smoke` | 2 |
| `outputs/eval-ours-m3-a2en2-smoke` | 2 |
| `outputs/eval-ours-m3-fv-en-smoke1` | 2 |
| `outputs/eval-ours-m31flash-a2cn-control37` | 142 |
| `outputs/eval-ours-m31flash-default5` | 5 |
| `outputs/eval-ours-m31flash-low5` | 5 |
| `outputs/eval-ours-m31flash-minimal5` | 5 |
| `outputs/eval-ours-qwen35a3b-142` | 142 |
| `outputs/eval-ours-qwen35plus-en-nofv-smoke1` | 4 |
| `outputs/eval-ours-qwen35plus-en-nofv-smoke2` | 12 |
| `outputs/eval-ours-qwen35plus-fv-cn-smoke1` | 2 |
| `outputs/eval-ours-qwen35plus-fv-en-smoke1` | 4 |
| `outputs/eval-ours-qwen35plus-fv-en-smoke2` | 12 |
| `outputs/eval-ours-qwen35plus-smoke3` | 1 |
| `outputs/eval-ours-terra-gapoff-smoke` | 3 |
