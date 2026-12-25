# 批 relative-change 的离线预检

普通连续时序使用 (故障窗均值 − 基线窗均值) / |基线窗均值|。沿用正式方法的数值精度与除零保护。基线均值为零但仍有波动时，相对变化不可计算，按 from_zero 单列。触零、重启等状态事件保留正式语义。其他模态不参与替换。

从仓库根运行，指定与适配器指纹一致的缓存目录。

```bash
.venv/bin/python -m delta_rca.ablations.relative_change \
  --adapter delta_rca/configs/gen3_adapter_synth_v8.yaml \
  --telemetry-cache delta_rca/outputs/stage2_telemetry_cache
```

snapshots 为快照数，series 为逐实例原始序列数（含按需和边指标），changed_series 为按存档精度输出有差异的序列数，newly_unscaled 为新增不可归一化的序列数，telemetry_errors 为快照内已有取数错误数。预检允许缓存子集，需另核对覆盖率。

本批只比较计算结果。未生成模型输入或运行判决。后续固定候选池、实例和证据条目，核对字符截断与表头公式说明后再比较定位准确率。

## 批 relative-table 的事实表与判决提示词接入

从仓库根执行离线对账。需要清单内第二层产物、全部正式第三层归档及与适配器匹配的双窗缓存。示例沿用裸表消融的第 3 跑选栏，可显式指定同一清单内的其他运行。

```bash
.venv/bin/python -m delta_rca.ablations.relative_change.prepare \
  --inputs delta_rca/ablations/inputs_current.json \
  --seed-run delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_modelselect_kmax10_r3 \
  --telemetry-cache delta_rca/outputs/stage2_telemetry_cache
```

默认只输出汇总。追加 `--out delta_rca/outputs/ablation_relative_pairs` 可在新目录逐案保存 formal_prompt 和 relative_prompt，供离线检查。该入口不发送请求。visible 计入正式表第 6 列可见、可比的普通时序条数，changed 统计显示值变化的条数，unavailable 统计新增无法计算的条数，cases_changed 统计至少一条读数改变的案例数。均不把图例改写计作读数变化。

先按归档点名装栏，核对正式表和判决提示词字符数，再用正式实例选择规则从原始缓存恢复均值。按正式表已展示的条目替换尺度值，不按新字符长度重新截断。零均值出现抵消时，保留原位置与 z，尺度标为不可计算。候选池、补盲、排序、调用边、附加栏、判决段及判读原则均冻结。图例同步说明第 6 列分母，实际字符数允许变化。

本对照只检验模型看到的时序尺度值对判决的作用。标准差仍用于 z、证据顺序和上游计算，不能据此推断从整个管线移除标准差的效果。
