# RQ3 数据记录（方法形态 / 底座 / 思考档；142 案；台账截至 2026-12-10）

数据记录，只有表与口径事实。来源：`main_table.build()`（登记表 + 冻结材料，已逐格与 `numbers.json` 核对）与登记表里开思考那档的条目，本文件 `--write` 重算；**不要手改**。

## 1. 怎么读

- 口径：只比较 zero-shot / few-shot / CoT prompting / ReAct 四种形态；AC@1 / AC@3 / AC@5 / MRR@5 四个指标都比；三个因素（方法形态、底座、思考档）一次只变一个，另外两个固定。
- 最低思考档下的「四种形态 × 六底座 × 四指标」就是主表里的格子（第 2 节）。按底座看是形态的影响（第 3 节），按形态看是底座的影响（第 4 节），对应论文图 `fig:rq3-lowest-level`。
- 思考档：固定形态与底座，最低档 → 开思考，四个指标的净变化（第 5 节），对应论文图 `fig:rq3-thinking`；两档的精确值另出为 `tables/rq3-thinking.tex`（论文已无附录，此表留给单独成文的附录）。
- 表里每格只写一个数：单遍运行取那一遍；同一格在主表、本记录、论文各表里同数。

## 2. 最低思考档下的取值（主表里的格子）

### 2.1 论文口径（AC 一位小数百分比，MRR@5 三位小数）

| 底座 | 形态 | AC@1 | AC@3 | AC@5 | MRR@5 |
|---|---|---|---|---|
| MiniMax-M3 | Zero-shot | 49.3 | 64.1 | 75.4 | 0.587 |
| MiniMax-M3 | Few-shot | 43.0 | 72.5 | 83.1 | 0.587 |
| MiniMax-M3 | CoT prompting | 28.9 | 61.3 | 81.7 | 0.478 |
| MiniMax-M3 | ReAct | 39.4 | 69.7 | 80.3 | 0.551 |
| MiniMax-M3.1-Flash | Zero-shot | 47.2 | 64.8 | 78.2 | 0.583 |
| MiniMax-M3.1-Flash | Few-shot | 34.5 | 64.1 | 76.8 | 0.513 |
| MiniMax-M3.1-Flash | CoT prompting | 26.1 | 48.6 | 68.3 | 0.402 |
| MiniMax-M3.1-Flash | ReAct | 45.1 | 70.4 | 79.6 | 0.577 |
| DeepSeek-V4.1-Flash | Zero-shot | 58.5 | 66.2 | 75.4 | 0.637 |
| DeepSeek-V4.1-Flash | Few-shot | 47.2 | 55.6 | 71.8 | 0.545 |
| DeepSeek-V4.1-Flash | CoT prompting | 46.5 | 73.2 | 84.5 | 0.610 |
| DeepSeek-V4.1-Flash | ReAct | 39.4 | 52.8 | 70.4 | 0.493 |
| Qwen3.5-Plus | Zero-shot | 41.5 | 59.2 | 71.8 | 0.523 |
| Qwen3.5-Plus | Few-shot | 14.8 | 38.0 | 61.3 | 0.295 |
| Qwen3.5-Plus | CoT prompting | 17.6 | 49.3 | 78.9 | 0.373 |
| Qwen3.5-Plus | ReAct | 49.3 | 73.9 | 81.7 | 0.621 |
| Qwen3.5-Flash | Zero-shot | 26.8 | 50.7 | 67.6 | 0.407 |
| Qwen3.5-Flash | Few-shot | 34.5 | 54.2 | 74.6 | 0.476 |
| Qwen3.5-Flash | CoT prompting | 10.6 | 45.1 | 73.2 | 0.305 |
| Qwen3.5-Flash | ReAct | 23.2 | 66.2 | 76.8 | 0.455 |
| GPT-5.6-Terra | Zero-shot | 35.9 | 54.2 | 77.5 | 0.492 |
| GPT-5.6-Terra | Few-shot | 34.5 | 69.0 | 83.1 | 0.539 |
| GPT-5.6-Terra | CoT prompting | 35.2 | 61.3 | 80.3 | 0.508 |
| GPT-5.6-Terra | ReAct | 50.7 | 76.1 | 83.1 | 0.634 |

### 2.2 案数核对（MRR@5 三位小数）

| 底座 | 形态 | AC@1 | AC@3 | AC@5 | MRR@5 |
|---|---|---|---|---|
| MiniMax-M3 | Zero-shot | 70 | 91 | 107 | 0.587 |
| MiniMax-M3 | Few-shot | 61 | 103 | 118 | 0.587 |
| MiniMax-M3 | CoT prompting | 41 | 87 | 116 | 0.478 |
| MiniMax-M3 | ReAct | 56 | 99 | 114 | 0.551 |
| MiniMax-M3.1-Flash | Zero-shot | 67 | 92 | 111 | 0.583 |
| MiniMax-M3.1-Flash | Few-shot | 49 | 91 | 109 | 0.513 |
| MiniMax-M3.1-Flash | CoT prompting | 37 | 69 | 97 | 0.402 |
| MiniMax-M3.1-Flash | ReAct | 64 | 100 | 113 | 0.577 |
| DeepSeek-V4.1-Flash | Zero-shot | 83 | 94 | 107 | 0.637 |
| DeepSeek-V4.1-Flash | Few-shot | 67 | 79 | 102 | 0.545 |
| DeepSeek-V4.1-Flash | CoT prompting | 66 | 104 | 120 | 0.610 |
| DeepSeek-V4.1-Flash | ReAct | 56 | 75 | 100 | 0.493 |
| Qwen3.5-Plus | Zero-shot | 59 | 84 | 102 | 0.523 |
| Qwen3.5-Plus | Few-shot | 21 | 54 | 87 | 0.295 |
| Qwen3.5-Plus | CoT prompting | 25 | 70 | 112 | 0.373 |
| Qwen3.5-Plus | ReAct | 70 | 105 | 116 | 0.621 |
| Qwen3.5-Flash | Zero-shot | 38 | 72 | 96 | 0.407 |
| Qwen3.5-Flash | Few-shot | 49 | 77 | 106 | 0.476 |
| Qwen3.5-Flash | CoT prompting | 15 | 64 | 104 | 0.305 |
| Qwen3.5-Flash | ReAct | 33 | 94 | 109 | 0.455 |
| GPT-5.6-Terra | Zero-shot | 51 | 77 | 110 | 0.492 |
| GPT-5.6-Terra | Few-shot | 49 | 98 | 118 | 0.539 |
| GPT-5.6-Terra | CoT prompting | 50 | 87 | 114 | 0.508 |
| GPT-5.6-Terra | ReAct | 72 | 108 | 118 | 0.634 |

## 3. ① 方法形态的影响（固定底座与思考档：同一底座、同一指标上比四种形态）

| 底座 | 指标 | 最高 | 最低 | 极差（AC 百分点 / MRR） |
|---|---|---|---|--:|
| MiniMax-M3 | AC@1 | Zero-shot 49.3 | CoT prompting 28.9 | 20.4 |
| MiniMax-M3 | AC@3 | Few-shot 72.5 | CoT prompting 61.3 | 11.3 |
| MiniMax-M3 | AC@5 | Few-shot 83.1 | Zero-shot 75.4 | 7.7 |
| MiniMax-M3 | MRR@5 | Zero-shot 0.587, Few-shot 0.587 | CoT prompting 0.478 | 0.109 |
| MiniMax-M3.1-Flash | AC@1 | Zero-shot 47.2 | CoT prompting 26.1 | 21.1 |
| MiniMax-M3.1-Flash | AC@3 | ReAct 70.4 | CoT prompting 48.6 | 21.8 |
| MiniMax-M3.1-Flash | AC@5 | ReAct 79.6 | CoT prompting 68.3 | 11.3 |
| MiniMax-M3.1-Flash | MRR@5 | Zero-shot 0.583 | CoT prompting 0.402 | 0.181 |
| DeepSeek-V4.1-Flash | AC@1 | Zero-shot 58.5 | ReAct 39.4 | 19.0 |
| DeepSeek-V4.1-Flash | AC@3 | CoT prompting 73.2 | ReAct 52.8 | 20.4 |
| DeepSeek-V4.1-Flash | AC@5 | CoT prompting 84.5 | ReAct 70.4 | 14.1 |
| DeepSeek-V4.1-Flash | MRR@5 | Zero-shot 0.637 | ReAct 0.493 | 0.144 |
| Qwen3.5-Plus | AC@1 | ReAct 49.3 | Few-shot 14.8 | 34.5 |
| Qwen3.5-Plus | AC@3 | ReAct 73.9 | Few-shot 38.0 | 35.9 |
| Qwen3.5-Plus | AC@5 | ReAct 81.7 | Few-shot 61.3 | 20.4 |
| Qwen3.5-Plus | MRR@5 | ReAct 0.621 | Few-shot 0.295 | 0.326 |
| Qwen3.5-Flash | AC@1 | Few-shot 34.5 | CoT prompting 10.6 | 23.9 |
| Qwen3.5-Flash | AC@3 | ReAct 66.2 | CoT prompting 45.1 | 21.1 |
| Qwen3.5-Flash | AC@5 | ReAct 76.8 | Zero-shot 67.6 | 9.2 |
| Qwen3.5-Flash | MRR@5 | Few-shot 0.476 | CoT prompting 0.305 | 0.171 |
| GPT-5.6-Terra | AC@1 | ReAct 50.7 | Few-shot 34.5 | 16.2 |
| GPT-5.6-Terra | AC@3 | ReAct 76.1 | Zero-shot 54.2 | 21.8 |
| GPT-5.6-Terra | AC@5 | Few-shot 83.1, ReAct 83.1 | Zero-shot 77.5 | 5.6 |
| GPT-5.6-Terra | MRR@5 | ReAct 0.634 | Zero-shot 0.492 | 0.142 |

## 4. ② 底座的影响（固定形态与思考档：同一形态、同一指标上比六个底座）

| 形态 | 指标 | 最好 | 最差 | 极差（AC 百分点 / MRR） |
|---|---|---|---|--:|
| Zero-shot | AC@1 | DeepSeek-V4.1-Flash 58.5 | Qwen3.5-Flash 26.8 | 31.7 |
| Zero-shot | AC@3 | DeepSeek-V4.1-Flash 66.2 | Qwen3.5-Flash 50.7 | 15.5 |
| Zero-shot | AC@5 | MiniMax-M3.1-Flash 78.2 | Qwen3.5-Flash 67.6 | 10.6 |
| Zero-shot | MRR@5 | DeepSeek-V4.1-Flash 0.637 | Qwen3.5-Flash 0.407 | 0.230 |
| Few-shot | AC@1 | DeepSeek-V4.1-Flash 47.2 | Qwen3.5-Plus 14.8 | 32.4 |
| Few-shot | AC@3 | MiniMax-M3 72.5 | Qwen3.5-Plus 38.0 | 34.5 |
| Few-shot | AC@5 | MiniMax-M3 83.1, GPT-5.6-Terra 83.1 | Qwen3.5-Plus 61.3 | 21.8 |
| Few-shot | MRR@5 | MiniMax-M3 0.587 | Qwen3.5-Plus 0.295 | 0.292 |
| CoT prompting | AC@1 | DeepSeek-V4.1-Flash 46.5 | Qwen3.5-Flash 10.6 | 35.9 |
| CoT prompting | AC@3 | DeepSeek-V4.1-Flash 73.2 | Qwen3.5-Flash 45.1 | 28.2 |
| CoT prompting | AC@5 | DeepSeek-V4.1-Flash 84.5 | MiniMax-M3.1-Flash 68.3 | 16.2 |
| CoT prompting | MRR@5 | DeepSeek-V4.1-Flash 0.610 | Qwen3.5-Flash 0.305 | 0.305 |
| ReAct | AC@1 | GPT-5.6-Terra 50.7 | Qwen3.5-Flash 23.2 | 27.5 |
| ReAct | AC@3 | GPT-5.6-Terra 76.1 | DeepSeek-V4.1-Flash 52.8 | 23.2 |
| ReAct | AC@5 | GPT-5.6-Terra 83.1 | DeepSeek-V4.1-Flash 70.4 | 12.7 |
| ReAct | MRR@5 | GPT-5.6-Terra 0.634 | Qwen3.5-Flash 0.455 | 0.179 |

### 派生量（AC 按未取整的案数换算成百分点；MRR 为三位小数）

- AC@1：形态的极差 16.2 个百分点（GPT-5.6-Terra）~ 34.5 个百分点（Qwen3.5-Plus）；底座的极差 27.5 个百分点（ReAct）~ 35.9 个百分点（CoT prompting）。
- AC@3：形态的极差 11.3 个百分点（MiniMax-M3）~ 35.9 个百分点（Qwen3.5-Plus）；底座的极差 15.5 个百分点（Zero-shot）~ 34.5 个百分点（Few-shot）。
- AC@5：形态的极差 5.6 个百分点（GPT-5.6-Terra）~ 20.4 个百分点（Qwen3.5-Plus）；底座的极差 10.6 个百分点（Zero-shot）~ 21.8 个百分点（Few-shot）。
- MRR@5：形态的极差 0.109（MiniMax-M3）~ 0.326（Qwen3.5-Plus）；底座的极差 0.179（ReAct）~ 0.305（CoT prompting）。
- 最低档下 24 格的取值范围：AC@1 10.6~58.5；AC@3 38.0~76.1；AC@5 61.3~84.5；MRR@5 0.295~0.637。
- AC@1 上在各底座里最高的次数：Zero-shot 3、Few-shot 1、CoT prompting 0、ReAct 2（共六个底座，并列都计）。
- 三个因素各自让每个指标最多变多少（正文表 `tab:rq3-factors`，一格一个数 = 最大变化；依次 AC@1 / AC@3 / AC@5 / MRR@5，AC 百分点 / MRR@5 三位小数；形态与底座取最低档下的最大极差，思考档取 5.5 节 24 对差值的最大绝对值）：Method form 34.5 / 35.9 / 20.4 / 0.326；Backbone 35.9 / 34.5 / 21.8 / 0.305；Thinking level 12.0 / 20.4 / 15.5 / 0.133。
- 开思考 ÷ 形态、开思考 ÷ 底座（正文结尾：开思考一行四个指标都是最小，差距在 AC@5 上最小）：AC@1 0.35 / 0.33；AC@3 0.57 / 0.59；AC@5 0.76 / 0.71；MRR@5 0.41 / 0.44。

## 5. ③ 思考档（固定形态与底座：最低档 → 开思考）

### 5.1 两档各是什么（冻结材料里运行声明的档位）

| 底座 | 最低档 | 开思考 | 声明的档位记号（冻结材料） |
|---|---|---|---|
| MiniMax-M3 | disabled、disabled (vendor default) | enabled | `default、off、on` |
| MiniMax-M3.1-Flash | vendor low | vendor default (max)、vendor default (thinking on) | `default、low、max` |
| DeepSeek-V4.1-Flash | disabled (vendor default) | enabled | `default、on` |
| Qwen3.5-Plus | disabled (vendor default) | enabled | `default、on` |
| Qwen3.5-Flash | disabled (vendor default) | enabled | `default、on` |
| GPT-5.6-Terra | lowest channel level | vendor default (thinking on) | `default、suppress` |

### 5.2 两档取值（AC 案数，MRR@5 三位小数；一格一个数）

| 底座 | 形态 | AC@1 最低档 | AC@1 开思考 | AC@3 最低档 | AC@3 开思考 | AC@5 最低档 | AC@5 开思考 | MRR@5 最低档 | MRR@5 开思考 |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| MiniMax-M3 | Zero-shot | 70 | 70 | 91 | 105 | 107 | 120 | 0.587 | 0.622 |
| MiniMax-M3 | Few-shot | 61 | 52 | 103 | 99 | 118 | 117 | 0.587 | 0.551 |
| MiniMax-M3 | CoT prompting | 41 | 36 | 87 | 66 | 116 | 94 | 0.478 | 0.388 |
| MiniMax-M3 | ReAct | 56 | 53 | 99 | 101 | 114 | 118 | 0.551 | 0.552 |
| MiniMax-M3.1-Flash | Zero-shot | 67 | 72 | 92 | 101 | 111 | 115 | 0.583 | 0.622 |
| MiniMax-M3.1-Flash | Few-shot | 49 | 51 | 91 | 97 | 109 | 115 | 0.513 | 0.542 |
| MiniMax-M3.1-Flash | CoT prompting | 37 | 30 | 69 | 59 | 97 | 81 | 0.402 | 0.335 |
| MiniMax-M3.1-Flash | ReAct | 64 | 56 | 100 | 95 | 113 | 114 | 0.577 | 0.544 |
| DeepSeek-V4.1-Flash | Zero-shot | 83 | 70 | 94 | 109 | 107 | 119 | 0.637 | 0.628 |
| DeepSeek-V4.1-Flash | Few-shot | 67 | 65 | 79 | 108 | 102 | 120 | 0.545 | 0.619 |
| DeepSeek-V4.1-Flash | CoT prompting | 66 | 63 | 104 | 98 | 120 | 115 | 0.610 | 0.580 |
| DeepSeek-V4.1-Flash | ReAct | 56 | 66 | 75 | 90 | 100 | 109 | 0.493 | 0.569 |
| Qwen3.5-Plus | Zero-shot | 59 | 47 | 84 | 93 | 102 | 113 | 0.523 | 0.507 |
| Qwen3.5-Plus | Few-shot | 21 | 38 | 54 | 78 | 87 | 104 | 0.295 | 0.428 |
| Qwen3.5-Plus | CoT prompting | 25 | 22 | 70 | 94 | 112 | 116 | 0.373 | 0.405 |
| Qwen3.5-Plus | ReAct | 70 | 68 | 105 | 99 | 116 | 113 | 0.621 | 0.593 |
| Qwen3.5-Flash | Zero-shot | 38 | 31 | 72 | 75 | 96 | 105 | 0.407 | 0.408 |
| Qwen3.5-Flash | Few-shot | 49 | 32 | 77 | 74 | 106 | 107 | 0.476 | 0.413 |
| Qwen3.5-Flash | CoT prompting | 15 | 11 | 64 | 71 | 104 | 113 | 0.305 | 0.315 |
| Qwen3.5-Flash | ReAct | 33 | 34 | 94 | 71 | 109 | 96 | 0.455 | 0.390 |
| GPT-5.6-Terra | Zero-shot | 51 | 49 | 77 | 77 | 110 | 112 | 0.492 | 0.486 |
| GPT-5.6-Terra | Few-shot | 49 | 41 | 98 | 93 | 118 | 116 | 0.539 | 0.499 |
| GPT-5.6-Terra | CoT prompting | 50 | 50 | 87 | 85 | 114 | 108 | 0.508 | 0.495 |
| GPT-5.6-Terra | ReAct | 72 | 79 | 108 | 96 | 118 | 112 | 0.634 | 0.638 |

### 5.3 两档取值（论文口径）

| 底座 | 形态 | AC@1 最低档 | AC@1 开思考 | AC@3 最低档 | AC@3 开思考 | AC@5 最低档 | AC@5 开思考 | MRR@5 最低档 | MRR@5 开思考 |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| MiniMax-M3 | Zero-shot | 49.3 | 49.3 | 64.1 | 73.9 | 75.4 | 84.5 | 0.587 | 0.622 |
| MiniMax-M3 | Few-shot | 43.0 | 36.6 | 72.5 | 69.7 | 83.1 | 82.4 | 0.587 | 0.551 |
| MiniMax-M3 | CoT prompting | 28.9 | 25.4 | 61.3 | 46.5 | 81.7 | 66.2 | 0.478 | 0.388 |
| MiniMax-M3 | ReAct | 39.4 | 37.3 | 69.7 | 71.1 | 80.3 | 83.1 | 0.551 | 0.552 |
| MiniMax-M3.1-Flash | Zero-shot | 47.2 | 50.7 | 64.8 | 71.1 | 78.2 | 81.0 | 0.583 | 0.622 |
| MiniMax-M3.1-Flash | Few-shot | 34.5 | 35.9 | 64.1 | 68.3 | 76.8 | 81.0 | 0.513 | 0.542 |
| MiniMax-M3.1-Flash | CoT prompting | 26.1 | 21.1 | 48.6 | 41.5 | 68.3 | 57.0 | 0.402 | 0.335 |
| MiniMax-M3.1-Flash | ReAct | 45.1 | 39.4 | 70.4 | 66.9 | 79.6 | 80.3 | 0.577 | 0.544 |
| DeepSeek-V4.1-Flash | Zero-shot | 58.5 | 49.3 | 66.2 | 76.8 | 75.4 | 83.8 | 0.637 | 0.628 |
| DeepSeek-V4.1-Flash | Few-shot | 47.2 | 45.8 | 55.6 | 76.1 | 71.8 | 84.5 | 0.545 | 0.619 |
| DeepSeek-V4.1-Flash | CoT prompting | 46.5 | 44.4 | 73.2 | 69.0 | 84.5 | 81.0 | 0.610 | 0.580 |
| DeepSeek-V4.1-Flash | ReAct | 39.4 | 46.5 | 52.8 | 63.4 | 70.4 | 76.8 | 0.493 | 0.569 |
| Qwen3.5-Plus | Zero-shot | 41.5 | 33.1 | 59.2 | 65.5 | 71.8 | 79.6 | 0.523 | 0.507 |
| Qwen3.5-Plus | Few-shot | 14.8 | 26.8 | 38.0 | 54.9 | 61.3 | 73.2 | 0.295 | 0.428 |
| Qwen3.5-Plus | CoT prompting | 17.6 | 15.5 | 49.3 | 66.2 | 78.9 | 81.7 | 0.373 | 0.405 |
| Qwen3.5-Plus | ReAct | 49.3 | 47.9 | 73.9 | 69.7 | 81.7 | 79.6 | 0.621 | 0.593 |
| Qwen3.5-Flash | Zero-shot | 26.8 | 21.8 | 50.7 | 52.8 | 67.6 | 73.9 | 0.407 | 0.408 |
| Qwen3.5-Flash | Few-shot | 34.5 | 22.5 | 54.2 | 52.1 | 74.6 | 75.4 | 0.476 | 0.413 |
| Qwen3.5-Flash | CoT prompting | 10.6 | 7.7 | 45.1 | 50.0 | 73.2 | 79.6 | 0.305 | 0.315 |
| Qwen3.5-Flash | ReAct | 23.2 | 23.9 | 66.2 | 50.0 | 76.8 | 67.6 | 0.455 | 0.390 |
| GPT-5.6-Terra | Zero-shot | 35.9 | 34.5 | 54.2 | 54.2 | 77.5 | 78.9 | 0.492 | 0.486 |
| GPT-5.6-Terra | Few-shot | 34.5 | 28.9 | 69.0 | 65.5 | 83.1 | 81.7 | 0.539 | 0.499 |
| GPT-5.6-Terra | CoT prompting | 35.2 | 35.2 | 61.3 | 59.9 | 80.3 | 76.1 | 0.508 | 0.495 |
| GPT-5.6-Terra | ReAct | 50.7 | 55.6 | 76.1 | 67.6 | 83.1 | 78.9 | 0.634 | 0.638 |

### 5.4 差值 = 开思考 − 最低档（AC 案数，MRR@5 三位小数；柱状图画净变化）

| 底座 | 形态 | AC@1 | AC@3 | AC@5 | MRR@5 |
|---|---|---|---|---|
| MiniMax-M3 | Zero-shot | +0 | +14 | +13 | +0.035 |
| MiniMax-M3 | Few-shot | -9 | -4 | -1 | -0.036 |
| MiniMax-M3 | CoT prompting | -5 | -21 | -22 | -0.090 |
| MiniMax-M3 | ReAct | -3 | +2 | +4 | +0.001 |
| MiniMax-M3.1-Flash | Zero-shot | +5 | +9 | +4 | +0.039 |
| MiniMax-M3.1-Flash | Few-shot | +2 | +6 | +6 | +0.029 |
| MiniMax-M3.1-Flash | CoT prompting | -7 | -10 | -16 | -0.067 |
| MiniMax-M3.1-Flash | ReAct | -8 | -5 | +1 | -0.033 |
| DeepSeek-V4.1-Flash | Zero-shot | -13 | +15 | +12 | -0.009 |
| DeepSeek-V4.1-Flash | Few-shot | -2 | +29 | +18 | +0.074 |
| DeepSeek-V4.1-Flash | CoT prompting | -3 | -6 | -5 | -0.030 |
| DeepSeek-V4.1-Flash | ReAct | +10 | +15 | +9 | +0.076 |
| Qwen3.5-Plus | Zero-shot | -12 | +9 | +11 | -0.016 |
| Qwen3.5-Plus | Few-shot | +17 | +24 | +17 | +0.133 |
| Qwen3.5-Plus | CoT prompting | -3 | +24 | +4 | +0.032 |
| Qwen3.5-Plus | ReAct | -2 | -6 | -3 | -0.028 |
| Qwen3.5-Flash | Zero-shot | -7 | +3 | +9 | +0.001 |
| Qwen3.5-Flash | Few-shot | -17 | -3 | +1 | -0.063 |
| Qwen3.5-Flash | CoT prompting | -4 | +7 | +9 | +0.010 |
| Qwen3.5-Flash | ReAct | +1 | -23 | -13 | -0.065 |
| GPT-5.6-Terra | Zero-shot | -2 | +0 | +2 | -0.006 |
| GPT-5.6-Terra | Few-shot | -8 | -5 | -2 | -0.040 |
| GPT-5.6-Terra | CoT prompting | +0 | -2 | -6 | -0.013 |
| GPT-5.6-Terra | ReAct | +7 | -12 | -6 | +0.004 |

### 5.5 升 / 平 / 降的配对数与差值范围

| 范围 | 指标 | 降 | 平 | 升 | 最小差 | 最大差 |
|---|---|--:|--:|--:|--:|--:|
| 24 对 | AC@1 | 16 | 2 | 6 | -17 | +17 |
| 24 对 | AC@3 | 11 | 1 | 12 | -23 | +29 |
| 24 对 | AC@5 | 9 | 0 | 15 | -22 | +18 |
| 24 对 | MRR@5 | 13 | 0 | 11 | -0.090 | +0.133 |
| 仅 Zero-shot | AC@1 | 4 | 1 | 1 | -13 | +5 |
| 仅 Zero-shot | AC@3 | 0 | 1 | 5 | +0 | +15 |
| 仅 Zero-shot | AC@5 | 0 | 0 | 6 | +2 | +13 |
| 仅 Zero-shot | MRR@5 | 3 | 0 | 3 | -0.016 | +0.039 |
| 仅 Few-shot | AC@1 | 4 | 0 | 2 | -17 | +17 |
| 仅 Few-shot | AC@3 | 3 | 0 | 3 | -5 | +29 |
| 仅 Few-shot | AC@5 | 2 | 0 | 4 | -2 | +18 |
| 仅 Few-shot | MRR@5 | 3 | 0 | 3 | -0.063 | +0.133 |
| 仅 CoT prompting | AC@1 | 5 | 1 | 0 | -7 | +0 |
| 仅 CoT prompting | AC@3 | 4 | 0 | 2 | -21 | +24 |
| 仅 CoT prompting | AC@5 | 4 | 0 | 2 | -22 | +9 |
| 仅 CoT prompting | MRR@5 | 4 | 0 | 2 | -0.090 | +0.032 |
| 仅 ReAct | AC@1 | 3 | 0 | 3 | -8 | +10 |
| 仅 ReAct | AC@3 | 4 | 0 | 2 | -23 | +15 |
| 仅 ReAct | AC@5 | 3 | 0 | 3 | -13 | +9 |
| 仅 ReAct | MRR@5 | 3 | 0 | 3 | -0.065 | +0.076 |

- 24 对的平均变化（开思考 − 最低档）：AC@1 -2.6 案（-1.8 个百分点）；AC@3 +2.5 案（+1.8 个百分点）；AC@5 +1.9 案（+1.3 个百分点）；MRR@5 -0.003。

### 5.6 每格出处

| 底座 | 形态 | 最低档登记项 | 最低档运行 | 开思考登记项 | 开思考运行 |
|---|---|---|---|---|---|
| MiniMax-M3 | Zero-shot | `baseline_m3_zeroshot` | `minimax-m3/zeroshot/default/eval-baseline-zeroshot` | `think_m3_zeroshot_high` | `minimax-m3/zeroshot/on/eval-baseline-zeroshot-m3think-142` |
| MiniMax-M3 | Few-shot | `think_m3_fewshot_low` | `minimax-m3/fewshot/off/eval-baseline-fewshot-m3off-142` | `think_m3_fewshot_high` | `minimax-m3/fewshot/on/eval-baseline-fewshot-m3on-142` |
| MiniMax-M3 | CoT prompting | `baseline_m3_cot` | `minimax-m3/cot/default/eval-baseline-cot-142` | `think_m3_cot_high` | `minimax-m3/cot/on/eval-baseline-cot-m3think-142` |
| MiniMax-M3 | ReAct | `baseline_m3_react` | `minimax-m3/react/default/eval-baseline-react-142` | `think_m3_react_high` | `minimax-m3/react/on/eval-baseline-react-m3think-142` |
| MiniMax-M3.1-Flash | Zero-shot | `baseline_m3_1_flash_zeroshot_low` | `minimax-m3.1-flash/zeroshot/low/eval-baseline-zeroshot-m31flow-142` | `think_m3_1_flash_zeroshot_high` | `minimax-m3.1-flash/zeroshot/default/eval-baseline-zeroshot-m31f-142` |
| MiniMax-M3.1-Flash | Few-shot | `think_m3_1_flash_fewshot_low` | `minimax-m3.1-flash/fewshot/low/eval-baseline-fewshot-m31flow-142` | `think_m3_1_flash_fewshot_high` | `minimax-m3.1-flash/fewshot/max/eval-baseline-fewshot-m31fmax-142` |
| MiniMax-M3.1-Flash | CoT prompting | `think_m3_1_flash_cot_low` | `minimax-m3.1-flash/cot/low/eval-baseline-cot-m31flow-142` | `think_m3_1_flash_cot_high` | `minimax-m3.1-flash/cot/max/eval-baseline-cot-m31fmax-142` |
| MiniMax-M3.1-Flash | ReAct | `think_m3_1_flash_react_low` | `minimax-m3.1-flash/react/low/eval-baseline-react-m31flow-142` | `think_m3_1_flash_react_high` | `minimax-m3.1-flash/react/default/eval-baseline-react-m31f-142` |
| DeepSeek-V4.1-Flash | Zero-shot | `baseline_ds_zeroshot` | `deepseek-v4.1-flash/zeroshot/default/eval-baseline-zeroshot-dsflash-142` | `think_dsflash_zeroshot_high` | `deepseek-v4.1-flash/zeroshot/on/eval-baseline-zeroshot-dsflash-think-142` |
| DeepSeek-V4.1-Flash | Few-shot | `think_dsflash_fewshot_low` | `deepseek-v4.1-flash/fewshot/default/eval-baseline-fewshot-dsflash-142` | `think_dsflash_fewshot_high` | `deepseek-v4.1-flash/fewshot/on/eval-baseline-fewshot-dsflash-think-142` |
| DeepSeek-V4.1-Flash | CoT prompting | `baseline_dsflash_cot` | `deepseek-v4.1-flash/cot/default/eval-baseline-cot-dsflash-142` | `think_dsflash_cot_high` | `deepseek-v4.1-flash/cot/on/eval-baseline-cot-dsflash-think-142` |
| DeepSeek-V4.1-Flash | ReAct | `baseline_dsflash_react` | `deepseek-v4.1-flash/react/default/eval-baseline-react-dsflash-142` | `think_dsflash_react_high` | `deepseek-v4.1-flash/react/on/eval-baseline-react-dsflash-think-142` |
| Qwen3.5-Plus | Zero-shot | `baseline_qwen_zeroshot` | `qwen3.5-plus/zeroshot/default/eval-baseline-zeroshot-qwen35plus-142` | `think_qwen35plus_zeroshot_high` | `qwen3.5-plus/zeroshot/on/eval-baseline-zeroshot-qwen35plus-think-142` |
| Qwen3.5-Plus | Few-shot | `baseline_qwen_fewshot` | `qwen3.5-plus/fewshot/default/eval-baseline-fewshot-qwen35plus-142` | `think_qwen35plus_fewshot_high` | `qwen3.5-plus/fewshot/on/eval-baseline-fewshot-qwen35plus-think-142` |
| Qwen3.5-Plus | CoT prompting | `baseline_qwen_cot` | `qwen3.5-plus/cot/default/eval-baseline-cot-qwen35plus-142` | `think_qwen35plus_cot_high` | `qwen3.5-plus/cot/on/eval-baseline-cot-qwen35plus-think-142` |
| Qwen3.5-Plus | ReAct | `baseline_qwen_react` | `qwen3.5-plus/react/default/eval-baseline-react-qwen35plus-142` | `think_qwen35plus_react_high` | `qwen3.5-plus/react/on/eval-baseline-react-qwen35plus-think-142` |
| Qwen3.5-Flash | Zero-shot | `baseline_qwen35flash_zeroshot` | `qwen3.5-flash/zeroshot/default/eval-baseline-zeroshot-qwen35flash-142` | `think_qwen35flash_zeroshot_high` | `qwen3.5-flash/zeroshot/on/eval-baseline-zeroshot-qwen35flash-think-142` |
| Qwen3.5-Flash | Few-shot | `baseline_qwen35flash_fewshot` | `qwen3.5-flash/fewshot/default/eval-baseline-fewshot-qwen35flash-142` | `think_qwen35flash_fewshot_high` | `qwen3.5-flash/fewshot/on/eval-baseline-fewshot-qwen35flash-think-142` |
| Qwen3.5-Flash | CoT prompting | `baseline_qwen35flash_cot` | `qwen3.5-flash/cot/default/eval-baseline-cot-qwen35flash-142` | `think_qwen35flash_cot_high` | `qwen3.5-flash/cot/on/eval-baseline-cot-qwen35flash-think-142` |
| Qwen3.5-Flash | ReAct | `baseline_qwen35flash_react` | `qwen3.5-flash/react/default/eval-baseline-react-qwen35flash-142` | `think_qwen35flash_react_high` | `qwen3.5-flash/react/on/eval-baseline-react-qwen35flash-think-142` |
| GPT-5.6-Terra | Zero-shot | `baseline_gpt_zeroshot` | `gpt-5.6-terra/zeroshot/suppress/eval-baseline-zeroshot-terra-suppress` | `think_terra_zeroshot_high` | `gpt-5.6-terra/zeroshot/default/eval-baseline-zeroshot-terra` |
| GPT-5.6-Terra | Few-shot | `think_terra_fewshot_low` | `gpt-5.6-terra/fewshot/suppress/eval-baseline-fewshot-terra-suppress` | `think_terra_fewshot_high` | `gpt-5.6-terra/fewshot/default/eval-baseline-fewshot-terra` |
| GPT-5.6-Terra | CoT prompting | `baseline_terra_cot` | `gpt-5.6-terra/cot/suppress/eval-baseline-cot-terra-suppress` | `think_terra_cot_high` | `gpt-5.6-terra/cot/default/eval-baseline-cot-terra` |
| GPT-5.6-Terra | ReAct | `baseline_terra_react` | `gpt-5.6-terra/react/suppress/eval-baseline-react-terra-suppress` | `think_terra_react_high` | `gpt-5.6-terra/react/default/eval-baseline-react-terra` |

## 6. 与本方法的对照（只列数）

- 四种形态在两档全部 48 个格子里各指标的最高值：AC@1 58.5；AC@3 76.8；AC@5 84.5；MRR@5 0.638。
- 本方法（主表，最低档）各底座的取值：

| 底座 | AC@1 | AC@3 | AC@5 | MRR@5 |
|---|---|---|---|---|
| MiniMax-M3 | 82.6 | 93.0 | 95.2 | 0.879 |
| MiniMax-M3.1-Flash | 80.3 | 90.8 | 93.0 | 0.855 |
| DeepSeek-V4.1-Flash | 79.6 | 92.1 | 96.0 | 0.864 |
| Qwen3.5-Plus | 75.0 | 90.0 | 94.0 | 0.824 |
| Qwen3.5-Flash | 77.5 | 90.1 | 93.7 | 0.836 |
| GPT-5.6-Terra | 78.2 | 90.1 | 95.1 | 0.847 |

## 7. 口径事实

- 最低档 = 主表那一格的同一遍运行；开思考那档 = 登记项 `think_*_high`，各一遍。两档都是单遍运行，AC 的差值是整数案。
- 差值是净变化（开思考命中的案数 − 最低档命中的案数），不是逐案方向一致的案数；逐案材料不在本记录里。
- 本方法只有最低档的运行（MiniMax-M3.1-Flash 为厂商低档、GPT-5.6-Terra 为渠道最低档），没有开思考的对照，所以不进本节的图。
- mABC / MicroRCA-Agent / TrioXpert / DecompRCA 没有开思考的运行，不进本节的比较（只在主表里）。
- 每个方法、每个底座、每档各只用一个数（单遍运行）。
