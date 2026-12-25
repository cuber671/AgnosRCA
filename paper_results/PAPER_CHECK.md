# 论文稿数字 ↔ 冻结运行 对账（自动生成，勿手改；`paper_check.py` 重写）

来源：`paper/main.tex` 的主结果表与思考档表，共 56 行。规则：同方法、同基座，且 AC@1 / AC@3 / AC@5（百分数，一位小数）与 MRR@5（三位小数）都相同，才算对上；且必须唯一。

| 表 | 方法 | 基座 | 档 | 论文 AC@1 / AC@3 / AC@5 / MRR | 对上的冻结运行 |
|---|---|---|---|---|---|
| tab:main-results | baro | none |  | 28.9 / 62.0 / 70.4 / 0.453 | ✓ `none/baro/default/eval-baseline-baro-142` |
| tab:main-results | pyrca | none |  | 45.1 / 59.9 / 64.8 / 0.525 | ✓ `none/pyrca/default/eval-baseline-pyrca-142` |
| tab:main-results | causalrca | none |  | 4.2 / 26.8 / 46.5 / 0.189 | ✓ `none/causalrca/default/eval-baseline-causalrca-142` |
| tab:main-results | microrank | none |  | 8.5 / 23.9 / 23.9 / 0.143 | ✓ `none/microrank/default/eval-baseline-microrank-142` |
| tab:main-results | easyrca | none |  | 4.2 / 15.5 / 15.5 / 0.096 | ✓ `none/easyrca/default/eval-baseline-easyrca-142` |
| tab:main-results | tracerca | none |  | 15.5 / 22.5 / 25.4 / 0.191 | ✓ `none/tracerca/default/eval-baseline-tracerca-142` |
| tab:main-results | nezha | none |  | 10.6 / 42.3 / 61.3 / 0.286 | ✓ `none/nezha/default/eval-baseline-nezha-142` |
| tab:main-results | rcd | none |  | 9.2 / 25.4 / 51.4 / 0.214 | ✓ `none/rcd/default/eval-baseline-rcd-142` |
| tab:main-results | cot | minimax-m3 |  | 28.9 / 61.3 / 81.7 / 0.478 | ✓ `minimax-m3/cot/default/eval-baseline-cot-142` |
| tab:main-results | react | minimax-m3 |  | 39.4 / 69.7 / 80.3 / 0.552 | ✓ `minimax-m3/react/default/eval-baseline-react-142` |
| tab:main-results | mabc | minimax-m3 |  | 35.2 / 61.3 / 77.5 / 0.500 | ✓ `minimax-m3/mabc/default/eval-baseline-mabc-142` |
| tab:main-results | microrca-agent | minimax-m3 |  | 21.8 / 51.4 / 69.0 / 0.385 | ✓ `minimax-m3/microrca-agent/default/eval-baseline-microrca-agent-142` |
| tab:main-results | trioxpert | minimax-m3 |  | 37.3 / 61.3 / 73.2 / 0.506 | ✓ `minimax-m3/trioxpert/default/eval-baseline-trioxpert` |
| tab:main-results | active-rca | minimax-m3 |  | 51.4 / 80.3 / 90.1 / 0.665 | ✗ 没有运行对得上（已登记缺口：论文稿写 51.4 / 80.3 / 90.1 / 0.665；现存运行里没有一次对得上。已查过的候选：eval-ours-m3-a2en-142（52.1 / 81.0 / 90.8 / 0.672； 11-25 首跑是 56.3 / 83.1 / 90.1 / 0.697，其中 38 案因缺口开关漏开、12-02 重跑后变了）；eval-ours-m3-a2en-gapon-tdy-142 （52.1 / 81.0 / 90.8 / 0.669）；paper_final_142/minimax-m3/active-rca 实为 gapoff 变体（57.0 / 81.7 / 90.8 / 0.700）； 对它做三态折叠重放的五个口径也都不对。论文数字的出处待查，查清前这一行不能引用。） |
| tab:main-results | cot | minimax-m3.1-flash |  | 21.1 / 41.5 / 57.0 / 0.335 | ✓ `minimax-m3.1-flash/cot/max/eval-baseline-cot-m31fmax-142` |
| tab:main-results | react | minimax-m3.1-flash |  | 39.4 / 66.9 / 80.3 / 0.544 | ✓ `minimax-m3.1-flash/react/default/eval-baseline-react-m31f-142` |
| tab:main-results | mabc | minimax-m3.1-flash |  | 22.5 / 41.5 / 47.2 / 0.323 | ✓ `minimax-m3.1-flash/mabc/default/eval-baseline-mabc-m31flash-142` |
| tab:main-results | microrca-agent | minimax-m3.1-flash |  | 21.1 / 45.1 / 65.5 / 0.361 | ✓ `minimax-m3.1-flash/microrca-agent/default/eval-baseline-microrca-agent-m31flash` |
| tab:main-results | trioxpert | minimax-m3.1-flash |  | 40.1 / 62.0 / 76.1 / 0.527 | ✓ `minimax-m3.1-flash/trioxpert/default/eval-baseline-trioxpert-m31flash-142` |
| tab:main-results | active-rca | minimax-m3.1-flash |  | 45.1 / 78.9 / 87.3 / 0.618 | ✓ `minimax-m3.1-flash/active-rca/a2en/eval-ours-m31flash-a2en-142` |
| tab:main-results | cot | deepseek-v4.1-flash |  | 46.5 / 73.2 / 84.5 / 0.610 | ✓ `deepseek-v4.1-flash/cot/default/eval-baseline-cot-dsflash-142` |
| tab:main-results | react | deepseek-v4.1-flash |  | 39.4 / 52.8 / 70.4 / 0.493 | ✓ `deepseek-v4.1-flash/react/default/eval-baseline-react-dsflash-142` |
| tab:main-results | mabc | deepseek-v4.1-flash |  | 51.4 / 77.5 / 84.5 / 0.652 | ✓ `deepseek-v4.1-flash/mabc/default/eval-baseline-mabc-dsflash-142` |
| tab:main-results | microrca-agent | deepseek-v4.1-flash |  | 26.1 / 47.2 / 60.6 / 0.376 | ✓ `deepseek-v4.1-flash/microrca-agent/default/eval-baseline-microrca-agent-dsflash-142` |
| tab:main-results | trioxpert | deepseek-v4.1-flash |  | 31.7 / 64.8 / 79.6 / 0.492 | ✓ `deepseek-v4.1-flash/trioxpert/default/eval-baseline-trioxpert-dsflash-142` |
| tab:main-results | active-rca | deepseek-v4.1-flash |  | 54.9 / 81.7 / 92.3 / 0.693 | ✓ `deepseek-v4.1-flash/active-rca/a2en/eval-ours-dsflash-a2en-142` |
| tab:main-results | cot | gpt-5.6-terra |  | 35.2 / 61.3 / 80.3 / 0.508 | ✓ `gpt-5.6-terra/cot/suppress/eval-baseline-cot-terra-suppress` |
| tab:main-results | react | gpt-5.6-terra |  | 50.7 / 76.1 / 83.1 / 0.634 | ✓ `gpt-5.6-terra/react/suppress/eval-baseline-react-terra-suppress` |
| tab:main-results | mabc | gpt-5.6-terra |  | 46.5 / 73.9 / 83.1 / 0.610 | ✓ `gpt-5.6-terra/mabc/suppress-3/eval-baseline-mabc-terra-suppress3` |
| tab:main-results | microrca-agent | gpt-5.6-terra |  | 41.5 / 58.5 / 70.4 / 0.511 | ✓ `gpt-5.6-terra/microrca-agent/default/eval-baseline-microrca-agent-terra-142` |
| tab:main-results | trioxpert | gpt-5.6-terra |  | 40.1 / 63.4 / 74.6 / 0.529 | ✓ `gpt-5.6-terra/trioxpert/default/eval-baseline-trioxpert-terra-142` |
| tab:main-results | active-rca | gpt-5.6-terra |  | 54.9 / 79.6 / 84.5 / 0.671 | ✓ `gpt-5.6-terra/active-rca/en2/eval-gpt56terra-en2-142` |
| tab:thinking-axis | fewshot | minimax-m3 | 低档 | 43.0 / 72.5 / 83.1 / 0.587 | ✓ `minimax-m3/fewshot/off/eval-baseline-fewshot-m3off-142` |
| tab:thinking-axis | fewshot | minimax-m3 | 高档 | 36.6 / 69.7 / 82.4 / 0.552 | ✓ `minimax-m3/fewshot/on/eval-baseline-fewshot-m3on-142` |
| tab:thinking-axis | cot | minimax-m3 | 低档 | 28.9 / 61.3 / 81.7 / 0.478 | ✓ `minimax-m3/cot/default/eval-baseline-cot-142` |
| tab:thinking-axis | cot | minimax-m3 | 高档 | 25.4 / 46.5 / 66.2 / 0.388 | ✓ `minimax-m3/cot/on/eval-baseline-cot-m3think-142` |
| tab:thinking-axis | react | minimax-m3 | 低档 | 39.4 / 69.7 / 80.3 / 0.552 | ✓ `minimax-m3/react/default/eval-baseline-react-142` |
| tab:thinking-axis | react | minimax-m3 | 高档 | 37.3 / 71.1 / 83.1 / 0.552 | ✓ `minimax-m3/react/on/eval-baseline-react-m3think-142` |
| tab:thinking-axis | fewshot | minimax-m3.1-flash | 低档 | 34.5 / 64.1 / 76.8 / 0.513 | ✓ `minimax-m3.1-flash/fewshot/low/eval-baseline-fewshot-m31flow-142` |
| tab:thinking-axis | fewshot | minimax-m3.1-flash | 高档 | 35.9 / 68.3 / 81.0 / 0.542 | ✓ `minimax-m3.1-flash/fewshot/max/eval-baseline-fewshot-m31fmax-142` |
| tab:thinking-axis | cot | minimax-m3.1-flash | 低档 | 26.1 / 48.6 / 68.3 / 0.402 | ✓ `minimax-m3.1-flash/cot/low/eval-baseline-cot-m31flow-142` |
| tab:thinking-axis | cot | minimax-m3.1-flash | 高档 | 21.1 / 41.5 / 57.0 / 0.335 | ✓ `minimax-m3.1-flash/cot/max/eval-baseline-cot-m31fmax-142` |
| tab:thinking-axis | react | minimax-m3.1-flash | 低档 | 45.1 / 70.4 / 79.6 / 0.577 | ✓ `minimax-m3.1-flash/react/low/eval-baseline-react-m31flow-142` |
| tab:thinking-axis | react | minimax-m3.1-flash | 高档 | 39.4 / 66.9 / 80.3 / 0.544 | ✓ `minimax-m3.1-flash/react/default/eval-baseline-react-m31f-142` |
| tab:thinking-axis | fewshot | deepseek-v4.1-flash | 低档 | 47.2 / 55.6 / 71.8 / 0.545 | ✓ `deepseek-v4.1-flash/fewshot/default/eval-baseline-fewshot-dsflash-142` |
| tab:thinking-axis | fewshot | deepseek-v4.1-flash | 高档 | 45.8 / 76.1 / 84.5 / 0.619 | ✓ `deepseek-v4.1-flash/fewshot/on/eval-baseline-fewshot-dsflash-think-142` |
| tab:thinking-axis | cot | deepseek-v4.1-flash | 低档 | 46.5 / 73.2 / 84.5 / 0.610 | ✓ `deepseek-v4.1-flash/cot/default/eval-baseline-cot-dsflash-142` |
| tab:thinking-axis | cot | deepseek-v4.1-flash | 高档 | 44.4 / 69.0 / 81.0 / 0.580 | ✓ `deepseek-v4.1-flash/cot/on/eval-baseline-cot-dsflash-think-142` |
| tab:thinking-axis | react | deepseek-v4.1-flash | 低档 | 39.4 / 52.8 / 70.4 / 0.493 | ✓ `deepseek-v4.1-flash/react/default/eval-baseline-react-dsflash-142` |
| tab:thinking-axis | react | deepseek-v4.1-flash | 高档 | 46.5 / 63.4 / 76.8 / 0.569 | ✓ `deepseek-v4.1-flash/react/on/eval-baseline-react-dsflash-think-142` |
| tab:thinking-axis | fewshot | gpt-5.6-terra | 低档 | 34.5 / 69.0 / 83.1 / 0.539 | ✓ `gpt-5.6-terra/fewshot/suppress/eval-baseline-fewshot-terra-suppress` |
| tab:thinking-axis | fewshot | gpt-5.6-terra | 高档 | 28.9 / 65.5 / 81.7 / 0.499 | ✓ `gpt-5.6-terra/fewshot/default/eval-baseline-fewshot-terra` |
| tab:thinking-axis | cot | gpt-5.6-terra | 低档 | 35.2 / 61.3 / 80.3 / 0.508 | ✓ `gpt-5.6-terra/cot/suppress/eval-baseline-cot-terra-suppress` |
| tab:thinking-axis | cot | gpt-5.6-terra | 高档 | 35.2 / 59.9 / 76.1 / 0.495 | ✓ `gpt-5.6-terra/cot/default/eval-baseline-cot-terra` |
| tab:thinking-axis | react | gpt-5.6-terra | 低档 | 50.7 / 76.1 / 83.1 / 0.634 | ✓ `gpt-5.6-terra/react/suppress/eval-baseline-react-terra-suppress` |
| tab:thinking-axis | react | gpt-5.6-terra | 高档 | 55.6 / 67.6 / 78.9 / 0.638 | ✓ `gpt-5.6-terra/react/default/eval-baseline-react-terra` |

合计：对上 55 行；数字相同但不唯一 0 行；对不上 1 行（其中未登记 0 行）。
