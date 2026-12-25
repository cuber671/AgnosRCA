"""消融臂 w/ Bare-Table：裸表排序——拆光判读脚手架（delta_rca/ablations；GT 盲、零现采）。

拆什么：第三层的判读脚手架 = 判决段（显著性排序榜 + 方向尾巴）+ 四条判读原则。本臂一次全拆：
提示词 = 任务说明 + 只摆事实表（与正式逐字节同一套，含分流补栏）+ 一句极简排名指令 + 回复 JSON 格式。
检验「判读脚手架总共值多少」：裸表 ≈ 完整 → 脚手架可全拆（方法大简化）；裸表远低于完整 → 教读法承重。
与既有参照算术互补：裸表 − 去判决段（111.5，11 口径）≈ 四条规则的单独价值；完整 − 裸表 = 脚手架总净值。

保留的一句约束（披露）：「只从表内服务名里选」——这是输出合法性约束（防编造名字），不属于判读脚手架；
校准指导（"强候选进前 3-5"）与全部读法指导随脚手架一起拆掉。回复 JSON 格式保留（解析契约不变）。

用法（零 LLM 对账，只出集合级计数）：
  .venv/bin/python delta_rca/ablations/run_ablation.py --inputs delta_rca/ablations/inputs_current.json \
      --arm bare_table --dry-run
批次记录：见 ablations/CATALOG.md「推理 / 判读方式」（跑完结算时补）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.stage3_rerank.prompt import PROMPT_HEAD, reply_tail                      # noqa: E402

BARE_RANK_INSTRUCTION = (
    "Rank the top {k} most likely ROOT CAUSE services from the candidate table above, most likely first. "
    "Choose ONLY from the service names in the first column of the table.\n"
)


def bare_prompt(table_text: str, k: int) -> str:
    """裸表提示词 = 任务说明 + 只摆事实表 + 一句极简排名指令 + 回复 JSON 格式（无判决段、无判读原则）。"""
    return PROMPT_HEAD + "\n\n" + table_text + "\n\n" + BARE_RANK_INSTRUCTION.format(k=k) + reply_tail(k)
