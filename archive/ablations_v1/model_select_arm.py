"""消融臂 w/ Model-Select：补栏的决定权交给模型（两次调用；delta_rca/ablations；GT 盲、零现采）。

消融什么：正式方法的补栏由代码按状态事件定向（分流，确定性规则）。本臂把**决定权**交给模型：
  第一段：9 列裸核事实表 + 四栏「菜单」（告警规则名 | 盲扫指标 | 高密度日志 | 调用边错误，各配一句说明），
          模型以严格 JSON 点名想要的栏（{"wanted": [...]}，可为空集）；
  第二段：把点名的栏按固定顺序装上（渲染件与正式分支同源 _append_columns），按正式判读出榜
          （判决段方向尾巴 + 四条判读原则，与基线逐字节同款）。
对照 = 代码定向（现役基线 118.0）；单变量 = **补栏的决定权（代码规则 ↔ 模型自选）**，披露模型多一次交互。
测的是方法分工哲学的边界：判断力能不能外溢到「要什么材料」的选择上（代码规则是零阈值状态事件，歧义案不变通；
模型看得见表，理论上可以自适应点名）。

数据：两半都从归档取（正式路 branch_cells + 补采文件，重合即 fail-fast），零现采。装栏顺序固定
（规则名 → 盲扫 → 日志 → 调用错误），与模型的点名顺序无关（确定性）。选择解析只认 {"wanted": [四栏名子集]}，
非法即该案 PARSE_FAILED（如实入账，不重试）。

用法（零 LLM 对账，只出集合级计数）：
  .venv/bin/python delta_rca/ablations/run_ablation.py --inputs delta_rca/ablations/inputs_current.json \
      --arm model_select --supplement delta_rca/outputs/ablation_inputs_current_supplement.json --dry-run
批次记录：见 ablations/CATALOG.md「分流 / 补栏」（跑完结算时补）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.stage3_rerank import routing as R                                                 # noqa: E402

FAMILIES = ("alert_rules", "sweep", "logs", "calls")          # 装栏固定顺序（与点名顺序无关）

MENU_HEAD = (
    "You are triaging a microservice incident. Below is the facts table (9 core columns, measurement only); "
    "four extra column families can be appended on your request:\n"
    "- alert_rules: the alert rule names that fired for the candidates\n"
    "- sweep: raw metric sweep (blind scan) for candidates\n"
    "- logs: high-density log summaries per candidate\n"
    "- calls: call-edge error grouping per candidate\n"
)
MENU_INSTRUCTION = (
    'Choose which families you need before any ranking. Reply with strict JSON only, no explanations: '
    '{"wanted": ["<family>", ...]} - "wanted" lists only family names from the menu above (it may be empty).'
)


def menu_prompt(table9_text: str) -> str:
    """第一段提示词：裸核表 + 菜单 + 点名指令（不排名、不教读法——第一段只做选择）。"""
    return MENU_HEAD + "\n\n" + table9_text + "\n\n" + MENU_INSTRUCTION


def parse_choice(text: str) -> list[str]:
    """点名解析：只认 {"wanted": [四栏名子集]}；非法 JSON / 越界名 / 重复名 / 非列表即抛错（如实记失败）。"""
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("点名不是合法 JSON") from None
    wanted = d.get("wanted") if isinstance(d, dict) else None
    if (not isinstance(wanted, list) or any(w not in FAMILIES for w in wanted)
            or len(set(wanted)) != len(wanted)):
        raise ValueError('点名格式非法：需 {"wanted": [四栏名子集]}')
    return [w for w in FAMILIES if w in set(wanted)]           # 固定顺序归一


def append_families_table(tbl9: dict, stage2_doc: dict, *, wanted, rule_cells=None,
                          sweep_cells=None, log_cells=None, call_cells=None) -> dict:
    """把点名的栏装上（固定顺序；渲染件与正式分支同源）。点名空集时原样返回裸核表。"""
    wanted = tuple(w for w in FAMILIES if w in set(wanted))
    if not wanted:
        return tbl9
    cell_keys = {"alert_rules": "rule_cells", "sweep": "sweep_cells",
                 "logs": "log_cells", "calls": "call_cells"}
    heads = [R.RULE_HEAD, R.SWEEP_HEAD, R.LOG_SUMMARY_HEAD, R.CALL_HEAD]
    cells_map = {"rule_cells": rule_cells, "sweep_cells": sweep_cells,
                 "log_cells": log_cells, "call_cells": call_cells}
    heads_w, rows_w = [], []
    for fam in wanted:
        key = cell_keys[fam]
        if cells_map.get(key) is None:
            raise ValueError(f"点名了 {fam} 但该栏数据缺失：两半归档都不含此栏")
        heads_w.append(heads[FAMILIES.index(fam)])
        rows_w.append(cells_map[key])
    legend = (R._RULE_LEGEND if "alert_rules" in wanted else "")
    if any(f in wanted for f in ("sweep", "logs", "calls")):
        legend += R.multimodal_legend(R.smoothing_span())
    svc_order = [c["service"] for c in stage2_doc["candidates"]]
    cells_by_svc = {svc: [rows_w[i][svc] for i in range(len(rows_w))] for svc in svc_order}
    out = R._append_columns(stage2_doc, heads_w, legend, cells_by_svc)
    return out
