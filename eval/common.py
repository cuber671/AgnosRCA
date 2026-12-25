"""评价侧共享小工具（BARO 记录路径、jsonl 读取、百分比格式、事实类型归类）。GT 只在评价侧使用。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BARO_RECORDS = ROOT / "outputs/paper_final_142/statistical/baro/run_records.jsonl"


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _pct(x: float) -> str:
    return f"{x:.1%}"


def _fact_kind(c: dict | None) -> str:
    """真因行事实类型（只摆事实表的读法；判决词仅用于评价侧报告，不进模型可见文本）。"""
    from delta_rca.policy import ZERO_DIP
    if c is None:
        return "不在候选行里"
    deltas = c["own_deltas"]
    if any(x.get("status") == ZERO_DIP for x in deltas):
        return "健康量表触 0"
    if any(x.get("from_zero") for x in deltas):
        return "仅从零出现"
    return "仅连续变化"
