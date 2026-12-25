"""消融臂 w/ Bare-Table（ablations/bare_table.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 裸表提示词 = 任务说明 + 表 + 一句极简排名指令 + 回复 JSON；**无判决段、无四条判读原则**；
2. 极简指令保留输出合法性约束（只从表内第一列服务名里选），不保留任何读法 / 校准指导；
3. 静态锁：零浮点字面量、零案号、不导入评价侧（读 GT）模块。
"""
from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.ablations import bare_table as BT                                                # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                    # noqa: E402
    PROMPT_HEAD, VERDICT_HEAD, evidence_rules, reply_tail,
)

K = 5
TABLE_HEAD = "# Candidate facts table (service | src | role | onset)"
TABLE_BODY = "svc-a | A1 | business | 16:17:00(x2) | obs 3, changed 1, flat 2 | m_hi 1->3s | none | none | none"


def _table_text():
    return f"{TABLE_HEAD}\n{TABLE_BODY}"


# ---------- 1：裸表提示词的形状 ----------

def test_bare_prompt_has_no_scaffolding():
    prompt = BT.bare_prompt(_table_text(), K)
    assert prompt.startswith(PROMPT_HEAD + "\n\n" + TABLE_HEAD)      # 任务说明 + 表在前
    assert prompt.endswith(BT.BARE_RANK_INSTRUCTION.format(k=K) + reply_tail(K))
    assert evidence_rules(K) not in prompt                           # 四条判读原则全拆
    assert VERDICT_HEAD not in prompt and "(z" not in prompt         # 判决段全拆
    assert "Choose ONLY from the service names" in prompt            # 输出合法性约束保留（披露项）
    assert "top 3-5" not in prompt                                   # 校准指导随脚手架拆掉


def test_instruction_is_one_line_and_k_aware():
    for k in (3, 5):
        inst = BT.BARE_RANK_INSTRUCTION.format(k=k)
        assert f"top {k}" in inst and "ROOT CAUSE" in inst
        assert len(inst.strip().splitlines()) == 1                   # 一句话一行（排名指令 + 合法性约束）


# ---------- 2：静态锁 ----------

def test_module_has_no_float_literals_case_ids_or_eval_side_imports():
    src = Path(BT.__file__).read_text(encoding="utf-8")
    floats = [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
              if t.type == tokenize.NUMBER and re.search(r"[.eE]", t.string)]
    assert not floats, floats
    assert not re.search(r"session-\d", src)
    modules = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            modules.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module)
    assert not [m for m in modules if m and re.search(r"eval|ground|truth|baselines", m)], modules
