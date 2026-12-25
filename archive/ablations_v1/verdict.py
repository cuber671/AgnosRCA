"""消融臂 w/ Verdict：事实照旧，表后追加一段「谁更可疑」（delta_rca/ablations；GT 盲、零系统硬编码、零门槛）。

消融什么：正式路径的证据层只摆事实——不设异常分、不下判决词、不排可疑顺序，谁更可疑由模型读表自己定。
本臂反过来试：事实表逐字节不动，在表后、判读原则之前追加一段证据层自己的结论——全部候选按可疑度从高到低
排成一张榜。检验的是「证据层不下结论、让模型自己读」这一设计有没有承重。

判决段怎么来（只用表里已有的尺子：不引入新统计量，不设门槛，不贴标签）：
  - 分数：候选自己的可比事实里最大的那一个显著性（stage2_distill.table._sig_z：指标 = 均值变化 ÷ 基线标准差，
    计数 = 泊松 z）。这就是第 6 列装填用的那把尺子，数值本来也印在第 6 列里；状态事件（[reached 0] /
    [restarted]）与从零出现（[from 0]）不参与打分，照旧只在表里陈述；
  - 顺序：分数从高到低；同分保持表里的行序；算不出显著性的排在最后。
这一段只做一件事：替模型说出「谁排前面」。

与正式路径的差别（只有插入的这一段，前后逐字节不动）：正式提示词 = 任务说明 + 事实表 + 判读原则 + 回复格式；
本臂 = 任务说明 + 事实表 + 判决段 + 判读原则 + 回复格式。判读原则与回复格式仍在最后、逐字节相同，判决段不在
提示词末尾。把判决段整段删掉就是正式提示词（split_verdict；零 LLM 对账逐案核对这一条）。
分流与追加栏不动：本臂重放同一份归档追加栏。

用法（零 LLM 体检，只出集合级计数）：
  .venv/bin/python delta_rca/ablations/verdict.py --inputs delta_rca/ablations/inputs_v8.json
跑模型：run_ablation.py --arm verdict。

批次记录：尚未写进 README。
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.policy import RESTARTED, ZERO_DIP                                           # noqa: E402
from delta_rca.stage2_distill import table as T                                            # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                # noqa: E402
    DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, build_rerank_prompt, build_rerank_table,
    order_candidates_for_view,
)
from delta_rca.stage3_rerank import prompt as P                                             # noqa: E402

SEP = " | "
N_CORE_COLS = 9                      # 「只摆事实」表的列数
OWN_COL = 5                          # 第 6 列（候选自己的信号）的下标
FIRST_ROW_LINE = 3                   # 候选行的起始行：窗口行、表头、图例之后（与 content_table._append_columns 同一版式）
BLOCK_SEP = P.VERDICT_SEP            # 判决段常量与构造 2026-12-11 起单源在 stage3_rerank.prompt（已并入主方法）
BLOCK_HEAD = P.VERDICT_HEAD
LEAD = P.VERDICT_LEAD
NO_Z = P.VERDICT_NO_Z

ROW_STATS = ("rows", "rows_scored", "rows_no_z", "rows_tied", "rows_top_fact_listed", "moved_rows")
CASE_STATS = ("top_is_table_row_1", "block_chars")
STATS = ROW_STATS + CASE_STATS           # verdict_table 逐案给出的体检计数（案数由调用方自己数）


def _score(cand: dict) -> tuple[float | None, dict | None]:
    """候选的分数 = 它自己可比事实里最大的显著性（与第 6 列装填同一把尺子、同一个排法），以及打出这个分数的那条事实。
    状态事件与从零出现不在可比事实里，不参与打分。"""
    mags = cand.get("magnitudes")
    fin = [s for s in cand["own_deltas"]
           if s.get("status") not in (ZERO_DIP, RESTARTED) and not s.get("from_zero")]
    fin.sort(key=lambda x: (T._sig_z(x) is None, -(T._sig_z(x) or 0), -T._mag_of(mags, x["signal"]), x["signal"]))
    top = next((s for s in fin if T._sig_z(s) is not None), None)
    return (T._sig_z(top), top) if top is not None else (None, None)


def _ranked(scores: list[float | None]) -> list[int]:
    """可疑顺序：分数从高到低；同分保持表里的行序；算不出显著性的排最后。返回按表行序下标给出的名次名单。"""
    return sorted(range(len(scores)), key=lambda i: (scores[i] is None, -(scores[i] or 0), i))


def _check_layout(lines: list[str], n_cands: int) -> None:
    """候选行在表里的位置：窗口行、表头、图例之后，每候选一行，最后一行是平线计数。版式不是这样就不追加。"""
    if (len(lines) != FIRST_ROW_LINE + n_cands + 1
            or not lines[1].startswith(T.TABLE_HEADER[:-1])
            or not lines[2].startswith(T.TABLE_LEGEND)
            or not lines[FIRST_ROW_LINE + n_cands].startswith("# Not listed")):
        raise ValueError("表的版式与预期不符（窗口行、表头、图例之后应紧跟候选行，末尾一行平线计数）")


def verdict_table(
    stage2_doc: dict, *, order: str = DEFAULT_TABLE_ORDER, branch_cells: dict | None = None,
) -> dict:
    """本臂的事实表 = 正式路径 build_rerank_table 的结果 + 判决段（前者逐字节不动地接在前面）。text / chars / est_tokens
    三个键与正式路径同形，其余是体检计数（判决段多少字符、多少行的位置与表里不同、多少行的分数本来就在第 6 列里等）。"""
    base = build_rerank_table(stage2_doc, order=order, branch_cells=branch_cells)
    cands = order_candidates_for_view(stage2_doc["candidates"], order)
    lines = base["text"].split("\n")
    _check_layout(lines, len(cands))
    scored: list[tuple[float | None, str]] = []
    visible: list[bool] = []
    for i, c in enumerate(cands):
        parts = lines[FIRST_ROW_LINE + i].split(SEP)
        if len(parts) < N_CORE_COLS or parts[0] != c["service"] or parts[OWN_COL] != T._own_cell(c):
            raise ValueError(f"表行版式与预期不符（第 {i + 1} 个候选行拆不出第 6 列）：不追加判决段")
        z, top = _score(c)
        scored.append((z, c["service"]))
        visible.append(z is not None and T._fmt_fact(top) in parts[OWN_COL])      # 分数是表里本来就印着的数
    ranked = _ranked([z for z, _ in scored])
    block = P.verdict_block(cands)                    # 与正式方法同一份单源构造（逐字节不漂移）
    text = base["text"] + BLOCK_SEP + block
    return {
        "text": text, "chars": len(text), "est_tokens": max(1, round(len(text) / 4)),
        "rows": len(cands), "rows_scored": sum(1 for z, _ in scored if z is not None),
        "rows_no_z": sum(1 for z, _ in scored if z is None),
        "rows_tied": sum(n for n in Counter(z for z, _ in scored if z is not None).values() if n > 1),
        "rows_top_fact_listed": sum(visible),
        "moved_rows": sum(1 for rank, i in enumerate(ranked) if rank != i),
        "top_is_table_row_1": int(ranked[0] == 0), "block_chars": len(block),
    }


def verdict_prompt(
    stage2_doc: dict, *, k: int, variant: str = DEFAULT_PROMPT_VARIANT, order: str = DEFAULT_TABLE_ORDER,
    branch_cells: dict | None = None,
) -> tuple[str, dict]:
    """本臂的整份提示词：事实表 + 判决段作 table_text，判读原则与回复格式走正式路径的 build_rerank_prompt（不动）。"""
    tbl = verdict_table(stage2_doc, order=order, branch_cells=branch_cells)
    return build_rerank_prompt(tbl["text"], k=k, variant=variant), tbl


def split_verdict(prompt: str, *, k: int) -> tuple[str, str]:
    """把本臂的提示词拆成（去掉判决段的提示词, 判决段）。判决段连同它与事实表之间的空行；前一项必须正好是
    只摆事实表的提示词（并入主方法前这就是正式提示词）——零 LLM 对账核对的就是这一条。"""
    return P.split_verdict_block(prompt, k=k)


def precheck(inputs) -> dict:
    """零 LLM 体检：逐案用固定输入把正式提示词和本臂提示词各构一遍，只累加集合级计数；
    逐案核对「把判决段整段删掉 = 正式提示词」，有一案对不上就报错。"""
    rc = inputs.manifest["run_config"]
    k, variant, order = int(rc["k"]), rc["variant"], rc["table_order"]
    agg: Counter = Counter()
    for sid in inputs.session_ids:
        doc, cells = inputs.stage2_doc(sid), inputs.branch_cells(sid)
        base = build_rerank_table(doc, order=order, branch_cells=cells)
        got = verdict_table(doc, order=order, branch_cells=cells)
        prompt = build_rerank_prompt(got["text"], k=k, variant=variant)
        stripped, _ = split_verdict(prompt, k=k)
        if stripped != build_rerank_prompt(base["text"], k=k, variant=variant):
            raise ValueError("去掉判决段后与正式提示词不同：本臂改动了判决段以外的地方")
        agg["cases"] += 1
        agg["table_chars"] += base["chars"]
        agg["prompt_chars_formal"] += len(stripped)
        agg["prompt_chars_verdict"] += len(prompt)
        agg.update({key: got[key] for key in STATS})
    return dict(agg)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", required=True, help="固定输入清单（ablations/frozen_inputs.py freeze 所出）")
    a = ap.parse_args(argv)
    from delta_rca.ablations.frozen_inputs import load_frozen_inputs

    inputs = load_frozen_inputs(ROOT / a.inputs)
    s = precheck(inputs)
    n = s["cases"]
    print(f"===== w/ Verdict 零 LLM 体检（{n} 案）=====")
    print(f"去掉判决段后与正式提示词逐字相同的案：{n}/{n}")
    print(f"判决段：{s['rows']} 行，共 {s['block_chars']:,} 字符；有分数的 {s['rows_scored']} 行，"
          f"算不出显著性的 {s['rows_no_z']} 行，与其他行同分的 {s['rows_tied']} 行；"
          f"打出分数的那条事实本来就在第 6 列里的 {s['rows_top_fact_listed']}/{s['rows']} 行")
    print(f"顺序：判决名次与表里行序不同的 {s['moved_rows']} 行；榜首就是表里第 1 行的案 {s['top_is_table_row_1']}/{n}")
    print(f"字符：提示词 {s['prompt_chars_formal']:,} → {s['prompt_chars_verdict']:,}")


if __name__ == "__main__":
    main()
