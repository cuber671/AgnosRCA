"""消融臂 w/ Unsorted-Verdict：同一段分数清单，不排序（delta_rca/ablations；GT 盲、零系统硬编码、零门槛）。

消融什么：w/ Verdict（事实表 + 表后按可疑度排序的判决段，两跑 AC@1 117 对正式 111.5）涨的分到底来自哪里——
「按可疑度排出来的顺序」，还是「表后多一段每候选的分数摘要」。本臂把判决段原样保留：同位置（表后、判读原则
之前）、同行数、同格式（N. 服务 (zX)）、每行同一个分数（该候选自己可比事实里最大的显著性，与第 6 列装填同一把
尺子 stage2_distill.table._sig_z），只有两处不同：
  - 行的顺序换成表里的行序（行号 = 行序；同分、算不出显著性都不再有先后可言）；
  - 段首措辞相应去掉「most suspicious first」——清单确实不是按可疑度排的，照抄那句就是给模型一句假话。
分流、追加栏、判读原则、回复格式都不动；把这段整段删掉同样是正式提示词（split_block，零 LLM 对账逐案核对）。

检验的是排序本身有没有承重（单变量：两臂每行的内容与分数相同，差别只有顺序与段首一句）：
  - 本臂与判决臂同档 → 涨分来自「多一段分数摘要」，「谁更可疑」的顺序不承重，判决段不应按排序口径并入；
  - 本臂回到正式水平 → 顺序承重，支持判决段按「谁更可疑」并入。

用法（零 LLM 体检，只出集合级计数）：
  .venv/bin/python delta_rca/ablations/verdict_unsorted.py --inputs delta_rca/ablations/inputs_v8.json
跑模型：run_ablation.py --arm verdict_unsorted。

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

from delta_rca.ablations.verdict import (                                                  # noqa: E402
    BLOCK_SEP, NO_Z, _check_layout, _ranked, _score,
)
from delta_rca.stage2_distill import table as T                                            # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                # noqa: E402
    DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, build_rerank_prompt, build_rerank_table,
    evidence_rules, order_candidates_for_view,
)

SEP = " | "
N_CORE_COLS = 9                      # 「只摆事实」表的列数
OWN_COL = 5                          # 第 6 列（候选自己的信号）的下标
FIRST_ROW_LINE = 3                   # 候选行的起始行：窗口行、表头、图例之后（与 verdict._check_layout 同一版式）
HEAD = ("Evidence-layer verdict, candidates in table order (the number is the largest z among that candidate's "
        "own comparable signals):")
LEAD = BLOCK_SEP + HEAD              # 判决段在提示词里的开头（空行 + 段首）

STATS = ("rows", "rows_scored", "rows_no_z", "rows_tied", "rows_top_fact_listed", "order_mismatch_rows", "block_chars")


def verdict_unsorted_table(
    stage2_doc: dict, *, order: str = DEFAULT_TABLE_ORDER, branch_cells: dict | None = None,
) -> dict:
    """本臂的事实表 = 正式路径 build_rerank_table 的结果（逐字节不动）+ 判决段（表行序的分数清单）。
    text / chars / est_tokens 与正式路径同形，其余是体检计数。order_mismatch_rows = 按分数排会换位的行数——
    本臂带着这份顺序信息但不用它。"""
    base = build_rerank_table(stage2_doc, order=order, branch_cells=branch_cells)
    cands = order_candidates_for_view(stage2_doc["candidates"], order)
    lines = base["text"].split("\n")
    _check_layout(lines, len(cands))
    entries: list[tuple[str, float | None]] = []
    visible = []
    for i, c in enumerate(cands):
        parts = lines[FIRST_ROW_LINE + i].split(SEP)
        if len(parts) < N_CORE_COLS or parts[0] != c["service"] or parts[OWN_COL] != T._own_cell(c):
            raise ValueError(f"表行版式与预期不符（第 {i + 1} 个候选行拆不出第 6 列）：不追加判决段")
        z, top = _score(c)
        entries.append((c["service"], z))
        visible.append(z is not None and T._fmt_fact(top) in parts[OWN_COL])      # 分数是表里本来就印着的数
    score_rank = {i: rank for rank, i in enumerate(_ranked([z for _, z in entries]), 1)}
    block = "\n".join([HEAD] + [
        f"{i + 1}. {svc}" + (f" (z{T._fnum(z)})" if z is not None else f" ({NO_Z})")
        for i, (svc, z) in enumerate(entries)
    ])
    text = base["text"] + BLOCK_SEP + block
    return {
        "text": text, "chars": len(text), "est_tokens": max(1, round(len(text) / 4)),
        "rows": len(cands), "rows_scored": sum(z is not None for _, z in entries),
        "rows_no_z": sum(z is None for _, z in entries),
        "rows_tied": sum(n for n in Counter(z for _, z in entries if z is not None).values() if n > 1),
        "rows_top_fact_listed": sum(visible),
        "order_mismatch_rows": sum(1 for i in range(len(cands)) if score_rank[i] != i + 1),
        "block_chars": len(block),
    }


def split_block(prompt: str, *, k: int) -> tuple[str, str]:
    """把本臂的提示词拆成（去掉判决段的提示词, 判决段）。判决段连同它与事实表之间的空行；前一项必须正好是
    正式提示词——零 LLM 对账核对的就是这一条。"""
    tail = evidence_rules(k)
    try:
        start = prompt.index(LEAD)
        end = prompt.index(tail, start)
    except ValueError:
        raise ValueError("提示词里找不到判决段，或判决段后面不是判读原则") from None
    return prompt[:start] + prompt[end:], prompt[start + len(BLOCK_SEP):end]


def verdict_unsorted_prompt(
    stage2_doc: dict, *, k: int, variant: str = DEFAULT_PROMPT_VARIANT, order: str = DEFAULT_TABLE_ORDER,
    branch_cells: dict | None = None,
) -> tuple[str, dict]:
    """本臂的整份提示词：事实表 + 判决段作 table_text，判读原则与回复格式走正式路径的 build_rerank_prompt（不动）。"""
    tbl = verdict_unsorted_table(stage2_doc, order=order, branch_cells=branch_cells)
    return build_rerank_prompt(tbl["text"], k=k, variant=variant), tbl


def precheck(inputs) -> dict:
    """零 LLM 体检：逐案用固定输入把正式提示词和本臂提示词各构一遍，只累加集合级计数；
    逐案核对「把判决段整段删掉 = 正式提示词」，有一案对不上就报错。"""
    rc = inputs.manifest["run_config"]
    k, variant, order = int(rc["k"]), rc["variant"], rc["table_order"]
    agg: Counter = Counter()
    for sid in inputs.session_ids:
        doc, cells = inputs.stage2_doc(sid), inputs.branch_cells(sid)
        base = build_rerank_table(doc, order=order, branch_cells=cells)
        got = verdict_unsorted_table(doc, order=order, branch_cells=cells)
        prompt = build_rerank_prompt(got["text"], k=k, variant=variant)
        stripped, _ = split_block(prompt, k=k)
        if stripped != build_rerank_prompt(base["text"], k=k, variant=variant):
            raise ValueError("去掉判决段后与正式提示词不同：本臂改动了判决段以外的地方")
        agg["cases"] += 1
        agg["prompt_chars_formal"] += len(stripped)
        agg["prompt_chars_unsorted"] += len(prompt)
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
    print(f"===== w/ Unsorted-Verdict 零 LLM 体检（{n} 案）=====")
    print(f"去掉判决段后与正式提示词逐字相同的案：{n}/{n}")
    print(f"判决段：{s['rows']} 行（表行序），共 {s['block_chars']:,} 字符；有分数的 {s['rows_scored']} 行，"
          f"算不出显著性的 {s['rows_no_z']} 行，与其他行同分的 {s['rows_tied']} 行；"
          f"打出分数的那条事实本来就在第 6 列里的 {s['rows_top_fact_listed']}/{s['rows']} 行")
    print(f"顺序：按分数排会换位的 {s['order_mismatch_rows']} 行（本臂不用这个顺序）")
    print(f"字符：提示词 {s['prompt_chars_formal']:,} → {s['prompt_chars_unsorted']:,}")


if __name__ == "__main__":
    main()
