"""消融臂 w/ Verdict-Edge：判决段每行追加最强变化调用边的方向（delta_rca/ablations；GT 盲、零现采）。

增强什么：正式判决段每行 = 名次 + 服务 + (zX)，只给自身显著性排序。本臂在每行追加该候选**最强可比变化
调用边**的方向提示："| in<-caller"（它是被调方，出错可能是别人传给它的）或 "| out->callee"（它是调用方，
它的下游出错了）。呼应判读原则第 2 条（传播方向：caller 多半是受害者，callee 更接近源头）——方向信息本就
在表的调用列里，判决段此前没给。

排序语义与正式判决段同源（同一 verdict_ranking，"谁更可疑"的顺序不动）——单变量 = 每行多一句方向线索。
可比边 = edges_in_new ∪ edges_out_new 里 z 非空且非 from_zero 的边，取 z 最大者（同分保持归档顺序）；
没有可比边的候选不加尾巴。数据全部来自归档第二层文档，零现采、零 LLM。

用法（零 LLM 对账，只出集合级计数）：
  .venv/bin/python delta_rca/ablations/run_ablation.py --inputs delta_rca/ablations/inputs_kmax10.json \
      --arm verdict_edge --dry-run
批次记录：见 ablations/CATALOG.md「证据层（判决段增强）」（跑完结算时补）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.stage3_rerank.prompt import (                                       # noqa: E402
    VERDICT_NO_Z, _fnum, verdict_ranking,
)

VERDICT_EDGE_SEP = "\n\n"
VERDICT_EDGE_HEAD = (
    "Evidence-layer verdict, most suspicious first (the number is the largest z among that candidate's own "
    "comparable signals; the arrow shows its strongest changed call edge: a caller whose calls out are failing "
    "is usually a downstream victim, while the callee is closer to the root cause):"
)


def edge_note(cand: dict) -> str:
    """该候选最强可比变化调用边的方向尾巴：'| in<-caller' 或 '| out->callee'；没有可比边则空串。
    可比 = z 非空且非 from_zero；取 z 最大者（同分保持归档顺序，先 in 后 out）。"""
    best = None                                                    # (z, 方向串)，同分保留先到者
    for tag, edges in (("in", cand.get("edges_in_new") or ()), ("out", cand.get("edges_out_new") or ())):
        for e in edges:
            if not isinstance(e, dict) or e.get("z") is None or e.get("from_zero"):
                continue
            arrow = (f"| in<-{e['caller']}" if tag == "in" else f"| out->{e['callee']}")
            if best is None or e["z"] > best[0]:
                best = (e["z"], arrow)
    return "" if best is None else f" {best[1]}"


def verdict_edge_block(candidates: list[dict]) -> str:
    """增强判决段：与正式 verdict_ranking 同序，每行在 (zX) 之后追加方向尾巴。"""
    lines = [VERDICT_EDGE_HEAD]
    for rank, (svc, z) in enumerate(verdict_ranking(candidates), 1):
        by_svc = {c["service"]: c for c in candidates}[svc]
        lines.append(f"{rank}. {svc}"
                     + (f" (z{_fnum(z)})" if z is not None else f" ({VERDICT_NO_Z})")
                     + edge_note(by_svc))
    return "\n".join(lines)


def append_verdict_edge_block(table: dict, stage2_doc: dict, order: str = "pool"):
    """模型可见表 = 事实表（含分流追加栏，逐字节不动地放前面）+ 增强判决段。"""
    from delta_rca.stage3_rerank.prompt import order_candidates_for_view
    cands = order_candidates_for_view(stage2_doc["candidates"], order)
    text = table["text"] + VERDICT_EDGE_SEP + verdict_edge_block(cands)
    return {**table, "text": text, "chars": len(text), "est_tokens": max(1, round(len(text) / 4))}
