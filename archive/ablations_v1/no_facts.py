"""消融臂 w/o Facts-Table：提示词里把事实表整个拿掉，模型只看判决榜出排名（delta_rca/ablations；GT 盲、零系统硬编码）。

消融什么：正式方法的提示词 = 事实表（含分流追加栏）+ 判决段 + 判读原则 + 回复格式。本臂把事实表整个拿掉，
模型在环内只看判决榜（与正式方法逐字节同源的 verdict_block：段首 + 每候选一行「N. 服务 (zX)」）出排名。
检验的是事实表在环内的价值：免费的读数已经知道，判决榜的排序本身直接当答案只有 76/142（不经模型）——
本臂回答「模型看着榜，靠自己的先验能不能补回几案」。

与正式提示词的差别（单变量 = 事实表缺席及其直接引用）：
  - 任务说明里「using a dual-window delta evidence table (…)」一词换成「using the evidence verdict list below (…)」
    （正式任务说明的措辞若变了，本臂 fail-fast，不静默跟着错）；
  - 判读原则四条被一条出榜要求替换：前三条教的是「怎么读事实表」，表没了就不适用；出榜要求沿用正式第 4 条的
    口径，把「第一列的候选表」换成「上面的判决榜」；
  - 判决榜、回复格式与正式方法逐字节同源（单源 verdict_block / reply_tail；零 LLM 对账逐案核对判决榜同源）。
分流与追加栏照旧重放入档（榜上没有它们，但产物契约、分流一致性与评价脚本照常工作）。

用法（零 LLM 对账，只出集合级计数）：
  .venv/bin/python delta_rca/ablations/no_facts.py --inputs delta_rca/ablations/inputs_v8verdict.json
跑模型：run_ablation.py --arm no_facts。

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

from delta_rca.stage3_rerank import prompt as P                                            # noqa: E402
from delta_rca.stage3_rerank.prompt import DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, reply_tail   # noqa: E402

OLD_FRAGMENT = "using a dual-window delta evidence table (fault window vs preceding baseline window)"
NEW_FRAGMENT = "using the evidence verdict list below (each service's largest dual-window significance, most suspicious first)"
RANK_RULES = (
    "\n\nRank the top {k} most likely ROOT CAUSE services from the verdict list above, most likely first, "
    "following one rule:\n"
    "1. Choose ONLY from service names in the verdict list; output {k} distinct services ordered by likelihood "
    "so that all strong contenders appear in the top 3-5.\n"
)


def _task_head() -> str:
    if OLD_FRAGMENT not in P.PROMPT_HEAD:
        raise ValueError("正式任务说明的措辞变了：本臂的替换对不上，先更新本模块")
    return P.PROMPT_HEAD.replace(OLD_FRAGMENT, NEW_FRAGMENT)


def no_facts_prompt(
    stage2_doc: dict, *, k: int, variant: str = DEFAULT_PROMPT_VARIANT, order: str = DEFAULT_TABLE_ORDER,
) -> tuple[str, dict]:
    """本臂的整份提示词 = 任务说明（表引用换为榜引用）+ 判决榜（单源构造）+ 出榜要求 + 回复格式。
    第二个返回值是判决榜的 {text, chars}（产物里的 table_chars 按它记；事实表在本臂不存在）。"""
    block = P.verdict_block(P.order_candidates_for_view(stage2_doc["candidates"], order))
    prompt = _task_head() + "\n\n" + block + RANK_RULES.format(k=k) + reply_tail(k, variant)
    return prompt, {"text": block, "chars": len(block)}


def precheck(inputs) -> dict:
    """零 LLM 对账：逐案用固定输入构本臂提示词与正式提示词各一遍。逐案核对判决榜与正式提示词里的判决段逐字节
    同源、提示词里没有任何事实表引用；只累加集合级计数，有一案对不上就报错。"""
    rc = inputs.manifest["run_config"]
    k, variant, order = int(rc["k"]), rc["variant"], rc["table_order"]
    agg: Counter = Counter()
    for sid in inputs.session_ids:
        doc = inputs.stage2_doc(sid)
        prompt, blk = no_facts_prompt(doc, k=k, variant=variant, order=order)
        formal = P.build_rerank_prompt(
            P.append_verdict_block(
                P.build_rerank_table(doc, order=order, branch_cells=inputs.branch_cells(sid)), doc, order=order,
            )["text"], k=k, variant=variant)
        if blk["text"] != P.split_verdict_block(formal, k=k)[1]:
            raise ValueError("本臂的判决榜与正式提示词里的判决段不同：构造漂了，先修再跑")
        if "candidate table" in prompt or P.evidence_rules(k) in prompt:
            raise ValueError("本臂的提示词里还有事实表的引用：判读原则没换干净")
        agg["cases"] += 1
        agg["prompt_chars"] += len(prompt)
        agg["block_chars"] += blk["chars"]
        agg["formal_chars"] += len(formal)
    return dict(agg)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", required=True, help="固定输入清单（ablations/frozen_inputs.py freeze 所出）")
    a = ap.parse_args(argv)
    from delta_rca.ablations.frozen_inputs import load_frozen_inputs

    inputs = load_frozen_inputs(ROOT / a.inputs)
    s = precheck(inputs)
    n = s["cases"]
    print(f"===== w/o Facts-Table 零 LLM 对账（{n} 案）=====")
    print(f"判决榜与正式提示词逐字节同源、无事实表引用：{n}/{n}")
    print(f"字符：判决榜 {s['block_chars']:,}；本臂提示词 {s['prompt_chars']:,}（正式 {s['formal_chars']:,} 的 "
          f"{s['prompt_chars'] / s['formal_chars']:.1%}）")


if __name__ == "__main__":
    main()
