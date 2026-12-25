"""消融臂 w/ Re-Read：同一份材料，带着自己的第一遍答案重读一遍再出终榜（delta_rca/ablations；GT 盲、零系统硬编码）。

消融什么：正式方法一次过堂——模型读一遍材料直接出榜。本臂第二遍：把与正式方法逐字节相同的提示词再发一次，
只在最前面加一段序言「你 provisional 的答案是 …，请逐行重读材料后给终榜」。第一遍答案不重跑模型，
用清单里现成的正式归档运行（驱动 --first-pass 给出，机械读取，GT 盲）。检验的是「带着自己的第一遍答案重读」
是修正错误还是锚定错误：温度为 0，同样的输入会得到同样的输出，所以第二遍必须让模型看到自己的第一遍答案。

与正式提示词的差别（单变量 = 前置序言）：正式提示词（事实表 + 判决段 + 判读原则 + 回复格式）逐字节不动地
跟在序言后面；判读口径与正式完全一致（历史教训：两遍口径不一致时直判案少对 8 案）。
第一遍答案必须非空且全在候选池内（fail-fast；序言里原样回放，不解读）。

用法（零 LLM 对账，只出集合级计数）：
  .venv/bin/python delta_rca/ablations/reread.py --inputs delta_rca/ablations/inputs_v8verdict.json \
      --first-pass delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdict_llm_r2
跑模型：run_ablation.py --arm reread --first-pass <同一目录>。

批次记录：尚未写进 README。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.stage3_rerank import prompt as P                                            # noqa: E402

PREAMBLE = ("You already gave a provisional answer for this incident: your provisional ranking was {ranking}. "
            "Read the evidence table again row by row, double-check the services you ranked, "
            "then give your final ranking.\n\n")


def reread_prompt(formal_prompt: str, first_ranking: list[str], *, pool: list[str]) -> str:
    """本臂提示词 = 序言（原样回放第一遍答案）+ 正式提示词（逐字节不动地跟在后面）。
    第一遍答案必须非空且全在候选池内，否则 fail-fast。"""
    if not first_ranking:
        raise ValueError("第一遍答案为空：不能当序言")
    outside = [s for s in first_ranking if s not in set(pool)]
    if outside:
        raise ValueError(f"第一遍答案里有候选池外的服务（{len(outside)} 个）：归档与固定输入不一致")
    return PREAMBLE.format(ranking=json.dumps(first_ranking, ensure_ascii=False)) + formal_prompt


def precheck(inputs, first_pass: dict[str, list[str]]) -> dict:
    """零 LLM 对账：逐案用固定输入构正式提示词与本臂提示词各一遍，核对序言之后是正式提示词，只累加集合级计数。"""
    rc = inputs.manifest["run_config"]
    k, variant, order = int(rc["k"]), rc["variant"], rc["table_order"]
    agg: Counter = Counter()
    for sid in inputs.session_ids:
        doc = inputs.stage2_doc(sid)
        tbl = P.append_verdict_block(P.build_rerank_table(doc, order=order, branch_cells=inputs.branch_cells(sid)),
                                     doc, order=order)
        formal = P.build_rerank_prompt(tbl["text"], k=k, variant=variant)
        prompt = reread_prompt(formal, first_pass[sid], pool=doc["pool_services"])
        if not prompt.endswith(formal):
            raise ValueError("序言之后不是正式提示词：构造漂了，先修再跑")
        agg["cases"] += 1
        agg["formal_chars"] += len(formal)
        agg["prompt_chars"] += len(prompt)
        agg["echo_chars"] += len(json.dumps(first_pass[sid], ensure_ascii=False))
    return dict(agg)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", required=True, help="固定输入清单（ablations/frozen_inputs.py freeze 所出）")
    ap.add_argument("--first-pass", required=True, help="第一遍答案的归档运行目录（须是清单里的正式运行）")
    a = ap.parse_args(argv)
    from delta_rca.ablations.frozen_inputs import load_frozen_inputs
    from delta_rca.ablations.run_ablation import load_first_pass

    inputs = load_frozen_inputs(ROOT / a.inputs)
    first_pass = load_first_pass(inputs, a.first_pass)
    s = precheck(inputs, first_pass)
    n = s["cases"]
    print(f"===== w/ Re-Read 零 LLM 对账（{n} 案）=====")
    print(f"序言之后是正式提示词：{n}/{n}")
    print(f"字符：正式 {s['formal_chars']:,} → 本臂 {s['prompt_chars']:,}"
          f"（序言里回放的第一遍答案列表共 {s['echo_chars']:,} 字符）")


if __name__ == "__main__":
    main()
