"""消融 #1（去模型读表判读）现役口径仪器：零 LLM 直接用判决段排序出榜（delta_rca/ablations；GT 盲）。

依据：归档实证「模型只看榜照抄」与「直接用上游分数出榜」逐案等价（142/142），故本支消融无需再调用模型——
对现役冻结清单的每个案取同一 verdict_ranking（显著性从高到低、同分保持池序、无显著性排最后）直接落盘，
与正式驱动产物同形（schema / session_id / ranking / status 等），供 stage3_route_eval 原样评价。
运行 `ablation_nofacts_current_m3` 之类目录由此生成；对照现役基线四跑。逐案记录带结构分流（取自冻结清单，GT 盲），
配置里声明消融臂（`ablation.arm = nofacts`）与候选池所在底座，供 paper_results 的采集脚本按消融臂归类。

用法：
  .venv/bin/python delta_rca/ablations/rank_only.py --inputs delta_rca/ablations/inputs_current.json \
      --out delta_rca/outputs/ablation_nofacts_current_m3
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

from delta_rca.stage3_rerank.prompt import order_candidates_for_view, verdict_ranking       # noqa: E402

SCHEMA = "delta_rca.ablations.rank_only@v1"


def build_doc(inputs, sid: str, *, k: int, order: str) -> dict:
    """单案：判决段排序 → 出榜文档（与正式驱动产物同形；零 LLM）。"""
    doc = inputs.stage2_doc(sid)
    ranking = [svc for svc, _ in verdict_ranking(order_candidates_for_view(doc["candidates"], order))]
    return {"schema": SCHEMA, "session_id": sid, "mode": "rank_only", "model": "none", "k": k,
            "variant": "listwise", "table_order": order, "pool_services": list(doc["pool_services"]),
            "stage1_prior_order": list(doc["stage1_prior_order"]), "ranking": ranking[:k],
            "status": "OK", "usage": {}, "prompt_chars": 0, "table_chars": 0}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", required=True, help="冻结清单（相对仓库根）")
    ap.add_argument("--out", required=True, help="输出目录（相对仓库根，须在 delta_rca/outputs/ 下）")
    ap.add_argument("--order", default="pool")
    a = ap.parse_args(argv)
    from delta_rca.ablations.frozen_inputs import load_frozen_inputs
    from delta_rca.stage1_nomination.statistical import _guard_out

    inputs = load_frozen_inputs(ROOT / a.inputs)
    out_dir = _guard_out(ROOT / a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = inputs.manifest["run_config"]
    k, order = int(rc["k"]), a.order
    recs = []
    for sid in inputs.session_ids:
        doc = build_doc(inputs, sid, k=k, order=order)
        (out_dir / f"{sid}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        recs.append({"session_id": sid, "status": "OK", "llm_calls": 0, "prompt_chars": 0,
                     "ranking": doc["ranking"], "pool_services": doc["pool_services"],
                     "route": inputs.route_info(sid)["route"], "usage": {}})
    (out_dir / "run_records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({
        "mode": "rank_only", "model": "rank_only", "stage2_dir": inputs.manifest["stage2_dir"],
        "n": len(inputs.session_ids), "k": k, "order": order, "ablation": {"arm": "nofacts"},
        "note": "零 LLM：判决段排序直接出榜（与模型照抄逐案等价，归档已证）",
        "inputs": {"stage2_docs": inputs.manifest["digests"]["stage2_docs"][:12]},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[rank_only] 完成：{len(inputs.session_ids)} 案，零 LLM 出榜；产物在 {out_dir}")


if __name__ == "__main__":
    main()
