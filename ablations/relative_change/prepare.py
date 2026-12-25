"""批 relative-table。重放归档点名，构造正式与相对变化率判决提示词，零网络。"""
import argparse
import json
from collections import Counter
from pathlib import Path

from delta_rca.adapter import load_adapter
from delta_rca.ablations.frozen_inputs import load_frozen_inputs
from delta_rca.ablations.run_ablation import (
    ROOT, _manifest_run, arm_table, guard_out_dir, load_seed_wanted,
)
from delta_rca.stage3_rerank.prompt import (
    MODEL_MENU_FAMILIES, append_verdict_block, build_rerank_prompt,
)
from .table import render_relative_table


def build_pair(inputs, sid, cache, adapter, seed, wanted):
    rc = inputs.manifest["run_config"]
    doc = inputs.stage2_doc(sid)
    if doc["session_id"] != sid or inputs.branch_cells(sid)["enrichment"] != "model_select":
        raise ValueError("冻结案或归档选栏策略不匹配")
    if set(wanted[sid]) - set(MODEL_MENU_FAMILIES):
        raise ValueError("归档点名含未知附加栏")
    order = rc["table_order"]
    base = arm_table(inputs, sid, order=order, arm="relative_change", seed_wanted=wanted)

    def finish(table):
        final = append_verdict_block(table, doc, order=order)
        return build_rerank_prompt(final["text"], k=int(rc["k"]), variant=rc["variant"]), final["chars"]

    formal, chars = finish(base)
    archived = seed.docs[sid]
    if (len(formal), chars) != (int(archived["prompt_chars"]), int(archived["table_chars"])):
        raise ValueError("重建的正式表或提示词字符数与归档不一致")
    relative = render_relative_table(doc, cache, adapter, base)
    prompt, relative_chars = finish(relative)
    return dict(arm="relative_change", seed_run=seed.name, wanted=wanted[sid],
                pool_services=doc["pool_services"], formal_prompt=formal, relative_prompt=prompt,
                formal_table_chars=chars, relative_table_chars=relative_chars,
                counts={k: relative[k] for k in ("visible", "changed", "unavailable")})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--telemetry-cache", type=Path, required=True)
    parser.add_argument("--seed-run", required=True)
    parser.add_argument("--out", type=Path, help="省略时只做内存对账")
    args = parser.parse_args(argv)
    out = guard_out_dir(ROOT / args.out, base=ROOT) if args.out else None
    if out and out.exists():
        raise FileExistsError(out)
    inputs = load_frozen_inputs(ROOT / args.inputs)
    if inputs.manifest["run_config"]["route_policy"] != "model_select":
        raise ValueError("此臂要求 model_select 冻结清单")
    adapter = load_adapter(ROOT / inputs.manifest["adapter_path"])
    seed = _manifest_run(inputs, args.seed_run, ROOT, "--seed-run")
    wanted = load_seed_wanted(inputs, args.seed_run, base=ROOT)
    pairs, totals = {}, Counter()
    for sid in inputs.session_ids:
        path = ROOT / args.telemetry_cache / f"{sid}.json"
        cache = json.loads(path.read_text(encoding="utf-8"))
        pair = build_pair(inputs, sid, cache, adapter, seed, wanted)
        totals.update(pair["counts"])
        totals["cases_changed"] += bool(pair["counts"]["changed"])
        pairs[sid] = pair
    if not pairs:
        raise ValueError("冻结清单无可用输入")
    if out:
        out.mkdir(parents=True, exist_ok=False)
        for sid, pair in pairs.items():
            (out / f"{sid}.json").write_text(json.dumps(pair, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(cases=len(pairs), **totals), sort_keys=True))


if __name__ == "__main__":
    main()
