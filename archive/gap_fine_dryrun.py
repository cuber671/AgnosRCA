"""先出榜后补缺口精排（gap_fine）零 LLM 体检（delta_rca/eval；不读 GT、不调模型、不写任何产物）。

两件事：
  1. 对选定的案渲染第 1 步提示词（与真实跑批逐字节相同），报体量、非 ASCII 字符数、判决词命中、工具声明情况，
     并与同案纯精排提示词比体量；
  2. --probe：用脚本化的假模型走完整流程（第 1 步：榜 = 粗选初步顺位，缺口 = 初榜前两名，补查 = 前两名的日志 +
     两人之间两条调用边里各取前两条；第 2 步：核对写 no、榜不动），补查走真实数据源（ES 只读探针；快照带按需事实的
     另有节点自身状态），报取数状态、内容类别、耗时、第 2 步提示词体量。假模型不看真因，只用来把管线走通。

用法：
  .venv/bin/python delta_rca/eval/gap_fine_dryrun.py --coarse-dir delta_rca/outputs/<粗选目录> [--probe] [--limit 8]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                          # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, build_es_client              # noqa: E402
from delta_rca.archive import gap_fine                                          # noqa: E402
from delta_rca.archive.fine import build_fine_prompt, build_fine_table         # noqa: E402
from delta_rca.stage3_rerank.probes import ProbeContext                               # noqa: E402
from delta_rca.stage3_rerank.run_stage3 import _record, run_stage3_case               # noqa: E402

VERDICT_WORDS = ("NEW", "SURGE", "ZERO_DIP", "SATURATION", "DROP", "CHRONIC", "QUIET", "NO_DATA", "FLAT",
                 "STRONG_DELTA", "MODERATE_DELTA", "VICTIM_ONLY", "pre-existing", "mild-rise",
                 "rate-insignificant", "no-baseline", "in_err", "out_err", "own_NEW", "UP", "DOWN")


def _verdict_hits(text: str) -> list[str]:
    hits = [w for w in VERDICT_WORDS if re.search(rf"(?<![A-Za-z_]){re.escape(w)}(?![A-Za-z_])", text)]
    return hits + (["chronic"] if "chronic" in text.lower() else [])


def scripted_model(stage2_doc: dict, shortlist: list[str], tools: tuple[str, ...]):
    """脚本化假模型（确定性、不看真因）：返回 llm_fn。"""
    top = shortlist[:2]
    seen: list[str] = []
    probes = [{"tool": "logs", "gap": 0, "service": top[0]}, {"tool": "edge", "gap": 0, "src": top[0], "dst": top[1]}]
    if "inside_state" in tools:
        probes = probes[:1] + [{"tool": "inside_state", "gap": 0, "service": top[1]}]

    def llm(prompt: str) -> tuple[str, dict]:
        seen.append(prompt)
        if len(seen) == 1:
            obj = {"ranking": list(shortlist), "changes": "unchanged",
                   "gaps": [{"between": list(top), "undecided": "which of the two drives the change",
                             "settling": "first error time on the call between them"}],
                   "requests": [p for p in probes if p["tool"] in tools][:2]}
        else:
            obj = {"checks": [{"gap": 0, "settled": "no", "reading": "scripted"}], "ranking": list(shortlist),
                   "changes": "unchanged"}
        return json.dumps(obj), {"input_tokens": max(1, len(prompt) // 4), "output_tokens": 120}

    return llm, seen


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--coarse-dir", required=True)
    ap.add_argument("--stage2-dir", default="", help="默认取粗选存档记录的第二层目录")
    ap.add_argument("--sessions", default="", help="仅这些案（逗号分隔）；--probe 时默认取前 --limit 案")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--probe", action="store_true", help="走真实数据源执行补查")
    a = ap.parse_args(argv)
    coarse_dir = ROOT / a.coarse_dir
    cfg = json.loads((coarse_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("mode") != "coarse":
        raise ValueError(f"{a.coarse_dir} 不是粗选产物")
    s2_dir = ROOT / (a.stage2_dir or cfg["stage2_dir"])
    adp = load_adapter(None)

    files = sorted(coarse_dir.glob("session-*.json"))
    if a.sessions:
        want = {x.strip() for x in a.sessions.split(",") if x.strip()}
        files = [p for p in files if p.stem in want]
    if not a.sessions and a.probe:
        files = files[: max(1, a.limit)]
    if not files:
        raise ValueError("没有匹配的案")

    es = prom = members = roles = deps = None
    if a.probe:
        members, roles, _, deps = adp.load_inventory()
        prom = PromClient(adp.prom_endpoint)
        es = build_es_client()
    sizes: Counter = Counter()
    plain_sizes: list[int] = []
    step2_sizes: list[int] = []
    non_ascii = verdicts = 0
    tool_sets: Counter = Counter()
    fact_status: Counter = Counter()
    content: Counter = Counter()
    step2_status: Counter = Counter()
    statuses: Counter = Counter()
    fact_chars: dict[str, int] = {}
    per_probe_s: list[float] = []
    try:
        for p in files:
            s2 = json.loads((s2_dir / p.name).read_text(encoding="utf-8"))
            coarse = json.loads(p.read_text(encoding="utf-8"))
            if coarse.get("status") != "OK" or not coarse.get("shortlist"):
                continue
            sl = list(coarse["shortlist"])
            tools = gap_fine.declared_tools(s2, adp)
            tool_sets[tools] += 1
            tbl = build_fine_table(s2, sl)["text"]
            p1 = gap_fine.build_gap_rank_prompt(tbl, sl, coarse.get("reasons") or {}, tools_text=gap_fine.tool_lines(s2, adp))
            sizes["p1_chars"] += len(p1)
            sizes["p1_max"] = max(sizes["p1_max"], len(p1))
            non_ascii += sum(1 for ch in p1 if ord(ch) >= 128)
            verdicts += len(_verdict_hits(p1))
            plain_sizes.append(len(build_fine_prompt(tbl, sl, coarse.get("reasons") or {})))
            if not a.probe:
                continue
            pctx = ProbeContext(session_id=s2["session_id"], window=s2["window"], baseline_window=s2["baseline_window"],
                                pool_services=s2["pool_services"], members=members, roles=roles, dependencies=deps,
                                prom=prom, es=es, stage2_doc=s2, adapter=adp)
            llm, seen = scripted_model(s2, sl, tools)
            real_probe, t0_case = gap_fine.execute_probe, time.time()

            def timed(ctx, tool, args):                                          # 只读探针 + 计时
                t0 = time.time()
                try:
                    return real_probe(ctx, tool, args)
                finally:
                    per_probe_s.append(time.time() - t0)

            gap_fine.execute_probe = timed
            try:
                doc = run_stage3_case(s2, mode=gap_fine.GAP_FINE_MODE, model="scripted", llm_fn=llm, probe_ctx=pctx,
                                      coarse_doc=coarse, adapter=adp)
            finally:
                gap_fine.execute_probe = real_probe
            statuses[doc["status"]] += 1
            step2_status[doc["step2_status"]] += 1
            for f in doc["facts"]:
                fact_status[f["status"]] += 1
                meta = f.get("meta") or {}
                key = ("unavailable" if f["status"] != "ok" else
                       "logs_changed" if meta.get("changed_templates") else "logs_nothing" if "changed_templates" in meta else
                       "edge_no_spans" if "spans" in meta and not sum(meta["spans"]) else "edge_with_spans" if "spans" in meta else
                       "inside_moved" if meta.get("moved") else "inside_nothing")
                content[key] += 1
                fact_chars[f["tool"]] = max(fact_chars.get(f["tool"], 0), len(f["text"]))
            if len(seen) == 2:
                step2_sizes.append(len(seen[1]))
                non_ascii += sum(1 for ch in seen[1] if ord(ch) >= 128)
                verdicts += len(_verdict_hits(seen[1]))
            rec = _record(doc)
            print(f"[dryrun] {doc['session_id']} st={doc['status']} tools={rec.get('tools')} "
                  f"ok={rec.get('n_ok')} unav={rec.get('n_unavailable')} step2={doc['step2_status']} "
                  f"p1={len(seen[0])} p2={len(seen[1]) if len(seen) > 1 else 0} 用时 {time.time() - t0_case:.1f}s")
    finally:
        if es is not None:
            es.close()

    n = sum(tool_sets.values())
    print(f"\n[dryrun] 案数 {n}（--probe={a.probe}）")
    print(f"第 1 步提示词：均 {sizes['p1_chars'] / max(1, n):.0f} 字符、最大 {sizes['p1_max']}；同案纯精排均 "
          f"{sum(plain_sizes) / max(1, len(plain_sizes)):.0f} 字符；非 ASCII {non_ascii}、判决词 {verdicts}")
    print(f"工具声明：{dict(tool_sets)}")
    if a.probe:
        print(f"单案状态 {dict(statuses)}；第 2 步 {dict(step2_status)}；补查状态 {dict(fact_status)}；内容 {dict(content)}")
        if step2_sizes:
            print(f"第 2 步提示词：均 {sum(step2_sizes) / len(step2_sizes):.0f} 字符、最大 {max(step2_sizes)}；"
                  f"（以上非 ASCII / 判决词两列含第 2 步；日志模板原文可含中文）")
        if per_probe_s:
            print(f"探针耗时：均 {sum(per_probe_s) / len(per_probe_s):.2f}s、最大 {max(per_probe_s):.2f}s（{len(per_probe_s)} 次）；"
                  f"事实块最大字符 {fact_chars}")


if __name__ == "__main__":
    main()
