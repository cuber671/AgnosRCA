"""因果对位精排（causal_fine）零 LLM 体检（delta_rca/eval；不读 GT、不调模型、不写任何产物）。

两件事：
  1. 对选定的案渲染第 1 步提示词（与真实跑批逐字节相同），报体量、非 ASCII 字符数、判决词命中、工具声明情况，
     并与同案纯精排提示词比体量；
  2. --probe：用脚本化的假模型走完整流程（第 1 步：榜 = 初步顺位，前 5 名各写一条定位，第 1 名标 unsettled，
     缺口 = 前两名，补查 = 第 2 名的日志 + 两人之间一条调用边；第 2 步：核对写 yes、把前两名对换、给这两名重写定位），
     补查走真实数据源（ES 只读探针），报取数状态、内容类别、耗时、第 2 步提示词体量。假模型不看真因，只用来把管线走通。

初步顺位从哪来：--coarse-dir 给了就用那份初排存档；没给（初排还没跑）就用表内行序充当初步顺位、不带初排事实，
报出的体量因此只是估算（真实初排还会给每个候选带一句事实）。

用法：
  .venv/bin/python delta_rca/eval/causal_fine_dryrun.py --stage2-dir delta_rca/outputs/stage2_m3_gen_v4 \\
      [--coarse-dir delta_rca/outputs/<初排目录>] [--probe] [--limit 8]
"""
from __future__ import annotations

import argparse
import hashlib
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
from delta_rca.archive import causal_fine, gap_fine                              # noqa: E402
from delta_rca.archive.causal_fine import CAUSAL_FINE_MODE                      # noqa: E402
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
    probes = [{"tool": "logs", "gap": 0, "service": top[1]}, {"tool": "edge", "gap": 0, "src": top[0], "dst": top[1]}]
    labels = ("unsettled", "self_change", "dragged", "self_change", "dragged")

    def llm(prompt: str) -> tuple[str, dict]:
        seen.append(prompt)
        if len(seen) == 1:
            obj = {"ranking": list(shortlist),
                   "causal": {s: {"relation": rel, "basis": "scripted"} for s, rel in zip(shortlist, labels)},
                   "gaps": [{"between": list(top), "undecided": "which of the two drives the change",
                             "settling": "first error time on the call between them"}],
                   "requests": [p for p in probes if p["tool"] in tools][:2]}
        else:
            obj = {"checks": [{"gap": 0, "settled": "yes", "reading": "scripted"}],
                   "ranking": [top[1], top[0], *shortlist[2:]],
                   "causal": {top[1]: {"relation": "self_change", "basis": "scripted"},
                              top[0]: {"relation": "dragged", "basis": "scripted"}}}
        return json.dumps(obj), {"input_tokens": max(1, len(prompt) // 4), "output_tokens": 200}

    return llm, seen


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage2-dir", required=True)
    ap.add_argument("--coarse-dir", default="", help="初排产物目录；不给就用表内行序充当初步顺位（体量只是估算）")
    ap.add_argument("--sessions", default="", help="仅这些案（逗号分隔）；--probe 时默认取前 --limit 案")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--probe", action="store_true", help="走真实数据源执行补查")
    a = ap.parse_args(argv)
    s2_dir = ROOT / a.stage2_dir
    adp = load_adapter(None)
    coarse_dir = ROOT / a.coarse_dir if a.coarse_dir else None
    if coarse_dir is not None:
        cfg = json.loads((coarse_dir / "config.json").read_text(encoding="utf-8"))
        if cfg.get("mode") != "coarse":
            raise ValueError(f"{a.coarse_dir} 不是初排产物")

    files = sorted(s2_dir.glob("session-*.json"))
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
    relations: Counter = Counter()
    fact_chars: dict[str, int] = {}
    prints: dict[int, set[str]] = {}                # 名单人数 → 模型可见文字（表与顺位段除外）的指纹
    per_probe_s: list[float] = []
    anchor = "\n\nOrder these candidates, most likely root cause first, following"
    try:
        for p in files:
            s2 = json.loads(p.read_text(encoding="utf-8"))
            if coarse_dir is None:
                sl, reasons = [c["service"] for c in s2["candidates"]], {}
                coarse = {"session_id": s2["session_id"], "schema": "delta_rca.stage3.shortlist@v2",
                          "mode": "coarse", "k": 5, "status": "OK", "shortlist": sl,
                          "table_services": list(sl), "appended": [], "reasons": reasons,
                          "repair": {"unknown": [], "duplicates": 0}, "table_order": "pool",
                          "model": "scripted"}
            else:
                coarse = json.loads((coarse_dir / p.name).read_text(encoding="utf-8"))
                if coarse.get("status") != "OK" or not coarse.get("shortlist"):
                    continue
                sl, reasons = list(coarse["shortlist"]), coarse.get("reasons") or {}
            tools = causal_fine.declared_tools(s2, adp)
            tool_sets[tools] += 1
            tbl = build_fine_table(s2, sl)["text"]
            p1 = causal_fine.build_causal_rank_prompt(
                tbl, sl, reasons, tools_text=causal_fine.tool_lines(s2, adp))
            sizes["p1_chars"] += len(p1)
            sizes["p1_max"] = max(sizes["p1_max"], len(p1))
            non_ascii += sum(1 for ch in p1 if ord(ch) >= 128)
            verdicts += len(_verdict_hits(p1))
            plain_sizes.append(len(build_fine_prompt(tbl, sl, reasons, directness=False)))
            tail = p1[p1.index(anchor):p1.index("Tools:\n")]            # 四条原则 + 缺口说明（不含随名单人数变的收尾句）
            prints.setdefault(len(sl), set()).add(hashlib.sha256(tail.encode()).hexdigest()[:16])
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
                doc = run_stage3_case(s2, mode=CAUSAL_FINE_MODE, model="scripted", llm_fn=llm, probe_ctx=pctx,
                                      coarse_doc=coarse, adapter=adp)
            finally:
                gap_fine.execute_probe = real_probe
            statuses[doc["status"]] += 1
            step2_status[doc["step2_status"]] += 1
            relations.update(c["relation"] for c in doc["causal"])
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
    print(f"\n[dryrun] 案数 {n}（--probe={a.probe}；初步顺位{'取自初排存档' if coarse_dir else '用表内行序充当'}）")
    print(f"第 1 步提示词：均 {sizes['p1_chars'] / max(1, n):.0f} 字符、最大 {sizes['p1_max']}；同案纯精排均 "
          f"{sum(plain_sizes) / max(1, len(plain_sizes)):.0f} 字符；非 ASCII {non_ascii}、判决词 {verdicts}")
    print(f"工具声明：{dict(tool_sets)}")
    print("四条原则 + 缺口说明的指纹（按名单人数）："
          + "；".join(f"{k} → {'/'.join(sorted(v))}" for k, v in sorted(prints.items())))
    if a.probe:
        print(f"单案状态 {dict(statuses)}；第 2 步 {dict(step2_status)}；补查状态 {dict(fact_status)}；内容 {dict(content)}；"
              f"终榜定位的关系 {dict(relations)}")
        if step2_sizes:
            print(f"第 2 步提示词：均 {sum(step2_sizes) / len(step2_sizes):.0f} 字符、最大 {max(step2_sizes)}；"
                  f"（以上非 ASCII / 判决词两列含第 2 步；日志模板原文可含中文）")
        if per_probe_s:
            print(f"探针耗时：均 {sum(per_probe_s) / len(per_probe_s):.2f}s、最大 {max(per_probe_s):.2f}s（{len(per_probe_s)} 次）；"
                  f"事实块最大字符 {fact_chars}")


if __name__ == "__main__":
    main()
