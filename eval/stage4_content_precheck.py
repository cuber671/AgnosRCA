"""第四层「内容面」预检查（delta_rca/eval；零 LLM；只读 ES；读 GT 与台账）。

问的问题：第四层现在只看「只摆事实」表（日志 / 调用链在表里只剩计数），判不出故障类型——
如果把三类内容补给第四层（日志小抄、调用边小抄、变化了的按需细指标），冒烟案里到底有没有能区分机制的内容？
对每个冒烟案取两个服务（真因服务、第四层排第 1 的服务），各打印：
  - 日志小抄（现行 render_digest 的 probe_new_logs）
  - 该服务变化最大的几条调用边小抄（现行 render_digest 的 probe_edge_detail）
  - 该服务变化了的按需细指标（第二层产物里的 on_demand_facts）
只抽台账里读过的案（内容 + GT 类型会逐案打印给读的人看；没读过的案不碰）。

用法：.venv/bin/python delta_rca/eval/stage4_content_precheck.py --sessions delta_rca/outputs/stage4_smoke_sessions.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                          # noqa: E402
from delta_rca.policy import DEFAULT_GUARDRAILS                                      # noqa: E402
from delta_rca.stage2_distill.delta import MOVED_STATUSES                             # noqa: E402
from delta_rca.stage2_distill.distill import _eval_member_signals                     # noqa: E402
from delta_rca.stage2_distill.fetch import fetch_session_telemetry                    # noqa: E402
from delta_rca.eval.common import BARO_RECORDS, _jsonl                                # noqa: E402
from delta_rca.eval.fault_types import load_catalog                                   # noqa: E402
from delta_rca.eval.inspected_cases import LAST_UPDATED, inspected_as_of              # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, build_es_client                 # noqa: E402
from delta_rca.stage3_rerank.probes import ProbeContext, execute_probe                 # noqa: E402

EDGES_PER_SERVICE = 4


def _moved_on_demand(od: list[dict]) -> list[str]:
    out = []
    for o in od:
        if o.get("status") not in MOVED_STATUSES:
            continue
        b, f = o.get("base"), o.get("fault")
        r = f" x{o['ratio']:.3g}" if o.get("ratio") is not None else ""
        z = f" z{o['change']:.3g}" if o.get("change") is not None else ""
        out.append(f"{o['signal']} {b}->{f} [{o['status']}{r}{z}]")
    return out


def _top_edges(c: dict, pool: list[str]) -> list[tuple[str, str]]:
    """该服务池内变化最大的几条调用边 (caller, callee)：入边按 caller -> 该服务，出边按该服务 -> callee；
    错误数涨得多的在前。"""
    svc = c["service"]
    edges = []
    for e in [*(c.get("edges_in_new") or []), *(c.get("edges_out_new") or [])]:
        if e["caller"] != svc and e["callee"] != svc:
            continue
        pair = (e["caller"], e["callee"])
        if pair[0] not in pool or pair[1] not in pool or pair[0] == pair[1]:
            continue
        rise = abs(float(e.get("fault") or 0)) - abs(float(e.get("base") or 0))
        edges.append((-rise, 0, pair))
    edges.sort()
    out, seen = [], set()
    for _, _, pair in edges:
        if pair in seen:
            continue
        seen.add(pair)
        out.append(pair)
        if len(out) == EDGES_PER_SERVICE:
            break
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sessions", required=True, help="案号清单文件（每行一个）")
    ap.add_argument("--stage2", default="delta_rca/outputs/stage2_m3_gen_v8")
    ap.add_argument("--judge-dir", default="delta_rca/outputs/stage4_judge_ds_smoke")
    ap.add_argument("--out", default="delta_rca/outputs/stage4_content_precheck.txt")
    a = ap.parse_args(argv)

    sids = [s.strip() for s in (ROOT / a.sessions).read_text(encoding="utf-8").split() if s.strip()]
    seen_all = inspected_as_of(LAST_UPDATED)
    fresh = [s for s in sids if s not in seen_all]
    if fresh:
        raise ValueError(f"清单里有没读过的案，预检查不碰：{fresh}")
    catalog = load_catalog()
    gt_service = {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}
    ranked = {r["session_id"]: r for r in _jsonl(ROOT / a.judge_dir / "run_records.jsonl")}

    adp = load_adapter()
    members, roles, _, deps = adp.load_inventory()
    prom, es = PromClient(adp.prom_endpoint), build_es_client()

    lines: list[str] = []
    for sid in sids:
        doc = json.loads((ROOT / a.stage2 / f"{sid}.json").read_text(encoding="utf-8"))
        pool, by_svc = doc["pool_services"], {c["service"]: c for c in doc["candidates"]}
        tel = fetch_session_telemetry(doc["window"], members, prom, None, adapter=adp)
        rec = ranked[sid]
        g = gt_service[sid]
        ask = [g] + [it["service"] for it in rec["items"][:1] if it["service"] != g]
        ask = [s for s in ask if s in by_svc]                   # 池漏的真因服务不在第二层候选里，无档可看
        ctx = ProbeContext(
            session_id=sid, window=doc["window"], baseline_window=doc["baseline_window"],
            pool_services=pool, members=members, roles=roles, dependencies=deps,
            prom=prom, es=es, stage2_doc=doc, adapter=adp,
        )
        meta = catalog["sessions"][sid]
        lines.append(f"===== {sid} | GT {meta['family']} {meta['type']} | true service {g}"
                     f"{' (not in pool)' if g not in by_svc else ''} | ranked #1 {rec['items'][0]['service']}"
                     f" -> judge {rec['items'][0]['labels']}")
        for svc in ask:
            c = by_svc[svc]
            tag = "TRUE" if svc == g else "TOP1"
            logs = execute_probe(ctx, "probe_new_logs", {"service": svc})["summary"]
            lines.append(f"--- [{tag}] {svc} (role {c['role']})")
            lines.append(logs)
            for src, dst in _top_edges(c, pool):
                lines.append(execute_probe(ctx, "probe_edge_detail", {"src": src, "dst": dst})["summary"])
            od = _moved_on_demand(_eval_member_signals(svc, tel, adp.spec_by_name, guardrails=DEFAULT_GUARDRAILS)[3])
            lines.append("[on-demand moved] " + ("; ".join(od) if od else "none"))
        lines.append("")
        print(f"{sid} done", flush=True)
    (ROOT / a.out).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
