"""第二层驱动（delta_rca；纯代码、零阈值、零 LLM、GT 盲，由外部系统适配器驱动）。

读第一层产物目录（逐案 session-*.json），从 Prometheus + ES 拉取双窗遥测（或复用
--telemetry-cache 缓存快照），执行零阈值双窗连续变化蒸馏 + 排序补盲至 k_max +「只摆事实」表生成，
结果只写到 delta_rca/outputs/ 下。

遥测缓存与目录绑定（批 delta-cache-fingerprint）：每份快照取数时盖上目录内容指纹（信号目录、采集栈字段映射、
平台依赖跨度、索引名等）；读缓存前逐案核对，指纹不符、或旧快照没有指纹 → 跑之前就报错，不静默沿用——
目录改了，旧缓存不会自己补上新信号。要换目录就换一个缓存目录全量重取，旧缓存留作历史运行复现。
收尾另报「声明了却一次都没取到」的信号（如实报，不拦）。

用法：
  .venv/bin/python delta_rca/stage2_distill/run_stage2.py \
    --stage1-dir delta_rca/outputs/stage1_m3_tl_onset \
    --out delta_rca/outputs/stage2_m3_gen_v2 \
    --telemetry-cache delta_rca/outputs/stage2_telemetry_cache \
    [--adapter delta_rca/configs/gen3_adapter.yaml] [--k-max 11]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import (                                           # noqa: E402
    DEFAULT_ADAPTER_PATH, SystemAdapter, load_adapter,
)
from delta_rca.policy import Guardrails                                   # noqa: E402
from delta_rca.stage1_nomination.statistical import _guard_out            # noqa: E402
from delta_rca.stage2_distill.contract import SCHEMA, validate_distilled  # noqa: E402
from delta_rca.stage2_distill.distill import K_MAX, distill_case          # noqa: E402
from delta_rca.stage2_distill.fetch import (                              # noqa: E402
    PromClient, build_es_client, check_cache_fingerprint, fetch_session_telemetry, signals_seen,
)
from delta_rca.stage2_distill.table import TABLE_VIEW, render_table       # noqa: E402

SESSIONS = ROOT / "data/sessions"


def load_inventory(adapter: SystemAdapter | None = None) -> tuple[list[str], dict[str, str], dict[str, bool]]:
    adp = adapter or load_adapter(DEFAULT_ADAPTER_PATH)
    members, roles, cand_flags, _ = adp.load_inventory()
    return members, roles, cand_flags


def run_stage2_case(
    stage1_doc: dict,
    telemetry: dict,
    *,
    members: list[str],
    roles: dict[str, str],
    candidate_flags: dict[str, bool],
    platform_probe: bool = True,
    signal_probe: bool = True,
    k_max: int = K_MAX,
    adapter: SystemAdapter | None = None,
    guardrails: Guardrails | None = None,
) -> dict:
    """单案蒸馏 + 渲染「只摆事实」表 + 契约校验。GT 盲。"""
    doc = distill_case(
        stage1_doc, telemetry, members, roles, candidate_flags,
        platform_probe=platform_probe, signal_probe=signal_probe, k_max=k_max,
        adapter=adapter, guardrails=guardrails,
    )
    doc["schema"] = SCHEMA
    doc["table"] = render_table(doc)
    validate_distilled(doc, members, candidate_flags)
    return doc


def _summary_row(doc: dict) -> dict:
    return {
        "session_id": doc["session_id"],
        "stage1_k": doc["stage1_k"],
        "k": doc["k"],
        "pool_services": doc["pool_services"],
        "added_services": doc["added_services"],
        "added_reasons": {c["service"]: c["added_reason"] for c in doc["candidates"] if c["stage2_added"]},
        "own_active_n": {c["service"]: len(c["own_deltas"]) for c in doc["candidates"]},
        "in_edge_new_n": {c["service"]: len(c["edges_in_new"]) for c in doc["candidates"]},
        "out_edge_new_n": {c["service"]: len(c["edges_out_new"]) for c in doc["candidates"]},
        "flat_total": doc["flat_total"],
        "table_chars": doc["table"]["chars"],
        "table_est_tokens": doc["table"]["est_tokens"],
        "table_view": TABLE_VIEW,
        "telemetry_errors": len(doc["telemetry_errors"]),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage1-dir", required=True, help="第一层输出目录（相对仓库根）")
    ap.add_argument("--out", required=True, help="输出目录（须在 delta_rca/outputs/ 下）")
    ap.add_argument("--adapter", default="", help="外部系统适配器 YAML（空=默认适配器）")
    ap.add_argument("--telemetry-cache", default="delta_rca/outputs/stage2_telemetry_cache",
                    help="双窗遥测原始快照缓存目录（须在 delta_rca/outputs/ 下；已有即复用，但必须与现行目录指纹相符，"
                         "不符直接报错——那时换一个目录全量重取）")
    ap.add_argument("--prom-endpoint", default="")
    ap.add_argument("--no-es", action="store_true", help="只查 Prometheus，不查 ES（消融/调试用）")
    ap.add_argument("--no-platform-probe", action="store_true", help="关闭平台/基础设施角色补盲（消融用）")
    ap.add_argument("--no-signal-probe", action="store_true", help="关闭业务角色补盲（消融用）")
    ap.add_argument("--k-max", type=int, default=K_MAX, help="候选池总上限（工程护栏）")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    adp = load_adapter(a.adapter or None)
    s1_dir = ROOT / a.stage1_dir
    if not s1_dir.exists():
        raise FileNotFoundError(f"第一层目录不存在：{s1_dir}")
    out_dir = _guard_out(ROOT / a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = _guard_out(ROOT / a.telemetry_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)

    members, roles, cand_flags = load_inventory(adp)
    s1_files = sorted(s1_dir.glob("session-*.json"))
    if a.limit:
        s1_files = s1_files[:a.limit]
    if not s1_files:
        raise ValueError(f"{s1_dir} 下无 session-*.json")

    need_fetch = any(not (cache_dir / p.name).exists() for p in s1_files)
    # 读缓存前先核对目录指纹（跑之前就拦，不做完一半才发现）：目录改了，旧快照不会补上新信号，不许静默沿用
    stale = []
    for p in s1_files:
        cpath = cache_dir / p.name
        if cpath.exists():
            try:
                check_cache_fingerprint(json.loads(cpath.read_text(encoding="utf-8")), adp, cpath.name)
            except ValueError:
                stale.append(cpath.name)
    if stale:
        raise ValueError(
            f"遥测缓存与现行目录不符：{cache_dir} 里 {len(stale)} 个案的快照不是按现行目录取的（如 {stale[0]}）。"
            "目录改了，旧快照不会补上新信号——请换一个 --telemetry-cache 目录全量重取（只读，142 案约 2 分钟），"
            f"旧缓存留作历史运行复现。现行目录指纹 {adp.telemetry_fingerprint}")
    prom = PromClient(a.prom_endpoint or adp.prom_endpoint) if need_fetch else None
    es = build_es_client() if (need_fetch and not a.no_es) else None

    gr = Guardrails(k_max=a.k_max)
    t_all = time.time()
    todo = [p for p in s1_files if not (a.resume and (out_dir / p.name).exists())]
    seen_sets: list[set[str]] = []                     # 每案取到过的目录信号名（收尾时报「声明了却一次都没取到」的）

    def work(s1_path: Path) -> dict:
        sid = s1_path.stem
        s1_doc = json.loads(s1_path.read_text(encoding="utf-8"))
        cpath = cache_dir / f"{sid}.json"
        if cpath.exists():
            telemetry = json.loads(cpath.read_text(encoding="utf-8"))
        else:
            bundle = json.loads((SESSIONS / sid / f"{sid}{adp.alerts.bundle_suffix}").read_text(encoding="utf-8"))
            win_key = (adp.alerts.window_start_field.rsplit(".", 1)[0]
                       if "." in adp.alerts.window_start_field else "observation_window")
            telemetry = fetch_session_telemetry(bundle[win_key], members, prom, es, adapter=adp)
            cpath.write_text(json.dumps(telemetry, ensure_ascii=False), encoding="utf-8")
        seen_sets.append(signals_seen(telemetry))

        doc = run_stage2_case(
            s1_doc, telemetry, members=members, roles=roles, candidate_flags=cand_flags,
            platform_probe=not a.no_platform_probe, signal_probe=not a.no_signal_probe,
            k_max=a.k_max, adapter=adp, guardrails=gr,
        )
        (out_dir / f"{sid}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        return doc

    try:
        docs = []
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            for i, doc in enumerate(ex.map(work, todo), 1):
                docs.append(doc)
                if i % 20 == 0 or i == len(todo):
                    print(f"[stage2] {i}/{len(todo)} {doc['session_id']} k={doc['stage1_k']}->{doc['k']} "
                          f"added={doc['added_services']} tok~{doc['table']['est_tokens']} "
                          f"err={len(doc['telemetry_errors'])}", flush=True)
    finally:
        if es is not None:
            es.close()

    if a.resume:
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("session-*.json"))]

    recs = [_summary_row(d) for d in docs]
    seen: set[str] = set().union(*seen_sets) if seen_sets else set()
    never_seen = [m.signal for m in adp.metrics if m.signal not in seen]      # 声明了却一次都没取到的信号（如实报，不拦）
    (out_dir / "run_records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8"
    )
    (out_dir / "config.json").write_text(json.dumps({
        "stage1_dir": a.stage1_dir, "telemetry_cache": a.telemetry_cache,
        "system_name": adp.system_name, "catalog_fingerprint": adp.telemetry_fingerprint,
        "declared_signals": len(adp.metrics), "signals_never_seen": never_seen,
        "platform_probe": not a.no_platform_probe, "signal_probe": not a.no_signal_probe,
        "k_max": a.k_max, "no_es": a.no_es, "n": len(recs),
        "guardrails": asdict(gr),
        "table_view": TABLE_VIEW,
        "elapsed_s": round(time.time() - t_all, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    avg_k = sum(r["k"] for r in recs) / len(recs)
    avg_tok = sum(r["table_est_tokens"] for r in recs) / len(recs)
    n_err = sum(r["telemetry_errors"] for r in recs)
    print(f"\n[stage2] 完成：{len(recs)} 案，用时 {time.time()-t_all:.1f}s；"
          f"池均 {avg_k:.2f} 个；表均 ~{avg_tok:.0f} tok；取数错误 {n_err}；"
          f"目录信号 {len(adp.metrics)} 条、一次都没取到的 {len(never_seen)} 条"
          + (f"：{never_seen}" if never_seen else "") + f"；产物在 {out_dir}")


if __name__ == "__main__":
    main()
