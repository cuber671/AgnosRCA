"""第一层驱动：逐案 A（压缩 → 1 次调用）+ B（BARO 全量分）+ C（标签）→ 候选池落盘。

运行时 GT 盲（本模块不读 ground-truth；候选池的评价脚本在 delta_rca/eval/ 下，离线跑）。
每路一个开关：--no-a / --no-b / --c-inject（默认 A、B 开，C 只贴标签）。
B 路可直接复用已转储的全量分（--stat-dump），避免重复查 Prometheus。
LLM 复用 baselines/zeroshot 的 call_llm（只读导入）：默认 MiniMax-M3、不传
effort = 端点默认不思考。产物只允许落在 delta_rca/outputs/ 下。

系统清单与告警字段映射都取自外部适配器（--adapter，空=默认适配器）：本模块不写死任何
清单路径或告警字段名，与第二、三层同一份适配器 YAML。

用法（本地代理常死，跑批一律直连）：
  http_proxy= https_proxy= all_proxy= no_proxy='*' .venv/bin/python \
    delta_rca/stage1_nomination/run_stage1.py --out <输出目录（须在 delta_rca/outputs/ 下）> \
    [--stat-dump <统计路转储目录>] [--workers 3] [--resume]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import AlertSchema, field_value, load_adapter     # noqa: E402
from delta_rca.stage1_nomination.compress import (  # noqa: E402
    DEFAULT_SECTIONS, SECTIONS, compress_alerts)
from delta_rca.stage1_nomination.contract import SCHEMA, validate_pool   # noqa: E402
from delta_rca.stage1_nomination.fuse import fuse_pool                   # noqa: E402
from delta_rca.stage1_nomination.semantic import (  # noqa: E402
    A_OFF, DEFAULT_PROMPT_VARIANT, PROMPT_VARIANTS, nominate_semantic)
from delta_rca.stage1_nomination.statistical import (                   # noqa: E402
    _guard_out, statistical_nominate)
from delta_rca.stage1_nomination.topological import build_context        # noqa: E402

SESSIONS = ROOT / "data/sessions"


def run_stage1_case(sess_dir: Path, *, llm_fn=None, stat_fn=None, stat_rec=None,
                    members=None, edges=(), roles=None, use_a=True, use_b=True,
                    c_inject=False, model="", prompt_variant=DEFAULT_PROMPT_VARIANT,
                    rich_rows=False, sections=DEFAULT_SECTIONS, row_order="onset",
                    schema: AlertSchema | None = None) -> dict:
    """单案：告警包 → pool 文档（契约校验过）。GT 盲。

    schema：告警字段映射（来自适配器；不给即缺省 gen3 告警包格式），决定告警包文件名后缀、
    告警列表与窗口起点字段、服务名/触发时刻/规则/级别/观测值的位置。"""
    schema = schema or AlertSchema()
    bundle = json.loads((sess_dir / f"{sess_dir.name}{schema.bundle_suffix}")
                        .read_text(encoding="utf-8"))
    alerts = bundle[schema.alerts_field]
    ctx = build_context(alerts, members, edges, schema)

    a_res = {"status": A_OFF, "ranking": [], "usage": {}, "prompt_chars": 0}
    comp = None
    if use_a and llm_fn is not None:
        comp = compress_alerts(alerts, ctx, roles,
                               window_start=field_value(bundle, schema.window_start_field),
                               rich=rich_rows, sections=sections, row_order=row_order, schema=schema)
        a_res = nominate_semantic(comp["text"], members, llm_fn, prompt_variant)

    b_res = {"status": "B_OFF", "ranking": [], "scores": {}}
    if use_b:
        if stat_rec is not None:                       # 复用已转储的全量分
            b_res = {"status": stat_rec["status"], "ranking": stat_rec.get("ranking") or [],
                     "scores": stat_rec.get("scores") or {}}
        else:
            r = stat_fn(sess_dir)
            b_res = {"status": r["status"], "ranking": r.get("ranking") or [],
                     "scores": r.get("scores") or {}}

    fused = fuse_pool(a_res["ranking"], b_res["ranking"], ctx, b_res["scores"],
                      c_inject=c_inject)
    doc = {
        "schema": SCHEMA, "session_id": sess_dir.name, "model": model, "k": fused["k"],
        "prompt_variant": prompt_variant, "rich_rows": rich_rows,
        "sections": list(sections), "row_order": row_order,
        "pool": fused["pool"], "prior_order": fused["prior_order"], "gates": fused["gates"],
        "status": {"A": a_res["status"], "B": b_res["status"],
                   "C": "INJECT" if c_inject else "TAGS"},
        "usage": a_res["usage"],
        "compressed": None if comp is None else {kk: comp[kk] for kk in
                                                 ("chars", "n_rows", "n_bearing", "n_alerts")},
        "prompt_chars": a_res["prompt_chars"],
        "topo": ctx["topo"],
    }
    if "error" in a_res:
        doc["a_error"] = a_res["error"]
    if "raw_head" in a_res:
        doc["a_raw_head"] = a_res["raw_head"]
    validate_pool(doc, members)
    return doc


def _record(doc: dict) -> dict:
    """run_records.jsonl 的一行（压缩掉 pool 明细，明细在逐案 pool.json）。"""
    return {"session_id": doc["session_id"], "status": doc["status"], "k": doc["k"],
            "prior_order": doc["prior_order"],
            "a_ranking": [r["service"] for r in sorted(
                (r for r in doc["pool"] if r["rank"]["A"]), key=lambda r: r["rank"]["A"])],
            "gates": doc["gates"], "usage": doc["usage"], "compressed": doc["compressed"],
            "prompt_chars": doc["prompt_chars"], "a_error": doc.get("a_error")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="相对仓库根，须在 delta_rca/outputs/ 下")
    ap.add_argument("--model", default="MiniMax-M3")
    ap.add_argument("--effort", default="", help="传给 call_llm；空=M3 端点默认（不思考）")
    ap.add_argument("--stat-dump", default="", help="复用 statistical.py 转储目录")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-a", action="store_true", help="关语义路")
    ap.add_argument("--no-b", action="store_true", help="关统计路")
    ap.add_argument("--c-inject", action="store_true", help="拓扑路静默候选注入池（默认关）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 案（冒烟）")
    ap.add_argument("--prompt-variant", default=DEFAULT_PROMPT_VARIANT, choices=PROMPT_VARIANTS)
    ap.add_argument("--rich-rows", action="store_true", help="行内补告警层级/信号名")
    ap.add_argument("--sections", default=",".join(DEFAULT_SECTIONS) or "none",
                    help=f"附加小节，逗号分隔（{'/'.join(SECTIONS)}）；none=只留时间表（默认）")
    ap.add_argument("--row-order", default="onset", choices=("onset", "alpha"))
    ap.add_argument("--adapter", default="", help="外部系统适配器 YAML（系统清单与告警字段映射；空=默认适配器）")
    a = ap.parse_args(argv)
    sections = () if a.sections.strip().lower() == "none" else tuple(
        x.strip() for x in a.sections.split(",") if x.strip())

    out_dir = _guard_out(ROOT / a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    adp = load_adapter(a.adapter or None)
    members, roles, _, edges = adp.load_inventory()
    schema = adp.alerts

    llm_fn = None
    if not a.no_a:
        sys.path.insert(0, str(ROOT / "baselines/zeroshot"))
        import run_zeroshot                              # 只读复用传输层
        key = run_zeroshot._load_api_key()
        effort = a.effort or None
        llm_fn = lambda p: run_zeroshot.call_llm(p, key, a.model, effort)  # noqa: E731

    stat_fn, dumps = None, {}
    if not a.no_b:
        if a.stat_dump:
            dump_path = ROOT / a.stat_dump / "run_records.jsonl"
            if not dump_path.exists():
                raise FileNotFoundError(f"统计路转储缺失：{dump_path}（先跑 statistical.py）")
            dumps = {r["session_id"]: r for r in map(
                json.loads, (l for l in dump_path.read_text(encoding="utf-8").splitlines()
                             if l.strip()))}
        else:
            from delta_rca.stage1_nomination import statistical
            cand_names = list(statistical.run_baro._entity_maps()[0])
            stat_fn = lambda sd: statistical_nominate(sd, cand_names)  # noqa: E731

    sessions = [d for d in sorted(SESSIONS.iterdir())
                if (d / f"{d.name}{schema.bundle_suffix}").exists()]
    if a.limit:
        sessions = sessions[:a.limit]
    todo = [d for d in sessions
            if not (a.resume and (out_dir / f"{d.name}.json").exists())]

    def work(sd: Path) -> dict:
        doc = run_stage1_case(sd, llm_fn=llm_fn, stat_fn=stat_fn, stat_rec=dumps.get(sd.name),
                              members=members, edges=edges, roles=roles,
                              use_a=not a.no_a, use_b=not a.no_b, c_inject=a.c_inject,
                              model=a.model + ("/" + a.effort if a.effort else ""),
                              prompt_variant=a.prompt_variant, rich_rows=a.rich_rows,
                              sections=sections, row_order=a.row_order, schema=schema)
        (out_dir / f"{sd.name}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        return doc

    docs = []
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for doc in ex.map(work, todo):
            docs.append(doc)
            print(f"[stage1] {doc['session_id']} A={doc['status']['A']} B={doc['status']['B']} "
                  f"k={doc['k']} in={doc['usage'].get('in', 0)}", flush=True)
    if a.resume:
        docs = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(out_dir.glob("session-*.json"))]

    recs = [_record(d) for d in docs]
    (out_dir / "run_records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({
        "model": a.model, "effort": a.effort, "use_a": not a.no_a, "use_b": not a.no_b,
        "c_inject": a.c_inject, "stat_dump": a.stat_dump, "n": len(recs),
        "prompt_variant": a.prompt_variant, "rich_rows": a.rich_rows,
        "sections": list(sections), "row_order": a.row_order, "adapter": adp.system_name},
        ensure_ascii=False, indent=1), encoding="utf-8")
    a_status = {}
    for r in recs:
        a_status[r["status"]["A"]] = a_status.get(r["status"]["A"], 0) + 1
    used = [r["usage"] for r in recs if r["usage"]]
    avg_in = sum(u["in"] for u in used) / len(used) if used else 0
    avg_out = sum(u["out"] for u in used) / len(used) if used else 0
    print(f"\n[stage1] 完成：{len(recs)} 案；A 状态 {a_status}；"
          f"平均 token in={avg_in:.0f} out={avg_out:.0f}；产物在 {out_dir}")


if __name__ == "__main__":
    main()
