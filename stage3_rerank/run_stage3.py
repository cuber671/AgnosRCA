"""第三层驱动（delta_rca；GT 盲、零系统硬编码、无门控，终榜一律由 LLM 给出）。

现役三种模式，各存各的产物：
  - llm        : 全量一次过堂终榜（主方法）——模型拿完整事实表按判读原则出 Top-5；
                 默认就是现行主方法 model_select（每案 2 次调用：先由模型看裸核表点名要哪些附加栏，装栏后判读，
                 见 routing.py）；显式给 --route-policy '' 才是只有核心 9 列（1 次调用 / 案，只供复现早期归档运行）
  - probed_llm : 全量 LLM，每案由模型自主决定直接输出终榜（1 次调用）或点名 1~2 个探针取日志 / 调用边小抄后再判（2 次调用）
  - menu_llm   : 全量 LLM，先看补查菜单点名要看内部状态的候选（可一个不点），再出终榜
                 （每案 2 次调用；补查块取自第二层产物里的按需事实，不查 Prom / ES）

输入是第二层的「只摆事实」表（每候选一行、无判决词、按入池先后排）。两步式粗排 / 精排与各精排变体
已归档在 delta_rca/archive/（历史消融，不在现役管线）。--mode 必须显式给出（各模式都会调用 LLM，跑批须授权）。

用法：
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    no_proxy='*' NO_PROXY='*' .venv/bin/python delta_rca/stage3_rerank/run_stage3.py \
    --stage2-dir delta_rca/outputs/<第二层目录> \
    --out delta_rca/outputs/<输出目录> --mode llm --model MiniMax-M3 --effort none --workers 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                        # noqa: E402
from delta_rca.policy import DEFAULT_GUARDRAILS                                   # noqa: E402
from delta_rca.stage1_nomination.statistical import _guard_out                    # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, build_es_client            # noqa: E402
from delta_rca.stage2_distill.table import TABLE_VIEW                             # noqa: E402
from delta_rca.stage3_rerank.contract import (                                       # noqa: E402
    CHECK_VARIANT, SCHEMA, VALID_MODES, validate_ranking,
)
from delta_rca.stage3_rerank.content_table import call_cells_for                       # noqa: E402
from delta_rca.stage3_rerank.menu_rerank import MENU_MODE, rerank_menu_llm              # noqa: E402
from delta_rca.stage3_rerank.probed_rerank import rerank_probed_llm               # noqa: E402
from delta_rca.stage3_rerank.probes import PROBE_VIEW, ProbeContext               # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                      # noqa: E402
    DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, PROMPT_VARIANTS, TABLE_ORDERS,
)
from delta_rca.stage3_rerank.rerank import rerank_llm                             # noqa: E402
from delta_rca.stage3_rerank.metric_sweep import (                                # noqa: E402
    DEFAULT_SWEEP_DEDUP, SWEEP_DEDUP_MODES, covered_in_table_raw_metrics,
)
from delta_rca.stage3_rerank.routing import (                                     # noqa: E402
    DEFAULT_ROUTE_POLICY, ENRICH_ALERT_RULES, ENRICH_CALL_ERRORS, ROUTE_POLICIES, alert_rule_cells,
    classify_structure, collect_branch_cells, enrichment_for, load_session_alerts,
    policy_needs_alerts, policy_needs_es, policy_needs_prom,
)

LLM_MODES = ("llm", "probed_llm", "menu_llm")
PROBE_MODES = ("probed_llm",)
MENU_MODES = (MENU_MODE,)


def resolve_route_policy(arg: str | None, mode: str) -> str:
    """命令行 --route-policy 的取值归一：不给（None）时 --mode llm 用现行主方法 model_select
    （2026-12-12 用户裁定：不再靠开关），其余模式不补栏；显式给的值（含空串 = 只有核心 9 列）原样返回。"""
    if arg is None:
        return DEFAULT_ROUTE_POLICY if mode == "llm" else ""
    return arg


def run_stage3_case(
    stage2_doc: dict,
    *,
    mode: str,
    llm_fn=None,
    probe_ctx: ProbeContext | None = None,
    model: str = "",
    k: int = 5,
    variant: str = DEFAULT_PROMPT_VARIANT,
    table_order: str = DEFAULT_TABLE_ORDER,
    adapter=None,
    call_cells: dict[str, str] | None = None,
    rule_cells: dict[str, str] | None = None,
    branch_cells: dict | None = None,
    route_info: dict | None = None,
) -> dict:
    """单案第三层重排 + 契约校验。GT 盲。表 = 第二层「只摆事实」表（唯一实现，无显示规则开关）；
    mode=probed_llm 另需 probe_ctx（日志 / 调用边探针取数）与适配器；
    mode=menu_llm 另需适配器（菜单从目录渲染；空 = 默认适配器）；
    call_cells / rule_cells / branch_cells / route_info 均只支持 mode=llm，且不同传参口径互斥。"""
    if variant == CHECK_VARIANT and mode != "llm":
        raise ValueError(f"变体 {CHECK_VARIANT} 只支持 mode=llm（补查 / 菜单模式的回复格式没带小格表）")
    if call_cells is not None and mode != "llm":
        raise ValueError("call_cells（--call-errors 调用边错误分组栏）只支持 mode=llm")
    if (rule_cells is not None or branch_cells is not None or route_info is not None) and mode != "llm":
        raise ValueError("rule_cells / branch_cells / route_info（--route-policy 结构分流）只支持 mode=llm")
    if sum(x is not None for x in (call_cells, rule_cells, branch_cells)) > 1:
        raise ValueError("call_cells / rule_cells / branch_cells 不能同时传入")
    if mode == "llm":
        if llm_fn is None:
            raise ValueError("mode=llm 必须提供 llm_fn")
        res = rerank_llm(stage2_doc, llm_fn, k=k, variant=variant, table_order=table_order,
                         call_cells=call_cells, rule_cells=rule_cells, branch_cells=branch_cells)
        doc = {
            "schema": SCHEMA, "session_id": stage2_doc["session_id"],
            "mode": "llm", "model": model, "k": k,
            "variant": variant, "table_order": table_order, "table_view": TABLE_VIEW,
            "pool_services": list(stage2_doc["pool_services"]),
            "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
            "ranking": res["ranking"], "status": res["status"],
            "usage": res["usage"], "prompt_chars": res["prompt_chars"],
            "table_chars": res["table_chars"],
        }
        if variant == CHECK_VARIANT:                    # 小格表：OK 态带全池格表，失败态为空（代码不补格）
            doc["checks"] = list(res.get("checks") or [])
        if call_cells is not None:                      # 调用边错误分组栏：当时取到的栏内容随产物入档（可复现）
            doc["call_errors"] = True
            doc["call_cells"] = dict(call_cells)
        if rule_cells is not None:                      # 告警规则名栏：当时转述的栏内容随产物入档（可复现）
            doc["alert_rules"] = True
            doc["rule_cells"] = dict(rule_cells)
        if branch_cells is not None:                    # 多模态分支扩展栏：当时取到的各栏随产物入档（可复现）
            doc["branch_cells"] = {
                key: (dict(val) if isinstance(val, dict) else val) for key, val in branch_cells.items()
            }
        if route_info is not None:                      # 结构分流元信息（零阈值、零打分、可复核）
            doc["route"] = route_info["route"]
            doc["route_policy"] = route_info["policy"]
            doc["enrichment"] = route_info["enrichment"]
            doc["state_event_services"] = list(route_info["state_event_services"])
        for opt in ("reason", "error", "raw_head", "wanted", "llm_calls"):   # llm_calls：两段式主方法带 2，单次调用路径不带
            if opt in res:
                doc[opt] = res[opt]
    elif mode == "probed_llm":
        if llm_fn is None or probe_ctx is None:
            raise ValueError("mode=probed_llm 必须提供 llm_fn 与 probe_ctx")
        res = rerank_probed_llm(
            stage2_doc, llm_fn, probe_ctx, k=k, variant=variant, table_order=table_order,
        )
        doc = {
            "schema": SCHEMA, "session_id": stage2_doc["session_id"],
            "mode": "probed_llm", "model": model, "k": k,
            "variant": variant, "table_order": table_order, "table_view": TABLE_VIEW,
            "probe_view": res["probe_view"],
            "pool_services": list(stage2_doc["pool_services"]),
            "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
            "ranking": res["ranking"], "status": res["status"],
            "usage": res["usage"], "prompt_chars": res.get("prompt_chars", 0),
            "table_chars": res.get("table_chars", 0),
            "probed": res["probed"], "probe_calls": res["probe_calls"],
            "llm_calls": res["llm_calls"],
        }
        for opt in ("reason", "error", "raw_head", "probe_chars"):
            if opt in res:
                doc[opt] = res[opt]
    elif mode == MENU_MODE:
        if llm_fn is None:
            raise ValueError("mode=menu_llm 必须提供 llm_fn")
        res = rerank_menu_llm(stage2_doc, llm_fn, k=k, variant=variant, table_order=table_order, adapter=adapter)
        doc = {
            "schema": SCHEMA, "session_id": stage2_doc["session_id"],
            "mode": MENU_MODE, "model": model, "k": k,
            "variant": variant, "table_order": table_order, "table_view": TABLE_VIEW,
            "pool_services": list(stage2_doc["pool_services"]),
            "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
            "requests": res["requests"], "ranking": res["ranking"], "status": res["status"],
            "usage": res["usage"], "prompt_chars": res["prompt_chars"],
            "table_chars": res["table_chars"], "menu_chars": res["menu_chars"],
            "supplement_chars": res["supplement_chars"], "request_trace": res["request_trace"],
            "rejected_requests": res["rejected_requests"], "llm_calls": res["llm_calls"],
        }
        for opt in ("open", "reason", "error", "raw_head"):
            if opt in res:
                doc[opt] = res[opt]
    else:
        raise ValueError(f"未知 mode：{mode!r}（可选 {sorted(VALID_MODES)}）")
    validate_ranking(doc, stage2_doc["pool_services"])
    return doc


def _record(doc: dict) -> dict:
    rec = {
        "session_id": doc["session_id"], "mode": doc["mode"], "model": doc["model"],
        "status": doc["status"], "k": doc["k"], "pool_size": len(doc["pool_services"]),
        "pool_services": doc["pool_services"], "usage": doc.get("usage") or {},
        "prompt_chars": doc.get("prompt_chars", 0), "error": doc.get("error"),
        "ranking": doc["ranking"],
    }
    if doc["mode"] in PROBE_MODES:
        rec["probed"] = doc.get("probed", False)
        rec["llm_calls"] = doc.get("llm_calls", 0)
        rec["n_probes"] = len(doc.get("probe_calls") or ())
    elif doc["mode"] in MENU_MODES:
        rec["requests"] = doc.get("requests") or []
        rec["n_requests"] = len(doc.get("requests") or ())
        rec["supplement_chars"] = doc.get("supplement_chars", 0)
        rec["llm_calls"] = doc.get("llm_calls", 0)
    elif doc["mode"] == "llm":
        rec["llm_calls"] = doc.get("llm_calls", 1)                       # 两段式主方法如实记 2（点名段 + 判读段）
        if "checks" in doc:                             # 小格表变体：逐案带格表（评价侧核对读数是否如实）
            rec["checks"] = doc["checks"]
        if "call_cells" in doc:                         # 调用边错误分组栏变体：记开了开关、几行有内容
            rec["call_errors"] = bool(doc["call_cells"])
            rec["call_rows_filled"] = sum(1 for c in doc["call_cells"].values() if c != "none")
        if "rule_cells" in doc:                         # 告警规则名栏变体：记开了开关、几行有内容
            rec["alert_rules"] = bool(doc["rule_cells"])
            rec["rule_rows_filled"] = sum(1 for c in doc["rule_cells"].values() if c != "none")
        if "branch_cells" in doc:                       # 多模态分支扩展栏：各模态分别记有内容行数
            bc = doc["branch_cells"]
            for key, out_k in (("rule_cells", "rule_rows_filled"), ("sweep_cells", "sweep_rows_filled"),
                               ("log_cells", "log_rows_filled"), ("call_cells", "call_rows_filled")):
                if isinstance(bc.get(key), dict):
                    rec[out_k] = sum(1 for c in bc[key].values() if c not in ("none", "unavailable"))
        if "route" in doc:                              # 结构分流元信息（零阈值、零打分、可复核）
            rec["route"] = doc["route"]
            rec["route_policy"] = doc.get("route_policy", "")
            rec["enrichment"] = doc.get("enrichment", "")
            rec["n_state_event_rows"] = len(doc.get("state_event_services") or ())
    return rec


def _parse_session_filter(spec: str) -> set[str] | None:
    if not spec:
        return None
    p = Path(spec)
    if p.exists() and p.is_file():
        return {l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
    return {x.strip() for x in spec.split(",") if x.strip()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage2-dir", required=True, help="第二层蒸馏目录（相对仓库根）")
    ap.add_argument("--out", required=True, help="输出目录（须在 delta_rca/outputs/ 下）")
    ap.add_argument(
        "--mode", required=True, choices=sorted(VALID_MODES),
        help="llm=全量一次过堂终榜（主方法，1 次调用 / 案）；"
             "probed_llm=全量 LLM 自主决定直判或单轮补查（日志 / 调用边探针，只读）；"
             "menu_llm=全量 LLM 先看菜单点名补查运行时状态再出终榜（各模式都会调用 LLM，跑批须授权）",
    )
    ap.add_argument("--model", default="MiniMax-M3")
    ap.add_argument("--effort", default="", help="传给 call_llm；空=端点默认")
    ap.add_argument("--variant", default=DEFAULT_PROMPT_VARIANT, choices=PROMPT_VARIANTS)
    ap.add_argument("--table-order", default=DEFAULT_TABLE_ORDER, choices=TABLE_ORDERS)
    ap.add_argument("--adapter", default="", help="外部系统适配器 YAML（补查 / 点名补查 / 结构分流用；空=默认）")
    ap.add_argument("--prom-endpoint", default="")
    ap.add_argument("--sessions-dir", default="data/sessions", help="告警包根目录（告警规则名栏用，只读）")
    ap.add_argument("--sessions", default="", help="仅跑指定案号（逗号分隔或每行一案号的文件路径）")
    ap.add_argument("--k", type=int, default=DEFAULT_GUARDRAILS.top_k)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--call-errors", action="store_true",
                    help="实验变体（批 delta-content-table）：每行末尾追加「调用边错误分组」栏（实时向 ES 取调用边明细，只读）；"
                         "只支持 --mode llm，原 9 列与判读原则、回复格式不变")
    ap.add_argument("--route-policy", default=None, choices=("", *ROUTE_POLICIES),
                    help=f"不给 = 现行主方法（{DEFAULT_ROUTE_POLICY}）：每案先让模型看裸核表、在四个附加栏家族里点名要哪些，"
                         "再按点名装栏判读（2 次调用 / 案）；其余取值为按有无状态事件分流的代码定向策略（历史实验线）；"
                         "显式给空串 = 只有核心 9 列（1 次调用 / 案，只供复现早期归档运行）。"
                         "只支持 --mode llm，与 --call-errors 互斥")
    ap.add_argument("--sweep-dedup", default=DEFAULT_SWEEP_DEDUP, choices=SWEEP_DEDUP_MODES,
                    help="盲扫去重口径：catalog=目录常驻信号全局排除（默认，已归档实测所用）；"
                         "row=再放回本行第 6 列被截断的信号（未经 LLM 实测）")
    a = ap.parse_args(argv)
    a.route_policy = resolve_route_policy(a.route_policy, a.mode)
    if a.call_errors and a.mode != "llm":
        raise ValueError("--call-errors 只支持 --mode llm（补查 / 菜单模式自己另有取数路径）")
    if a.route_policy and a.mode != "llm":
        raise ValueError("--route-policy 只支持 --mode llm")
    if a.route_policy and a.call_errors:
        raise ValueError("--route-policy 与 --call-errors 互斥（均匀加调用边请用 --route-policy all_call_errors）")

    s2_dir = ROOT / a.stage2_dir
    if not s2_dir.exists():
        raise FileNotFoundError(f"第二层目录不存在：{s2_dir}")
    out_dir = _guard_out(ROOT / a.out)
    if out_dir.resolve() == s2_dir.resolve():
        raise ValueError(f"输出目录不能与输入目录相同（会覆盖输入产物）：{out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    in_files = sorted(s2_dir.glob("session-*.json"))
    sess_filter = _parse_session_filter(a.sessions)
    if sess_filter is not None:
        in_files = [p for p in in_files if p.stem in sess_filter]
    if a.limit:
        in_files = in_files[:a.limit]
    if not in_files:
        raise ValueError(f"{s2_dir} 下无匹配的 session-*.json")

    sys.path.insert(0, str(ROOT / "baselines/zeroshot"))
    import run_zeroshot                                          # 只读复用传输层
    key = run_zeroshot._load_api_key()
    effort = a.effort or None
    llm_fn = lambda p: run_zeroshot.call_llm(p, key, a.model, effort)  # noqa: E731
    model_tag = a.model + ("/" + a.effort if a.effort else "")

    adp = members = roles = deps = prom = es = excl_raw = None
    sessions_dir = ROOT / a.sessions_dir
    need_alerts = bool(a.route_policy) and policy_needs_alerts(a.route_policy)
    need_es = (a.mode in PROBE_MODES) or a.call_errors or (bool(a.route_policy) and policy_needs_es(a.route_policy))
    need_prom = (a.mode in PROBE_MODES) or a.call_errors or (bool(a.route_policy) and policy_needs_prom(a.route_policy))
    if a.mode in MENU_MODES or need_alerts or need_es or need_prom:
        adp = load_adapter(a.adapter or None)
    if need_alerts or need_es or need_prom:
        members, roles, _, deps = adp.load_inventory()
    if need_prom:
        prom = PromClient(a.prom_endpoint or adp.prom_endpoint)
        excl_raw = covered_in_table_raw_metrics(adp) if a.sweep_dedup == "catalog" else None
    if need_es:
        es = build_es_client()

    todo = [p for p in in_files if not (a.resume and (out_dir / p.name).exists())]
    t0 = time.time()

    def _probe_ctx(s2_doc: dict) -> ProbeContext:
        return ProbeContext(
            session_id=s2_doc["session_id"],
            window=s2_doc["window"], baseline_window=s2_doc["baseline_window"],
            pool_services=s2_doc["pool_services"], members=members, roles=roles,
            dependencies=deps, prom=prom, es=es, stage2_doc=s2_doc, adapter=adp,
        )

    def work(p: Path) -> dict:
        s2_doc = json.loads(p.read_text(encoding="utf-8"))
        pctx = _probe_ctx(s2_doc) if a.mode in PROBE_MODES else None
        call_cells = branch_cells = route_info = None
        if a.call_errors:
            call_cells = call_cells_for(_probe_ctx(s2_doc), s2_doc)               # 实时取调用边明细
        elif a.route_policy:
            info = classify_structure(s2_doc)
            enrich = enrichment_for(info["route"], a.route_policy)
            route_info = {**info, "policy": a.route_policy, "enrichment": enrich}
            bctx = _probe_ctx(s2_doc) if enrich not in ("none", ENRICH_ALERT_RULES) else None
            branch_cells = collect_branch_cells(
                enrich, s2_doc, sessions_dir=sessions_dir, adapter=adp,
                members=members, probe_ctx=bctx, excl_raw=excl_raw, sweep_dedup=a.sweep_dedup,
            )
        doc = run_stage3_case(
            s2_doc, mode=a.mode, llm_fn=llm_fn, probe_ctx=pctx, model=model_tag,
            k=a.k, variant=a.variant, table_order=a.table_order, adapter=adp,
            call_cells=call_cells, branch_cells=branch_cells, route_info=route_info,
        )
        (out_dir / p.name).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        return doc

    docs = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            futs = [ex.submit(work, p) for p in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                doc = fut.result()
                docs.append(doc)
                top = (doc.get("ranking") or [])[:3]
                extra = (
                    f" probed={int(doc['probed'])}({len(doc.get('probe_calls') or ())})"
                    if a.mode in PROBE_MODES else ""
                )
                if a.mode in MENU_MODES:
                    extra = f" requests={[r['service'] for r in doc.get('requests') or ()]}"
                if a.route_policy:
                    extra = f" route={doc.get('route')}/{doc.get('enrichment')}"
                print(f"[stage3] {i}/{len(todo)} {doc['session_id']} st={doc['status']} "
                      f"top3={top} in={(doc.get('usage') or {}).get('in', 0)}{extra}", flush=True)
    finally:
        if es is not None:
            es.close()

    if a.resume:
        allowed = {p.name for p in in_files}
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("session-*.json")) if p.name in allowed]
    else:
        docs.sort(key=lambda d: d["session_id"])

    recs = [_record(d) for d in docs]
    (out_dir / "run_records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8"
    )
    (out_dir / "config.json").write_text(json.dumps({
        "stage2_dir": a.stage2_dir, "mode": a.mode, "model": model_tag,
        "variant": a.variant, "table_order": a.table_order, "table_view": TABLE_VIEW,
        "probe_view": PROBE_VIEW, "call_errors": a.call_errors,
        "route_policy": a.route_policy, "sweep_dedup": a.sweep_dedup,
        "k": a.k, "n": len(recs),
        "elapsed_s": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    st_cnt = {}
    for r in recs:
        st_cnt[r["status"]] = st_cnt.get(r["status"], 0) + 1
    used = [r["usage"] for r in recs if r.get("usage")]
    in_sum = sum(u.get("in", 0) for u in used)
    out_sum = sum(u.get("out", 0) for u in used)
    pchars_sum = sum(int(r.get("prompt_chars") or 0) for r in recs)
    calls_sum = sum(int(r.get("llm_calls") or 0) for r in recs)
    p_info = ""
    if a.mode in MENU_MODES:
        n_req = sum(1 for r in recs if r.get("n_requests"))
        p_info = (f"；点名补查 {n_req}/{len(recs)} 案，共 {sum(int(r.get('n_requests') or 0) for r in recs)} 条"
                  f"（总 LLM 调用 {calls_sum} 次；终榜全部由 LLM 给出）")
    if a.mode in PROBE_MODES:
        np_ = sum(1 for r in recs if r.get("probed"))
        nd_ = len(recs) - np_
        p_info = (f"；模型直判 {nd_}/{len(recs)}，自主补查 {np_}/{len(recs)}"
                  f"（总 LLM 调用 {calls_sum} 次；终榜全部由 LLM 给出）")
    if a.call_errors:
        n_rows = sum(len(r.get("pool_services") or []) for r in recs)
        n_fill = sum(int(r.get("call_rows_filled") or 0) for r in recs)
        p_info += f"；调用边错误分组栏有内容的行 {n_fill}/{n_rows}"
    if a.route_policy:
        rt_cnt = Counter(r.get("route") for r in recs)
        en_cnt = Counter(r.get("enrichment") for r in recs)
        p_info += f"；结构分流({a.route_policy}) 路由 {dict(rt_cnt)} / 扩展 {dict(en_cnt)}；盲扫去重口径 {a.sweep_dedup}"
    print(f"\n[stage3] 完成：{len(recs)} 案，用时 {time.time()-t0:.1f}s；状态 {st_cnt}{p_info}；"
          f"总 token in={in_sum} out={out_sum}（prompt_chars={pchars_sum}）；产物在 {out_dir}")


if __name__ == "__main__":
    main()
