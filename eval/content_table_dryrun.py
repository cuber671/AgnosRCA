"""带内容栏的事实表：零 LLM 体量与省略核对（delta_rca/eval；只读 ES / Prometheus；不读 GT）。

问的问题：把日志模板与调用边错误分组两栏追加进事实表之后——
  1. 表涨多大（字符 / 估算 token，按几种预算各算一遍）；
  2. 两栏内部被预算省略掉多少（日志：变化的模板里列了几条；调用边：错误上升的边里列了几条）；
  3. 原有 9 列有没有被挤占（逐行核对原表行是不是新表行的前缀）。
每个候选行都取数（不挑行、不看真因）。只打印汇总数字，不打印案号、服务名与模板原文；逐案表文本落盘供后续跑批。

用法：.venv/bin/python delta_rca/eval/content_table_dryrun.py \
    --stage2 delta_rca/outputs/stage2_m3_gen_fulltel --out delta_rca/outputs/content_table_dryrun
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                              # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, build_es_client                  # noqa: E402
from delta_rca.stage2_distill.table import render_table                                  # noqa: E402
from delta_rca.stage3_rerank import content_table as C                                   # noqa: E402
from delta_rca.stage3_rerank.digest import _edge_stats, _logs_digest, render_logs        # noqa: E402
from delta_rca.stage3_rerank.probes import ProbeContext                                  # noqa: E402

DEFAULT_BUDGETS = "200:320:160,300:480:240,450:720:360"        # 日志栏 : 调用边栏 : 每条边 的字符预算


def _budgets(spec: str) -> list[tuple[int, int, int]]:
    out = []
    for part in spec.split(","):
        log, call, edge = (int(x) for x in part.split(":"))
        if not (0 < edge <= call and 0 < log):
            raise ValueError(f"预算非法（须 0 < 每条边 ≤ 调用边栏，且日志栏 > 0）：{part!r}")
        out.append((log, call, edge))
    return sorted(set(out))


def _shown(summary: str, marker: str) -> int:
    return sum(1 for line in summary.splitlines() if line.strip().startswith(marker))


def build_case(doc: dict, ctx: ProbeContext, budgets: list[tuple[int, int, int]]) -> dict:
    """单案：逐候选取日志小抄的原料与调用边明细，按每种预算渲染两栏并合成整表。"""
    pool = set(doc["pool_services"])
    raw = {}
    for cand in doc["candidates"]:
        svc = cand["service"]
        lg = _logs_digest(ctx, svc, cap=max(b[0] for b in budgets), with_rows=True)
        pairs = C.error_edges(cand, pool)
        raw[svc] = (lg, pairs, {pair: _edge_stats(ctx, pair[0], pair[1]) for pair in pairs})
    base_lines = render_table(doc)["text"].splitlines()
    out = {"base_chars": len("\n".join(base_lines)), "base_est_tokens": max(1, round(len("\n".join(base_lines)) / 4)),
           "budgets": {}}
    for log_cap, call_cap, edge_cap in budgets:
        cells, st = {}, {"log_changed": 0, "log_shown": 0, "log_new": 0, "log_new_shown": 0,
                         "edges_listed": 0, "edges_shown": 0}
        for cand in doc["candidates"]:
            svc = cand["service"]
            lg, pairs, stats = raw[svc]
            if lg["mode"] == "unavailable":
                log_cell = "unavailable"
            else:
                summary = render_logs(svc, t0_epoch=ctx.t0_epoch, proxy=lg["callers"], cap=log_cap, **lg["rows"])
                log_cell = C.render_log_cell({"mode": lg["mode"], "summary": summary})
                # 新出现的模板（基线 0 条、故障窗 > 0 条）单独计数：它们比「条数略有涨跌」的模板更可能写明机制
                st["log_changed"] += len(lg["items"])
                st["log_new"] += sum(1 for it in lg["items"] if it["base"] == 0 and it["fault"] > 0)
                st["log_shown"] += _shown(summary, "- ")
                st["log_new_shown"] += _shown(summary, "- ERR from 0 ") + _shown(summary, "- WARN from 0 ")
            call_cell = C.render_call_cell(pairs, stats, ctx.t0_epoch, ctx.schema.duration_divisor_to_ms,
                                           cap=call_cap, edge_cap=edge_cap)
            st["edges_listed"] += sum(1 for p in pairs if stats.get(p) is not None)
            st["edges_shown"] += call_cell.count("[edge:")
            cells[svc] = (log_cell, call_cell)
        table = C.render_content_table(doc, cells)
        n = len(doc["candidates"])
        new_lines = table["text"].splitlines()
        untouched = all(new_lines[3 + i].startswith(base_lines[3 + i] + " | ") for i in range(n))
        st.update({"chars": table["chars"], "est_tokens": table["est_tokens"], "base_columns_untouched": untouched,
                   "rows_with_logs": table["rows_with_logs"], "rows_with_calls": table["rows_with_calls"], "rows": n,
                   "text": table["text"]})
        out["budgets"][f"{log_cap}:{call_cap}:{edge_cap}"] = st
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage2", default="delta_rca/outputs/stage2_m3_gen_fulltel")
    ap.add_argument("--out", default="delta_rca/outputs/content_table_dryrun")
    ap.add_argument("--budgets", default=DEFAULT_BUDGETS, help="逗号分隔的「日志栏:调用边栏:每条边」字符预算")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    budgets = _budgets(a.budgets)
    out_dir = ROOT / a.out
    if out_dir.resolve().parts[-3:] != ("delta_rca", "outputs", out_dir.name):
        raise ValueError(f"输出目录须在 delta_rca/outputs/ 下：{out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    adp = load_adapter()
    members, roles, _, deps = adp.load_inventory()
    prom, es = PromClient(adp.prom_endpoint), build_es_client()
    files = sorted((ROOT / a.stage2).glob("session-*.json"))[:a.limit or None]
    todo = [p for p in files if not (out_dir / p.name).exists()]          # 已有即跳过（可续跑）
    t0 = time.time()

    def work(p: Path) -> Path:
        doc = json.loads(p.read_text(encoding="utf-8"))
        ctx = ProbeContext(
            session_id=p.stem, window=doc["window"], baseline_window=doc["baseline_window"],
            pool_services=doc["pool_services"], members=members, roles=roles, dependencies=deps,
            prom=prom, es=es, stage2_doc=doc, adapter=adp,
        )
        (out_dir / p.name).write_text(json.dumps(build_case(doc, ctx, budgets), ensure_ascii=False), encoding="utf-8")
        return p
    try:
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            for i, _ in enumerate(as_completed([ex.submit(work, p) for p in todo]), 1):
                if i % 10 == 0 or i == len(todo):
                    print(f"[dryrun] {i}/{len(todo)}", flush=True)
    finally:
        es.close()

    cases = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("session-*.json"))]
    if not cases:
        raise ValueError("没有生成任何案")
    n_cases = len(cases)
    base_tok = [c["base_est_tokens"] for c in cases]
    print(f"\n===== 带内容栏的事实表：{n_cases} 案，用时 {time.time() - t0:.0f}s =====")
    print(f"原表：估算 token 均值 {sum(base_tok) / n_cases:.0f}，最大 {max(base_tok)}")
    for key in sorted(cases[0]["budgets"], key=lambda k: tuple(int(x) for x in k.split(":"))):
        rows = [c["budgets"][key] for c in cases]
        n_rows = sum(r["rows"] for r in rows)
        tok = [r["est_tokens"] for r in rows]
        lc, ls = sum(r["log_changed"] for r in rows), sum(r["log_shown"] for r in rows)
        ln, lns = sum(r["log_new"] for r in rows), sum(r["log_new_shown"] for r in rows)
        el, esh = sum(r["edges_listed"] for r in rows), sum(r["edges_shown"] for r in rows)
        pct = lambda x, y: f"{100 * x / y:.1f}%" if y else "-"                       # noqa: E731
        print(f"预算 {key:>14}（日志栏:调用边栏:每条边）：token 均值 {sum(tok) / n_cases:.0f}"
              f"（+{pct(sum(tok) - sum(base_tok), sum(base_tok))}），最大 {max(tok)}；"
              f"有日志内容的行 {pct(sum(r['rows_with_logs'] for r in rows), n_rows)}，"
              f"有调用边内容的行 {pct(sum(r['rows_with_calls'] for r in rows), n_rows)}；"
              f"变化的日志模板列出 {ls}/{lc}（{pct(ls, lc)}；每行 {ls / n_rows:.1f} 条），"
              f"其中新出现的模板列出 {lns}/{ln}（{pct(lns, ln)}），"
              f"错误上升的调用边列出 {esh}/{el}（{pct(esh, el)}）；"
              f"原 9 列逐行未被挤占的案 {sum(r['base_columns_untouched'] for r in rows)}/{n_cases}")


if __name__ == "__main__":
    main()
