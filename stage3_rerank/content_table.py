"""带「内容栏」的事实表（delta_rca 第三层现行主方法：调用边错误分组栏，无状态事件分支第 12 列；--call-errors 为同内容的均匀对照；记录见 README「调用边错误分组栏进事实表」一节）。

在「只摆事实」表的 9 列之后，给每个候选行追加内容栏，只追加、各栏各用各的字符预算，不挤占原有 9 列：
  - 调用边错误分组（run_stage3 --call-errors；LLM 实验所用的那一栏）：错误数上升的池内调用边（入向 + 出向）
    及其按状态码 / 异常类 / span 名的错误分组（小抄 = digest.render_edge），跑批时逐候选实时取；
  - 日志模板（只有零 LLM 预检在用，见 eval/content_table_dryrun.py）：警告及以上、两窗计数有变化的模板
    （小抄 = digest.render_logs）——实测性价比差（每行约 17 条变化的模板，预算内只列得下 0~1 条），不进 LLM 实验。
这里只把多行小抄压成一行，怎么排、怎么省略仍由小抄决定。只摆事实：不下判决、不带判决词；
取不到如实写 unavailable / none。不给内容栏时主方法的表与提示词逐字节不变。
"""
from __future__ import annotations

from delta_rca.stage3_rerank.digest import _edge_stats, render_edge

LOG_CAP = 300                 # 日志栏每行字符预算（工程护栏）
CALL_CAP = 480                # 调用边栏每行字符预算（工程护栏）
EDGE_CAP = 240                # 调用边栏里每条边的字符预算（工程护栏；要装得下表头 + 耗时 + 至少一组错误分组）
MAX_ERROR_EDGES = 3           # 每行最多列几条调用边（工程护栏）
LOG_HEAD = "log templates that changed (warning and above)"
CALL_HEAD = "call errors by kind"
_CALL_LEGEND = (
    f" Column 10 ({CALL_HEAD}) lists, per candidate, this candidate's changed calls on which errors increased (in or "
    "out), with the errors grouped by status code, exception type or span name. It is read from the trace store; "
    "omissions are counted in the cell."
)
_LEGEND_ADDENDUM = (
    f" Column 10 ({LOG_HEAD}) lists, per candidate, the log templates (warning and above) whose count changed between "
    "the two windows, most severe first, with both counts and the first time each appeared; "
    f"column 11 ({CALL_HEAD}) lists this candidate's changed calls on which errors increased (in or out), with the "
    "errors grouped by status code, exception type or span name. Both columns are facts read from the log and trace "
    "stores; omissions are counted in the cell."
)


def flatten(text: str) -> str:
    """多行小抄压成一行：去掉行首缩进与项目符，各行用分号连接；小抄内部的竖线分隔换成分号，
    让「 | 」只作表的列分隔符（内容栏里的模板原文与调用边小抄自带竖线）。"""
    return "; ".join(part for part in (line.strip().lstrip("- ").strip().replace(" | ", "; ") for line in text.splitlines())
                     if part)


def error_edges(cand: dict, pool: set[str], max_edges: int = MAX_ERROR_EDGES) -> list[tuple[str, str]]:
    """该候选错误数上升的池内调用边 (caller, callee)：入向 + 出向合并、去重，错误数涨得多的在前，至多 max_edges 条。"""
    svc, found, seen = cand["service"], [], set()
    for e in [*(cand.get("edges_in_new") or []), *(cand.get("edges_out_new") or [])]:
        pair = (e["caller"], e["callee"])
        if (e["kind"] != "error" or pair in seen or pair[0] not in pool or pair[1] not in pool
                or (svc not in pair) or float(e.get("fault") or 0) <= float(e.get("base") or 0)):
            continue
        seen.add(pair)
        found.append((float(e.get("fault") or 0) - float(e.get("base") or 0), pair))
    found.sort(key=lambda x: (-x[0], x[1]))
    return [pair for _, pair in found[:max_edges]]


def render_log_cell(logs: dict) -> str:
    """日志栏：小抄压成一行；没有日志源如实写 unavailable。"""
    if logs.get("mode") == "unavailable":
        return "unavailable"
    return flatten(logs["summary"])


def render_call_cell(pairs: list[tuple[str, str]], stats: dict, t0_epoch: float, duration_divisor_to_ms: float,
                     *, cap: int = CALL_CAP, edge_cap: int = EDGE_CAP) -> str:
    """调用边栏：每条边的小抄压成一行，按给定顺序在预算内尽量列；装不下从尾部整条省略并写明条数；一条都没有为 none。"""
    items = [(pair, flatten(render_edge(pair[0], pair[1], st, t0_epoch, duration_divisor_to_ms=duration_divisor_to_ms,
                                        cap=edge_cap))) for pair in pairs if (st := stats.get(pair)) is not None]
    text = ""
    for shown in range(len(items), -1, -1):
        parts = [cell for _, cell in items[:shown]]
        if shown < len(items):
            parts.append(f"(+{len(items) - shown} more edges)")
        text = "; ".join(parts)
        if len(text) <= cap:
            break
    return text or "none"


def call_cells_for(ctx, stage2_doc: dict) -> dict[str, str]:
    """逐候选算调用边栏（跑批时实时向 ES 取调用边明细；只取错误上升的池内边，取不到明细的边不占位）。
    同一条边会同时出现在调用方与被调方两行，每条边只取一次明细。"""
    pool = set(stage2_doc["pool_services"])
    out: dict[str, str] = {}
    stats: dict[tuple[str, str], dict | None] = {}
    for cand in stage2_doc["candidates"]:
        pairs = error_edges(cand, pool)
        for pair in pairs:
            if pair not in stats:
                stats[pair] = _edge_stats(ctx, pair[0], pair[1])
        out[cand["service"]] = render_call_cell(pairs, stats, ctx.t0_epoch, ctx.schema.duration_divisor_to_ms)
    return out


def _append_columns(stage2_doc: dict, heads: list[str], legend_addendum: str, cells_by_svc: dict[str, list[str]]) -> dict:
    """原「只摆事实」表 + 若干内容栏：原 9 列逐字节不动（只追加），表头 / 图例各补说明；候选行数与顺序同原表。"""
    from delta_rca.stage2_distill.table import render_table      # 延迟导入：用到扩展栏时才载入

    base = render_table(stage2_doc)["text"].splitlines()
    n = len(stage2_doc["candidates"])
    head, legend, rows, tail = base[1], base[2], base[3:3 + n], base[3 + n:]
    assert head.endswith(")") and len(rows) == n
    lines = [base[0], head[:-1] + "".join(f" | {h}" for h in heads) + ")", legend + legend_addendum]
    n_cols = len(heads)
    filled = [0] * n_cols
    for row, svc in zip(rows, [c["service"] for c in stage2_doc["candidates"]]):
        cells = cells_by_svc.get(svc, ["none"] * n_cols)
        assert len(cells) == n_cols
        for i, cell in enumerate(cells):
            filled[i] += int(cell not in ("unavailable", "none"))
        lines.append(row + "".join(f" | {cell}" for cell in cells))
    lines.extend(tail)
    text = "\n".join(lines)
    return {"text": text, "chars": len(text), "est_tokens": max(1, round(len(text) / 4)),
            "base_chars": len("\n".join(base)), "rows": n, "filled": filled}


def render_content_table(stage2_doc: dict, cells: dict[str, tuple[str, str]]) -> dict:
    """原表 + 两栏（日志模板、调用边错误分组）。cells：服务名 →（日志栏, 调用边栏）。"""
    out = _append_columns(stage2_doc, [LOG_HEAD, CALL_HEAD], _LEGEND_ADDENDUM,
                          {svc: list(pair) for svc, pair in cells.items()})
    return {**out, "rows_with_logs": out["filled"][0], "rows_with_calls": out["filled"][1]}


def render_call_error_table(stage2_doc: dict, call_cells: dict[str, str]) -> dict:
    """原表 + 调用边错误分组一栏（run_stage3 --call-errors）。call_cells：服务名 → 栏内容。"""
    out = _append_columns(stage2_doc, [CALL_HEAD], _CALL_LEGEND, {svc: [cell] for svc, cell in call_cells.items()})
    return {**out, "rows_with_calls": out["filled"][0]}
