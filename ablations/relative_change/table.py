"""批 relative-table。冻结正式表装填结果，仅替换第六列普通时序的尺度读数。"""
import re

from delta_rca.stage2_distill import table as T
from delta_rca.stage2_distill.delta import CHANGED, series_delta
from delta_rca.stage2_distill.distill import _metric_facts, _scan_metric_series
from delta_rca.stage2_distill.fetch import check_cache_fingerprint
from . import relative_change


def _measurement(items, rule, min_points, fact):
    # 在原始精度上复算。若两个实例归档值相同、相对变化却不同，按正式择优的首个同分实例取值。
    selected = _scan_metric_series(items, rule, min_points)
    if any(fact.get(k) != v for k, v in _metric_facts(selected).items()):
        raise ValueError("遥测缓存与冻结指标不一致")
    for item in items:
        pair = item["base"], item["fault"]
        if series_delta(*pair, min_points=min_points, **rule) == selected:
            return relative_change(*pair, min_points=min_points, **rule)
    raise ValueError("无法还原正式实例")


def render_relative_table(doc, cache, adapter, table):
    """接受已按正式行序、预算和归档点名装好的表。保留 z、附加栏和调用边。"""
    check_cache_fingerprint(cache, adapter)
    if any(cache[key] != doc[key] for key in ("window", "baseline_window")):
        raise ValueError("遥测缓存与冻结表的窗口不一致")
    lines = table["text"].splitlines()
    old = "Nx scale on each fact gives change / max(own baseline level, own baseline dispersion)"
    new = ("Nx scale for column 6 time series gives absolute mean change / absolute baseline mean "
           "(scale unavailable for a zero or numerically negligible mean); otherwise Nx scale gives "
           "change / max(own baseline level, own baseline dispersion)")
    if not lines[2].startswith(T.TABLE_LEGEND) or old not in T.TABLE_LEGEND:
        raise ValueError("事实表图例已变，请重新核对尺度定义")
    lines[2] = lines[2].replace(old, new, 1)
    specs = adapter.spec_by_name
    candidates = {c["service"]: c for c in doc["candidates"]}
    visible = changed = unavailable = 0
    for i in range(3, 3 + doc["k"]):
        cols = lines[i].split(" | ", 6)
        svc, cell = cols[0], cols[5]
        cand = candidates.pop(svc)
        if cell != T._own_cell(cand):
            raise ValueError("冻结表第六列与正式装填结果不一致")
        edits = []
        for fact in cand["own_deltas"]:
            if fact["modality"] != "metric" or fact["status"] != CHANGED or fact.get("from_zero"):
                continue
            original = T._fmt_fact(fact)
            match = re.search(r"(?:^|; )(" + re.escape(original) + r")(?=; |$)", cell)
            if not match:
                continue  # 已被正式预算截断
            visible += 1
            sig = fact["signal"]
            result = _measurement(cache["metrics"][svc][sig], specs[sig].rule,
                                  doc["config"]["guardrails"]["min_points"], fact)
            token = T._fnum(abs(fact["change"])) + "x scale"
            if original.count(token) != 1:
                raise ValueError("指标尺度格式不一致")
            if result["change"] is None:
                value = "scale unavailable"
                unavailable += 1
            else:
                value = T._fnum(abs(result["change"])) + "x scale"
            if value != token:
                edits.append((*match.span(1), original.replace(token, value)))
        for start, end, replacement in sorted(edits, reverse=True):
            cell = cell[:start] + replacement + cell[end:]
        changed += len(edits)
        cols[5] = cell
        lines[i] = " | ".join(cols)
    if candidates:
        raise ValueError("冻结候选行缺失")
    text = "\n".join(lines)
    return {**table, "text": text, "chars": len(text), "est_tokens": max(1, round(len(text) / 4)),
            "visible": visible, "changed": changed, "unavailable": unavailable}
