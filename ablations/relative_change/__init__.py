"""批 relative-change，见同目录 README。只替换普通连续时序的变化量分母。"""
import statistics
from collections import Counter

from delta_rca.stage2_distill.delta import CHANGED, _finite, _r, _sig, series_delta
from delta_rca.stage2_distill.fetch import check_cache_fingerprint


def _relative(original, base, fault):
    # 状态事件、平线、样本不足等沿用正式定义。计算时不能用已舍入的档案均值。
    if original["status"] != CHANGED or original["from_zero"]:
        return original
    bm = statistics.mean(base)
    if abs(bm) <= 1e-12:  # 与 series_delta 的可除尺度下限一致
        return dict(original, change=None, magnitude=None, from_zero=True)
    fm = statistics.mean(fault)
    change = (fm - bm) / abs(bm)
    stored = _sig(change) if _r(bm) == _r(fm) == 0 else _r(change, 4)
    return dict(original, change=stored, magnitude=abs(stored))


def relative_change(base_vals, fault_vals, **rule):
    """与 series_delta 同形，返回带符号的相对变化和绝对幅度。"""
    base, fault = _finite(base_vals), _finite(fault_vals)
    return _relative(series_delta(base, fault, **rule), base, fault)


def audit_snapshot(snapshot, adapter):
    """统计原始序列变化数，含按需指标和边指标，先于多实例择优。"""
    check_cache_fingerprint(snapshot, adapter)
    specs = adapter.spec_by_name
    totals = Counter(snapshots=1, series=0, changed_series=0, newly_unscaled=0,
                     telemetry_errors=len(snapshot["errors"]))

    def compare(signal, item):
        rule = specs[signal].rule
        if not isinstance(item["base"], list) or not isinstance(item["fault"], list):
            raise ValueError("双窗序列必须为列表")
        base, fault = _finite(item["base"]), _finite(item["fault"])
        original = series_delta(base, fault, **rule)
        result = _relative(original, base, fault)
        totals["series"] += 1
        totals["changed_series"] += result != original
        totals["newly_unscaled"] += result["from_zero"] and not original["from_zero"]

    for signals in snapshot["metrics"].values():
        for signal, items in signals.items():
            for item in items:
                compare(signal, item)
    for items in snapshot["edge_metrics"].values():
        for item in items:
            compare(item["signal"], item)
    return totals
