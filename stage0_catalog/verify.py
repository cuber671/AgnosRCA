"""表达式实测验证（第 0 步的第三段；零 LLM；只读 Prometheus）。

模型写出的每条表达式都要对一段系统在线的时间真实执行。取不到序列、或序列的归属解析不到任何清单成员，这一条就不进目录，
原因如实入档。归属解析与第二层取数是同一套规则（application / job 别名 / pod 名 → 成员 / fixed 成员 / 调用边两端）。

数学体检（check_sanity=True）只查不变量，不设任何业务阈值；不误伤健康期正常为 0 的重启或错误率，也不误伤可能非零的原始累积
重启计数器。它对应提示词里的三条规则：
  数学健康  验证窗内没有有限采样值；bool_up 从未为正；按窗口算的 restart_count 在每个采样点都为正（没有重启的窗里它应回到 0）；
            clamp_max(..., 0) 死公式；表达式整体是一层 clamp、且里面的量在每个采样点都严格够不到那个界（信号只会返回界值）。
  归属      自身信号（非调用边）对同一个归属只许返回一条序列。第二层对同一候选的多条序列只保留变化最大的一条（本意是多副本里
            取最差的那个）；多条若来自别的维度（如每个对端一条），就成了「所有对端里变化最大的那个」。
  时间尺度  一切带窗口的函数（rate / irate / increase / resets / changes …）的窗口有两条界：长了不行——基线窗与故障窗各只有几分钟，
            窗口长了会把变化抹平，还会把故障窗之前发生的事件报成窗内的；短了也不行——窗口里至少要装下所读指标的若干个样本。
            上限由对比窗口长度推出（不超过它的四分之一），下限由采集时量到的采样间隔推出。
另有两条不看任何案的检查：在线目标（scraped_members）——哪些清单成员有自己的抓取目标；状态事件覆盖（state_event_coverage）——
清单里每个成员是否至少被一条状态事件类信号解析到（没有自己抓取目标的成员不作要求）。
"""
from __future__ import annotations

import math
import re

from delta_rca.adapter import (DEFAULT_OWNER_LABELS, OWNER_JOB, edge_labels, resolve_owner)   # 归属解析的单源（与第二层取数同一处）

SANITY_RULES = "v8"                                                 # 现行体检口径的标识（写进合成清单）
STATE_EVENT_PROFILES = ("bool_up", "restart_count", "uptime_reset")  # 状态事件类信号的物理类型
STANDARD_WINDOWS = ("15s", "30s", "1m", "2m", "5m", "10m", "30m", "1h")   # 窗口上限只在这些常见时长里取
MIN_SAMPLES_PER_WINDOW = 4                  # 一个窗口至少要装下所读指标的几个样本

_CLAMP_MAX_CALL = re.compile(r"\bclamp_max\s*\(")
_ZERO_LIT = re.compile(r"^[+-]?0+(?:\.0+)?$")
_WINDOWED_RE = re.compile(r"\b(rate|irate|increase|resets|changes|delta|idelta|deriv)\s*\(")       # 函数名是第 1 组
_METRIC_TOKEN_RE = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")
_OUTERMOST_CLAMP = re.compile(r"^(clamp_min|clamp_max)\s*\(")
_NUMERIC_LIT = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_WINDOW_LIT = re.compile(r"^(\d+)([smhdwy])$")
_WINDOW_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800, "y": 31536000}


def windowed_calls(expr: str) -> list[tuple[str, str, str]]:
    """表达式里每个带窗口的函数调用 → (函数名, 括号里的原文, 窗口原文)，按出现顺序；嵌套的调用各自算一次，
    同一次调用里有几个范围选择器就记几条。"""
    out = []
    for m in _WINDOWED_RE.finditer(expr):
        depth, j = 1, m.end()
        while j < len(expr) and depth:
            depth += {"(": 1, ")": -1}.get(expr[j], 0)
            j += 1
        inner = expr[m.end():j - 1]
        for window in re.findall(r"\[([^\[\]]+)\]", inner):    # 参数里的每个范围选择器，在哪一层都算（子查询 [5m:1m] 不是时长）
            if ":" not in window:
                out.append((m.group(1), inner, window.strip()))
    return out


def window_seconds(window: str) -> int:
    """PromQL 时长（数字 + s / m / h / d / w / y）→ 秒；写法不对直接报错。"""
    m = _WINDOW_LIT.match(str(window).strip())
    if not m:
        raise ValueError(f"窗口必须写成 PromQL 时长（如 1m、30s）：{window!r}")
    return _WINDOW_SECONDS[m.group(2)] * int(m.group(1))


def rate_window_max(comparison_window: str) -> str:
    """窗口上限：不超过对比窗口四分之一的最大常见时长（对比窗口 = 第二层基线窗与故障窗各有多长，来自接入事实文件）。"""
    quarter = window_seconds(comparison_window) // 4
    fits = [w for w in STANDARD_WINDOWS if window_seconds(w) <= quarter]
    if not fits:
        raise ValueError(f"comparison_window {comparison_window!r} 太短：装不下任何一个常见时长（最短 {STANDARD_WINDOWS[0]}）的四分之一")
    return fits[-1]


def _window_error(expr: str, max_window: str, intervals: dict) -> str | None:
    """时间尺度规则：第一个越界的窗口 → 拒绝原因；都合规返回 None。
    上限：窗口长于 max_window。下限：窗口装不下所读指标（采样间隔已量到的）MIN_SAMPLES_PER_WINDOW 个样本。"""
    limit = window_seconds(max_window)
    for fn, arg, window in windowed_calls(expr):
        try:
            sec = window_seconds(window)
        except ValueError:
            continue                                              # 不是字面量时长：不下结论
        if sec > limit:
            return (f"the {fn}(...) window {window} is longer than the maximum {max_window}: the baseline and the fault window are "
                    f"each only a few minutes long, and a longer window blurs a change and reports events that happened before the "
                    f"window; use a window of at most {max_window}")
        for name in sorted({t for t in _METRIC_TOKEN_RE.findall(arg) if intervals.get(t)}):
            need = MIN_SAMPLES_PER_WINDOW * int(intervals[name])
            if sec < need:
                return (f"the {fn}(...) window {window} holds fewer than {MIN_SAMPLES_PER_WINDOW} samples of {name} (one sample every "
                        f"{intervals[name]}s): a rate or an increase computed from too few samples is not reliable; use a window of at "
                        f"least {need} seconds and at most {max_window}")
    return None


def scraped_members(prom, selectors: list[str], members, *, start: str, end: str, job_aliases: dict[str, str],
                    owner_labels: dict[str, str] | None = None) -> set:
    """哪些清单成员有自己的抓取目标（看各来源族的 up 序列、按 job 归属解析到谁）。没有自己抓取目标的成员，其状态只能经由
    别的成员导出的指标来量，所以状态事件覆盖不对它作要求。"""
    out: set = set()
    for sel in selectors:
        try:
            series = prom.query_range(f"up{sel}", start, end)
        except Exception:
            continue
        for s in series:
            owner = resolve_owner(OWNER_JOB, s.get("metric") or {}, members, job_aliases=job_aliases,
                                  owner_labels=owner_labels or DEFAULT_OWNER_LABELS)
            if owner:
                out.add(owner)
    return out

def _resolve_owners(series: list[dict], mode: str, members, job_aliases: dict[str, str],
                    owner_labels: dict[str, str] | None = None) -> set:
    """这些序列按归属方式解析到的清单成员（单源在 delta_rca.adapter，与第二层取数同一处；调用边看调用方一侧）。"""
    return {o for s in series
            if (o := resolve_owner(mode, s.get("metric") or {}, members, job_aliases=job_aliases,
                                   owner_labels=owner_labels or DEFAULT_OWNER_LABELS))}


def state_event_coverage(prom, signals: list[dict], members, *, start: str, end: str, job_aliases: dict[str, str],
                         owner_labels: dict[str, str] | None = None) -> dict:
    """状态事件覆盖（状态事件规则的不看任何案的检查）：清单里每个成员至少被一条状态事件类信号解析到。
    只数 bool_up / restart_count / uptime_reset 的自身信号；返回 {"members": 成员数, "covered": [...], "uncovered": [...]}。
    某条信号查不到序列或查询出错时不算它覆盖（如实：它本来也没解析到任何成员）。"""
    covered: set = set()
    for sig in signals:
        if sig.get("profile") not in STATE_EVENT_PROFILES or sig["owner_mode"].startswith("edge:"):
            continue
        try:
            series = prom.query_range(sig["expr"], start, end)
        except Exception:
            continue
        covered |= _resolve_owners(series, sig["owner_mode"], members, job_aliases, owner_labels)
    names = sorted(set(members))
    return {"members": len(names), "covered": sorted(covered), "uncovered": sorted(set(names) - covered)}


def _has_clamp_max_zero(expr: str) -> bool:
    """检查 PromQL 里是否出现 clamp_max(<任意表达式>, 0)——把非负速率/占比永久截顶在 0 的死公式。"""
    for m in _CLAMP_MAX_CALL.finditer(expr):
        depth = 1
        comma_at = -1
        pos = m.end()
        while pos < len(expr) and depth > 0:
            ch = expr[pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    break
            elif ch == "," and depth == 1:
                comma_at = pos
            pos += 1
        if depth == 0 and comma_at != -1:
            arg2 = expr[comma_at + 1:pos].strip()
            if _ZERO_LIT.match(arg2):
                return True
    return False


def _outermost_clamp(expr: str) -> tuple[str, str, str] | None:
    """表达式整体就是一层 clamp_min / clamp_max(...) 时返回 (函数名, 里面的表达式, 界的文本)；否则 None。
    括号 / 方括号 / 花括号按配对计数，双引号里的内容不算；这一层的右括号必须是整个表达式的最后一个字符。"""
    text = expr.strip()
    m = _OUTERMOST_CLAMP.match(text)
    if not m:
        return None
    depth, comma_at, close, in_str, escaped = 1, -1, -1, False, False
    for pos in range(m.end(), len(text)):
        ch = text[pos]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                close = pos
                break
        elif ch == "," and depth == 1:
            comma_at = pos
    if close == -1 or text[close + 1:].strip() or comma_at == -1:
        return None
    return m.group(1), text[m.end():comma_at].strip(), text[comma_at + 1:close].strip()


def _finite_values(series: list[dict]) -> list[float]:
    vals: list[float] = []
    for s in series:
        for _, raw in (s.get("values") or ()):
            try:
                v = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                vals.append(v)
    return vals


def _sanity_error(sig: dict, series: list[dict]) -> str | None:
    """数学健康规则：返回拒绝原因，通过返回 None。"""
    vals = _finite_values(series)
    if not vals:
        return "no finite sample values in the verification window"
    profile = sig.get("profile")
    if profile == "bool_up" and max(vals) <= 0:
        return "bool_up signal is never positive in the verification window"
    if profile == "restart_count" and windowed_calls(sig["expr"]) and min(vals) > 0:
        # 按窗口算的重启次数在没有重启的窗里会回到 0；每个采样点都为正，说明它数的不是重启
        # （如 increase(运行时长[5m]) 恒约等于窗口秒数）。原始的累积计数器可能非零，不受此条约束。
        return ("restart_count signal is positive at every instant of the verification window: a count of restarts over "
                "a window reaches 0 while nothing restarts, so this expression does not count restarts")
    if _has_clamp_max_zero(sig["expr"]) and max(vals) <= 0:
        return "expression clamps values to <= 0 via clamp_max(..., 0)"
    return None


def _clamp_hides(sig: dict, prom, start: str, end: str) -> str | None:
    """数学健康规则：表达式整体是一层 clamp，单独执行里面的表达式——它在验证窗内每个采样点都严格落在界的外侧
    （贴着界不算），说明这层 clamp 从头生效到尾、信号只会返回界值。里面的表达式单独执行不了时不下结论。"""
    outer = _outermost_clamp(sig["expr"])
    if outer is None:
        return None
    fn, inner, bound_text = outer
    if not _NUMERIC_LIT.match(bound_text):
        return None
    bound = float(bound_text)
    try:
        series = prom.query_range(inner, start, end)
    except Exception:
        return None
    vals = _finite_values(series)
    if not vals:
        return None
    at_bound = lambda v: math.isclose(v, bound)                                           # noqa: E731
    outside = ((lambda v: v > bound and not at_bound(v)) if fn == "clamp_max"
               else (lambda v: v < bound and not at_bound(v)))                            # noqa: E731
    if not all(outside(v) for v in vals):
        return None
    side = "above" if fn == "clamp_max" else "below"
    return (f"the outer {fn}(..., {bound_text}) is active at every instant of the verification window: the expression "
            f"inside it stays {side} {bound_text} throughout, so the signal only ever returns {bound_text} (a bound that "
            f"the inner expression never reaches hides the measurement; clamp_max lowers a value to at most the bound, "
            f"clamp_min raises it to at least the bound)")


def _multi_series_owner(sig: dict, series: list[dict], owner_labels: dict[str, str] | None = None) -> str | None:
    """归属规则：自身信号（非调用边）对同一个归属返回了不止一条标签集不同的序列 → 返回拒绝原因，否则 None。
    自身信号 = 每个归属一个数。归属按归属标签的取值算（application / job / pod 各用自己的标签，fixed 归属只有一个），
    与第二层取数是同一规则：pod 归属下每个 pod 各是一个归属，多副本是不同的归属；同一标签集的多段序列算一条。
    原因里只说条数与差在哪些标签，不带归属名与标签取值。"""
    mode = sig["owner_mode"]
    if mode.startswith("edge:"):
        return None
    label = None if mode.startswith("fixed:") else (owner_labels or DEFAULT_OWNER_LABELS)[mode]   # fixed 归属只有一个，不看标签
    seen: dict[str, set[tuple]] = {}
    for s in series:
        lbl = s.get("metric") or {}
        owner = (lbl.get(label) or "") if label else ""
        seen.setdefault(owner, set()).add(tuple(sorted(lbl.items())))
    owner_sets = max(seen.values(), key=len, default=set())
    if len(owner_sets) < 2:
        return None
    keys = {k for x in owner_sets for k in dict(x)}
    differing = sorted(k for k in keys if len({dict(x).get(k) for x in owner_sets}) > 1)
    return (f"the expression returns several series for the same owner ({len(owner_sets)} series, differing in labels: "
            f"{', '.join(differing)}): an own signal must be exactly one series per owner. The pipeline keeps only the series "
            f"with the largest change among those of one owner (meant for replicas of the same quantity), so one series per peer "
            f"or per part turns into the largest change across different things, and every service that merely calls a slow one "
            f"looks as affected as the faulty one. Aggregate the extra labels away; a measurement of what the owner sees of the "
            f"things it calls describes those things, not the owner (declare it as a call edge, or leave it out)")


def verify_signals(
    prom,
    signals: list[dict],
    members,
    *,
    start: str,
    end: str,
    job_aliases: dict[str, str],
    check_sanity: bool = False,
    max_rate_window: str | None = None,
    metric_intervals: dict | None = None,
    owner_labels: dict[str, str] | None = None,
) -> dict:
    """逐条执行 → {"kept": [...], "dropped": [{..., "reason"}]}；kept 带 owners（解析到的成员，至多列 5 个）与序列数。
    check_sanity=True 时做数学体检；max_rate_window 是窗口上限（由对比窗口长度推出，如 "1m"），体检时必须给；
    metric_intervals 是采集时量到的各指标采样间隔（秒），时间尺度规则用它定窗口下限（没量到的指标不设下限）。
    owner_labels：各归属方式的标签名（不给 = 常见写法）。"""
    if check_sanity and not max_rate_window:
        raise ValueError("数学体检需要窗口上限（由接入事实文件的 comparison_window 推出），代码里不写死")
    kept, dropped = [], []
    for sig in signals:
        try:
            series = prom.query_range(sig["expr"], start, end)
        except Exception as ex:                                   # 表达式写错、端点报错：如实记录，不中断整族
            dropped.append({**sig, "reason": f"query error: {ex}"[:200]})
            continue
        if not series:
            dropped.append({**sig, "reason": "no series in the verification window"})
            continue
        mode, owners = sig["owner_mode"], _resolve_owners(series, sig["owner_mode"], members, job_aliases, owner_labels)
        if not owners:
            dropped.append({**sig, "reason": "no returned series resolves to a candidate service (every series must carry "
                                             f"the label that identifies its owner for owner_mode {mode!r})"})
            continue
        if check_sanity:
            bad = _sanity_error(sig, series)
            if bad is None:
                bad = _clamp_hides(sig, prom, start, end)
            if bad is None:
                bad = _multi_series_owner(sig, series, owner_labels)
            if bad is None:
                bad = _window_error(sig["expr"], max_rate_window, metric_intervals or {})
            if bad is not None:
                dropped.append({**sig, "reason": bad})
                continue
        kept.append({**sig, "owners": sorted(owners)[:5], "n_series": len(series)})
    return {"kept": kept, "dropped": dropped}
