"""采集系统自己的声明（第 0 步的第一段；零 LLM；只读 Prometheus）。

两类采集，都只看系统「运行时的样子」，不看任何案、不看任何故障窗：
  1. 在线时段：按分钟看各来源族的 `up<选择器>`，找「全部抓取目标都在线」的连续段。指标采集与表达式实测验证都对着最近的一段做
     （系统现在在线，这段就是现在）。
  2. 指标事实（对一个来源族 = 接入事实里若干 PromQL 选择器圈出的一组抓取目标）：
     - 指标名（去重、排序）；
     - 元数据：类型 / 说明 / 单位（/api/v1/metadata）；
     - 取值概况：序列数、当前读数为 0 的序列数、读数为 1 的序列数（认 0/1 量表用；不带任何门槛）；
     - 采样间隔：一段时间里一条序列的样本数换算出的间隔（时间尺度规则用它定窗口下限）；
     - 标签名与归属标签的样例。
这里只有采集与计数，不做选择。
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from delta_rca.adapter import DEFAULT_OWNER_LABELS, edge_labels

MAX_LABELS = 12                   # 每条指标最多列几个标签名（工程护栏）
MAX_HELP_CHARS = 110              # 说明文字最多保留几个字符（工程护栏）
MAX_SAMPLE_CHARS = 40             # 归属标签样例值最多保留几个字符（工程护栏）
MAX_SERIES_SAMPLE = 3             # 每条指标抽几条序列看标签（工程护栏）
WORKERS = 8                       # 并发查询数（工程护栏）
NAME_LOOKBACK_MINUTES = 15        # 找指标名时往参考时刻之前看几分钟（工程护栏）
SAMPLE_WINDOW = "2m"              # 量采样间隔看多久（工程护栏）
SAMPLE_WINDOW_S = 120
PLATFORM_LABELS = ("container", "instance")      # 采集平台自带的标签：也列出样例，便于认出哪个标签标识归属
ALIVE_STEP = "60s"                # 看在线时段的步长
ALIVE_CHUNK = timedelta(days=5)   # 在线时段每次查几天（单次范围查询的点数上限之内）


class PromMeta:
    """只读元数据客户端：指标名、元数据、即时查询、范围查询。"""

    def __init__(self, endpoint: str, timeout: int = 30):
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str, **params):
        url = f"{self.endpoint}{path}?{urllib.parse.urlencode(params)}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as ex:                   # 把服务端原话带出来，不吞成一行状态码
            raise RuntimeError(f"Prometheus {path} HTTP {ex.code}: {ex.read().decode('utf-8', 'replace')[:300]}") from None
        if data.get("status") != "success":
            raise RuntimeError(f"Prometheus {path} failed: {data.get('error')}")
        return data["data"]

    def names(self, selector: str, at: str | None = None) -> list[str]:
        """指标名：带参考时刻时只认该时刻前后 15 分钟内出现过的序列（系统现在没在跑时，指标名要回历史里找）。"""
        if at is None:
            return list(self._get("/api/v1/label/__name__/values", **{"match[]": selector}))
        end = datetime.fromisoformat(at.replace("Z", "+00:00"))
        start = end - timedelta(minutes=NAME_LOOKBACK_MINUTES)
        return list(self._get("/api/v1/label/__name__/values", **{"match[]": selector,
                                                                "start": _iso(start), "end": _iso(end)}))

    def metadata(self) -> dict[str, list[dict]]:
        """元数据只有当前还在抓的指标才有（Prometheus 不留历史元数据）；没抓到的指标 type / help 记空。"""
        return self._get("/api/v1/metadata", limit=-1)

    def count(self, expr: str, at: str | None = None) -> int:
        res = self.instant(expr, at)
        return int(float(res[0]["value"][1])) if res else 0

    def instant(self, expr: str, at: str | None = None) -> list[dict]:
        return self._get("/api/v1/query", query=expr, **({"time": at} if at else {})).get("result") or []

    def rng(self, expr: str, start: str, end: str, step: str) -> list[dict]:
        return self._get("/api/v1/query_range", query=expr, start=start, end=end, step=step).get("result") or []


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _base(name: str, selector: str) -> str:
    """指标名 + 选择器 → 合法的选择器。用 __name__ 匹配：带冒号的预聚合指标名（如 a:b:c）直接拼在花括号前是非法 PromQL。"""
    inner = selector.strip()
    if not (inner.startswith("{") and inner.endswith("}")):
        raise ValueError(f"matches 里的选择器必须写成 {{...}}：{selector!r}")
    inner = inner[1:-1].strip()
    return '{__name__="' + name + '"' + (", " + inner if inner else "") + "}"


def owner_label_names(family: dict, owner_labels: dict[str, str] | None = None) -> list[str]:
    """本族提示词里要列样例的标签名：各归属方式的标签名（按接入事实声明的）、调用边两端的标签名（写在归属方式里），
    加上采集平台自带的两个；去重、保持先后。"""
    labels = owner_labels or DEFAULT_OWNER_LABELS
    names = [labels["application"], labels["pod"], labels["job"]]
    for mode in family.get("allowed_owner_modes") or ():
        if str(mode).startswith("edge:"):
            names += list(edge_labels(mode))
    return list(dict.fromkeys([*names, *PLATFORM_LABELS]))


def _one_metric(meta, name: str, selector: str, md: dict, at: str | None, owner_names: list[str]) -> tuple[str, dict]:
    base = _base(name, selector)
    total = meta.count(f"count({base})", at)
    labels: list[str] = []
    owner_samples: dict[str, str] = {}
    for s in (meta.instant(f"topk({MAX_SERIES_SAMPLE}, {base})", at) if total else []):
        lbl = s.get("metric") or {}
        for k in lbl:
            if k != "__name__" and k not in labels:
                labels.append(k)
        for k in owner_names:
            if k in lbl and k not in owner_samples:
                owner_samples[k] = str(lbl[k])[:MAX_SAMPLE_CHARS]
    entry = (md.get(name) or [{}])[0]
    # 采样间隔：采样窗里一条序列最多有几个样本 → 平均隔多少秒一个；取不到样本时记 None（不下结论）
    n = meta.count(f"max(count_over_time({base}[{SAMPLE_WINDOW}]))", at) if total else 0
    return name, {
        "type": str(entry.get("type") or ""), "unit": str(entry.get("unit") or ""),
        "help": " ".join(str(entry.get("help") or "").split())[:MAX_HELP_CHARS],
        "labels": sorted(labels)[:MAX_LABELS],
        "series": total,
        "at0": meta.count(f"count({base} == 0)", at) if total else 0,
        "at1": meta.count(f"count({base} == 1)", at) if total else 0,
        "interval": round(SAMPLE_WINDOW_S / n) if n > 0 else None,
        "owner_samples": owner_samples,
    }


def harvest_family(meta, family: dict, at: str | None = None, owner_labels: dict[str, str] | None = None) -> dict:
    """一个来源族的指标事实：{family, selectors, at, metrics: {指标名: 事实}}。指标按首次出现的选择器取样。"""
    matches = list(family["matches"])
    if not matches:
        raise ValueError(f"来源族 {family['name']!r} 没有 matches（PromQL 选择器）")
    first: dict[str, int] = {}
    for i, sel in enumerate(matches):
        for n in meta.names(sel, at):
            first.setdefault(n, i)
    md = meta.metadata()
    order = sorted(first)
    owner_names = owner_label_names(family, owner_labels)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        facts = dict(ex.map(lambda n: _one_metric(meta, n, matches[first[n]], md, at, owner_names), order))
    return {"family": family["name"], "selectors": matches, "at": at, "metrics": facts}


def _scan_alive(meta, selectors: list[str], start: datetime, end: datetime, seen: dict | None = None) -> dict[str, dict[int, list]]:
    """{选择器: {时刻: [出现的序列数, 在线的序列数]}}。seen 记着每条序列哪些时刻已经记过（相邻两段查询在边界时刻会各返回
    同一个点，不能重复计数）。"""
    out: dict[str, dict[int, list]] = {}
    seen = {} if seen is None else seen
    for sel in selectors:
        rows: dict[int, list] = out.setdefault(sel, {})
        for s in meta.rng(f"up{sel}", _iso(start), _iso(end), ALIVE_STEP):
            done = seen.setdefault((sel, tuple(sorted((s.get("metric") or {}).items()))), set())
            for ts, v in s["values"]:
                t = int(float(ts))
                if t in done:
                    continue
                done.add(t)
                row = rows.setdefault(t, [0, 0])
                row[0] += 1
                row[1] += int(v == "1")
    return out


def _usual_target_count(rows: dict[int, list]) -> int:
    """一个选择器「通常有几个抓取目标」：按时刻看出现过的序列数，取持续最久的那个取值（并列取大的）。
    不用「历史上最多」：重新部署的两分钟里多出来的目标会让其余所有时刻都算不上全部在线。"""
    best_val, best_len, run_val, run_len, prev = 0, 0, None, 0, None
    for t in sorted(rows):
        v = rows[t][0]
        if v == run_val and prev is not None and t - prev <= 60:
            run_len += 1
        else:
            run_val, run_len = v, 1
        if run_len > best_len or (run_len == best_len and v > best_val):
            best_val, best_len = v, run_len
        prev = t
    return best_val


def _merge_alive(scans: list[dict[str, dict[int, list]]]) -> tuple[dict[int, list], int]:
    """把几段查询的结果并起来，只留「每个选择器都处在它通常的目标数上」的时刻 → ({时刻: [出现数, 在线数]}, 目标总数)。
    「通常的目标数」按选择器在整段范围里持续最久的数目算；从来没有稳定目标的选择器不参与。"""
    rows_by_sel: dict[str, dict[int, list]] = {}
    for scan in scans:
        for sel, rows in scan.items():
            rows_by_sel.setdefault(sel, {}).update(rows)
    usual = {sel: _usual_target_count(rows) for sel, rows in rows_by_sel.items()}
    usual = {sel: n for sel, n in usual.items() if n > 0}
    merged: dict[int, list] = {}
    for sel, rows in rows_by_sel.items():
        if sel not in usual:
            continue
        for t in rows:
            cells = [rows_by_sel[s].get(t) for s in usual]
            if all(c is not None and c[0] == usual[s] for c, s in zip(cells, usual)):
                merged[t] = [sum(c[0] for c in cells), sum(c[1] for c in cells)]
    return merged, sum(usual.values())


def _segments(merged: dict[int, list]) -> list[dict]:
    """连续的「全部目标都在线」的时刻段：[{start, end, minutes, targets}]（断一分钟就算断）。"""
    out, run = [], []
    for t in sorted(merged):
        if merged[t][0] == merged[t][1]:
            if run and t - run[-1] > 60:
                out.append(run)
                run = []
            run.append(t)
        elif run:
            out.append(run)
            run = []
    if run:
        out.append(run)
    return [{"start": a[0], "end": a[-1], "minutes": len(a), "targets": merged[a[0]][0]} for a in out]


def alive_segments(meta, selectors: list[str], start: str, end: str) -> list[dict]:
    """一段范围里「全部抓取目标都在线」的连续段。目标数按每个时刻实际存在的序列数算（Pod 会更换实例名，不能拿全程出现过的
    标签组合当分母），「通常有几个目标」按持续最久的数目算。没有任何 up 序列的选择器不参与。"""
    s, e = (datetime.fromisoformat(x.replace("Z", "+00:00")) for x in (start, end))
    merged, _ = _merge_alive([_scan_alive(meta, list(selectors), s, e)])
    return _segments(merged)


def find_reference_window(meta, selectors: list[str], *, now: datetime, verify_minutes: int = 15,
                          lookback_days: int = 90) -> dict:
    """参考时段：往回看 lookback_days 天，找「全部抓取目标都在线、且不短于验证时长」的最近一段连续段，取它的最后
    verify_minutes 分钟做验证窗，参考时刻取验证窗里居中的整分钟。「通常有几个目标」要在整个回溯范围里定（系统的一部分停下来
    之后，剩下的部分「全都在线」不等于系统在线），所以先把整段查完再选。找不到 → 报错（可显式给参考时刻）。
    只看 up 序列，不看任何案。"""
    selectors = list(selectors)
    horizon = now - timedelta(days=lookback_days)
    scans: list[dict[str, dict[int, list]]] = []
    seen: dict = {}
    chunk_end = now
    while chunk_end > horizon:                                 # 分块查（单次范围查询的点数有上限）
        chunk_start = max(horizon, chunk_end - ALIVE_CHUNK)
        scans.append(_scan_alive(meta, selectors, chunk_start, chunk_end, seen))
        chunk_end = chunk_start
    merged, targets = _merge_alive(scans)
    if not merged:
        raise ValueError(f"最近 {lookback_days} 天里 Prometheus 没有任何抓取目标的 up 序列：请确认接入事实文件里的来源族选择器")
    need = verify_minutes * 60
    for seg in reversed(_segments(merged)):
        if seg["end"] - seg["start"] >= need:
            start, end = seg["end"] - need, seg["end"]
            at = datetime.fromtimestamp(start, tz=now.tzinfo) + timedelta(minutes=(verify_minutes + 1) // 2)
            return {"reference_time": _iso(at), "start": _iso(datetime.fromtimestamp(start, tz=now.tzinfo)),
                    "end": _iso(datetime.fromtimestamp(end, tz=now.tzinfo)), "targets": targets}
    raise ValueError(f"最近 {lookback_days} 天里找不到「全部抓取目标都在线、且不短于 {verify_minutes} 分钟」的时段："
                     "请用 --at 显式给一个系统在线的参考时刻")


def format_facts(facts: dict) -> list[str]:
    """指标事实压成每条一行（纯 ASCII 由上游保证；模型直接读的就是这些行）。"""
    lines = []
    for name in sorted(facts):
        f = facts[name]
        sampling = f"sample every {f['interval']}s" if f.get("interval") else "sampling interval not measured"
        lines.append(
            f"{name} | type {f['type'] or '?'} | unit {f['unit'] or '-'} | {f['help'] or '-'} | "
            f"labels: {', '.join(f['labels']) or '-'} | series {f['series']} (at0 {f['at0']}, at1 {f['at1']}) | "
            f"{sampling} | "
            f"owner samples: {'; '.join(f'{k}={v}' for k, v in f['owner_samples'].items()) or '-'}")
    return lines
