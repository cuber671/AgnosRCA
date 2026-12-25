"""第二层「只摆事实」表（delta_rca；EN 载体，ASCII-only；零阈值、唯一实现、不留开关）。

把 distill_case 的连续双窗变化压成一张每候选一行的表，直接供第三层做跨候选对比重排：
1. 不设门槛：只要故障窗相对基线窗有变化（非完全平线），全部保留在数据里；完全没变的平线不列，
   只报条数（行内 obs / changed / flat + 底部 flat_total）。
2. 三类事实分开列、预算内填充、明写省略（可比段按显著性装填，批 delta-table-z-packing）：
   - 状态事件没有幅度可言，排在行首、受 EVENT_CHARS 预算约束（适配器布尔语义开关）：触 0 事件（常态为正的
     健康量表在故障窗触 0）归入 [reached 0]；重启事件（声明的重启计数故障窗均值高于基线，或 uptime 量表
     故障窗最小值低于基线见过的最小值 = 重置；批 delta-restart-event）归入 [restarted]，排在触 0 之后；
   - 可比自身尺度的信号按显著性降序装填（指标 = 均值变化 ÷ 基线标准差，计数 = 泊松 z；两者都是
     「变化跨过自身背景波动几倍」；没有分布的聚合标量排在其后、彼此按幅度降序），每条指标事实写明
     zN.N；在 OWN_CHARS 预算内从头部装起，装不下从尾部整体省略并写「(+N less significant not
     listed)」（只从尾部切、不跳条）。显著性只定「谁先被看见」（筛子），不改任何尺子与门槛（尺子）；
   - 基线为 0 的信号（从零出现）没有自身水平可比，单独归一类（[from 0]），排在可比信号后面，
     受 FROM_ZERO_CHARS 预算约束，超出同样写明省略数；
   - 入向 / 出向调用边同理，受 EDGE_CHARS 预算约束，池外对端匿名 ext；调用边级指标一条边上挂几条信号就各列一条，
     标签与单位取自目录声明（延迟类且表达式声明了分位数写 pNN，其余写信号名；批 delta-stage0-gap-diagnosis）；
   - 第 9 列「callee notes」：对第 8 列里每个池内被调方，按出向边变化从大到小复述它自己
     那一行里的事实——被调方健康量表触 0 时标 [reached 0]，并写有几条来自候选的调用边进来也变了、其中最大变化；
     同一被调方只写一次，受 NOTE_CHARS 预算约束。只复述、不下判决；与调用边各用各的预算，互不挤占。
     设计依据见 README「批 delta-callee-note」一节。
3. 只摆事实：不出现判决词与档位标签；只留原始数字与连续变化量。

连续变化尺度（零参数无量纲，单源 stage2_distill.delta）：
  连续序列      |fault_mean - base_mean| ÷ max(|base_mean|, base_std)
  计数          泊松 z = (F - B) / sqrt(B + 1)
  依赖调用错误  以调用量为暴露量的条件二项 z（调用量等比上涨时约为 0）
  聚合标量      |F - B| ÷ |B|
  从零出现      基线为 0，无自身尺度可比：单独归入 [from 0]，排在可比信号之后
"""
from __future__ import annotations

from delta_rca.policy import DEFAULT_GUARDRAILS, RESTARTED, ZERO_DIP

# 工程预算护栏（单源 policy.py）：只影响列几条与省略计数，不是异常判决门槛
OWN_CHARS = DEFAULT_GUARDRAILS.own_chars
EVENT_CHARS = DEFAULT_GUARDRAILS.event_chars
FROM_ZERO_CHARS = DEFAULT_GUARDRAILS.from_zero_chars
EDGE_CHARS = DEFAULT_GUARDRAILS.edge_chars
NOTE_CHARS = DEFAULT_GUARDRAILS.note_chars
TABLE_VIEW = "facts"

TABLE_HEADER = (
    "# Candidate facts table (service | src | role | onset | signals observed/changed/flat | "
    "own signals that moved, most significant first | calls in | calls out | callee notes)"
)

TABLE_LEGEND = (
    "# Facts only, no thresholds or labels. Notation: name base->fault unit (fault-window min..max; ratio x). "
    "Within a row, comparable signals are packed most significant first: significance = how far the change "
    "spans the signal's own background variation (metrics: baseline standard deviations, shown as zN.N; "
    "counts: the Poisson z shown on the fact), so a large ratio on a tiny jittery baseline does not crowd out "
    "a change that clearly left its own background; facts with no computable dispersion (per-window aggregates) "
    "follow, largest change first. Nx scale on each fact gives change / max(own baseline level, own baseline "
    "dispersion); for counts the ratio x carries it; dependency-call errors "
    "also give per-call error rate and call-volume ratio. Three kinds of facts are kept apart because they are "
    "not on one scale: [reached 0] = a health gauge that was positive in the baseline hit 0 inside the fault "
    "window (an availability event of that service; listed first); [restarted] = a declared restart counter rose or "
    "an uptime-like gauge reset inside the fault window (the process restarted; a state transition of that service, "
    "listed after [reached 0]); comparable signals follow; [from 0] = signals "
    "or call errors whose baseline was 0, so no relative scale exists (listed after comparable signals). "
    "Flat lines (zero net change or <2 points) are not listed, only counted in column 5. "
    "Column 9 restates, for each callee named in column 8 (largest change first), facts about that callee from its own "
    "row: [reached 0] when its health gauge hit 0, and how many candidates' changed calls lead into it, with the largest "
    "of those changes on the edge scale. Judge from the numbers."
)


def _require_facts(doc: dict) -> None:
    """表只认零阈值连续变化版第二层产物；旧版产物直接报错并指路，不静默兜底。"""
    cands = doc.get("candidates") or []
    cfg = doc.get("config") or {}
    if (not cands or "guardrails" not in cfg
            or any(k not in doc for k in ("edge_magnitudes", "flat_total"))
            or any("magnitudes" not in c for c in cands)):
        raise ValueError(
            "第二层产物为旧版格式（缺少零阈值连续变化清单 / guardrails）：请用 run_stage2.py 重新生成第二层产物")


def _fmt_pct(x) -> str:
    return "?" if x is None else f"{float(x) * 100:.3g}%"


def _num(x) -> str:
    if x is None:
        return "?"
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, int):
        return str(x)
    return f"{float(x):.3g}"


def _fmt_rate_facts(s: dict) -> str:
    if "base_rate" not in s:
        return ""
    out = f" rate {_fmt_pct(s.get('base_rate'))}->{_fmt_pct(s.get('fault_rate'))}"
    if s.get("rate_ratio"):
        out += f" ({_num(s['rate_ratio'])}x)"
    if s.get("traffic_ratio"):
        out += f" traffic {_num(s['traffic_ratio'])}x"
    return out


def _clock(iso: str | None) -> str:
    return iso[11:19] if isinstance(iso, str) and len(iso) >= 19 else "-"


def _src_tag(c: dict) -> str:
    if c["stage2_added"]:
        return f"S2+{c['added_reason'].split('_')[0]}"
    rk = c["stage1"]["rank"]
    parts = []
    if rk.get("A"):
        parts.append(f"A{rk['A']}")
    if rk.get("B"):
        parts.append(f"B{rk['B']}")
    if rk.get("C"):
        parts.append(f"C{rk['C']}")
    return "+".join(parts) if parts else "-"


def _fnum(x) -> str:
    """表里的数字：整数原样；浮点最多 4 位有效数字，千位以上不用科学计数法。"""
    if x is None:
        return "?"
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, int):
        return str(x)
    v = float(x)
    if v.is_integer() and abs(v) < 10 ** 15:
        return str(int(v))
    s = f"{v:.4g}"
    if "e" in s and abs(v) >= 1:
        s = f"{v:.0f}" if abs(v) >= 10 ** 4 else f"{v:.1f}"
    return s


def _fz(s: dict) -> str:
    z = s.get("rate_z") if "rate_z" in s else s.get("z")
    return "" if z is None else f"z{_fnum(z)}"


def _mag_of(mags: dict | None, key: str) -> float:
    v = (mags or {}).get(key)
    return abs(float(v)) if v is not None else 0


def _std_z(s: dict) -> float | None:
    """指标事实的显著性：均值变化 ÷ 基线标准差；没有基线离散度（std 缺失或为 0）时说不出，None。"""
    b, f, sd = s.get("base"), s.get("fault"), s.get("base_std")
    if b is None or f is None or sd is None or float(sd) <= 0:
        return None
    return abs(float(f) - float(b)) / float(sd)


def _sig_z(s: dict) -> float | None:
    """可比事实的显著性：指标用基线标准差，计数用泊松 z（两者都是「跨过自身背景波动几倍」）；
    聚合标量每窗只有一个值、没有分布，None（排在有显著性的事实后面）。"""
    return _std_z(s) if s.get("modality") == "metric" else s.get("z")


def _fmt_fact(s: dict) -> str:
    """单条信号的客观事实：原始数字 + 连续变化量，无判决词。"""
    name, unit = s["signal"], s.get("unit") or ""
    if "base_ms" in s:                                     # 聚合标量：|delta| / |base|
        r = f"{_fnum(s['ratio'])}x; " if s.get("ratio") else ""
        chg = abs(float(s["change"])) if s.get("change") is not None else 0
        return f"{name} {_fnum(s.get('base_ms'))}->{_fnum(s.get('fault_ms'))}ms ({r}{_fnum(chg)}x scale)"
    b, f = _fnum(s.get("base")), _fnum(s.get("fault"))
    if s.get("modality") == "metric":
        lo, hi = s.get("fault_min"), s.get("fault_max")
        rng = f"{_fnum(lo)}..{_fnum(hi)}" if lo is not None and hi is not None and lo != hi else ""
        if s.get("from_zero"):
            return f"{name} {b}->{f}{unit}" + (f" ({rng})" if rng else "")
        parts = []
        if rng:
            parts.append(rng)
        if s.get("ratio"):
            parts.append(f"{_fnum(s['ratio'])}x")
        if s.get("change") is not None:
            parts.append(f"{_fnum(abs(float(s['change'])))}x scale")
        z = _std_z(s)
        if z is not None:
            parts.append(f"z{_fnum(z)}")
        return f"{name} {b}->{f}{unit} ({'; '.join(parts)})" if parts else f"{name} {b}->{f}{unit}"
    parts = [f"{_fnum(s['ratio'])}x" if s.get("ratio") else "", _fz(s)]
    return f"{name} {b}->{f}{unit} ({'; '.join(p for p in parts if p)}){_fmt_rate_facts(s)}"


def _pack_ranked(items: list[tuple[float, str]], cap: int, tail_tpl: str = "(+{n} smaller not listed)") -> str:
    """按给定顺序在字符预算内尽量列；装不下从尾部起整体省略并写明还有几条没列（只从尾部切、不跳条）。"""
    text = ""
    for shown in range(len(items), -1, -1):
        parts = [txt for _, txt in items[:shown]]
        if shown < len(items):
            parts.append(tail_tpl.format(n=len(items) - shown))
        text = "; ".join(parts)
        if len(text) <= cap:
            break
    return text


def _edge_key(e: dict) -> str:
    return f"{e['caller']}->{e['callee']}|{e['kind']}"


def _edge_label(e: dict) -> str:
    """边事实在表里的标签：调用错误边 err；边级指标边取种类名里来自目录声明的部分——
    latency_pNN → pNN（表达式声明的分位数），物理类型:信号名 → 信号名。归档产物只有这两种写法。"""
    kind = e["kind"]
    if kind == "error":
        return "err"
    if kind.startswith("latency_"):
        return kind[len("latency_"):]
    return kind.split(":", 1)[1] if ":" in kind else kind


def _edge_body(e: dict) -> str:
    """一条调用边在表里的写法：调用错误边 err（计数与泊松 z）；边级指标边写目录声明的标签、两窗均值与单位
    （标签 = 表达式声明的分位数或信号名），不写死成某一种指标。"""
    b, f = _fnum(e.get("base")), _fnum(e.get("fault"))
    if e["kind"] == "error":
        r = f"{_fnum(e['ratio'])}x; " if e.get("ratio") else ""
        return f"err {b}->{f} ({r}z{_fnum(e.get('z'))})"
    label, unit = _edge_label(e), e.get("unit") or "s"
    if e.get("from_zero"):
        return f"{label} {b}->{f}{unit} (from 0)"
    r = f"{_fnum(e['ratio'])}x; " if e.get("ratio") else ""
    chg = abs(float(e["change"])) if e.get("change") is not None else 0
    return f"{label} {b}->{f}{unit} ({r}{_fnum(chg)}x scale)"


def _ranked_edges(edges: list[dict], mags: dict | None) -> tuple[list[tuple[float, str, dict]], list[tuple[float, str, dict]]]:
    """去重并分两类：可比尺度调用边按变化幅度降序；从零出现调用边单独排后。"""
    seen, fin, fz = set(), [], []
    for e in edges:
        k = _edge_key(e)
        if k in seen:
            continue
        seen.add(k)
        label = f"{e['caller']} -> {e['callee']} | {_edge_body(e)}"
        if e.get("from_zero"):
            fz.append((abs(float(e.get("fault") or 0)), label, e))
        else:
            fin.append((_mag_of(mags, k), label, e))
    fin.sort(key=lambda x: (-x[0], x[1]))
    fz.sort(key=lambda x: (-x[0], x[1]))
    return fin, fz


def _fmt_event(s: dict) -> str:
    """触 0 事件（常态为正的健康量表在故障窗触 0）：只陈述基线->故障均值、故障窗范围与均值倍率。"""
    name, unit = s["signal"], s.get("unit") or ""
    lo, hi = s.get("fault_min"), s.get("fault_max")
    rng = f"fault-window {_fnum(lo)}..{_fnum(hi)}{unit}" if lo is not None and hi is not None else ""
    r = f"mean {_fnum(s['ratio'])}x" if s.get("ratio") else ""
    return f"{name} {_fnum(s.get('base'))}->{_fnum(s.get('fault'))}{unit} ({'; '.join(p for p in (rng, r) if p)})"


def _own_cell(c: dict) -> str:
    """三类事实分开列（不在一个尺度上，不混排）：[reached 0] 触 0 事件 → 可比信号（按显著性装填：
    z 大者先，没有显著性的事实排后、彼此按幅度降序）→ [from 0] 从零出现。各自装不下都写明省略数。"""
    mags = c.get("magnitudes")
    ev, ev_rs, fin, fz = [], [], [], []
    for s in c["own_deltas"]:
        if s.get("status") == ZERO_DIP:
            ev.append(_fmt_event(s))
        elif s.get("status") == RESTARTED:
            ev_rs.append(_fmt_event(s))
        elif s.get("from_zero"):
            fz.append((abs(float(s.get("fault") or 0)), _fmt_fact(s)))
        else:
            fin.append(s)
    # 可比段按显著性装填（显著性只定谁先被看见，是筛子不是判决门槛；顺序与幅度无关）
    fin.sort(key=lambda x: (_sig_z(x) is None, -(_sig_z(x) or 0), -_mag_of(mags, x["signal"]), x["signal"]))
    fz.sort(key=lambda x: (-x[0], x[1]))
    parts = []
    if ev:
        parts.append("[reached 0] " + _pack_ranked([(0, x) for x in ev], EVENT_CHARS, "(+{n} more reached-0 not listed)"))
    if ev_rs:
        parts.append("[restarted] " + _pack_ranked([(0, x) for x in ev_rs], EVENT_CHARS, "(+{n} more restarted not listed)"))
    if fin:
        parts.append(_pack_ranked([(0, _fmt_fact(x)) for x in fin], OWN_CHARS, "(+{n} less significant not listed)"))
    if fz:
        parts.append("[from 0] " + _pack_ranked(fz, FROM_ZERO_CHARS, "(+{n} more from 0 not listed)"))
    return "; ".join(parts) or "none"


def _callee_note(callee: dict, pool_set: set[str], mags: dict | None) -> str:
    """被调方小注：只复述被调方自己那一行里已有的事实，不下判决——
    健康量表触 0 时标 [reached 0]（信号名）；有几条来自候选的调用边进来也变了、其中最大变化（边尺子）。
    池外调用方在表里匿名，不计数。"""
    parts = []
    dipped = [s["signal"] for s in callee["own_deltas"] if s.get("status") == ZERO_DIP]
    if dipped:
        parts.append(f"[reached 0] {dipped[0]}")
    restarted = [s["signal"] for s in callee["own_deltas"] if s.get("status") == RESTARTED]
    if restarted:
        parts.append(f"[restarted] {restarted[0]}")
    callers = {e["caller"] for e in callee["edges_in_new"] if e["caller"] in pool_set}
    note = f"calls in from {len(callers)} caller" + ("" if len(callers) == 1 else "s")
    fin, _ = _ranked_edges(callee["edges_in_new"], mags)
    if fin and fin[0][0] > 0:
        note += f", max {_fnum(fin[0][0])}x scale"
    parts.append(note)
    return "[" + "; ".join(parts) + "]"


def _calls_cell(c: dict, doc: dict, pool_set: set[str], perspective: str) -> str:
    """该候选的入向 / 出向变化调用边（可比尺度按变化幅度降序，从零出现排后）；池外对端匿名 ext。"""
    svc, mags = c["service"], doc.get("edge_magnitudes")
    e_in, e_out = [], []
    for e in [*c["edges_in_new"], *c["edges_out_new"]]:
        if e["callee"] == svc:
            e_in.append(e)
        elif e["caller"] == svc:
            e_out.append(e)
    fin, fz = _ranked_edges(e_in if perspective == "in" else e_out, mags)

    def _fmt_list(lst):
        out = []
        for mag, _, e in lst:
            peer = e["caller"] if perspective == "in" else e["callee"]
            peer = peer if peer in pool_set else "ext"
            arrow = f"{peer}->" if perspective == "in" else f"->{peer}"
            out.append((mag, f"{arrow} {_edge_body(e)}"))
        return out

    items = _fmt_list(fin) + _fmt_list(fz)
    return f"{perspective}: " + (_pack_ranked(items, EDGE_CHARS) or "none")


def _notes_cell(c: dict, doc: dict, pool_set: set[str], by_svc: dict[str, dict]) -> str:
    """第 9 列：第 8 列（calls out）里每个池内被调方一条小注，按通向它的出向边变化从大到小排，同一被调方只写一次；
    受 NOTE_CHARS 预算约束，装不下从尾部整体省略并写明条数。没有池内出向被调方时为 none。"""
    svc, mags = c["service"], doc.get("edge_magnitudes")
    fin, fz = _ranked_edges([e for e in c["edges_out_new"] if e["caller"] == svc], mags)
    items, seen = [], set()
    for mag, _, e in [*fin, *fz]:
        peer = e["callee"]
        if peer not in pool_set or peer in seen:
            continue
        seen.add(peer)
        items.append((mag, f"{peer} {_callee_note(by_svc[peer], pool_set, mags)}"))
    return _pack_ranked(items, NOTE_CHARS, "(+{n} more not listed)") if items else "none"


def render_table(doc: dict) -> dict:
    """「只摆事实」表：每候选一行（9 列，无档位列、零阈值）+ 没变的平线计数。EN ASCII。"""
    _require_facts(doc)
    w, bw = doc["window"], doc["baseline_window"]
    gates = doc.get("stage1_gates") or {}
    pool_set = set(doc["pool_services"])
    by_svc = {c["service"]: c for c in doc["candidates"]}
    lines = [
        f"Fault window {_clock(w['start'])}..{_clock(w['end'])} UTC "
        f"(baseline {_clock(bw['start'])}..{_clock(bw['end'])}). "
        f"Candidates: {doc['k']} (stage1={doc['stage1_k']}, stage2_added={len(doc['added_services'])}). "
        f"Stage1 top1_agree={str(bool(gates.get('agree_top1'))).lower()}.",
        TABLE_HEADER,
        TABLE_LEGEND,
    ]
    for c in doc["candidates"]:
        s1 = c["stage1"]
        onset = f"{_clock(s1['first_onset'])}(x{s1['alert_count']})" if s1["bearing"] else "silent"
        n_moved = len(c["own_deltas"])
        counts = f"obs {c['n_observed']}, changed {n_moved}, flat {max(0, c['n_observed'] - n_moved)}"
        lines.append(
            f"{c['service']} | {_src_tag(c)} | {c['role']} | {onset} | {counts} | {_own_cell(c)} | "
            f"{_calls_cell(c, doc, pool_set, 'in')} | {_calls_cell(c, doc, pool_set, 'out')} | "
            f"{_notes_cell(c, doc, pool_set, by_svc)}"
        )
    lines.append(f"# Not listed (zero net change or <2 points): flat signals across all candidates = {doc['flat_total']}.")
    text = "\n".join(lines)
    return {"text": text, "chars": len(text), "est_tokens": max(1, round(len(text) / 4))}
