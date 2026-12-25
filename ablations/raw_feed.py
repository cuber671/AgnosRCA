"""消融臂 w/ Raw-Feed：去第二层代码测量，原始序列直喂（delta_rca/ablations；GT 盲、零系统硬编码）。

消融什么：正式方法第二层（纯代码、零模型调用）把每候选的逐点遥测压成「只摆事实」表（均值 / 差值 / 比率 /
显著性 / 状态判定全部代码算好再进提示词）。本臂把这层压缩计算整个拿掉：同一份遥测快照、同一第 1 步候选池
（不加补盲——补盲选人要靠代码算的显著性，留着它 = 留半个代码测量层）、同一回复格式与判读原则，只把
「事实表 + 判决段」换成逐点原始序列，均值 / 差值 / 比率 / 显著性 / 状态跃变全部由模型自己从原始点里算。
检验「双窗对比与显著性汇总交给确定性代码」值多少：掉分 = 代码测量承重（论文能回答「为什么不把原始监控
直接丢给大模型」）；打平 = 方法可简化。名分是「分工下放」：不是去掉一个功能模块，而是把确定性计算挪进
模型上下文。

给模型的（边界写死，论文披露）：
  - 逐点原始序列：候选自身全部指标（多实例信号逐条带 #序号）+ 候选为任一端的调用边序列，零截断零挑选
    （142 案实测每案约 2 万字符、最大 3.3 万，远小于上下文）；
  - 上游事实：src / role / 告警 onset(x次数) / 新增边的身份（caller->callee，只取拓扑标签，边上的
    z / delta 等第二层计算值一律不带；与正式表第 2~4 列同源，单源 _src_tag / _clock）；
  - 快照自带的聚合计数：日志 warn/err、客户端调用量、依赖 trace 统计（采集/存储侧聚合，不是第二层的压缩
    计算；快照里没有原始日志行，要原始行需另跑只读重采——本臂不做，如实披露）；
  - 窗口元数据（同一固定规则）与服务名分节。
代码仍做的只有四件事：选窗（同一固定规则）、查询集（同一目录）、四位有效数字的显示格式化、分节排版。
任何均值 / 差值 / 比率 / 显著性 / 状态判定都不进提示词；判决段整个拿掉（它的输入是代码算的显著性，本臂
不存在）；判读原则四条读法逐字保留，只把与表排版绑定的四处字句换成原始序列口径（白名单替换，单测锁定）。

数据绑定：--cache 的遥测快照逐案窗口必须与第二层文档一致（fail-fast）；批次绑定快照聚合指纹
（cache_fingerprint），随 params 进 config.json 与逐案 ablation 字段。

用法（零 LLM 对账，只出集合级计数）：
  .venv/bin/python delta_rca/ablations/run_ablation.py --inputs delta_rca/ablations/inputs_v8verdict.json \
      --arm raw_feed --cache delta_rca/outputs/stage2_telemetry_cache --dry-run
跑模型：run_ablation.py --arm raw_feed --cache <同一目录> --out delta_rca/outputs/ablation_rawfeed_v8verdict_m3

批次记录：见 ablations/CATALOG.md「证据层（第二层完全变体）」（跑完结算时补）。
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.stage2_distill.table import _clock, _src_tag                       # noqa: E402
from delta_rca.stage3_rerank.prompt import evidence_rules, reply_tail             # noqa: E402

RAW_PROMPT_HEAD = (
    "You are reranking root-cause candidates for a microservice incident using raw dual-window "
    "monitoring series (fault window vs preceding baseline window); all averaging, comparisons and "
    "significance are yours to compute from the raw points."
)

# 判读原则的白名单替换（四处，全部与表排版绑定；四条读法本身逐字不动，单测锁定「替换确实发生且仅此四处」）。
_RULE_INTRO_OLD = "from the candidate table above"
_RULE_INTRO_NEW = "from the raw series above"
_RULE_R1_OLD = ("([reached 0]: its process or endpoint was down; [restarted]: a declared restart or reset; "
                "[from 0]: appeared only in the fault window)")
_RULE_R1_NEW = ("(a health gauge that was positive and reached 0: its process or endpoint was down; "
                "a restart or reset counter that rose or reset: the process restarted; "
                "a series that appears only in the fault window)")
_RULE_R3_OLD = "visible in the table"
_RULE_R3_NEW = "visible in the data above"
_RULE_R4_OLD = "in the first column of the candidate table"
_RULE_R4_NEW = "above"

# 本臂的原始序列块里不许出现的第二层产物记号（状态事件标签 / 显著性记法 / 判决段字样）；出现即 fail-fast。
FORBIDDEN = ("[reached 0]", "[restarted]", "[from 0]", "(z", "RESTARTED", "ZERO_DIP", "verdict", "significance")

FMT = ".4g"                       # 显示格式化：四位有效数字；不做任何统计换算（披露项）


def _fmt(v) -> str:
    return format(float(v), FMT)


def stage1_pool(doc: dict) -> list[str]:
    """第 1 步候选池（不加补盲）；池大小必须与 stage1_k 一致，否则 fail-fast。"""
    if "stage1_k" not in doc:
        raise ValueError("第二层文档缺 stage1_k：无法确定第 1 步池大小")
    pool = [c["service"] for c in doc["candidates"] if not c["stage2_added"]]
    if len(pool) != int(doc["stage1_k"]):
        raise ValueError(f"第 1 步候选数 {len(pool)} 与 stage1_k {doc['stage1_k']} 不一致：文档形状不对")
    return pool


def _series_line(name: str, base: list, fault: list, st: dict) -> str:
    """一条序列的原始点行；空序列（两窗都无点）写 no samples。零统计换算，只数点数与非有限值。"""
    if not isinstance(base, list) or not isinstance(fault, list):
        raise ValueError(f"序列 {name} 的 base/fault 不是数组：快照不对")
    st["points"] += len(base) + len(fault)
    st["nonfinite"] += sum(1 for v in (*base, *fault) if isinstance(v, float) and not math.isfinite(v))
    if not base and not fault:
        st["empty"] += 1
        return f"{name}: no samples"
    st["series"] += 1
    return (f"{name}: base[{len(base)}]= {','.join(_fmt(v) for v in base)}"
            f" | fault[{len(fault)}]= {','.join(_fmt(v) for v in fault)}")


def render_raw_block(cache: dict, doc: dict) -> dict:
    """原始序列块：候选分节（上游事实头 + 逐点序列 + 日志计数）+ 调用边分节（边序列 + 调用量 + trace 统计）。
    零截断零挑选；候选 = 第 1 步池（补盲服务不渲染）；块里不许出现第二层产物记号，出现即 fail-fast。"""
    pool = stage1_pool(doc)
    by_svc = {c["service"]: c for c in doc["candidates"]}
    st = {"series": 0, "points": 0, "empty": 0, "nonfinite": 0}
    w, bw = cache["window"], cache["baseline_window"]
    lines = [f"FAULT {w['start']}~{w['end']} | BASELINE {bw['start']}~{bw['end']} | {len(pool)} candidates"]
    for svc in pool:
        c = by_svc[svc]
        s1 = c["stage1"]
        onset = f"{_clock(s1['first_onset'])}(x{s1['alert_count']})" if s1["bearing"] else "silent"
        extras = []
        for key, label in (("edges_in_new", "new edges in"), ("edges_out_new", "new edges out")):
            if c[key]:
                pairs = []
                for e in c[key]:
                    if not isinstance(e, dict) or not {"caller", "callee"} <= set(e):
                        raise ValueError(f"{svc} 的 {key} 缺 caller/callee：文档形状不对")
                    pairs.append(f"{e['caller']}->{e['callee']}")
                extras.append(f"{label}: {','.join(dict.fromkeys(pairs))}")
        lines.append(f"## {svc} (src: {_src_tag(c)}, role: {c['role']}, onset {onset}"
                     + (", " + ", ".join(extras) if extras else "") + ")")
        for sig, arr_list in cache["metrics"].get(svc, {}).items():
            if not isinstance(arr_list, list) or not arr_list or any(
                    not isinstance(a, dict) or set(a) != {"base", "fault"} for a in arr_list):
                raise ValueError(f"{svc}/{sig} 的包裹形状不是 [{{base, fault}}]：快照不对")
            for i, arr in enumerate(arr_list):
                name = sig if len(arr_list) == 1 else f"{sig}#{i + 1}"
                lines.append(_series_line(name, arr["base"], arr["fault"], st))
        lg = cache["logs"].get(svc)
        if lg:
            for key in ("base_warn", "fault_warn", "base_err", "fault_err"):
                if not isinstance(lg.get(key), int):
                    raise ValueError(f"{svc} 的日志计数 {key} 不是整数：快照不对")
            lines.append(f"logs: warn {_fmt(lg['base_warn'])}->{_fmt(lg['fault_warn'])}, "
                         f"err {_fmt(lg['base_err'])}->{_fmt(lg['fault_err'])}")
    edge_lines = []
    for edge, arr_list in cache["edge_metrics"].items():
        s, _, d = edge.partition("->")
        if s not in pool and d not in pool:
            continue
        for item in arr_list:
            if not isinstance(item, dict) or set(item) != {"signal", "base", "fault"}:
                raise ValueError(f"调用边序列 {edge} 的形状不是 [{{signal, base, fault}}]：快照不对")
            edge_lines.append(_series_line(f"{edge} {item['signal']}", item["base"], item["fault"], st))
    for edge, cv in cache["client_edges"].items():
        s, _, d = edge.partition("->")
        if s in pool or d in pool:
            if not isinstance(cv, dict) or not {"base", "fault"} <= set(cv):
                raise ValueError(f"客户端调用量 {edge} 形状不对：快照不对")
            edge_lines.append(f"calls {edge}: {_fmt(cv['base'])}->{_fmt(cv['fault'])}")
    for svc in pool:
        dt = cache["dep_traces"].get(svc)
        if dt:
            need = ("base_total", "fault_total", "base_err", "fault_err", "base_p95_ms", "fault_p95_ms")
            if not isinstance(dt, dict) or any(k not in dt for k in need):
                raise ValueError(f"{svc} 的依赖 trace 统计缺字段：快照不对")
            edge_lines.append(f"trace {svc}: total {_fmt(dt['base_total'])}->{_fmt(dt['fault_total'])}, "
                              f"err {_fmt(dt['base_err'])}->{_fmt(dt['fault_err'])}, "
                              f"p95 {_fmt(dt['base_p95_ms'])}->{_fmt(dt['fault_p95_ms'])} ms")
    if edge_lines:
        lines.append("## calls & dependencies (edges touching candidates)")
        lines += edge_lines
    text = "\n".join(lines)
    hit = [bad for bad in FORBIDDEN if bad in text]
    if hit:
        raise ValueError(f"原始序列块里出现了第二层产物记号 {hit}：本臂必须只给原始数据")
    return {"text": text, "chars": len(text), **st}


def raw_rules(k: int) -> str:
    """判读原则（本臂）：从正式 evidence_rules 单源出发，只做白名单字句替换；替换不中即 fail-fast
    （正式原则文本变了必须先对齐本臂，不静默沿用旧句）。"""
    rules = evidence_rules(k)
    for old, new in ((_RULE_INTRO_OLD, _RULE_INTRO_NEW), (_RULE_R1_OLD, _RULE_R1_NEW),
                     (_RULE_R3_OLD, _RULE_R3_NEW), (_RULE_R4_OLD, _RULE_R4_NEW)):
        if old not in rules:
            raise ValueError(f"判读原则里找不到要替换的字句（{old[:40]}…）：正式原则文本变了，先对齐本臂替换")
        rules = rules.replace(old, new)
    return rules


def cache_fingerprint(cache_dir: str | Path, *, base: Path = ROOT) -> str:
    """遥测快照的聚合指纹（文件名 + 逐文件内容摘要的 sha256）；绑定进批次记录，快照一换即可发现。"""
    p = Path(cache_dir)
    if not p.is_absolute():
        p = base / p
    if not p.is_dir():
        raise ValueError(f"遥测快照目录不存在：{cache_dir}")
    h = hashlib.sha256()
    n = 0
    for f in sorted(p.glob("session-*.json")):
        h.update(f.name.encode("utf-8"))
        h.update(hashlib.sha256(f.read_bytes()).digest())
        n += 1
    if not n:
        raise ValueError("遥测快照目录里没有 session-*.json：目录不对")
    return h.hexdigest()


def case_block(inputs, sid: str, cache_dir: str | Path, *, k: int, base: Path = ROOT) -> dict:
    """本案的 raw 臂提示词与统计：快照窗口必须与第二层文档一致（fail-fast）→ 渲染 →
    组装（raw 任务说明 + 原始序列块 + 判读原则 + 回复格式）。"""
    path = Path(cache_dir)
    if not path.is_absolute():
        path = base / path
    f = path / f"{sid}.json"
    if not f.is_file():
        raise ValueError(f"遥测快照缺本案文件：{f}")
    cache = json.loads(f.read_text(encoding="utf-8"))
    doc = inputs.stage2_doc(sid)
    if cache.get("window") != doc["window"] or cache.get("baseline_window") != doc["baseline_window"]:
        raise ValueError("遥测快照窗口与第二层文档不一致：数据面变了，先对齐快照再跑")
    blk = render_raw_block(cache, doc)
    prompt = RAW_PROMPT_HEAD + "\n\n" + blk["text"] + raw_rules(k) + reply_tail(k)
    return {"prompt": prompt, "prompt_chars": len(prompt), "table_chars": blk["chars"],
            "series": blk["series"], "points": blk["points"], "empty": blk["empty"],
            "nonfinite": blk["nonfinite"]}
