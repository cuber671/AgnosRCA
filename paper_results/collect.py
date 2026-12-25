"""把仓库里已有的全部实验结果收进论文指标目录（只读源目录；不读真因、不打印逐案内容）。

四类来源，各用自己的读法取出「逐案最终榜单」，再归到同一个三级分类下：
  基座模型 → 方法 → 变体（思考档 / 载体 / 路由策略 …）→ 运行（文件名 = 原始目录名，可追溯）

  来源                      目录                                              读法
  v1 基线（非 LLM 与 LLM）   outputs/eval-baseline-*、outputs/paper_final_142/   榜单字段 ranking / final_top5 / top5；
                                                                              名字按 v1 评价协议去掉 Pod 后缀；重跑追加的重复记录以后来的为准
  Active-RCA（v1， ours）    outputs/eval-ours-*、eval-gpt56*、eval-claude*     与 v1 打分器同规则：ranked_candidates 的假设编号 →
                                                                              a1_package 里的实体 → 去 Pod 后缀 → 去重
  delta_rca（本文方法）      delta_rca/outputs/stage3_*、ablation_*            记录里的 ranking（已是清单成员名）；ablation_* 是消融运行，按配置里的消融臂归类

收录规则：只收全量 142 案的运行（官方汇总的分母，或没有官方汇总时的记录数）；冒烟 / 探针 / 部分运行不收，索引里列出。
对账：每次运行都用同一把尺子重算 AC@1/3/5，与它自己官方汇总里的命中数逐项比（写在索引的「对账」列）。

用法（相对仓库根）：
  .venv/bin/python delta_rca/paper_results/collect.py            # 只扫描并对账，打印集合级报告
  .venv/bin/python delta_rca/paper_results/collect.py --write    # 重写 runs/ 并重新生成 INDEX.md / index.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.eval.common import _jsonl                                                 # noqa: E402
from delta_rca.eval.stage3_route_eval import _score                                       # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
SCHEMA = "delta_rca.paper_results.run@v2"
N_FULL = 142

# ---------- 名字归一：与 v1 评价协议（scripts/run_eval_30.py 的 strip_service）同一规则 ----------
_POD = re.compile(r"^(?P<base>.+)-[a-z0-9]{1,10}-[a-z0-9]{3,10}$")
_NUM = re.compile(r"^(?P<base>.+)-\d{1,3}$")


def strip_service(name: str) -> str:
    """Pod 名 → 服务名（mysql-0 → mysql；finance-service-65ccd7d489-tds4p → finance-service）。"""
    m = _POD.match(name) or _NUM.match(name)
    return m.group("base") if m else name


# ---------- 三级分类的词表 ----------
BACKBONES: "OrderedDict[str, str]" = OrderedDict([
    ("none", "无底座（统计 / 非 LLM 方法）"),
    ("minimax-m3", "MiniMax-M3"), ("minimax-m3.1-flash", "MiniMax-M3.1-Flash"),
    ("deepseek-v4.1-flash", "DeepSeek-V4.1-Flash"),
    ("qwen3.5-plus", "Qwen3.5-Plus"), ("qwen3.5-flash", "Qwen3.5-Flash"), ("qwen3.5-a3b", "Qwen3.5-A3B"),
    ("qwen3.7-plus", "Qwen3.7-Plus"),
    ("gpt-5.6-terra", "GPT-5.6-Terra"), ("gpt-5.6-luna", "GPT-5.6-Luna"), ("claude-haiku-5.5", "Claude Haiku 5.5"),
])
STATISTICAL = OrderedDict([("baro", "BARO"), ("pyrca", "PyRCA"), ("causalrca", "CausalRCA"), ("microrank", "MicroRank"),
                           ("easyrca", "EasyRCA"), ("tracerca", "TraceRCA"), ("nezha", "Nezha"), ("rcd", "RCD")])
LLM_BASELINES = OrderedDict([("zeroshot", "zero-shot"), ("cot", "CoT prompting"), ("react", "ReAct"), ("mabc", "mABC"),
                             ("microrca-agent", "MicroRCA-Agent"), ("trioxpert", "TrioXpert"), ("fewshot", "few-shot"),
                             ("lats-rca", "LATS-RCA"), ("rclagent", "RCLAgent"), ("decoprca", "DecompRCA")])
FAMILY = OrderedDict([("statistical", "统计方法（非 LLM）"), ("llm-baseline", "LLM 基线"),
                      ("ours-v1", "Active-RCA（v1）"), ("ours", "delta_rca（本方法）")])
METHODS = OrderedDict([(k, (v, "statistical")) for k, v in STATISTICAL.items()]
                      + [(k, (v, "llm-baseline")) for k, v in LLM_BASELINES.items()]
                      + [("active-rca", ("Active-RCA", "ours-v1")), ("delta-rca", ("delta_rca", "ours"))])
LEVELS = OrderedDict([("default", "默认"), ("on", "开思考"), ("off", "显式关思考"), ("low", "低档"), ("max", "max_tokens 上限"),
                      ("suppress", "压到渠道最低档"), ("suppress-2", "压到渠道最低档（第 2 遍）"),
                      ("suppress-3", "压到渠道最低档（第 3 遍）"), ("run-2", "同配置第 2 遍")])

# v1 基线目录名里的「基座 + 档位」记号 → (基座, 档位)
_TOKENS = {
    "m3": ("minimax-m3", "default"), "m3think": ("minimax-m3", "on"), "m3on": ("minimax-m3", "on"),
    "m3off": ("minimax-m3", "off"), "m31f": ("minimax-m3.1-flash", "default"), "m31flash": ("minimax-m3.1-flash", "default"),
    "m31flow": ("minimax-m3.1-flash", "low"), "m31fmax": ("minimax-m3.1-flash", "max"),
    "m31f2": ("minimax-m3.1-flash", "run-2"), "dsflash": ("deepseek-v4.1-flash", "default"),
    "dsoff": ("deepseek-v4.1-flash", "off"), "qwen35plus": ("qwen3.5-plus", "default"), "qwen35flash": ("qwen3.5-flash", "default"),
    "qwen35a3b": ("qwen3.5-a3b", "default"), "qwen37plus": ("qwen3.7-plus", "default"),
    "terra": ("gpt-5.6-terra", "default"), "luna": ("gpt-5.6-luna", "default"),
}
_LEVEL_TOKENS = {"think": "on", "on": "on", "off": "off", "low": "low", "max": "max", "suppress": "suppress",
                 "suppress2": "suppress-2", "suppress3": "suppress-3", "thinkoff": "off"}
_MULTI_TOKEN_METHODS = {("microrca", "agent"): "microrca-agent", ("lats", "rca"): "lats-rca"}
_PF142_BACKBONE = {"minimax-m3": "minimax-m3", "minimax-m3.1-flash": "minimax-m3.1-flash",
                   "deepseek-v4.1-flash": "deepseek-v4.1-flash", "gpt-5.6-terra": "gpt-5.6-terra"}
_PF142_LEVEL = {("minimax-m3.1-flash", "cot"): "max"}       # paper_final_142 里没有原始目录孪生件的运行，档位按 RECORD 记载
_DELTA_MODEL = {"MiniMax-M3": ("minimax-m3", "off"), "MiniMax-M3/none": ("minimax-m3", "off"), "MiniMax-M3/on": ("minimax-m3", "on"),
                "deepseek-flash/none": ("deepseek-v4.1-flash", "off"),
                "qwen3.5-plus-2026-02-15/none": ("qwen3.5-plus", "off"),
                "qwen3.5-flash-2026-02-23/none": ("qwen3.5-flash", "off"),
                # MiniMax-M3.1-Flash 思考关不掉（关→400），正式档位 effort low（2026-12-13 批 flash-两座远征）
                "MiniMax-M3.1-Flash/low": ("minimax-m3.1-flash", "low"),
                # GPT 系中转思考关不干净，suppress = 压到约 1/5 不归零（2026-12-12 批 delta-gpt56-probe）
                "gpt-5.6-terra/suppress": ("gpt-5.6-terra", "suppress"), "gpt-5.6-terra/none": ("gpt-5.6-terra", "suppress")}
_DELTA_POOL = {"m3": "minimax-m3", "m31flash": "minimax-m3.1-flash", "ds": "deepseek-v4.1-flash", "qwen": "qwen3.5-plus",
               "qwen35flash": "qwen3.5-flash", "gpt56": "gpt-5.6-terra"}
# delta_rca 的消融臂（运行配置里的 ablation.arm；mode=rank_only 的零 LLM 出榜归 nofacts）。只认词表，认不出直接报错，不猜
ABLATION_ARMS: "OrderedDict[str, str]" = OrderedDict([
    ("nofacts", "去模型读表判读：零 LLM，直接用上游分数出榜"),
    ("reread", "重读：带第一遍答案把同一份材料再读一遍"),
    ("raw_feed", "原始序列直喂：去代码测量，原始监控序列直接给模型"),
    ("bare_table", "裸表排序：去判读脚手架（判决段 + 判读原则）"),
    ("always_append", "不分流、人人全套栏"),
    ("model_select", "模型自选补栏：采纳为正式方法之前的实验臂"),
    ("verdict_edge", "判决段方向尾巴：采纳之前的实验臂"),
])
_NO_LLM_MODES = ("heuristic", "rank_only")        # 零 LLM 出榜：基座只表示候选池来自哪个底座


def methods_family(method: str) -> str:
    """方法所属的族（statistical / llm-baseline / ours-v1 / ours）。"""
    return METHODS[method][1]


# ---------- 读法 ----------
def _cases_sha256(cases: list[dict]) -> str:
    return hashlib.sha256(json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _ranking_of(rec: dict) -> list[str]:
    rk = rec.get("ranking")
    if not isinstance(rk, list):
        for k in ("final_top5", "top5"):
            if isinstance(rec.get(k), list):
                rk = rec[k]
                break
    return [strip_service(x) for x in (rk or []) if isinstance(x, str)]


def _per_case_records(d: Path, pattern: str) -> list[dict]:
    """逐案式存放的运行（没有 run_records.jsonl）：每个 session-* 目录下按文件名排序的最后一个文件是一条记录。"""
    out = []
    for sess in sorted(d.glob("session-*")):
        files = sorted(sess.glob(pattern))
        if files:
            try:
                out.append(json.loads(files[-1].read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
    return out


def _official(d: Path) -> tuple[list[int] | None, int | None, dict]:
    """官方汇总里的（AC@1/3/5 命中数，分母，标量字段）。没有汇总返回 (None, None, {})。"""
    p = d / "eval_summary.json"
    if not p.exists():
        return None, None, {}
    s = json.loads(p.read_text(encoding="utf-8"))
    for k in ("recall@1/3/5_all", "mean_recall@1/3/5", "recall@1/3/5", "AC@1/3/5"):
        if isinstance(s.get(k), list):
            return [int(x) for x in s[k]], int(s.get("denominator_scored") or 0) or None, _scalars(s)
    a2 = s.get("a2_ranking") or {}
    if a2:
        n = (a2.get("ac@1") or {}).get("n")
        return [(a2.get(k) or {}).get("hits") for k in ("ac@1", "ac@3", "ac@5")], n, _scalars(s)
    return None, None, _scalars(s)


def _scalars(s: dict) -> dict:
    out = {k: v for k, v in s.items() if isinstance(v, (int, float, str, bool)) or v is None}
    for k in ("llm_cost", "llm_tokens"):
        if isinstance(s.get(k), dict):
            out[k] = {kk: vv for kk, vv in s[k].items() if isinstance(vv, (int, float, str))}
    return out


def _v1_ours_entities(rec: dict, d: Path) -> list[str]:
    """Active-RCA 的最终榜单，与 v1 打分器同规则（scripts/run_eval_30.py::score）。"""
    hyp: dict[str, str] = {}
    for run_dir in sorted((d / rec["session_id"]).glob("run*")):
        f = run_dir / "a1_package.json"
        if f.exists():
            try:
                for h in json.loads(f.read_text(encoding="utf-8")).get("hypotheses") or []:
                    e = (h.get("root_cause") or {}).get("entity")
                    if e:
                        hyp[h["hypothesis_id"]] = e
            except (OSError, ValueError):
                pass
            break
    ranked = rec.get("ranked_candidates") or []
    for hid in ranked:                                   # 排除复核的影子假设：实体名编码在编号里
        for prefix in ("XEX-", "XDF-"):
            if str(hid).startswith(prefix) and str(hid) not in hyp:
                hyp[str(hid)] = str(hid)[len(prefix):]
                break
    out: list[str] = []
    for hid in ranked:
        e = hyp.get(hid)
        if e:
            es = strip_service(str(e))
            if es not in out:
                out.append(es)
    return out


def _parse_baseline_name(name: str) -> tuple[str, str, str]:
    """eval-baseline-<方法>[-<基座记号>][-<档位>][-142] → (方法, 基座, 档位)。认不出的记号直接报错。"""
    tokens = name.split("-")[2:]
    if tokens and tokens[-1] == "142":
        tokens = tokens[:-1]
    if tuple(tokens[:2]) in _MULTI_TOKEN_METHODS:
        method, rest = _MULTI_TOKEN_METHODS[tuple(tokens[:2])], tokens[2:]
    else:
        method, rest = ("microrca-agent" if tokens[0] == "mra" else tokens[0]), tokens[1:]
    if method not in METHODS:
        raise ValueError(f"{name}: 认不出方法 {method!r}")
    backbone, level = "none", "default"
    if method in LLM_BASELINES:
        backbone = "minimax-m3"                           # 不写基座 = MiniMax-M3 默认档
    for t in rest:
        if t in _TOKENS:
            backbone, lv = _TOKENS[t]
            level = lv
        elif t in _LEVEL_TOKENS:
            level = _LEVEL_TOKENS[t]
        else:
            raise ValueError(f"{name}: 认不出记号 {t!r}")
    return method, backbone, level


def _parse_ours_name(name: str) -> tuple[str, str, str]:
    """Active-RCA 目录名 → (基座, 变体, 思考档)。

    eval-ours-<基座记号>-<变体…>-142 / eval-gpt56<terra|luna>-<变体…>-142 / eval-claudehaiku55-<变体…>-142。
    变体原样保留目录名里的记号（a2en = EN 载体；gapoff = 关缺口门；low / lowen… = 低档实验；en2 = 第 2 遍）。"""
    tokens = name.split("-")[1:]
    if tokens and tokens[-1] == "142":
        tokens = tokens[:-1]
    if tokens[0] == "claudehaiku55":
        backbone, rest = "claude-haiku-5.5", tokens[1:]
    elif tokens[0] == "ours":
        bb_tok, rest = tokens[1], tokens[2:]
        if bb_tok not in _TOKENS:
            raise ValueError(f"{name}: 认不出基座记号 {bb_tok!r}")
        backbone = _TOKENS[bb_tok][0]
    elif tokens[0].startswith("gpt56"):
        bb_tok, rest = tokens[0][len("gpt56"):], tokens[1:]
        if bb_tok not in _TOKENS:
            raise ValueError(f"{name}: 认不出基座记号 {bb_tok!r}")
        backbone = _TOKENS[bb_tok][0]
    else:
        raise ValueError(f"{name}: 认不出 Active-RCA 目录名")
    level = "default"
    for t in rest:                                      # 思考档记号（thinkoff 等）单独记一栏，变体名里也保留
        if t in _LEVEL_TOKENS:
            level = _LEVEL_TOKENS[t]
    variant = "-".join(rest) or "default"
    return backbone, (variant[:-3] if variant.endswith("142") else variant), level


def _ablation_arm(arm: str) -> str:
    if arm not in ABLATION_ARMS:
        raise ValueError(f"认不出消融臂 {arm!r}（可选 {tuple(ABLATION_ARMS)}）")
    return arm


def _delta_variant(cfg: dict) -> str:
    mode, route, var, call = str(cfg.get("mode") or ""), str(cfg.get("route_policy") or ""), str(cfg.get("variant") or "listwise"), bool(cfg.get("call_errors"))
    arm = (cfg.get("ablation") or {}).get("arm")
    if arm is not None or mode == "rank_only":         # 消融运行：按配置里声明的臂归类
        return f"ablation-{_ablation_arm(arm or 'nofacts')}"
    if mode == "heuristic":
        return "heuristic"
    if mode == "llm":
        base = "call-errors" if call else (f"route-{route}" if route else "plain")
        return base if var == "listwise" else f"{base}-{var}"
    if mode in ("probed_llm", "selective_probed"):
        return "probed" if mode == "probed_llm" else "selective-probed"
    if mode == "selective_llm":
        return "selective-plain"
    if mode == "menu_llm":
        return "menu"
    if mode in ("coarse", "fine", "fine_menu", "hypo_fine", "gap_fine", "causal_fine"):
        return f"two-step-{mode}"
    raise ValueError(f"认不出第三层模式 {mode!r}")


# ---------- 四类来源 ----------
def _item(run, backbone, method, variant, family, source, kind, official, n_official, cases, status, config, **extra):
    return {"run": run, "backbone": backbone, "method": method, "variant": variant, "family": family,
            "source": source, "kind": kind, "official": official, "n_official": n_official, "cases": cases,
            "status": dict(status), "config": config, **extra}


def scan_v1_baselines() -> list[dict]:
    out, excluded = [], []
    for d in sorted((ROOT / "outputs").glob("eval-baseline-*")):
        if (d / "run_records.jsonl").exists():
            recs = _jsonl(d / "run_records.jsonl")
        elif d.is_dir() and list(d.glob("session-*")):
            recs = _per_case_records(d, "rep*.json")      # 逐案式
        else:
            continue
        cases: dict[str, dict] = {}
        for r in recs:                                    # 重跑追加的重复记录以后来的为准
            sid = r.get("session_id") or r.get("session")
            pool = r.get("pool_services")                 # 带候选池的基线（DecompRCA）把池一并冻结，统一尺子才算得出池命中
            cases[sid] = {"session_id": sid, "status": r.get("status"), "ranking": _ranking_of(r),
                          **({"pool_services": [x for x in pool if isinstance(x, str)]} if isinstance(pool, list) else {})}
        official, n_off, cfg = _official(d)
        cl = sorted(cases.values(), key=lambda c: c["session_id"])
        full = (n_off or len(cl)) == N_FULL
        try:
            method, backbone, level = _parse_baseline_name(d.name)
        except ValueError as ex:
            if full:
                raise
            excluded.append({"run": d.name, "source": str(d.relative_to(ROOT)), "n": len(cl), "n_official": n_off})
            continue
        it = _item(d.name, backbone, method, level, METHODS[method][1], str(d.relative_to(ROOT)), "v1-baseline", official, n_off,
                   cl, Counter(c["status"] for c in cl), cfg, full=full)
        (out if full else excluded).append(it)
    return out, excluded


def scan_v1_frozen() -> list[dict]:
    base = ROOT / "outputs/paper_final_142"
    out = []
    for d in sorted(list(base.glob("*/*")) + list((base / "thinking_axis").glob("*/*"))):
        if not (d / "run_records.jsonl").exists():
            continue
        rel = d.relative_to(base)
        recs = _jsonl(d / "run_records.jsonl")
        cases: dict[str, dict] = {}
        for r in recs:
            sid = r.get("session_id") or r.get("session")
            cases[sid] = {"session_id": sid, "status": r.get("status"), "ranking": _ranking_of(r)}
        cl = sorted(cases.values(), key=lambda c: c["session_id"])
        if rel.parts[0] == "statistical":
            backbone, method, level = "none", rel.parts[1], "default"
            if method not in STATISTICAL:
                raise ValueError(f"{rel}: 认不出统计方法 {method!r}")
            official, n_off, cfg = _official(d)
            out.append(_item(f"pf142-statistical-{method}", backbone, method, level, "statistical", str(d.relative_to(ROOT)),
                             "v1-frozen", official, n_off, cl, Counter(c["status"] for c in cl), cfg,
                             full=(n_off or len(cl)) == N_FULL))
            continue
        if rel.parts[0] == "thinking_axis":
            bb_dir, level_tok = rel.parts[1], rel.parts[2].split("-")[-1]
            method = rel.parts[2][: -len(level_tok) - 1]
            level = {"on": "on", "off": "off", "low": "low", "max": "max", "default": "default", "suppress": "suppress"}[level_tok]
        else:
            bb_dir, method, level = rel.parts[0], rel.parts[1], "default"
        backbone = _PF142_BACKBONE[bb_dir]
        if method == "active-rca":
            continue                                      # Active-RCA 的读法不同，统一走 scan_v1_ours 的孪生件
        if rel.parts[0] != "thinking_axis":
            level = _PF142_LEVEL.get((backbone, method), level)
        if method not in METHODS:
            raise ValueError(f"{rel}: 认不出方法 {method!r}")
        official, n_off, cfg = _official(d)
        out.append(_item(f"pf142-{bb_dir}-{rel.name}", backbone, method, level, METHODS[method][1], str(d.relative_to(ROOT)),
                         "v1-frozen", official, n_off, cl, Counter(c["status"] for c in cl), cfg, full=(n_off or len(cl)) == N_FULL))
    return out


def scan_v1_ours() -> tuple[list[dict], list[dict]]:
    full, excluded = [], []
    dirs = []
    for pat in ("eval-ours-*", "eval-gpt56*", "eval-claude*"):
        dirs += [d for d in (ROOT / "outputs").glob(pat)
                 if (d / "run_records.jsonl").exists() or (d.is_dir() and list(d.glob("session-*")))]
    for d in sorted(dirs):
        recs = (_jsonl(d / "run_records.jsonl") if (d / "run_records.jsonl").exists()
                else _per_case_records(d, "run*/run_record.json"))   # 逐案式
        cl = sorted(({"session_id": r["session_id"], "status": r.get("end_to_end"), "ranking": _v1_ours_entities(r, d)} for r in recs),
                    key=lambda c: c["session_id"])
        backbone, variant, level = _parse_ours_name(d.name)
        official, n_off, cfg = _official(d)
        it = _item(d.name, backbone, "active-rca", variant, "ours-v1", str(d.relative_to(ROOT)), "v1-ours", official, n_off, cl,
                   Counter(c["status"] for c in cl), cfg, full=(n_off or len(cl)) == N_FULL, thinking=level)
        (full if it["full"] else excluded).append(it)
    return full, excluded


def scan_delta() -> tuple[list[dict], list[dict]]:
    full, excluded = [], []
    out_root = ROOT / "delta_rca/outputs"
    for d in sorted(list(out_root.glob("stage3_*")) + list(out_root.glob("ablation_*"))):   # 正式运行与消融运行
        if not (d / "run_records.jsonl").exists() or not (d / "config.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        recs = _jsonl(d / "run_records.jsonl")
        if not recs or not isinstance(recs[0].get("ranking"), list):
            continue                                      # 不是第三层终榜产物
        s2 = str(cfg.get("stage2_dir") or "")
        cl = sorted(({"session_id": r["session_id"], "status": r.get("status"), "ranking": list(r.get("ranking") or []),
                      **{k: r.get(k) for k in ("pool_services", "route", "enrichment", "usage", "llm_calls", "prompt_chars") if k in r}}
                     for r in recs), key=lambda c: c["session_id"])
        model = str(cfg.get("model") or "")
        if model in _NO_LLM_MODES:
            pool = re.match(r"stage2_(" + "|".join(_DELTA_POOL) + ")_", s2.split("/")[-1])
            if not pool:
                raise ValueError(f"{d.name}: 零 LLM 运行认不出候选池来自哪个底座（{s2}）")
            backbone, thinking = _DELTA_POOL[pool.group(1)], "off"
        elif model in _DELTA_MODEL:
            backbone, thinking = _DELTA_MODEL[model]
        else:
            raise ValueError(f"{d.name}: 认不出基座 {model!r}")
        variant = _delta_variant(cfg)
        note = f"消融臂：{ABLATION_ARMS[variant[len('ablation-'):]]}" if variant.startswith("ablation-") else ""
        if model == "rank_only":
            note += "；零 LLM，候选池来自该底座的第一层"
        elif model == "heuristic":
            note = "候选池来自该底座的第一层；第三层不调模型"
        it = _item(d.name, backbone, "delta-rca", variant, "ours", str(d.relative_to(ROOT)), "delta", None, None, cl,
                   Counter(c["status"] for c in cl), cfg, full=len(cl) == N_FULL, thinking=thinking,
                   stage2=s2.split("/")[-1], note=note)
        (full if it["full"] else excluded).append(it)
    return full, excluded


def scan() -> tuple[list[dict], list[dict]]:
    """返回 (全量运行, 未收录)。同内容的重复件合并：以原始实验目录为准，其余路径记为别名。"""
    base_full, base_excl = scan_v1_baselines()
    ours_full, ours_excl = scan_v1_ours()
    delta_full, delta_excl = scan_delta()
    excluded = list(base_excl) + list(ours_excl) + list(delta_excl)
    merged: "OrderedDict[tuple, dict]" = OrderedDict()
    for it in sorted(base_full + ours_full + delta_full + scan_v1_frozen(),
                     key=lambda x: {"v1-baseline": 0, "v1-ours": 1, "delta": 2, "v1-frozen": 3}[x["kind"]]):
        if not it["full"]:
            excluded.append({"run": it["run"], "source": it["source"], "n": len(it["cases"]), "n_official": it["n_official"]})
            continue
        key = (it["backbone"], it["method"], _cases_sha256(it["cases"]))
        if key in merged:
            merged[key]["source_aliases"].append(it["source"])
        else:
            it["source_aliases"] = []
            merged[key] = it
    names = Counter(it["run"] for it in merged.values())
    dup = sorted(n for n, c in names.items() if c > 1)
    if dup:
        raise ValueError(f"运行名重复：{dup}")
    return list(merged.values()), excluded


# ---------- 快照 ----------
def snapshot_of(it: dict) -> dict:
    return {
        "schema": SCHEMA, "run": it["run"], "backbone": it["backbone"], "method": it["method"], "variant": it["variant"],
        "family": it["family"], "thinking": it.get("thinking", it["variant"] if it["method"] in LLM_BASELINES else "default"),
        "source": it["source"], "source_aliases": it.get("source_aliases", []), "kind": it["kind"],
        "official": it["official"], "n_official": it["n_official"], "status": it["status"], "config": it["config"],
        "stage2": it.get("stage2"), "note": it.get("note", ""),
        "n": len(it["cases"]), "cases_sha256": _cases_sha256(it["cases"]), "cases": it["cases"],
    }


def rel_path(snap: dict) -> Path:
    return Path(snap["backbone"]) / snap["method"] / snap["variant"] / f"{snap['run']}.json.gz"


def write_all() -> dict:
    full, excluded = scan()
    RUNS.mkdir(exist_ok=True)
    want = set()
    for it in full:
        snap = snapshot_of(it)
        p = RUNS / rel_path(snap)
        want.add(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(snap, ensure_ascii=False, separators=(",", ":")) + "\n"
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(payload.encode("utf-8"), mtime=0))
        tmp.replace(p)
    for old in sorted(RUNS.rglob("*.json*")):             # 清掉不再产生的旧文件（含早期的平铺 .json）
        if old not in want:
            old.unlink()
    for empty in sorted((d for d in RUNS.rglob("*") if d.is_dir()), reverse=True):
        if not any(empty.iterdir()):
            empty.rmdir()
    return write_index(full, excluded)


def load_snapshot(ref: str) -> dict:
    """ref = <基座>/<方法>/<变体>/<运行名>。读入并核对内容指纹。"""
    path = RUNS / f"{ref}.json.gz"
    if not path.exists():
        raise FileNotFoundError(f"没有冻结材料：{path}")
    snap = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    if snap.get("schema") != SCHEMA:
        raise ValueError(f"{ref} 的 schema 不是 {SCHEMA!r}")
    if snap["cases_sha256"] != _cases_sha256(snap["cases"]):
        raise ValueError(f"{ref} 的内容指纹不符（cases 被改过）")
    return snap


def all_snapshots() -> list[dict]:
    out = []
    for p in sorted(RUNS.rglob("*.json.gz")):
        out.append(load_snapshot(str(p.relative_to(RUNS))[: -len(".json.gz")]))
    return out


def ref_of(snap: dict) -> str:
    return f"{snap['backbone']}/{snap['method']}/{snap['variant']}/{snap['run']}"


# ---------- 指标与对账 ----------
def load_gt() -> dict[str, str]:
    from delta_rca.paper_results.compute import load_gt
    return load_gt()


def metrics_of(snap: dict, gt: dict[str, str]) -> dict:
    """与 delta_rca 日常评价同一把尺子（eval/stage3_route_eval._score）：AC@1/3/5、MRR@5。"""
    recs = [c for c in snap["cases"] if c["session_id"] in gt]
    sc = _score(recs, gt)
    return {"n": sc["n"], "ac@1": sc["ac@1"], "ac@3": sc["ac@3"], "ac@5": sc["ac@5"], "mrr@5": sc["mrr@5"],
            "ac@1_rate": sc["ac@1_rate"], "ac@3_rate": sc["ac@3_rate"], "ac@5_rate": sc["ac@5_rate"]}


def reconcile(m: dict, snap: dict) -> str:
    off = snap.get("official")
    if not off:
        return "无官方汇总"
    mine = [m["ac@1"], m["ac@3"], m["ac@5"]]
    return "与官方一致" if mine == [int(x) for x in off] else f"不一致（重算 {mine}，官方 {off}）"


# ---------- 索引 ----------
def _order(snap: dict) -> tuple:
    fam = list(FAMILY).index(snap["family"])
    methods = [k for k, v in METHODS.items() if v[1] == snap["family"]]
    return (list(BACKBONES).index(snap["backbone"]), fam, methods.index(snap["method"]), snap["variant"], snap["run"])


def _variant_label(snap: dict) -> str:
    if snap["method"] in STATISTICAL:
        return "—"
    if snap["method"] in LLM_BASELINES:
        return LEVELS.get(snap["variant"], snap["variant"])
    return snap["variant"]


def build_rows(full: list[dict]) -> list[dict]:
    """每次全量运行一行：分类、重算指标、对账。"""
    gt = load_gt()
    rows = []
    for it in full:
        snap = snapshot_of(it)
        m = metrics_of(snap, gt)
        rows.append({"ref": ref_of(snap), "backbone": snap["backbone"], "backbone_name": BACKBONES[snap["backbone"]],
                     "method": snap["method"], "method_name": METHODS[snap["method"]][0], "family": snap["family"],
                     "variant": snap["variant"], "variant_name": _variant_label(snap), "run": snap["run"], "source": snap["source"],
                     "source_aliases": snap["source_aliases"], "stage2": snap.get("stage2"), **m,
                     "official": snap["official"], "reconcile": reconcile(m, snap),
                     "cases_sha256": snap["cases_sha256"][:12]})
    rows.sort(key=lambda r: (_order({"backbone": r["backbone"], "method": r["method"], "family": r["family"], "variant": r["variant"], "run": r["run"]})))
    return rows


def write_index(full: list[dict], excluded: list[dict]) -> dict:
    rows = build_rows(full)
    excl = [{"run": it["run"], "source": it["source"], "n": it.get("n") or len(it.get("cases") or []),
             "n_official": it.get("n_official")} for it in sorted(excluded, key=lambda x: x["source"])]
    summary = {"schema": "delta_rca.paper_results.index@v1", "n_runs": len(rows), "n_excluded": len(excl),
               "reconcile": dict(Counter(r["reconcile"] if r["reconcile"] in ("与官方一致", "无官方汇总") else "不一致" for r in rows))}
    (HERE / "index.json").write_text(json.dumps({**summary, "runs": rows, "excluded": excl}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def cell(r, k):                                    # 百分比直接按案数 ÷ 分母算，不对取过 4 位的比率二次取整
        return f"{r[k]}（{100 * r[k] / r['n']:.1f}%）"
    md = ["# 实验结果索引（自动生成，勿手改；`collect.py --write` 重写）", "",
          f"全量 142 案的运行 **{len(rows)}** 次，按 **基座模型 → 方法 → 变体** 排列；未收录（冒烟 / 探针 / 部分运行）{len(excl)} 个，见文末。",
          "", "口径：AC@k = 真因在最终榜单前 k 名的案数（分母 142）；MRR@5 = 命中名次倒数的均值（未命中计 0）。"
          "所有方法用同一把尺子重算；「对账」列是重算结果与该运行自己官方汇总的比较。", ""]
    by_bb: "OrderedDict[str, list]" = OrderedDict()
    for r in rows:
        by_bb.setdefault(r["backbone"], []).append(r)
    for bb, rs in by_bb.items():
        md += [f"## {BACKBONES[bb]}", ""]
        fam: "OrderedDict[str, list]" = OrderedDict()
        for r in rs:
            fam.setdefault(r["family"], []).append(r)
        for f, frs in fam.items():
            md += [f"### {FAMILY[f]}", "", "| 方法 | 变体 | 运行 | AC@1 | AC@3 | AC@5 | MRR@5 | 对账 | 来源 |", "|---|---|---|---|---|---|---|---|---|"]
            for r in frs:
                src = r["source"] + (f"（另 {len(r['source_aliases'])} 处副本）" if r["source_aliases"] else "")
                md.append(f"| {r['method_name']} | {r['variant_name']} | `{r['run']}` | {cell(r, 'ac@1')} | {cell(r, 'ac@3')} | "
                          f"{cell(r, 'ac@5')} | {r['mrr@5']:.3f} | {r['reconcile']} | `{src}` |")
            md.append("")
    md += ["## 未收录（不是全量 142 案：冒烟 / 探针 / 部分运行 / 对照子集）", "", "| 目录 | 案数 |", "|---|---|"]
    md += [f"| `{e['source']}` | {e['n']} |" for e in excl]
    (HERE / "INDEX.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def check() -> int:
    """目录里的冻结材料与索引，是否等于「现在从源目录重新采集」的结果。不一致即退出码 1。"""
    full, _ = scan()
    want = {rel_path(snap): snap for snap in (snapshot_of(it) for it in full)}
    have = {p.relative_to(RUNS) for p in RUNS.rglob("*.json.gz")}
    bad = 0
    for p in sorted(set(want) - have):
        print(f"[collect-check] 缺冻结材料：{p}")
        bad += 1
    for p in sorted(have - set(want)):
        print(f"[collect-check] 多出的旧文件：{p}")
        bad += 1
    for p, snap in sorted(want.items()):
        if p in have and json.loads(gzip.decompress((RUNS / p).read_bytes()).decode("utf-8")) != snap:
            print(f"[collect-check] 冻结材料与源目录不一致：{p}")
            bad += 1
    if (HERE / "index.json").exists():
        old = json.loads((HERE / "index.json").read_text(encoding="utf-8"))
        gt = load_gt()
        rows = {}
        for it in full:
            snap = snapshot_of(it)
            rows[ref_of(snap)] = {**metrics_of(snap, gt), "reconcile": reconcile(metrics_of(snap, gt), snap),
                                  "cases_sha256": snap["cases_sha256"][:12]}
        now_rows = {r["ref"]: r for r in old["runs"]}
        for ref, r in rows.items():
            cur = now_rows.get(ref)
            if cur is None or any(cur.get(k) != v for k, v in r.items()):
                print(f"[collect-check] 索引与重算不一致：{ref}（跑 collect.py --write）")
                bad += 1
        if len(old["runs"]) != len(rows) or old["n_excluded"] != len(_):
            print(f"[collect-check] 索引条数与现在不同：索引 {len(old['runs'])} / 现在 {len(rows)}（跑 collect.py --write）")
            bad += 1
    print(f"[collect-check] {'目录与源一致' if not bad else str(bad) + ' 处不一致'}（{len(want)} 次运行）")
    return 1 if bad else 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="重写 runs/ 并重新生成索引")
    ap.add_argument("--check", action="store_true", help="核对目录里的冻结材料与索引是否等于现在重新采集的结果")
    a = ap.parse_args(argv)
    if a.check:
        sys.exit(check())
    if a.write:
        s = write_all()
        print(f"[collect] 已写入 runs/：{s['n_runs']} 次运行；未收录 {s['n_excluded']} 个；对账 {s['reconcile']}")
        return
    full, excluded = scan()
    gt = load_gt()
    rec: Counter = Counter()
    bad = []
    for it in full:
        snap = snapshot_of(it)
        r = reconcile(metrics_of(snap, gt), snap)
        bucket = r if r in ("与官方一致", "无官方汇总") else "不一致"
        rec[bucket] += 1
        if bucket == "不一致":
            bad.append((snap["run"], r))
    print(f"[collect] 全量运行 {len(full)} 次（{dict(Counter(it['kind'] for it in full))}）；未收录 {len(excluded)} 个")
    print(f"[collect] 对账：{dict(rec)}")
    for name, r in bad:
        print(f"   ✗ {name}: {r}")


if __name__ == "__main__":
    main()
