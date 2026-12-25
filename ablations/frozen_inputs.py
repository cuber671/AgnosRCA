"""消融实验的固定输入（delta_rca/ablations；零 LLM、零 GT；终端只出计数与指纹，不出案号、服务名与原文）。

消融的每一臂都要和正式方法看到同一份输入，臂与臂之间的差别只能来自被消融的那一个部件。这里把正式方法的归档运行
实际发给模型的东西钉成一份清单，跑消融前先按清单核对，任何一项不符即报错：

  1. 第二层产物（每案「只摆事实」表的原料）：按逐案内容指纹钉住源目录里的原文件，不复制；
  2. 第 10 列起的追加栏（branch_cells）：取自归档运行逐案落盘的栏内容——跑消融时重放，不现采
     （数据面会变，现采的栏与归档对不上；见 README「是否替换为正式版本」一节的核对）；
  3. 分流（route / enrichment / state_event_services）：与按第二层产物重算的结果逐案一致；
  4. 目录、接入事实、告警包、上游产物（第一层产物、第二层取数缓存）、模型可见文本（判读原则 / 回复格式 /
     各栏图例）与运行时代码的内容指纹。

冻结时的核对（不过即报错，不写清单）：
  - 各次正式运行的配置相同（用时除外），案号集合与第二层产物一致；
  - 正式运行之间逐案送给模型的东西相同（追加栏、分流、提示词与表的字符数、k、回复格式、行序）；
  - 用「第二层产物 + 归档追加栏」重建的表与提示词，字符数与归档逐案相同（重放可逐字节复现）。

「不分流、全案加栏」那一臂还需要正式运行没采过的栏（只加告警规则名的案缺三模态，只加三模态的案缺告警规则名），
由 collect-supplement 只读采一次、单独落盘、指纹记进清单；跑的时候同样重放，不现采。采集时数查询失败次数：
运行时取数对失败是静默跳过的，有失败就不落盘。

用法（相对仓库根）：
  .venv/bin/python delta_rca/ablations/frozen_inputs.py freeze \\
      --stage2 delta_rca/outputs/<第二层目录> --run delta_rca/outputs/<正式运行> [--run …] \\
      --adapter delta_rca/configs/<目录> --out delta_rca/ablations/<清单>.json [--expect-n <案数>]
  .venv/bin/python delta_rca/ablations/frozen_inputs.py check --inputs delta_rca/ablations/<清单>.json
  .venv/bin/python delta_rca/ablations/frozen_inputs.py collect-supplement \\
      --inputs delta_rca/ablations/<清单>.json --out delta_rca/outputs/<补采文件>.json [--workers 4]

批次记录：尚未写进 README。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import DEFAULT_ADAPTER_PATH, DEFAULT_PLUMBING_PATH, load_adapter   # noqa: E402
from delta_rca.policy import DEFAULT_GUARDRAILS                                                   # noqa: E402
from delta_rca.stage1_nomination.statistical import _guard_out                                     # noqa: E402
from delta_rca.stage3_rerank import metric_sweep as M                                              # noqa: E402
from delta_rca.stage3_rerank import routing as R                                                   # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                       # noqa: E402
    DEFAULT_PROMPT_VARIANT, append_model_families_table, append_verdict_block, build_rerank_prompt, build_rerank_table, evidence_rules, reply_tail,
)

MANIFEST_SCHEMA = "delta_rca.ablations.frozen_inputs@v1"
SUPPLEMENT_SCHEMA = "delta_rca.ablations.frozen_supplement@v1"
ROUTES = (R.ROUTE_STATE_EVENT, R.ROUTE_NO_STATE_EVENT)
# 现行主方法的两个分支扩展
FORMAL_ENRICHMENTS = (R.ENRICH_ALERT_RULES, R.ENRICH_MULTIMODAL)
# 补采文件认定「是对着这份清单采的」所用的两项指纹
SUPPLEMENT_SOURCE_KEYS = ("stage2_docs", "branch_cells")
# 归档运行里「送给模型的东西」：正式运行之间逐案必须相同
MODEL_VISIBLE_KEYS = ("branch_cells", "route", "enrichment", "state_event_services",
                      "prompt_chars", "table_chars", "k", "variant", "table_order")
# 正式运行配置里逐项相同的字段
RUN_CONFIG_KEYS = ("stage2_dir", "mode", "model", "variant", "table_order", "route_policy", "sweep_dedup", "k")
# 运行时算法代码：跑消融前再核一遍，改过一个字即报错（重放能否逐字节复现，靠的就是这些文件没变）
RUNTIME_CODE = ("delta_rca/adapter.py", "delta_rca/policy.py", "delta_rca/stage1_nomination/*.py",
                "delta_rca/stage2_distill/*.py", "delta_rca/stage3_rerank/*.py")
# 第二层运行配置里指向的上游产物：步骤消融（第一、二层）要用的那几份
UPSTREAM_KEYS = ("stage1_dir", "telemetry_cache")
# 核对失败时最多列几处不同
MAX_DIFF_LISTED = 12


# ---------- 指纹 ----------

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _digest_rows(rows: dict[str, bytes]) -> str:
    """{案号: 内容} → 一枚指纹：逐案先散列，按案号排序串起来再散列。清单里只放这一枚，不放逐案内容。"""
    h = hashlib.sha256()
    for sid in sorted(rows):
        h.update(f"{sid}:{_sha(rows[sid])}\n".encode("utf-8"))
    return h.hexdigest()


def _digest_dir(path: Path) -> str:
    """目录下全部 session-*.json 原字节的指纹（只钉逐案产物；目录里的汇总与报告不钉）。"""
    files = sorted(path.glob("session-*.json"))
    if not files:
        raise ValueError(f"目录里没有逐案产物（session-*.json）：{path}")
    return _digest_rows({p.stem: p.read_bytes() for p in files})


def _code_digests() -> dict[str, str]:
    out: dict[str, str] = {}
    for pattern in RUNTIME_CODE:
        for p in sorted(ROOT.glob(pattern)):
            out[p.relative_to(ROOT).as_posix()] = _sha(p.read_bytes())
    return out


def _text_fingerprints() -> dict[str, str]:
    """模型可见文本的指纹（sha256 前 12 位，与单测里的锁同口径）：判读原则、回复格式、各追加栏的图例。
    图例里的平滑秒数由接入事实声明的对比窗推出，不写死。"""
    k = DEFAULT_GUARDRAILS.top_k
    span = M.smoothing_span()
    return {
        "rules": _sha(evidence_rules(k).encode("utf-8"))[:12],
        "reply_tail": _sha(reply_tail(k, DEFAULT_PROMPT_VARIANT).encode("utf-8"))[:12],
        "rule_legend": _sha((R.RULE_HEAD + R._RULE_LEGEND).encode("utf-8"))[:12],
        "multimodal_legend": _sha(R.multimodal_legend(span).encode("utf-8"))[:12],
        "sweep_legend": _sha((R.SWEEP_HEAD + R.sweep_legend(span)).encode("utf-8"))[:12],
        "log_legend": _sha((R.LOG_SUMMARY_HEAD + R._LOG_SUMMARY_LEGEND).encode("utf-8"))[:12],
    }


def _alert_bundles(sessions_dir: Path, ids: list[str], suffix: str) -> dict[str, bytes]:
    return {sid: (sessions_dir / sid / f"{sid}{suffix}").read_bytes() for sid in ids}


# ---------- 读归档、核对、出清单 ----------

@dataclass
class Archived:
    """一次已归档的正式运行：配置、逐案归档文档（含落盘的追加栏）与它读的那份第二层产物（原字节）。"""
    name: str
    config: dict
    stage2: dict[str, bytes]
    docs: dict[str, dict]


def _rel(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


def _load_archived(stage2_dir: Path, run_dir: Path, base: Path) -> Archived:
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"不是一次完整的第三层运行（缺 config.json）：{run_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("mode") != "llm" or not cfg.get("route_policy"):
        raise ValueError(f"只适用于一次过堂且带 --route-policy 的运行：{run_dir}")
    s2 = {p.stem: p.read_bytes() for p in sorted(stage2_dir.glob("session-*.json"))}
    files = sorted(run_dir.glob("session-*.json"))
    if not s2 or not files:
        raise ValueError(f"第二层产物或归档运行里没有逐案文件：{stage2_dir}（{len(s2)} 案）、{run_dir}（{len(files)} 案）")
    if [p.stem for p in files] != sorted(s2):
        raise ValueError(f"归档运行与第二层产物的案号集合不一致：{run_dir} {len(files)} 案，{stage2_dir} {len(s2)} 案")
    docs: dict[str, dict] = {}
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        missing = [k for k in MODEL_VISIBLE_KEYS if k not in d]
        if missing:
            raise ValueError(f"归档逐案文档缺字段 {missing}（须是带 --route-policy 的运行）：{run_dir}")
        docs[p.stem] = d
    return Archived(name=_rel(run_dir, base), config=cfg, stage2=s2, docs=docs)


def collect_facts(
    stage2_dir: Path, run_dirs: list[Path], adapter_path: Path | None, sessions_dir: Path,
    *, base: Path = ROOT, expect_n: int = 0,
) -> tuple[dict, list[Archived]]:
    """按源文件的现状算出清单的全部内容，冻结前的核对不过即抛错（只出计数）。
    freeze 写下它；check / 跑消融前重算一遍再与清单比对。"""
    if not run_dirs:
        raise ValueError("至少给一次正式运行（--run）")
    archived = [_load_archived(stage2_dir, d, base) for d in run_dirs]
    head = archived[0]
    ids = sorted(head.docs)
    if expect_n and len(ids) != expect_n:
        raise ValueError(f"案数与预期不符：{len(ids)}（预期 {expect_n}）")
    for other in archived[1:]:
        if other.stage2 != head.stage2:
            raise ValueError(f"归档运行读到的第二层产物不是同一份：{other.name} 对 {head.name}")
        cfg_diff = [k for k in RUN_CONFIG_KEYS if head.config.get(k) != other.config.get(k)]
        if cfg_diff:
            raise ValueError(f"正式运行的配置不同（{cfg_diff}）：{other.name} 对 {head.name}")
        if head.config.get("route_policy") != "model_select":
            n_diff = sum(1 for sid in ids for k in MODEL_VISIBLE_KEYS if head.docs[sid].get(k) != other.docs[sid].get(k))
            if n_diff:
                raise ValueError(f"正式运行之间送给模型的内容不一致：{other.name} 对 {head.name}，{n_diff} 处")
        # model_select 策略：点名是模型输出、提示词构造的一部分，两跑合法不同——逐跑自洽校验见下方 replay

    adapter_file = Path(adapter_path) if adapter_path is not None else DEFAULT_ADAPTER_PATH
    if not adapter_file.is_absolute():
        adapter_file = base / adapter_file
    adp = load_adapter(adapter_file)
    docs = {sid: json.loads(b) for sid, b in head.stage2.items()}
    split: Counter = Counter()
    route_bad = replay_bad = 0
    p_total = t_total = 0
    policy = head.config["route_policy"]
    for sid in ids:
        d = head.docs[sid]
        info = R.classify_structure(docs[sid])
        route_bad += (info["route"] != d["route"] or info["state_event_services"] != d["state_event_services"]
                      or R.enrichment_for(info["route"], policy) != d["enrichment"])
        if d.get("enrichment") == "model_select":      # 两段式主方法：按归档点名重建（wanted 与四栏都在归档里）
            bc = d["branch_cells"]
            tbl = append_verdict_block(
                append_model_families_table(
                    build_rerank_table(docs[sid], order=d["table_order"]), docs[sid],
                    wanted=(d.get("wanted") or "").split(",") if d.get("wanted") else [],
                    rule_cells=bc.get("rule_cells"), sweep_cells=bc.get("sweep_cells"),
                    log_cells=bc.get("log_cells"), call_cells=bc.get("call_cells"),
                ), docs[sid], order=d["table_order"],
            )
        else:
            tbl = append_verdict_block(                # 判决段 2026-12-11 并入主方法：正式归档的字符数含判决段
                build_rerank_table(docs[sid], order=d["table_order"], branch_cells=d["branch_cells"]),
                docs[sid], order=d["table_order"],
            )
        replay_bad += (len(build_rerank_prompt(tbl["text"], k=int(d["k"]), variant=d["variant"])) != d["prompt_chars"]
                       or tbl["chars"] != d["table_chars"])
        split[info["route"]] += 1
        p_total += int(d["prompt_chars"])
        t_total += int(d["table_chars"])
    if route_bad:
        raise ValueError(f"落盘的分流与按第二层产物重算不一致：{route_bad} 案")
    if replay_bad:
        raise ValueError(f"用第二层产物与归档追加栏重建的表 / 提示词与归档字符数不一致：{replay_bad} 案")

    upstream: dict[str, str] = {}
    s2_cfg_path = stage2_dir / "config.json"
    s2_cfg = json.loads(s2_cfg_path.read_text(encoding="utf-8")) if s2_cfg_path.is_file() else {}
    for key in UPSTREAM_KEYS:
        if s2_cfg.get(key):
            up = Path(s2_cfg[key])
            upstream[key] = _digest_dir(up if up.is_absolute() else base / up)
    facts = {
        "schema": MANIFEST_SCHEMA,
        "n_cases": len(ids),
        "stage2_dir": _rel(stage2_dir, base),
        "runs": [a.name for a in archived],
        "adapter_path": _rel(adapter_file, base),
        "sessions_dir": _rel(sessions_dir, base),
        "run_config": {k: head.config.get(k) for k in RUN_CONFIG_KEYS if k != "stage2_dir"},
        "split": {rt: split.get(rt, 0) for rt in ROUTES},
        "prompt_chars_total": p_total,
        "table_chars_total": t_total,
        "adapter_fingerprint": adp.telemetry_fingerprint,
        "text_fingerprints": _text_fingerprints(),
        "digests": {
            "stage2_docs": _digest_rows(head.stage2),
            "branch_cells": _digest_rows({sid: _canon(head.docs[sid]["branch_cells"]) for sid in ids}),
            "alert_bundles": _digest_rows(_alert_bundles(sessions_dir, ids, adp.alerts.bundle_suffix)),
            "adapter_yaml": _sha(adapter_file.read_bytes()),
            "plumbing_yaml": _sha(DEFAULT_PLUMBING_PATH.read_bytes()),
            "code": _code_digests(),
            "upstream": upstream,
        },
    }
    return facts, archived


def _diff_paths(got, want, prefix: str = "") -> list[str]:
    """两份清单内容不同的叶子项。"""
    out: list[str] = []
    if isinstance(got, dict) and isinstance(want, dict):
        for key in sorted(set(got) | set(want)):
            out += _diff_paths(got.get(key), want.get(key), f"{prefix}{key}/")
    elif got != want:
        out.append(prefix.rstrip("/") or "(根)")
    return out


@dataclass
class FrozenInputs:
    """核对通过的固定输入：逐案取第二层产物、归档追加栏与分流元信息；清单里带补采栏时一并读入。"""
    manifest: dict
    archived: list[Archived]
    docs: dict[str, dict]
    supplement: dict | None

    @property
    def session_ids(self) -> list[str]:
        return sorted(self.docs)

    def stage2_doc(self, sid: str) -> dict:
        return self.docs[sid]

    def branch_cells(self, sid: str) -> dict:
        """正式运行当时送给模型的追加栏（原样，可直接作 branch_cells 重放）。"""
        return self.archived[0].docs[sid]["branch_cells"]

    def route_info(self, sid: str) -> dict:
        """分流元信息，与 run_stage3_case 的 route_info 同形：结构按第二层产物重算，策略与扩展取自归档。"""
        d = self.archived[0].docs[sid]
        return {**R.classify_structure(self.docs[sid]), "policy": self.manifest["run_config"]["route_policy"],
                "enrichment": d["enrichment"]}

    def archived_chars(self, sid: str) -> tuple[int, int]:
        """正式运行当时的（提示词字符数, 表字符数）：消融开关关着时重建结果须与之逐案相同。"""
        d = self.archived[0].docs[sid]
        return int(d["prompt_chars"]), int(d["table_chars"])

    def supplement_cells(self, sid: str) -> dict:
        """正式运行没采过的那一类栏（「不分流、全案加栏」用）；清单里没有补采栏即报错。"""
        if self.supplement is None:
            raise ValueError("清单里没有补采栏（先跑 collect-supplement）")
        return self.supplement["cases"][sid]


def load_frozen_inputs(manifest_path: Path, *, need_supplement: bool = False, base: Path = ROOT) -> FrozenInputs:
    """读清单并按它核对源文件，任何一项不符即报错。need_supplement=True 时清单里必须带补采栏。"""
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if man.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"不是固定输入清单：{manifest_path}")
    facts, archived = collect_facts(
        base / man["stage2_dir"], [base / p for p in man["runs"]],
        (base / man["adapter_path"]) if man["adapter_path"] else None,
        base / man["sessions_dir"], base=base, expect_n=int(man["n_cases"]),
    )
    drifted = _diff_paths(facts, {k: man.get(k) for k in facts})        # 只比清单自己记下的项（冻结日期与补采栏另算）
    if drifted:
        more = f" 等 {len(drifted)} 项" if len(drifted) > MAX_DIFF_LISTED else ""
        raise ValueError(f"源文件与固定输入清单不符（变了的项）：{drifted[:MAX_DIFF_LISTED]}{more}")
    sup = _load_supplement(man, base)
    if need_supplement and sup is None:
        raise ValueError(f"清单里没有补采栏（全案加栏那一臂需要；先跑 collect-supplement）：{manifest_path}")
    return FrozenInputs(manifest=man, archived=archived,
                        docs={sid: json.loads(b) for sid, b in archived[0].stage2.items()}, supplement=sup)


def _load_supplement(man: dict, base: Path = ROOT) -> dict | None:
    """读补采文件并核两件事：文件指纹与清单相同（采完没被改过）；它是对着这份清单的两项指纹采的。"""
    ref = man.get("supplement")
    if not ref:
        return None
    path = base / ref["path"]
    raw = path.read_bytes()
    if _sha(raw) != ref["sha256"]:
        raise ValueError(f"补采文件与清单里的指纹不符（采完之后被改过）：{path}")
    sup = json.loads(raw)
    if sup.get("schema") != SUPPLEMENT_SCHEMA or sup.get("source") != {k: man["digests"][k] for k in SUPPLEMENT_SOURCE_KEYS}:
        raise ValueError(f"补采文件不是对着这份清单采的：{path}")
    return sup


# ---------- 补采「不分流、全案加栏」缺的栏 ----------

class _CountedProm:
    """Prometheus 只读客户端的外壳：属性与调用原样转发，只数范围查询的次数与失败次数。
    运行时取数对失败是静默跳过的（盲扫查询失败就跳过这条序列），这里不改行为，只在外面记一笔。"""

    def __init__(self, inner):
        self._inner, self._lock = inner, threading.Lock()
        self.calls = self.failed = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def query_range(self, *args, **kwargs):
        with self._lock:
            self.calls += 1
        try:
            return self._inner.query_range(*args, **kwargs)
        except Exception:
            with self._lock:
                self.failed += 1
            raise


class _CountedEs:
    """ES 只读客户端的外壳：同上，数 _request 的次数；抛错或状态码不是 200 都记一次失败。"""

    def __init__(self, inner):
        self._inner, self._lock = inner, threading.Lock()
        self.calls = self.failed = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _request(self, *args, **kwargs):
        with self._lock:
            self.calls += 1
        try:
            res = self._inner._request(*args, **kwargs)
        except Exception:
            with self._lock:
                self.failed += 1
            raise
        if not (isinstance(res, tuple) and res and res[0] == 200):
            with self._lock:
                self.failed += 1
        return res


def live_collector(adapter_path: Path | None, sessions_dir: Path, *, sweep_dedup: str, prom, es):
    """与驱动同一入口（routing.collect_branch_cells，经 eval/repro_check.rebuild_cells）只读采栏。"""
    from delta_rca.eval.repro_check import rebuild_cells

    adp = load_adapter(adapter_path)
    members, roles, _, deps = adp.load_inventory()
    excl_raw = M.covered_in_table_raw_metrics(adp) if sweep_dedup == "catalog" else None

    def collect(enrichment: str, doc: dict) -> dict | None:
        return rebuild_cells(doc, enrichment, sessions_dir=sessions_dir, adp=adp, members=members, roles=roles,
                             deps=deps, prom=prom, es=es, excl_raw=excl_raw, sweep_dedup=sweep_dedup)
    return collect


def collect_supplement(
    inputs: FrozenInputs, *, sweep_dedup: str, collect, drift_check: bool = True, workers: int = 1,
) -> dict:
    """为「不分流、全案加栏」补齐正式运行没采过的栏，逐案返回与 branch_cells 同形的字典。
    只加告警规则名的案补采三模态，只加三模态的案补采告警规则名。
    另把本案归档的那类栏重采一遍作核对：告警规则名只由告警包决定，重采必须与归档相同（不同即报错）；
    三模态重采与归档是否相同只计数（drift_check），说明补采时数据面与归档时是否一致。"""
    if sweep_dedup not in M.SWEEP_DEDUP_MODES:
        raise ValueError(f"未知盲扫去重口径：{sweep_dedup!r}（可选 {M.SWEEP_DEDUP_MODES}）")

    def one(sid: str) -> tuple[str, dict, tuple[str, bool] | None]:
        doc = inputs.stage2_doc(sid)
        archived = inputs.branch_cells(sid)
        kind = archived["enrichment"]
        if kind not in FORMAL_ENRICHMENTS:
            raise ValueError(f"正式运行的分支扩展不是现行主方法的两种之一：{kind!r}")
        want = R.ENRICH_MULTIMODAL if kind == R.ENRICH_ALERT_RULES else R.ENRICH_ALERT_RULES
        cells = collect(want, doc)
        if not cells or cells.get("enrichment") != want:
            raise ValueError(f"补采的栏类型不对：要 {want!r}，采到 {(cells or {}).get('enrichment')!r}")
        again = collect(kind, doc) if (kind == R.ENRICH_ALERT_RULES or drift_check) else None
        return sid, cells, (None if again is None else (kind, again == archived))

    cells_by_sid: dict[str, dict] = {}
    recheck: dict[str, list[int]] = {kind: [0, 0] for kind in FORMAL_ENRICHMENTS}      # [与归档相同, 不同]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for fut in as_completed([ex.submit(one, sid) for sid in inputs.session_ids]):
            sid, cells, check = fut.result()
            cells_by_sid[sid] = cells
            if check is not None:
                recheck[check[0]][0 if check[1] else 1] += 1
    if recheck[R.ENRICH_ALERT_RULES][1]:
        raise ValueError(f"告警规则名重采与归档不一致：{recheck[R.ENRICH_ALERT_RULES][1]} 案（告警包或代码与冻结时不同）")

    def _count(kind: str) -> dict:
        same, differ = recheck[kind]
        return {"n": same + differ, "same": same}

    return {
        "cases": cells_by_sid,
        "kinds": {kind: sum(1 for v in cells_by_sid.values() if v["enrichment"] == kind) for kind in FORMAL_ENRICHMENTS},
        "recheck": {R.ENRICH_ALERT_RULES: _count(R.ENRICH_ALERT_RULES),
                    R.ENRICH_MULTIMODAL: _count(R.ENRICH_MULTIMODAL) if drift_check else None},
    }


def build_supplement(inputs: FrozenInputs, result: dict, *, sweep_dedup: str, queries: dict) -> dict:
    """补采文件的内容（清单里只记它的指纹与计数，逐案栏内容留在 outputs/ 下的这个文件里）。"""
    return {
        "schema": SUPPLEMENT_SCHEMA,
        "collected_at": date.today().isoformat(),
        "source": {k: inputs.manifest["digests"][k] for k in SUPPLEMENT_SOURCE_KEYS},
        "sweep_dedup": sweep_dedup,
        "n_cases": len(result["cases"]),
        "kinds": result["kinds"],
        "queries": queries,
        "recheck": result["recheck"],
        "cases": {sid: result["cases"][sid] for sid in sorted(result["cases"])},
    }


# ---------- 命令行 ----------

def _summary(facts: dict) -> str:
    rc = facts["run_config"]
    sp = facts["split"]
    tf = facts["text_fingerprints"]
    return (f"案数 {facts['n_cases']}；正式运行 {len(facts['runs'])} 次；分流 有事件 {sp[R.ROUTE_STATE_EVENT]} / "
            f"无事件 {sp[R.ROUTE_NO_STATE_EVENT]}；提示词 {facts['prompt_chars_total']:,} 字符、表 {facts['table_chars_total']:,} 字符；"
            f"策略 {rc['route_policy']}、盲扫去重 {rc['sweep_dedup']}、k={rc['k']}、回复格式 {rc['variant']}、行序 {rc['table_order']}；"
            f"目录指纹 {facts['adapter_fingerprint']}；判读原则 {tf['rules']}；回复尾 {tf['reply_tail']}；"
            f"三模态图例 {tf['multimodal_legend']}；运行时代码文件 {len(facts['digests']['code'])} 个")


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="核对并写清单")
    f.add_argument("--stage2", required=True, help="第二层产物目录（相对仓库根）")
    f.add_argument("--run", action="append", required=True, help="正式方法的归档运行（可给多次；第 1 次作重放来源）")
    f.add_argument("--adapter", default="", help="正式运行所用目录（空=默认目录）")
    f.add_argument("--sessions-dir", default="data/sessions")
    f.add_argument("--out", required=True, help="清单路径（相对仓库根，须在 delta_rca/ablations/ 下）")
    f.add_argument("--expect-n", type=int, default=0, help="预期的案数（0=不核）")
    f.add_argument("--force", action="store_true", help="清单已存在时覆盖（新清单不带补采栏）")
    c = sub.add_parser("check", help="按清单复核源文件与代码")
    c.add_argument("--inputs", required=True)
    s = sub.add_parser("collect-supplement", help="只读补采「不分流、全案加栏」缺的栏（ES / Prometheus 只读，零 LLM）")
    s.add_argument("--inputs", required=True)
    s.add_argument("--out", required=True, help="补采文件（相对仓库根，须在 delta_rca/outputs/ 下）")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--no-drift-check", action="store_true", help="不重采三模态核对数据面（省时间）")
    s.add_argument("--force", action="store_true", help="清单里已有补采栏、或补采文件已存在时重采并覆盖")
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        out = ROOT / a.out
        if out.resolve().parent != Path(__file__).resolve().parent or out.suffix != ".json":
            raise ValueError(f"清单须写在 delta_rca/ablations/ 下的 .json：{a.out}")
        if out.exists() and not a.force:
            raise FileExistsError(f"清单已存在（要重冻先确认，再加 --force）：{a.out}")
        adapter = (ROOT / a.adapter) if a.adapter else None
        facts, _ = collect_facts(ROOT / a.stage2, [ROOT / p for p in a.run], adapter, ROOT / a.sessions_dir,
                                 expect_n=a.expect_n)
        man = {"frozen_at": date.today().isoformat(), **facts}
        _write_json(out, man)
        print(f"[freeze] 核对通过：{_summary(facts)}")
        print(f"[freeze] 清单已写入 {out.relative_to(ROOT).as_posix()}（不带补采栏；全案加栏那一臂需要时跑 collect-supplement）")
    elif a.cmd == "check":
        inputs = load_frozen_inputs(ROOT / a.inputs)
        print(f"[check] 源文件、运行时代码与清单逐项相符：{_summary(inputs.manifest)}")
        ref = inputs.manifest.get("supplement")
        if ref:
            print(f"[check] 补采栏在（{ref['n_cases']} 案，指纹 {ref['sha256'][:12]}）")
        else:
            print("[check] 清单不带补采栏（全案加栏那一臂需要时跑 collect-supplement）")
    else:
        man_path = ROOT / a.inputs
        inputs = load_frozen_inputs(man_path)
        man = inputs.manifest
        out = _guard_out(ROOT / a.out)
        if not a.force and (man.get("supplement") or out.exists()):
            raise FileExistsError("清单里已有补采栏或补采文件已存在（要重采先确认，再加 --force）")
        from delta_rca.stage2_distill.fetch import PromClient, build_es_client

        adp = load_adapter((ROOT / man["adapter_path"]) if man["adapter_path"] else None)
        prom, es = _CountedProm(PromClient(adp.prom_endpoint)), _CountedEs(build_es_client())
        sweep_dedup = man["run_config"]["sweep_dedup"]
        t0 = time.time()
        try:
            collect = live_collector((ROOT / man["adapter_path"]) if man["adapter_path"] else None,
                                     ROOT / man["sessions_dir"], sweep_dedup=sweep_dedup, prom=prom, es=es)
            result = collect_supplement(inputs, sweep_dedup=sweep_dedup, collect=collect,
                                        drift_check=not a.no_drift_check, workers=a.workers)
        finally:
            es.close()
        queries = {"prom_calls": prom.calls, "prom_failed": prom.failed, "es_calls": es.calls, "es_failed": es.failed}
        if prom.failed or es.failed:
            raise ValueError(f"补采时有查询失败（Prometheus {prom.failed}/{prom.calls}，ES {es.failed}/{es.calls}）："
                             "不落盘，查清后重采")
        sup = build_supplement(inputs, result, sweep_dedup=sweep_dedup, queries=queries)
        _write_json(out, sup)
        man["supplement"] = {"path": out.relative_to(ROOT).as_posix(), "sha256": _sha(out.read_bytes()),
                             "n_cases": sup["n_cases"], "kinds": sup["kinds"], "queries": queries, "recheck": sup["recheck"]}
        _write_json(man_path, man)
        print(f"[collect-supplement] {sup['n_cases']} 案，用时 {time.time() - t0:.1f}s；"
              f"有事件案补采三模态 {sup['kinds'][R.ENRICH_MULTIMODAL]} 案，无事件案补采告警规则名 {sup['kinds'][R.ENRICH_ALERT_RULES]} 案；"
              f"查询 Prometheus {prom.calls} 次、ES {es.calls} 次，失败 0")
        for kind, rc in sup["recheck"].items():
            if rc:
                print(f"[collect-supplement] 归档的 {kind} 栏重采核对：{rc['same']}/{rc['n']} 案与归档逐字节相同")
        print(f"[collect-supplement] 补采文件 {man['supplement']['path']}（指纹 {man['supplement']['sha256'][:12]}）已记进清单 "
              f"{man_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
