"""消融批跑驱动（ablations/run_ablation.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. full 臂：逐案产物与正式驱动 run_stage3_case 逐字段相同（成功、调用失败、解析失败三种情形），
   字符数与正式运行落盘逐案相同；
2. reread 臂：实际发出的 = 序言（回放第一遍答案）+ 正式提示词，字符数按实际发送的记，其余字段与正式驱动相同；
   失败状态（调用失败 / 解析失败）跟随正式驱动，失败不补位；
3. 零 LLM 对账把发送换成截获，走的是同一条路径；full 臂对不上正式运行、reread 臂序言构造对不上，都报错；
4. 第一遍答案来源必须是清单里的正式运行，逐案缺答案报错（只出计数）；
5. 落盘与正式驱动同形：评价脚本 stage3_route_eval 原样读得动；输出目录只许 delta_rca/outputs/ablation_*；
6. 模块零浮点字面量、零案号；
7. 模型自选清单下，reread / bare_table 两臂的表跟着取表来源（清单里某次正式运行）的归档点名走：缺点名来源即报错、
   不再悄悄假定点了全部四栏；零 LLM 对账逐案核对按归档点名重建的正式提示词与来源运行落盘的字符数相同；
8. 去模型读表判读的零 LLM 仪器（rank_only.py）：榜单 = 判决段排序的前 k 名；记录带结构分流与 0 次调用，
   配置声明消融臂与候选池所在底座（结果目录的采集脚本据此归类）。
"""
from __future__ import annotations

import io
import json
import re
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

from delta_rca.ablations import frozen_inputs as FI                                            # noqa: E402
from delta_rca.ablations import rank_only as RO                                                   # noqa: E402
from delta_rca.ablations import run_ablation as RA                                              # noqa: E402
from delta_rca.ablations import reread as RR                                                    # noqa: E402
from delta_rca.ablations.always_append import COLUMNS, always_append_table, merged_cells        # noqa: E402
from delta_rca.eval.stage3_route_eval import evaluate_run                                       # noqa: E402
from delta_rca.stage1_nomination import statistical as ST                                       # noqa: E402
from delta_rca.stage3_rerank import routing as R                                                 # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                    # noqa: E402
    append_model_families_table, append_verdict_block, build_rerank_prompt, build_rerank_table,
    order_candidates_for_view, verdict_ranking,
)
from delta_rca.stage3_rerank.rerank import S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED                 # noqa: E402
from delta_rca.stage3_rerank.run_stage3 import run_stage3_case                                   # noqa: E402

SIDS = ("session-999991", "session-999992")          # 前 1 案有状态事件（告警规则栏），后 1 案没有（三模态栏）
K, VARIANT, ORDER, MODEL = 5, "listwise", "pool", "m/none"
RUN_NAME = "delta_rca/outputs/run_x"


# ---------- 合成的固定输入 ----------

def _metric(sig, base, fault, sd):
    chg = (fault - base) / max(abs(base), sd)
    return {"signal": sig, "modality": "metric", "tier": "primary", "unit": "s", "status": "CHANGED",
            "base": base, "fault": fault, "base_std": sd, "fault_max": fault, "fault_min": fault,
            "ratio": round(fault / base, 2), "delta": fault - base, "change": round(chg, 4),
            "magnitude": round(abs(chg), 4)}


def _zero_dip():
    return {"signal": "sig_up", "tier": "primary", "unit": "bool", "modality": "metric", "status": "ZERO_DIP",
            "base": 1.0, "fault": 0.5, "fault_min": 0.0, "fault_max": 1.0, "ratio": 0.5, "change": -0.5, "magnitude": 1.0}


def _cand(svc, own):
    return {"service": svc, "role": "business",
            "stage1": {"in_stage1": True, "paths": ["A"], "rank": {"A": 1, "B": None, "C": None}, "b_score": None,
                       "bearing": True, "first_onset": "2026-11-10T16:17:00Z", "alert_count": 2,
                       "topo_tag": "origin-like"},
            "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": len(own) + 3,
            "own_deltas": list(own), "magnitudes": {s["signal"]: s.get("magnitude") for s in own},
            "edges_in_new": [], "edges_out_new": []}


def _doc(sid, cands):
    return {"session_id": sid,
            "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
            "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
            "stage1_k": len(cands), "k": len(cands), "stage1_gates": {},
            "stage1_prior_order": [c["service"] for c in cands],
            "pool_services": [c["service"] for c in cands], "added_services": [], "candidates": cands,
            "active_edges": [], "edge_magnitudes": {}, "flat_total": 4, "config": {"guardrails": {"min_points": 2}}}


def _cells(kind, services):
    if kind == R.ENRICH_ALERT_RULES:
        return {"enrichment": kind, "rule_cells": {s: "UpLatency(x3)" for s in services}}
    none = {s: "none" for s in services}
    return {"enrichment": kind, "sweep_cells": dict(none), "log_cells": dict(none), "call_cells": dict(none)}


def _docs():
    return {
        SIDS[0]: _doc(SIDS[0], [_cand("svc-a", [_zero_dip(), _metric("m_hi", 1.0, 1.2, 0.05)]),
                                _cand("svc-b", [_metric("m_hi", 1.0, 1.2, 0.05)])]),
        SIDS[1]: _doc(SIDS[1], [_cand("svc-c", [_metric("m_hi", 1.0, 1.2, 0.05)]),
                                _cand("svc-d", [_metric("m_hi2", 1.0, 2.0, 0.1)])]),
    }


@pytest.fixture()
def inputs():
    docs = _docs()
    cells = {sid: _cells(R.ENRICH_ALERT_RULES if R.classify_structure(d)["route"] == R.ROUTE_STATE_EVENT
                         else R.ENRICH_MULTIMODAL, d["pool_services"]) for sid, d in docs.items()}
    archived = {}
    for sid, d in docs.items():
        info = R.classify_structure(d)
        tbl = append_verdict_block(build_rerank_table(d, branch_cells=cells[sid]), d)   # 正式归档含判决段
        archived[sid] = {"branch_cells": cells[sid], "route": info["route"], "enrichment": cells[sid]["enrichment"],
                         "state_event_services": info["state_event_services"],
                         "prompt_chars": len(build_rerank_prompt(tbl["text"], K)), "table_chars": tbl["chars"]}
    manifest = {
        "run_config": {"k": K, "variant": VARIANT, "table_order": ORDER,
                       "route_policy": "fixture_structured",          # 仅作标签（驱动不解析策略映射）
                       "sweep_dedup": "catalog", "model": MODEL},
        "digests": {"stage2_docs": "a" * 64, "branch_cells": "b" * 64}, "adapter_fingerprint": "fp",
        "prompt_chars_total": sum(a["prompt_chars"] for a in archived.values()),
        "stage2_dir": "delta_rca/outputs/stage2_x",
        "runs": [RUN_NAME],
    }
    return FI.FrozenInputs(manifest=manifest,
                           archived=[FI.Archived(name=RUN_NAME, config={}, stage2={}, docs=archived)],
                           docs=docs, supplement=None)


# ---------- 假模型 ----------

class EchoPool:
    """回一个按池序的前 k 名（合法 JSON）；记下每次收到的提示词。"""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return json.dumps({"ranking": re.findall(r"^(\S+) \| ", prompt, re.M)[:K]}), {"input_tokens": 7, "output_tokens": 3}


def _raising(prompt):
    raise RuntimeError("endpoint down")


def _garbage(prompt):
    return "I think svc-a is the root cause.", {"input_tokens": 7, "output_tokens": 3}


def _formal(inputs, sid, llm_fn):
    """正式驱动的同一次调用（run_stage3_case），作为逐字段比对的基准。"""
    return run_stage3_case(inputs.stage2_doc(sid), mode="llm", llm_fn=llm_fn, model=MODEL, k=K, variant=VARIANT,
                           table_order=ORDER, branch_cells=inputs.branch_cells(sid), route_info=inputs.route_info(sid))


def _run(inputs, sid, arm, params, first_pass, llm_fn, supplement_cases=None, **kw):
    return RA.run_ablation_case(inputs, sid, arm=arm, params=params, first_pass=first_pass,
                                supplement_cases=supplement_cases or {}, llm_fn=llm_fn,
                                model=MODEL, k=K, variant=VARIANT, order=ORDER, **kw)


def _first_pass(inputs):
    return {sid: inputs.stage2_doc(sid)["pool_services"][:2] for sid in SIDS}


def _supplement_cases(inputs):
    """每案的补采栏（正式路没采过的另一半，覆盖候选池全集）：有事件案补三模态、无事件案补规则名。"""
    out = {}
    for sid in SIDS:
        pool = inputs.stage2_doc(sid)["pool_services"]
        if inputs.route_info(sid)["route"] == R.ROUTE_STATE_EVENT:
            out[sid] = {"enrichment": R.ENRICH_MULTIMODAL, "sweep_cells": {s: "raw_q 1->5 (4x)" for s in pool},
                        "log_cells": {s: "none" for s in pool}, "call_cells": {s: "none" for s in pool}}
        else:
            out[sid] = {"enrichment": R.ENRICH_ALERT_RULES, "rule_cells": {s: "UpLatency(x3)" for s in pool}}
    return out


# ---------- 1：full 臂 ----------

def test_full_arm_is_the_formal_driver(inputs):
    for sid in SIDS:
        got = _run(inputs, sid, "full", {}, {}, EchoPool())
        assert got.pop("ablation") == {"arm": "full"}
        assert got == _formal(inputs, sid, EchoPool()) and got["status"] == S3_OK
    assert _run(inputs, SIDS[0], "full", {}, {}, _raising)["status"] == S3_CALL_FAILED
    assert _run(inputs, SIDS[0], "full", {}, {}, _garbage)["status"] == S3_PARSE_FAILED


# ---------- 2：reread 臂 ----------

def test_reread_sends_preamble_plus_the_formal_prompt(inputs):
    fp = _first_pass(inputs)
    for sid in SIDS:
        sent = EchoPool()
        got = _run(inputs, sid, "reread", {"first_pass": RUN_NAME}, fp, sent)
        want = _formal(inputs, sid, EchoPool())
        formal = RA.formal_prompt_for(inputs, sid, k=K, variant=VARIANT, order=ORDER)[0]
        prompt = RR.reread_prompt(formal, fp[sid], pool=inputs.stage2_doc(sid)["pool_services"])
        assert sent.prompts == [prompt]
        assert prompt.endswith(formal) and fp[sid][0] in prompt[:len(prompt) - len(formal)]
        assert (got["prompt_chars"], got["table_chars"]) == (len(prompt), inputs.archived_chars(sid)[1])
        assert got.pop("ablation") == {"arm": "reread", "first_pass": RUN_NAME}
        for key in ("prompt_chars", "table_chars"):
            got.pop(key), want.pop(key)
        want.pop("branch_cells")          # reread 单次调用路径产物无 branch_cells：剔除后比较
        assert got == want          # 其余字段相同（reread 走单次调用路径，产物不含 branch_cells 属预期）


def test_reread_failure_statuses_follow_the_formal_driver(inputs):
    fp = _first_pass(inputs)
    for llm, status in ((_raising, S3_CALL_FAILED), (_garbage, S3_PARSE_FAILED)):
        got = _run(inputs, SIDS[0], "reread", {"first_pass": RUN_NAME}, fp, llm)
        assert got["status"] == status and got["ranking"] == []         # 失败不补位


# ---------- 3：第一遍答案的装载 ----------

def test_load_first_pass_requires_a_manifest_run(inputs, tmp_path):
    run_dir = tmp_path / "delta_rca/outputs/run_x"
    run_dir.mkdir(parents=True)
    for sid in SIDS:
        (run_dir / f"{sid}.json").write_text(json.dumps({"ranking": ["svc-a", "svc-b"]}), encoding="utf-8")
    fp = RA.load_first_pass(inputs, RUN_NAME, base=tmp_path)
    assert fp == {sid: ["svc-a", "svc-b"] for sid in SIDS}
    with pytest.raises(ValueError, match="必须是清单里的正式运行"):
        RA.load_first_pass(inputs, "delta_rca/outputs/run_other", base=tmp_path)
    (run_dir / f"{SIDS[0]}.json").write_text(json.dumps({"ranking": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="没有可用答案"):
        RA.load_first_pass(inputs, RUN_NAME, base=tmp_path)


def test_main_requires_the_first_pass(inputs, monkeypatch):
    monkeypatch.setattr(RA, "load_frozen_inputs", lambda path: inputs)
    with pytest.raises(ValueError, match="必须给 --first-pass"):
        RA.main(["--inputs", "x", "--arm", "reread", "--dry-run"])
    with pytest.raises(ValueError, match="必须给 --supplement"):
        RA.main(["--inputs", "x", "--arm", "always_append", "--dry-run"])
    with pytest.raises(ValueError, match="必须给 --cache"):
        RA.main(["--inputs", "x", "--arm", "raw_feed", "--dry-run"])
    with pytest.raises(ValueError, match="跑模型必须给 --out"):
        RA.main(["--inputs", "x", "--arm", "full"])
    with pytest.raises(ValueError, match="未知消融臂"):
        RA.arm_params("menu", "", "")


# ---------- 3b：raw_feed 臂 ----------

class EchoSections:
    """回一个按分节序的前 k 名（合法 JSON）；记下每次收到的提示词。"""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return (json.dumps({"ranking": re.findall(r"^## (svc\S+) ", prompt, re.M)[:K]}),
                {"input_tokens": 7, "output_tokens": 3})


def _raw_cache(services):
    return {"window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
            "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
            "ip_map_size": 0,
            "metrics": {s: {"m": [{"base": [1.0, 2.0], "fault": [3.0, 4.0]}]} for s in services},
            "edge_metrics": {}, "logs": {}, "client_edges": {}, "dep_traces": {}, "errors": []}


def test_raw_feed_arm_sends_the_raw_series_prompt(inputs, tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for sid in SIDS:
        (cache_dir / f"{sid}.json").write_text(
            json.dumps(_raw_cache(inputs.stage2_doc(sid)["pool_services"])), encoding="utf-8")
    params = RA.arm_params("raw_feed", "", "", str(cache_dir))
    assert params["cache_fingerprint"] == RA.raw_feed.cache_fingerprint(cache_dir)
    sent = EchoSections()
    got = _run(inputs, SIDS[0], "raw_feed", params, {}, sent)
    built = RA.raw_feed.case_block(inputs, SIDS[0], str(cache_dir), k=K)
    assert sent.prompts == [built["prompt"]]
    assert (got["prompt_chars"], got["table_chars"]) == (built["prompt_chars"], built["table_chars"])
    assert got.pop("ablation") == {"arm": "raw_feed", "cache": str(cache_dir),
                                   "cache_fingerprint": params["cache_fingerprint"]}
    assert got["status"] == S3_OK
    rep = RA.dry_run(inputs, arm="raw_feed", params=params, first_pass={}, supplement_cases={}, sids=list(SIDS))
    assert all(rep[k] == 2 for k in ("cases", "cases_ok", "cases_path_consistent"))
    assert rep["cases_same_as_formal"] == 0 and rep["series"] == 4 and rep["points"] == 16


def test_bare_table_arm_sends_the_bare_prompt(inputs):
    sent = EchoPool()
    got = _run(inputs, SIDS[0], "bare_table", {}, {}, sent)
    tbl = build_rerank_table(inputs.stage2_doc(SIDS[0]), order=ORDER, branch_cells=inputs.branch_cells(SIDS[0]))
    prompt = RA.BT.bare_prompt(tbl["text"], k=K)
    assert sent.prompts == [prompt]
    assert (got["prompt_chars"], got["table_chars"]) == (len(prompt), tbl["chars"])
    assert got.pop("ablation") == {"arm": "bare_table"}
    for key in ("prompt_chars", "table_chars"):
        got.pop(key)
    want = _formal(inputs, SIDS[0], EchoPool())
    for key in ("prompt_chars", "table_chars", "branch_cells"):
        want.pop(key)
    assert got == want                                                 # 其余字段与正式驱动相同
    rep = RA.dry_run(inputs, arm="bare_table", params={}, first_pass={}, supplement_cases={}, sids=list(SIDS))
    assert all(rep[k] == 2 for k in ("cases", "cases_ok", "cases_path_consistent"))
    assert rep["cases_same_as_formal"] == 0


# ---------- 4：零 LLM 对账 ----------

def test_dry_run_walks_the_real_path_with_sending_intercepted(inputs):
    rep = RA.dry_run(inputs, arm="full", params={}, first_pass={}, supplement_cases={}, sids=list(SIDS))
    assert all(rep[k] == 2 for k in ("cases", "cases_ok", "cases_path_consistent", "cases_same_as_formal",
                                     "cases_matching_archived_chars"))
    fp = _first_pass(inputs)
    rep = RA.dry_run(inputs, arm="reread", params={"first_pass": RUN_NAME}, first_pass=fp, supplement_cases={},
                     sids=list(SIDS))
    assert all(rep[k] == 2 for k in ("cases", "cases_ok", "cases_path_consistent",
                                     "cases_prompt_is_preamble_plus_formal"))
    assert rep["cases_same_as_formal"] == 0 and rep["prompt_chars"] > inputs.manifest["prompt_chars_total"]
    rep = RA.dry_run(inputs, arm="always_append", params={"supplement": "supp.json"}, first_pass={},
                     supplement_cases=_supplement_cases(inputs), sids=list(SIDS))
    assert all(rep[k] == 2 for k in ("cases", "cases_ok", "cases_path_consistent"))
    assert rep["cases_same_as_formal"] == 0 and rep["cases_matching_archived_chars"] == 0
    assert rep["rows_with_rules"] == 4 and rep["rows_with_sweep"] >= 2 and rep["prompt_chars"] > inputs.manifest["prompt_chars_total"]


def test_main_refuses_when_the_full_arm_does_not_reconcile(inputs, monkeypatch, capsys):
    monkeypatch.setattr(RA, "load_frozen_inputs", lambda path: inputs)
    RA.main(["--inputs", "x", "--arm", "full", "--dry-run"])
    assert "产物字符数与正式运行落盘相同的案 2/2" in capsys.readouterr().out
    wrong = dict(inputs.archived[0].docs)
    wrong[SIDS[0]] = {**wrong[SIDS[0]], "prompt_chars": wrong[SIDS[0]]["prompt_chars"] + 1}
    broken = FI.FrozenInputs(manifest=inputs.manifest,
                             archived=[FI.Archived(name="x", config={}, stage2={}, docs=wrong)],
                             docs=inputs.docs, supplement=None)
    monkeypatch.setattr(RA, "load_frozen_inputs", lambda path: broken)
    with pytest.raises(ValueError, match="开关全关却与正式运行对不上"):
        RA.main(["--inputs", "x", "--arm", "full", "--dry-run"])


def test_main_refuses_when_the_reread_preamble_does_not_check_out(inputs, monkeypatch):
    monkeypatch.setattr(RA, "load_frozen_inputs", lambda path: inputs)
    monkeypatch.setattr(RA, "load_first_pass", lambda inputs, path: _first_pass(inputs))
    monkeypatch.setattr(RA, "reread_prompt", lambda formal, first_ranking, pool: formal)   # 序言没了
    with pytest.raises(ValueError, match="序言构造对不上"):
        RA.main(["--inputs", "x", "--arm", "reread", "--first-pass", RUN_NAME, "--dry-run"])


# ---------- 5：落盘同形、评价脚本读得动、输出目录护栏 ----------

def test_run_batch_archives_in_the_formal_shape_and_the_evaluator_reads_it(inputs, tmp_path, capsys):
    stage2 = tmp_path / "delta_rca/outputs/stage2_x"
    stage2.mkdir(parents=True)
    for sid in SIDS:
        (stage2 / f"{sid}.json").write_text(json.dumps(inputs.stage2_doc(sid)), encoding="utf-8")
    out = tmp_path / "delta_rca/outputs/ablation_reread"
    summary = RA.run_batch(inputs, arm="reread", params={"first_pass": RUN_NAME}, first_pass=_first_pass(inputs),
                           supplement_cases={}, llm_fn=EchoPool(), out_dir=out, model=MODEL, workers=1,
                           sids=list(SIDS), base=tmp_path)
    assert summary["n"] == 2 and summary["status"] == {S3_OK: 2} and summary["tokens_in"] == 14
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "run_records.jsonl", *(f"{s}.json" for s in SIDS)]
    recs = [json.loads(line) for line in (out / "run_records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["session_id"] for r in recs] == list(SIDS)
    assert all(r["llm_calls"] == 1 and len(r["ranking"]) == 2
               and r["ablation"] == {"arm": "reread", "first_pass": RUN_NAME} for r in recs)
    assert recs[0]["route"] == R.ROUTE_STATE_EVENT and recs[1]["route"] == R.ROUTE_NO_STATE_EVENT
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["ablation"] == {"arm": "reread", "first_pass": RUN_NAME} and cfg["n"] == 2
    log = capsys.readouterr().out
    assert "svc-a" not in log and SIDS[0] not in log                     # 进度与汇总行不带案号、不带名字
    rep = evaluate_run(out, stage2, {SIDS[0]: "svc-a", SIDS[1]: "svc-d"}, baseline_dir=None)   # 评价脚本原样读得动
    assert rep["n"] == 2 and rep["route_integrity_ok"] is True and rep["overall"]["ac@1"] == 1


def test_out_dir_guard(tmp_path):
    ok = tmp_path / "delta_rca/outputs/ablation_x"
    assert RA.guard_out_dir(ok, tmp_path) == ok
    for bad in ("delta_rca/outputs/stage3_x", "delta_rca/outputs/ablation_x/nested", "delta_rca/ablation_x", "x/ablation_x"):
        with pytest.raises(ValueError, match="以 ablation_ 开头"):
            RA.guard_out_dir(tmp_path / bad, tmp_path)


# ---------- 6：静态锁 ----------

def test_module_has_no_float_literals_or_case_ids():
    src = Path(RA.__file__).read_text(encoding="utf-8")
    floats = [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
              if t.type == tokenize.NUMBER and re.search(r"[.eE]", t.string)]
    assert not floats, floats
    assert not re.search(r"session-\d", src)


# ---------- 7：模型自选清单下的取表来源 ----------

MS_MARKS = {"rule_cells": "UpLatency(x3)", "sweep_cells": "raw_q 1->5", "log_cells": "ERR boom x3", "call_cells": "err 0->1"}
MS_WANTED = {SIDS[0]: ["calls", "logs"], SIDS[1]: []}          # 乱序点名（装栏时归一）；第二案空点名


def _ms_inputs(wanted_by_sid):
    """模型自选口径的固定输入：四个附加栏齐全；归档点名逐案给定，字符数按同一套构表 / 构提示词函数算出。"""
    docs = _docs()
    cells = {sid: {"enrichment": R.ENRICH_MODEL_SELECT,
                   **{key: {s: text for s in d["pool_services"]} for key, text in MS_MARKS.items()}}
             for sid, d in docs.items()}
    archived = {}
    for sid, d in docs.items():
        info = R.classify_structure(d)
        tbl = append_verdict_block(append_model_families_table(
            build_rerank_table(d), d, wanted=wanted_by_sid[sid],
            **{key: cells[sid][key] for key in MS_MARKS}), d)
        archived[sid] = {"branch_cells": cells[sid], "route": info["route"], "enrichment": R.ENRICH_MODEL_SELECT,
                         "state_event_services": info["state_event_services"],
                         "wanted": ",".join(wanted_by_sid[sid]),
                         "prompt_chars": len(build_rerank_prompt(tbl["text"], K)), "table_chars": tbl["chars"]}
    manifest = {
        "run_config": {"k": K, "variant": VARIANT, "table_order": ORDER, "route_policy": "model_select",
                       "sweep_dedup": "catalog", "model": MODEL},
        "digests": {"stage2_docs": "a" * 64, "branch_cells": "b" * 64}, "adapter_fingerprint": "fp",
        "prompt_chars_total": sum(a["prompt_chars"] for a in archived.values()),
        "stage2_dir": "delta_rca/outputs/stage2_x",
        "runs": [RUN_NAME],
    }
    return FI.FrozenInputs(manifest=manifest,
                           archived=[FI.Archived(name=RUN_NAME, config={}, stage2={}, docs=archived)],
                           docs=docs, supplement=None)


def test_seed_wanted_comes_from_a_manifest_run():
    inputs = _ms_inputs(MS_WANTED)
    assert RA.load_seed_wanted(inputs, RUN_NAME) == {SIDS[0]: ["calls", "logs"], SIDS[1]: []}
    with pytest.raises(ValueError, match="必须是清单里的正式运行"):
        RA.load_seed_wanted(inputs, "delta_rca/outputs/run_other")
    del inputs.archived[0].docs[SIDS[1]]["wanted"]
    with pytest.raises(ValueError, match="没有点名"):
        RA.load_seed_wanted(inputs, RUN_NAME)


def test_model_select_arms_refuse_to_run_without_a_seed(monkeypatch):
    inputs = _ms_inputs(MS_WANTED)
    for arm, params in (("bare_table", {}), ("reread", {"first_pass": RUN_NAME})):
        with pytest.raises(ValueError, match="必须给取表来源"):
            _run(inputs, SIDS[0], arm, params, _first_pass(inputs), EchoPool())
    monkeypatch.setattr(RA, "load_frozen_inputs", lambda path: inputs)
    with pytest.raises(ValueError, match="必须给取表来源 --seed-run"):
        RA.main(["--inputs", "x", "--arm", "bare_table", "--dry-run"])


def test_seeded_bare_table_is_the_formal_table_minus_the_scaffold():
    inputs = _ms_inputs(MS_WANTED)
    seed = RA.load_seed_wanted(inputs, RUN_NAME)
    sent = EchoPool()
    got = _run(inputs, SIDS[0], "bare_table", {"seed_run": RUN_NAME}, {}, sent, seed_wanted=seed)
    prompt = sent.prompts[0]
    assert "ERR boom x3" in prompt and "err 0->1" in prompt                 # 点名的两栏在表里
    assert "UpLatency(x3)" not in prompt and "raw_q 1->5" not in prompt     # 没点名的不在
    tbl = RA.arm_table(inputs, SIDS[0], order=ORDER, arm="bare_table", seed_wanted=seed)
    assert prompt == RA.BT.bare_prompt(tbl["text"], k=K)                     # 正是取表来源那张表去掉判决段与原则
    assert (got["prompt_chars"], got["table_chars"]) == (len(prompt), tbl["chars"])
    assert got["status"] == S3_OK and got["ablation"] == {"arm": "bare_table", "seed_run": RUN_NAME}
    sent = EchoPool()
    _run(inputs, SIDS[1], "bare_table", {"seed_run": RUN_NAME}, {}, sent, seed_wanted=seed)
    assert not any(text in sent.prompts[0] for text in MS_MARKS.values())   # 空点名：裸核表


def test_seeded_reconciliation_catches_a_table_that_does_not_match_the_seed():
    inputs = _ms_inputs(MS_WANTED)
    seed = RA.load_seed_wanted(inputs, RUN_NAME)
    rep = RA.dry_run(inputs, arm="reread", params={"first_pass": RUN_NAME, "seed_run": RUN_NAME},
                     first_pass=_first_pass(inputs), supplement_cases={}, sids=list(SIDS),
                     seed_wanted=seed, seed_run=RUN_NAME)
    assert all(rep[k] == 2 for k in ("cases", "cases_ok", "cases_path_consistent",
                                     "cases_prompt_is_preamble_plus_formal", "cases_matching_seed_chars"))
    rep = RA.dry_run(inputs, arm="bare_table", params={"seed_run": RUN_NAME}, first_pass={}, supplement_cases={},
                     sids=list(SIDS), seed_wanted=seed, seed_run=RUN_NAME)
    assert all(rep[k] == 2 for k in ("cases", "cases_ok", "cases_path_consistent", "cases_matching_seed_chars"))
    assert rep["cases_same_as_formal"] == 0                                 # 全四栏假定的那份与本臂不是同一张表
    inputs.archived[0].docs[SIDS[0]]["prompt_chars"] += 1                   # 取表来源的归档对不上：对账要能发现
    rep = RA.dry_run(inputs, arm="bare_table", params={"seed_run": RUN_NAME}, first_pass={}, supplement_cases={},
                     sids=list(SIDS), seed_wanted=seed, seed_run=RUN_NAME)
    assert rep["cases_matching_seed_chars"] == 1


def test_main_dry_run_reports_a_seeded_arm_on_a_model_select_manifest(monkeypatch, capsys):
    monkeypatch.setattr(RA, "load_frozen_inputs", lambda path: _ms_inputs(MS_WANTED))
    RA.main(["--inputs", "x", "--arm", "bare_table", "--seed-run", RUN_NAME, "--dry-run"])
    out = capsys.readouterr().out
    assert "按其归档点名重建的正式提示词与该运行落盘字符数相同的案 2/2" in out
    assert "两段式清单：产物字符数由冻结器按归档点名逐案核对" in out    # 两段式清单没有「与正式落盘相同」这个计数，报告不崩


# ---------- 8：去模型读表判读的零 LLM 仪器 ----------

def test_rank_only_instrument_ranks_by_the_verdict_order_and_declares_its_arm(inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(FI, "load_frozen_inputs", lambda path: inputs)
    monkeypatch.setattr(ST, "_guard_out", lambda p: p)
    monkeypatch.setattr(RO, "ROOT", tmp_path)
    RO.main(["--inputs", "x", "--out", "delta_rca/outputs/ablation_nofacts_x"])
    out = tmp_path / "delta_rca/outputs/ablation_nofacts_x"
    recs = [json.loads(line) for line in (out / "run_records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["session_id"] for r in recs] == list(inputs.session_ids)
    for r in recs:                                   # 榜单 = 判决段排序的前 k 名；零调用；带结构分流
        want = [svc for svc, _ in verdict_ranking(order_candidates_for_view(inputs.stage2_doc(r["session_id"])["candidates"], ORDER))]
        assert r["ranking"] == want[:K] and r["status"] == "OK" and r["llm_calls"] == 0 and r["usage"] == {}
        assert r["route"] == inputs.route_info(r["session_id"])["route"]
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["ablation"] == {"arm": "nofacts"} and cfg["mode"] == cfg["model"] == "rank_only"
    assert cfg["n"] == len(SIDS) and cfg["k"] == K


# ---------- 固定输入上的对账（本机有归档时才跑）----------

def test_full_arm_reconciles_on_current_inputs():
    man = ROOT / "delta_rca/ablations/inputs_current.json"
    if not man.is_file():
        pytest.skip("本机没有现役冻结清单")
    try:
        inputs = FI.load_frozen_inputs(man)
    except (FileNotFoundError, ValueError) as e:
        pytest.skip(f"现役冻结清单不可用：{e}")
    rep = RA.dry_run(inputs, arm="full", params={}, first_pass={}, supplement_cases={}, sids=inputs.session_ids)
    assert rep["cases"] == int(inputs.manifest["n_cases"])
    assert all(rep[k] == rep["cases"] for k in ("cases_ok", "cases_path_consistent", "cases_same_as_formal",
                                                "cases_menu_first"))
    if inputs.manifest["run_config"].get("route_policy") == "model_select":
        # 模型自选清单：裸表 / 重读的表跟着清单里最后一次正式运行的归档点名走，逐案与它落盘的字符数对上
        seed = inputs.manifest["runs"][-1]
        with pytest.raises(ValueError, match="必须给取表来源"):
            RA.dry_run(inputs, arm="bare_table", params={}, first_pass={}, supplement_cases={}, sids=inputs.session_ids)
        rep = RA.dry_run(inputs, arm="bare_table", params={}, first_pass={}, supplement_cases={},
                         sids=inputs.session_ids, seed_wanted=RA.load_seed_wanted(inputs, seed), seed_run=seed)
        assert all(rep[k] == rep["cases"] for k in ("cases_ok", "cases_path_consistent", "cases_matching_seed_chars"))
        assert rep["cases_same_as_formal"] == 0
        assert rep["prompt_chars"] < int(inputs.manifest["prompt_chars_total"])   # 拆了脚手架，理应更短
        rep = RA.dry_run(inputs, arm="reread", params={"first_pass": seed}, first_pass=RA.load_first_pass(inputs, seed),
                         supplement_cases={}, sids=inputs.session_ids,
                         seed_wanted=RA.load_seed_wanted(inputs, seed), seed_run=seed)
        assert all(rep[k] == rep["cases"] for k in ("cases_ok", "cases_path_consistent",
                                                    "cases_prompt_is_preamble_plus_formal", "cases_matching_seed_chars"))
        return
    # 代码定向清单：逐案字符核对由冻结器负责
    rep = RA.dry_run(inputs, arm="bare_table", params={}, first_pass={}, supplement_cases={}, sids=inputs.session_ids)
    assert all(rep[k] == rep["cases"] for k in ("cases_ok", "cases_path_consistent"))
    assert rep["cases_same_as_formal"] == 0
    assert rep["prompt_chars"] < int(inputs.manifest["prompt_chars_total"])   # 拆了脚手架，理应更短

def test_arms_reconcile_on_frozen_inputs():
    man = ROOT / "delta_rca/ablations/inputs_v8verdict.json"
    run_dir = ROOT / "delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdict_llm_r2"
    cache_dir = ROOT / "delta_rca/outputs/stage2_telemetry_cache"
    if not man.is_file() or not run_dir.is_dir() or not cache_dir.is_dir():
        pytest.skip("本机没有新基线清单、第一遍归档或遥测快照")
    try:
        inputs = FI.load_frozen_inputs(man)
    except (FileNotFoundError, ValueError) as e:
        pytest.skip(f"固定输入不可用：{e}")
    from delta_rca.ablations.run_ablation import load_first_pass as _lfp

    fp = _lfp(inputs, str(run_dir))
    rep = RA.dry_run(inputs, arm="full", params={}, first_pass={}, supplement_cases={}, sids=inputs.session_ids)
    assert rep["cases"] == int(inputs.manifest["n_cases"])
    assert all(rep[k] == rep["cases"] for k in ("cases_ok", "cases_path_consistent", "cases_same_as_formal",
                                                "cases_matching_archived_chars"))
    rep = RA.dry_run(inputs, arm="reread", params={"first_pass": str(run_dir)}, first_pass=fp,
                     supplement_cases={}, sids=inputs.session_ids)
    assert all(rep[k] == rep["cases"] for k in ("cases_ok", "cases_path_consistent",
                                                "cases_prompt_is_preamble_plus_formal"))
    assert rep["cases_same_as_formal"] == 0
    assert rep["prompt_chars"] > int(inputs.manifest["prompt_chars_total"])
    rep = RA.dry_run(inputs, arm="raw_feed", params=RA.arm_params("raw_feed", "", "", str(cache_dir)),
                     first_pass={}, supplement_cases={}, sids=inputs.session_ids)
    assert all(rep[k] == rep["cases"] for k in ("cases_ok", "cases_path_consistent"))
    assert rep["cases_same_as_formal"] == 0
    assert rep["prompt_chars"] > int(inputs.manifest["prompt_chars_total"])
    assert rep["nonfinite"] == 0
