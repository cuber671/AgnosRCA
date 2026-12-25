"""第四层故障说法单元测试（delta_rca/stage4_type；纯合成数据，零 LLM。只有「提示词不含类型名」一例读 GT 目录，
GT 目录缺席时跳过）。

锁语义：
- 提示词是独立的一步：只交「只摆事实」表和终榜上被问的服务（整个排序逐名），不给任何故障类型名单；EN ASCII；
  允许答 undetermined；写给只看这句话、看不到表的人看（裁判只读这句话）
- 运行时提示词零出现 GT 的故障类型名与它的通俗写法（给名单 = 把答案空间漏给模型）
- 模型的说法必须是英文：提示词明写「用英文回答」；说法里出现别的文字（中文等）记 S4_NON_ENGLISH 计错，
  标点 / 数字 / 符号 / 带变音的拉丁字母放行，代码不替它翻译
- 严格 JSON 解析：逆向取末尾合法对象；faults 须覆盖每个所问服务、不重复（服务名轻度变体归一）；缺项 = 解析失败；
  任何一名说法不是英文 = 整案载体违规；undetermined 归一
- 契约校验 fail-fast：OK 态 items 与所问服务逐个对应、同序、说法非空；失败态 items 为空
- 终榜没有可问的服务时如实记 S4_NO_TOP1，不调用模型；所问服务都必须在第二层候选池内
- 最终输出合成：带不带类型可选；带类型 = 排序逐名配说法；第四层问的服务序列必须等于那份终榜，否则报错
- --dry-run 只拼提示词报字符数，不取密钥、不调模型、不写产物
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.archive.stage4_type.contract import (                                # noqa: E402
    MODE, S4_CALL_FAILED, S4_NO_TOP1, S4_NON_ENGLISH, S4_OK, S4_PARSE_FAILED, SCHEMA, VALID_STATUS, validate_fault,
)
from delta_rca.archive.stage4_type.describe import (                                # noqa: E402
    FAULT_CHARS, NonEnglishFault, describe_faults, is_english_text, normalize_fault, parse_faults,
)
from delta_rca.archive.stage4_type.prompt import UNDETERMINED, build_type_prompt    # noqa: E402
from delta_rca.archive.stage4_type.run_stage4 import (                              # noqa: E402
    compose_final, main, ranked_services, run_stage4_case,
)

SVC, SVC_B, SVC_C = "svc-tc", "svc-b", "svc-c"
RANKING = [SVC, SVC_B, SVC_C]


def _cand(svc, own=()):
    return {"service": svc, "role": "business",
            "stage1": {"in_stage1": True, "paths": [], "rank": {}, "b_score": None, "bearing": False,
                       "first_onset": None, "alert_count": 0, "topo_tag": "origin-like"},
            "stage2_added": False, "added_reason": None, "added_triggers": [], "n_observed": 5,
            "own_deltas": list(own), "magnitudes": {}, "edges_in_new": [], "edges_out_new": []}


def _own(signal, magnitude):
    return [{"signal": signal, "tier": "primary", "unit": "ratio", "modality": "metric", "status": "CHANGED",
             "base": 0.4, "fault": 0.9, "ratio": 2.25, "change": 0.5, "magnitude": magnitude}]


def _s2_doc(session_id="session-999999"):
    return {
        "session_id": session_id,
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": 3, "k": 3, "stage1_gates": {"agree_top1": False, "n_paths_top1": 1},
        "stage1_prior_order": list(RANKING), "pool_services": list(RANKING), "added_services": [],
        "candidates": [_cand(SVC, _own("res_ratio", 3.0)), _cand(SVC_B), _cand(SVC_C)],
        "active_edges": [], "edge_magnitudes": {}, "flat_total": 0,
        "config": {"guardrails": {"min_points": 2}},
    }


def _s3_rec(session_id="session-999999", ranking=RANKING, status="OK"):
    return {"session_id": session_id, "status": status, "ranking": list(ranking), "pool_services": list(RANKING)}


def _reply(pairs, reverse=False, prefix=""):
    items = ", ".join(f'{{"service": "{s}", "fault": "{f}", "basis": "z"}}' for s, f in pairs)
    return f"{prefix}{{\"faults\": [{items}]}}"


def test_type_prompt_is_independent_ascii_and_taxonomy_free():
    prompt = build_type_prompt("TABLE TEXT HERE", [SVC, SVC_B])
    assert prompt.isascii()
    assert "TABLE TEXT HERE" in prompt and SVC in prompt and SVC_B in prompt
    assert "most likely first" in prompt                                    # 整个排序逐名发问，次序照终榜
    assert UNDETERMINED in prompt and "strict JSON" in prompt and '"faults"' in prompt
    assert "own words" in prompt                                            # 用自己的话说，不给类别词表
    assert "Reply in English" in prompt                                     # 说法用英文：提示词明写，不靠默认
    assert prompt.count('{"service": "<service>"') == 2                    # 一名一个回复位
    single = build_type_prompt("TABLE TEXT HERE", [SVC])
    assert "was ranked first" in single and single.isascii()
    for bad in ([], [SVC, SVC], [""]):
        with pytest.raises(ValueError):
            build_type_prompt("T", bad)
    from delta_rca.eval.fault_types import GT_DIR, load_catalog
    if not GT_DIR.exists():
        pytest.skip("GT 目录缺席")
    low = prompt.lower()
    leaked = []
    for name, meta in load_catalog()["types"].items():
        for form in (name, name.replace("_", " "), meta["display"] or ""):
            if form and form.lower() in low:
                leaked.append(form)
    assert leaked == [], f"第四层提示词里出现了故障类型的名字或通俗写法：{leaked}"


def test_parse_faults_reverse_json_coverage_order_and_failures():
    text = 'analysis {"x": 1} ' + _reply([(SVC_B, "latency rose"), (SVC, "cpu starved")], prefix="more ")
    items = parse_faults(text, [SVC, SVC_B])                               # 服务名顺序打乱：按所问顺序归位
    assert [(x["service"], x["fault"]) for x in items] == [(SVC, "cpu starved"), (SVC_B, "latency rose")]
    assert items[0]["basis"] == "z"
    varied = parse_faults('```json\n{"faults": [{"service": "Svc-Tc", "fault": "cpu starved"}]}\n```', [SVC])
    assert varied[0]["service"] == SVC and "basis" not in varied[0]          # 轻度变体归一；basis 可缺
    long = parse_faults(_reply([(SVC, "x" * (FAULT_CHARS + 20))]), [SVC])
    assert long[0]["fault"] == "x" * FAULT_CHARS
    for bad in ("no json here", '{"faults": "not a list"}',
                _reply([(SVC, "cpu starved")]),                              # 只答了一部分所问服务
                _reply([(SVC, "a"), (SVC, "b")]),                            # 同一服务两条
                _reply([(SVC, "a"), ("svc-outside", "b")]),
                _reply([(SVC, "a"), (SVC_B, "   ")]),
                '{"faults": [{"service": "svc-tc", "fault": 3}]}'):
        with pytest.raises(ValueError):
            parse_faults(bad, [SVC, SVC_B])
    with pytest.raises(NonEnglishFault):
        parse_faults(_reply([(SVC, "cpu starved"), (SVC_B, "内存顶到配额上限")]), [SVC, SVC_B])   # 一名不是英文 = 整案违规


def test_is_english_text_tolerates_punctuation_symbols_and_accented_latin():
    assert is_english_text("memory limit reached - container killed (ratio 0.9 -> 1.0)")
    assert is_english_text("latency p95 \u2265 200 ms \u2014 r\u00e9ponse lente \u00b5s")   # 符号、长破折号、变音、微符放行
    assert not is_english_text("内存压力") and not is_english_text("\u043f\u0430\u043c\u044f\u0442\u044c full")  # 中文、西里尔


def test_normalize_fault_undetermined():
    assert normalize_fault("  Undetermined. ") == UNDETERMINED
    assert normalize_fault("memory pressure") == "memory pressure"


def test_describe_faults_ok_parse_failed_call_failed():
    doc = _s2_doc()
    ok = describe_faults(doc, RANKING, lambda p: (_reply([(SVC, "cpu starved"), (SVC_B, "UNDETERMINED"),
                                                         (SVC_C, "latency rose")]),
                                                  {"input_tokens": 10, "output_tokens": 2}))
    assert ok["status"] == S4_OK and [x["fault"] for x in ok["items"]] == ["cpu starved", UNDETERMINED, "latency rose"]
    assert ok["usage"] == {"in": 10, "out": 2} and ok["prompt_chars"] > 0 and ok["table_chars"] > 0
    bad = describe_faults(doc, RANKING, lambda p: ("I think the services are fine.", {"input_tokens": 5}))
    assert bad["status"] == S4_PARSE_FAILED and bad["items"] == [] and "raw_head" in bad

    def boom(p):
        raise RuntimeError("endpoint down")
    failed = describe_faults(doc, RANKING, boom)
    assert failed["status"] == S4_CALL_FAILED and failed["items"] == [] and "endpoint down" in failed["error"]
    cn = describe_faults(doc, RANKING, lambda p: (_reply([(SVC, "CPU 被限压")]), {"input_tokens": 7}))
    assert cn["status"] == S4_NON_ENGLISH and cn["items"] == [] and cn["usage"] == {"in": 7, "out": 0}
    called = []
    with pytest.raises(ValueError):
        describe_faults(doc, [SVC, "svc-outside"], lambda p: called.append(p))
    assert called == []                                                    # 池外服务：先报错，不调模型


def test_validate_fault_contract():
    items = [{"service": SVC, "fault": "cpu starved"}, {"service": SVC_B, "fault": UNDETERMINED}]
    base = {"schema": SCHEMA, "session_id": "session-999999", "mode": MODE, "model": "m",
            "services": [SVC, SVC_B], "items": items, "status": S4_OK}
    validate_fault(base)
    for patch in ({"schema": "x"}, {"mode": "llm"}, {"status": "WEIRD"},
                  {"services": [SVC_B, SVC]},                              # items 没按所问顺序逐个对应
                  {"items": items[:1]},                                    # 所问两名只答一名
                  {"items": [{"service": SVC, "fault": " "}, items[1]]},
                  {"items": [{"service": SVC, "fault": 3}, items[1]]},
                  {"status": S4_PARSE_FAILED}, {"status": S4_NON_ENGLISH, "items": [{"service": SVC, "fault": "kept"}]}):
        with pytest.raises(ValueError):
            validate_fault({**base, **patch})
    validate_fault({**base, "services": [SVC], "items": items[:1]})        # 只问一名、答一名：合法
    validate_fault({**base, "status": S4_PARSE_FAILED, "items": []})
    validate_fault({**base, "status": S4_NON_ENGLISH, "items": []})
    validate_fault({**base, "services": [], "items": [], "status": S4_NO_TOP1})
    with pytest.raises(ValueError):
        validate_fault({**base, "services": [], "items": [], "status": S4_PARSE_FAILED})   # 无终榜只能是 S4_NO_TOP1
    with pytest.raises(ValueError):
        validate_fault(base, [SVC_B])                                      # 所问服务须在第二层候选池内
    assert VALID_STATUS == frozenset({S4_OK, S4_PARSE_FAILED, S4_NON_ENGLISH, S4_CALL_FAILED, S4_NO_TOP1})


def test_run_stage4_case_without_ranking_does_not_call_model():
    called = []
    seen = []

    def spy(p):
        called.append(p)
        seen[:] = [x for x in p.split("\n") if "State the fault" in x]
        return _reply([(SVC, "cpu starved"), (SVC_B, "undetermined"), (SVC_C, "latency rose")]), {}

    none_rec = _s3_rec(status="S3_PARSE_FAILED", ranking=[])
    assert ranked_services(none_rec) == [] and ranked_services(_s3_rec()) == RANKING
    doc = run_stage4_case(_s2_doc(), none_rec, llm_fn=spy, model="m")
    assert doc["status"] == S4_NO_TOP1 and doc["services"] == [] and doc["items"] == [] and called == []
    ok = run_stage4_case(_s2_doc(), _s3_rec(), llm_fn=spy, model="m")
    assert ok["status"] == S4_OK and ok["services"] == RANKING and len(called) == 1
    assert all(s in seen[0] for s in RANKING)                              # 一次调用里逐名发问
    validate_fault(ok)
    with pytest.raises(ValueError):
        run_stage4_case(_s2_doc(), _s3_rec(ranking=["svc-outside"]), llm_fn=spy, model="m")
    assert len(called) == 1                                                 # 名单里有池外服务：报错，不调模型


def test_compose_final_with_or_without_type():
    s3 = _s3_rec()
    typed = {**_s3_rec(), "schema": SCHEMA, "mode": MODE, "model": "m", "services": RANKING,
             "items": [{"service": SVC, "fault": "cpu starved"}, {"service": SVC_B, "fault": UNDETERMINED},
                       {"service": SVC_C, "fault": "latency rose"}], "status": S4_OK}
    plain = compose_final([s3], [], with_type=False)
    assert plain == [{"session_id": "session-999999", "ranking": RANKING, "top1": SVC}]
    full = compose_final([s3], [typed], with_type=True)
    assert full[0]["ranking_with_fault"] == [
        {"service": SVC, "fault": "cpu starved"}, {"service": SVC_B, "fault": UNDETERMINED},
        {"service": SVC_C, "fault": "latency rose"}]
    assert full[0]["fault_status"] == S4_OK and full[0]["ranking"] == RANKING
    broken = {**typed, "status": S4_PARSE_FAILED, "items": []}
    got = compose_final([s3], [broken], with_type=True)[0]
    assert [x["fault"] for x in got["ranking_with_fault"]] == [None, None, None] and got["fault_status"] == S4_PARSE_FAILED
    with pytest.raises(ValueError):
        compose_final([s3], [{**typed, "services": [SVC_B, SVC]}], with_type=True)       # 不是这份终榜
    with pytest.raises(ValueError):
        compose_final([s3], [], with_type=True)                                            # 类型产物不全


def test_cli_dry_run_builds_prompts_without_llm_or_writes(tmp_path):
    s2_dir, s3_dir = tmp_path / "s2", tmp_path / "s3"
    s2_dir.mkdir()
    s3_dir.mkdir()
    (s2_dir / "session-999999.json").write_text(json.dumps(_s2_doc()), encoding="utf-8")
    (s3_dir / "run_records.jsonl").write_text(json.dumps(_s3_rec()) + "\n", encoding="utf-8")
    out_rel = "delta_rca/outputs/stage4_type_dryrun_test"
    assert not (ROOT / out_rel).exists()
    main(["--stage2-dir", str(s2_dir), "--stage3-dir", str(s3_dir), "--out", out_rel, "--dry-run"])
    assert not (ROOT / out_rel).exists()                                   # 体检不写产物
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["run_records.jsonl", "s2", "s3", "session-999999.json"]
