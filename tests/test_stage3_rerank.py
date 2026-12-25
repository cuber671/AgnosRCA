"""第三层组件单元测试（delta_rca；纯合成数据，零 LLM / 零 GT）。

锁语义：
- 候选行序（pool：按进入候选池先后，默认；alpha：纯字母序；候选分档 delta_tier 已删除；EN ASCII 零非拉丁）
- 零 LLM 对照打分器已删除：mode=heuristic 报错
- 严格 JSON 解析（池外服务 fail-visible、围栏兼容、名称规范化、LLM 异常不崩）
- 契约校验（fail-fast 拒重复/超长/池外名）与端到端驱动
- listwise_causal 变体：出榜前先写因果梳理，键顺序固定「先对账、后点名」；默认变体仍是 listwise
- listwise_check 变体（批 delta-checklist）：出榜前先给表内每个候选填一张小格表（状态事件 / 自身变化 / 调用边方向），
  判读原则与其他变体字节级相同；格表须覆盖全池、字段类型严格，漏行或写坏一律解析失败（代码不补格）；只支持 mode=llm
- 模型可见提示词按指纹冻结（判读原则与两个回复格式）
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.stage3_rerank.contract import (                              # noqa: E402
    CHECK_VARIANT, SCHEMA, validate_ranking,
)
from delta_rca.stage3_rerank.prompt import (                           # noqa: E402
    DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, PROMPT_VARIANTS, TABLE_ORDERS, build_rerank_prompt,
    build_rerank_table, evidence_rules, order_candidates_for_view, reply_tail,
)
from delta_rca.stage3_rerank.rerank import (                           # noqa: E402
    S3_CALL_FAILED, S3_OK, S3_PARSE_FAILED, parse_ranking, parse_wanted, rerank_llm,
)
from delta_rca.stage3_rerank.run_stage3 import _record, run_stage3_case   # noqa: E402


def _cand(svc, *, rank_a=None, rank_b=None, own=(), e_in=(), e_out=(),
          added=False, reason=None, role="business"):
    return {
        "service": svc, "role": role,
        "stage1": {"in_stage1": not added, "paths": (["A"] if rank_a else []) + (["B"] if rank_b else []),
                   "rank": {"A": rank_a, "B": rank_b, "C": None}, "b_score": None,
                   "bearing": bool(rank_a), "first_onset": "2026-11-10T16:17:00Z" if rank_a else None,
                   "alert_count": 2 if rank_a else 0, "topo_tag": "origin-like"},
        "stage2_added": added, "added_reason": reason, "added_triggers": [],
        "n_observed": 5,
        "own_deltas": list(own), "magnitudes": {},
        "edges_in_new": list(e_in), "edges_out_new": list(e_out),
    }


def _s2_doc():
    edge = {"caller": "api-gateway", "callee": "mysql", "kind": "error", "unit": "spans",
            "status": "CHANGED", "base": 0, "fault": 25, "ratio": None, "z": 25.0, "magnitude": 25.0}
    cands = [
        _cand("api-gateway", rank_a=1, e_out=[edge]),
        _cand("credit-service", rank_a=2),
        _cand("auth-service", rank_b=1,
              own=[{"signal": "http_latency_p95", "tier": "primary", "unit": "s", "modality": "metric",
                    "status": "CHANGED", "base": 0.2, "fault": 1.4, "ratio": 7.0, "change": 6.0, "magnitude": 6.0}]),
        _cand("mysql", added=True, reason="platform_probe", role="platform",
              own=[{"signal": "mysql_up", "tier": "primary", "unit": "bool", "modality": "metric",
                    "status": "ZERO_DIP", "base": 1.0, "fault": 0.5, "fault_min": 0.0, "change": -0.5, "magnitude": 1.0}],
              e_in=[edge]),
        _cand("redis", rank_b=2, role="platform"),
        _cand("finance-service", rank_a=3),
    ]
    return {
        "session_id": "session-999999",
        "window": {"start": "2026-11-10T16:16:00Z", "end": "2026-11-10T16:20:00Z"},
        "baseline_window": {"start": "2026-11-10T16:12:00Z", "end": "2026-11-10T16:16:00Z"},
        "stage1_k": 5, "k": len(cands),
        "stage1_gates": {"agree_top1": False, "n_paths_top1": 1},
        "stage1_prior_order": ["api-gateway", "auth-service", "credit-service", "redis", "finance-service"],
        "pool_services": [c["service"] for c in cands],
        "added_services": ["mysql"],
        "candidates": cands,
        "active_edges": [edge], "edge_magnitudes": {}, "flat_total": 0,
        "config": {"guardrails": {"min_points": 2}},
    }


def test_pool_order_and_ascii_prompt():
    doc = _s2_doc()
    # 加入一条池外服务边，锁死表绝不泄露池外服务名、不含静态 topo 标签
    ext_edge = {"caller": "outside-caller", "callee": "mysql", "kind": "error", "unit": "spans",
                "verdict": "UP", "base": 0, "fault": 9, "ratio": None}
    doc["candidates"][3]["edges_in_new"].append(ext_edge)
    doc["active_edges"].append(ext_edge)

    assert TABLE_ORDERS == ("pool", "alpha") and DEFAULT_TABLE_ORDER == "pool"
    assert [c["service"] for c in order_candidates_for_view(doc["candidates"], "pool")] == doc["pool_services"]
    assert [c["service"] for c in order_candidates_for_view(doc["candidates"], "alpha")] == sorted(doc["pool_services"])
    with pytest.raises(ValueError):                               # 候选分档行序已删除
        order_candidates_for_view(doc["candidates"], "delta_tier")
    tbl = build_rerank_table(doc, "pool")
    assert "outside-caller" not in tbl["text"]
    assert "origin-like" not in tbl["text"] and "victim-like" not in tbl["text"]
    assert "ext-> err 0->9 (z?)" in tbl["text"]                   # 池外对端匿名，边只列事实
    for v in PROMPT_VARIANTS:
        p = build_rerank_prompt(tbl["text"], k=5, variant=v)
        assert all(ord(ch) < 128 for ch in p)
        assert "mysql" in p and "->mysql err 0->25" in p
    with pytest.raises(ValueError):
        build_rerank_prompt("X", variant="bogus")


def test_causal_variant_makes_the_model_account_before_it_names_a_source():
    """listwise_causal：出榜前先写因果梳理，键顺序固定为「先对账、后点名」——逐个 contender 写 for / against，
    再写 ruled_out，再写 source，最后才写 ranking；判读原则与其他变体字节级相同；不带门槛、判决词，也不带「最早」
    这类与原则 2（告警早不压过直接变化）相冲的措辞；默认变体仍是 listwise（现行主方法提示词不变）。"""
    text = build_rerank_table(_s2_doc(), "pool")["text"]
    assert PROMPT_VARIANTS == ("listwise", "listwise_reason", "listwise_causal", CHECK_VARIANT)
    assert DEFAULT_PROMPT_VARIANT == "listwise"
    p = build_rerank_prompt(text, k=5, variant="listwise_causal")
    assert all(ord(ch) < 128 for ch in p) and evidence_rules(5) in p
    order = [p.index(f'"{key}"') for key in ("contenders", "ruled_out", "source", "ranking")]
    assert order == sorted(order)                                   # 推理字段全部排在 ranking 之前
    assert p.index("most likely ROOT CAUSE services") < order[0]     # 判读原则在因果梳理之前
    assert "only after every contender entry is complete" in p and "2-3 strongest contenders" in p
    assert "first column of the table" in p and "5 distinct services" in p and p.count("<service") == 5
    p3 = build_rerank_prompt(text, k=3, variant="listwise_causal")
    assert "3 distinct services" in p3 and p3.count("<service") == 3
    tail = reply_tail(5, "listwise_causal").lower()
    assert "earliest" not in tail and "probe" not in tail and "threshold" not in tail
    for w in ("NEW", "SURGE", "ZERO_DIP", "DROP", "CHRONIC", "QUIET", "NO_DATA", "FLAT", "UP", "DOWN", "VICTIM_ONLY"):
        assert w not in p, w                                          # 判决词 / 档位标签不进提示词
    # 默认变体与一句理由变体不带因果梳理（判读原则里的 contenders 一词不是 JSON 键）：现行主方法提示词不变
    assert '"contenders"' not in build_rerank_prompt(text)
    assert '"contenders"' not in build_rerank_prompt(text, variant="listwise_reason")


def test_causal_json_is_parsed_and_the_written_analysis_is_recorded():
    doc = _s2_doc()
    reply = (
        '```json\n{"contenders": ['
        '{"service": "mysql", "for": "up_status 1->0.5, fault-window min 0", "against": "none: no other candidate explains it"},'
        '{"service": "api-gateway", "for": "calls to mysql err 0->25", '
        '"against": "its own signals did not move; the errors are on calls to mysql"}],'
        '"ruled_out": "api-gateway: errors only on calls out",'
        '"source": "mysql: health gauge reached 0; api-gateway fails calling it",'
        '"ranking": ["mysql", "api-gateway", "auth-service", "redis", "credit-service"]}\n```'
    )
    seen: list[str] = []
    def llm(p):
        seen.append(p)
        return reply, {"input_tokens": 900, "output_tokens": 120}
    r = rerank_llm(doc, llm, variant="listwise_causal")
    assert r["status"] == S3_OK and r["variant"] == "listwise_causal"
    assert r["ranking"] == ["mysql", "api-gateway", "auth-service", "redis", "credit-service"]   # 嵌套对象不干扰外层裁决
    assert '"contenders"' in seen[0] and seen[0].index('"contenders"') < seen[0].index('"ranking"')
    written = json.loads(r["reason"])                              # 模型出榜前写下的因果梳理原样入档（逐案复盘用）
    assert [c["service"] for c in written["contenders"]] == ["mysql", "api-gateway"]
    assert written["source"].startswith("mysql") and written["ruled_out"].startswith("api-gateway")
    d = run_stage3_case(doc, mode="llm", model="fake", llm_fn=lambda p: (reply, {}), k=5, variant="listwise_causal")
    assert d["variant"] == "listwise_causal" and d["ranking"][0] == "mysql" and json.loads(d["reason"])["contenders"]
    # 模型若把梳理与终榜拆成两个对象：终榜仍取最后一个满足契约的对象（梳理不在同一对象里则不入档）
    split = ('{"contenders": [{"service": "mysql", "for": "gauge reached 0", "against": "none"}], "ruled_out": "none", '
             '"source": "mysql"}\n{"ranking": ["mysql", "api-gateway", "auth-service", "redis", "credit-service"]}')
    r2 = rerank_llm(doc, lambda p: (split, {}), variant="listwise_causal")
    assert r2["status"] == S3_OK and r2["ranking"][0] == "mysql" and "reason" not in r2
    # 字符串里夹了未转义引号 → 整个对象不合法，如实报解析失败（不猜、不兜底）
    broken = ('{"contenders": [{"service": "mysql", "for": "gauge "reached" 0", "against": "none"}], "ruled_out": "none", '
              '"source": "mysql", "ranking": ["mysql", "api-gateway", "auth-service", "redis", "credit-service"]}')
    r3 = rerank_llm(doc, lambda p: (broken, {}), variant="listwise_causal")
    assert r3["status"] == S3_PARSE_FAILED and r3["ranking"] == [] and "contenders" in r3["raw_head"]
    # 其他变体的 reason 语义不变：listwise 无 reason，listwise_reason 取一句话
    assert "reason" not in rerank_llm(doc, lambda p: ('{"ranking": ["mysql", "api-gateway"]}', {}))
    one = rerank_llm(doc, lambda p: ('{"reason": "mysql gauge reached 0", "ranking": ["mysql", "api-gateway"]}', {}),
                     variant="listwise_reason")
    assert one["reason"] == "mysql gauge reached 0"


def test_parse_ranking_pool_strict_and_statuses():
    pool = _s2_doc()["pool_services"]
    rk, rsn = parse_ranking('```json\n{"ranking": ["mysql", "service-Auth_Service", "mysql"]}\n```', pool)
    assert rk == ["mysql", "auth-service"] and rsn is None
    # 逆向多候选解析：前文散文夹带花括号日志/说明时，仍稳稳提取末尾合法裁决 JSON
    chatty = (
        'Observed log snippet {"error": "timeout", "code": 500} and partial {broken brace.\n'
        'Therefore the final verdict is:\n'
        '{"ranking": ["mysql", "auth-service", "redis"]}\n'
        'Note: {"meta": "ignored trailing object"}'
    )
    rk2, _ = parse_ranking(chatty, pool)
    assert rk2 == ["mysql", "auth-service", "redis"]
    with pytest.raises(ValueError):
        parse_ranking('{"ranking": ["mysql", "not-in-pool"]}', pool)
    with pytest.raises(ValueError):
        parse_ranking("no json", pool)

    ok = rerank_llm(_s2_doc(), lambda p: ('{"ranking": ["mysql", "auth-service", "redis", "api-gateway", "credit-service"]}',
                                          {"input_tokens": 700, "output_tokens": 30}))
    assert ok["status"] == S3_OK and ok["ranking"][0] == "mysql" and ok["usage"] == {"in": 700, "out": 30}
    bad = rerank_llm(_s2_doc(), lambda p: ('{"ranking": ["ghost"]}', {}))
    assert bad["status"] == S3_PARSE_FAILED and bad["ranking"] == []

    def boom(p):
        raise RuntimeError("timeout")
    fail = rerank_llm(_s2_doc(), boom)
    assert fail["status"] == S3_CALL_FAILED and "timeout" in fail["error"]


def test_run_stage3_case_and_contract_fail_fast():
    s2 = _s2_doc()
    with pytest.raises(ValueError):                              # 零 LLM 对照打分器已删除
        run_stage3_case(s2, mode="heuristic")
    l = run_stage3_case(s2, mode="llm", model="fake",
                        llm_fn=lambda p: ('{"ranking": ["mysql", "auth-service", "redis", "credit-service", "api-gateway"]}', {}))
    assert l["schema"] == SCHEMA and l["status"] == S3_OK
    with pytest.raises(ValueError):
        validate_ranking({**l, "ranking": ["mysql", "mysql"]}, s2["pool_services"])
    with pytest.raises(ValueError):
        validate_ranking({**l, "ranking": ["outside-svc"]}, s2["pool_services"])
    with pytest.raises(ValueError):
        validate_ranking({**l, "mode": "heuristic"}, s2["pool_services"])


def _check_entry(svc, state_event, own_change, calls):
    return (f'{{"service": "{svc}", "state_event": {str(state_event).lower()}, '
            f'"own_change": {str(own_change).lower()}, "calls": "{calls}"}}')


GOOD_CHECKS = ", ".join([
    _check_entry("mysql", True, True, "in"),
    _check_entry("api-gateway", False, False, "out"),
    _check_entry("service-Auth_Service", False, True, "none"),          # 名称变体由同一套 normalize_name 归一
    _check_entry("credit-service", False, False, "none"),
    _check_entry("redis", False, False, "none"),
    _check_entry("finance-service", False, False, "none"),
])
GOOD_REPLY = ('{"checks": [' + GOOD_CHECKS + '], '
              '"ranking": ["mysql", "api-gateway", "auth-service", "redis", "credit-service"]}')


def test_check_variant_makes_the_model_read_every_row_before_it_ranks():
    """listwise_check：出榜前先给表内每个候选填一张小格表（状态事件 / 自身变化 / 调用边方向），三格都是「这一行里
    列没列出某类事实」的读数，不是判决；判读原则与其他变体字节级相同（只改回复格式这一个变量）；格表的 JSON 键排在
    ranking 之前；不带判决词 / 档位标签；其他三个变体的提示词不带格表（现行主方法提示词不变）。"""
    text = build_rerank_table(_s2_doc(), "pool")["text"]
    assert DEFAULT_PROMPT_VARIANT == "listwise" and CHECK_VARIANT == "listwise_check"
    p = build_rerank_prompt(text, k=5, variant=CHECK_VARIANT)
    assert all(ord(ch) < 128 for ch in p) and evidence_rules(5) in p
    order = [p.index(f'"{key}"') for key in ("checks", "ranking")]
    assert order == sorted(order)                                       # 格表排在 ranking 之前
    assert p.index("most likely ROOT CAUSE services") < order[0]         # 判读原则在格表之前
    assert "one entry per candidate row of the table" in p and "reading only that candidate's own row" in p
    assert "exactly one entry for every service in the first column" in p and "leave none out" in p
    assert "fill in every entry before writing" in p and "5 distinct services" in p and p.count("<service") == 5
    p3 = build_rerank_prompt(text, k=3, variant=CHECK_VARIANT)
    assert "3 distinct services" in p3 and p3.count("<service") == 3
    tail = reply_tail(5, CHECK_VARIANT).lower()
    for w in ("earliest", "probe", "threshold"):
        assert w not in tail, w
    for w in ("NEW", "SURGE", "ZERO_DIP", "DROP", "CHRONIC", "QUIET", "NO_DATA", "VICTIM_ONLY"):
        assert w not in p, w                                              # 判决词 / 档位标签不进提示词
    for v in ("listwise", "listwise_reason", "listwise_causal"):
        assert '"checks"' not in build_rerank_prompt(text, variant=v)       # 其他变体不带格表


def test_checklist_json_is_validated_covering_the_pool_and_recorded():
    doc = _s2_doc()
    pool = doc["pool_services"]
    seen: list[str] = []

    def llm(p):
        seen.append(p)
        return GOOD_REPLY, {"input_tokens": 900, "output_tokens": 200}
    r = rerank_llm(doc, llm, variant=CHECK_VARIANT)
    assert r["status"] == S3_OK and r["variant"] == CHECK_VARIANT and "reason" not in r
    assert r["ranking"] == ["mysql", "api-gateway", "auth-service", "redis", "credit-service"]
    assert [c["service"] for c in r["checks"]] == pool                    # 格表按表内行序归位
    assert r["checks"][3] == {"service": "mysql", "state_event": True, "own_change": True, "calls": "in"}
    assert r["checks"][2]["own_change"] is True and r["checks"][0]["calls"] == "out" and r["usage"] == {"in": 900, "out": 200}
    assert seen[0].index('"checks"') < seen[0].index('"ranking"')
    d = run_stage3_case(doc, mode="llm", model="fake", llm_fn=lambda p: (GOOD_REPLY, {}), k=5, variant=CHECK_VARIANT)
    assert d["variant"] == CHECK_VARIANT and d["checks"] == r["checks"] and d["ranking"] == r["ranking"]
    assert _record(d)["checks"] == r["checks"]                            # 逐案记录带格表（评价侧核对读数是否如实）
    validate_ranking(d, pool)
    # 漏一个候选、字段不是布尔、calls 不在词表、榜与格表拆成两个对象、榜里有池外名 → 一律解析失败，代码不补格、不补位
    for bad in (
        GOOD_REPLY.replace(", " + _check_entry("redis", False, False, "none"), ""),            # 漏一行
        GOOD_REPLY.replace(_check_entry("mysql", True, True, "in"),
                           '{"service": "mysql", "state_event": "false", "own_change": true, "calls": "in"}'),   # 布尔格写成字符串
        GOOD_REPLY.replace('"calls": "out"', '"calls": "both-or-none"'),
        GOOD_REPLY.replace(_check_entry("redis", False, False, "none"), _check_entry("mysql", False, False, "none")),
        '{"checks": [' + GOOD_CHECKS + ']}\n{"ranking": ["mysql", "api-gateway", "auth-service", "redis", "credit-service"]}',
        GOOD_REPLY.replace('"credit-service"]}', '"outside-svc"]}'),
    ):
        f = rerank_llm(doc, lambda p, _b=bad: (_b, {}), variant=CHECK_VARIANT)
        assert f["status"] == S3_PARSE_FAILED and f["ranking"] == [] and "checks" not in f, bad[:60]
    # 契约：OK 态格表必须覆盖全池且字段合法；失败态不许带格表
    with pytest.raises(ValueError):
        validate_ranking({**d, "checks": d["checks"][:5]}, pool)
    with pytest.raises(ValueError):
        validate_ranking({**d, "checks": []}, pool)
    with pytest.raises(ValueError):
        validate_ranking({**d, "checks": [{**d["checks"][0], "calls": "maybe"}, *d["checks"][1:]]}, pool)
    with pytest.raises(ValueError):
        validate_ranking({**d, "status": S3_PARSE_FAILED, "ranking": []}, pool)          # 失败态却带着格表
    failed = run_stage3_case(doc, mode="llm", model="fake",
                             llm_fn=lambda p: ('{"ranking": ["mysql", "auth-service"]}', {}), variant=CHECK_VARIANT)
    assert failed["status"] == S3_PARSE_FAILED and failed["ranking"] == [] and failed["checks"] == []
    validate_ranking(failed, pool)
    # 只支持一次过堂：补查 / 菜单模式的回复格式没带格表，点名即报错（不静默退回普通格式）
    with pytest.raises(ValueError, match="listwise_check"):
        run_stage3_case(doc, mode="probed_llm", model="fake", llm_fn=lambda p: (GOOD_REPLY, {}), variant=CHECK_VARIANT)
    # 其他变体的行为不变：不读格表（模型多写了也不入档）、不产生 checks 键
    plain = rerank_llm(doc, lambda p: (GOOD_REPLY, {}))
    assert plain["status"] == S3_OK and "checks" not in plain
    assert "checks" not in run_stage3_case(doc, mode="llm", model="fake", llm_fn=lambda p: (GOOD_REPLY, {}))
    assert "checks" not in _record(run_stage3_case(doc, mode="llm", model="fake", llm_fn=lambda p: (GOOD_REPLY, {})))


def test_model_visible_prompt_fingerprints_are_frozen():
    """模型可见提示词按指纹冻结（sha256 前 12 位）：判读原则（四处共用）与一次过堂的默认 / 小格表两种回复格式。
    改一个字就是新版本，须如实标注并重立预注册。"""
    def fp(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    assert fp(evidence_rules(5)) == "510785099694"
    assert fp(reply_tail(5, "listwise")) == "b0703e2a0296"
    assert fp(reply_tail(5, CHECK_VARIANT)) == "fe0776494951"
    assert fp(build_rerank_prompt("<TABLE>", 5, CHECK_VARIANT)) == "2ae58f5f1c33"     # 任务说明 + 占位表 + 原则 + 格表格式
    assert fp(build_rerank_prompt("<TABLE>", 5)) == "8eb8b62732c0"                    # 现行主方法整份提示词（占位表）
    # 调用边错误分组栏的固定文字（表头 + 图例说明）与三项预算也冻结：栏内容随案变，固定部分改一个字就是新版本
    from delta_rca.stage3_rerank import content_table as C
    assert fp(C.CALL_HEAD + C._CALL_LEGEND) == "48435dcc102e"
    assert (C.CALL_CAP, C.EDGE_CAP, C.MAX_ERROR_EDGES) == (480, 240, 3)


def test_call_error_column_is_opt_in_and_reaches_the_model():
    """调用边错误分组栏（批 delta-content-table 的 LLM 实验，--call-errors）：不给 call_cells 时表与提示词逐字节不变
    （现行主方法不受影响）；给了则只在每行末尾多一栏，判读原则与回复格式不变；逐案产物记下当时取到的栏内容；
    行序换成字母序时内容栏跟着行走；只支持一次过堂。"""
    from delta_rca.stage3_rerank.content_table import CALL_HEAD
    doc = _s2_doc()
    cells = {s: "none" for s in doc["pool_services"]}
    cells["mysql"] = "[edge:api-gateway->mysql] err 0->25; http=500(0->25)"
    plain = build_rerank_table(doc, "pool")["text"].splitlines()
    extra = build_rerank_table(doc, "pool", call_cells=cells)["text"].splitlines()
    assert len(plain) == len(extra) and extra[0] == plain[0] and extra[-1] == plain[-1]
    assert extra[1] == plain[1][:-1] + f" | {CALL_HEAD})" and CALL_HEAD in extra[2]
    for i, svc in enumerate(doc["pool_services"]):                         # 原 9 列逐字节在前，内容栏追加在后
        assert extra[3 + i] == plain[3 + i] + f" | {cells[svc]}"
    alpha = build_rerank_table(doc, "alpha", call_cells=cells)["text"].splitlines()
    for i, svc in enumerate(sorted(doc["pool_services"])):
        assert alpha[3 + i].startswith(svc + " | ") and alpha[3 + i].endswith("| " + cells[svc])
    seen: list[str] = []

    def llm(p):
        seen.append(p)
        return '{"ranking": ["mysql", "api-gateway", "auth-service", "redis", "credit-service"]}', {}
    r = rerank_llm(doc, llm, call_cells=cells)
    assert r["status"] == S3_OK and CALL_HEAD in seen[0] and "[edge:api-gateway->mysql]" in seen[0]
    assert evidence_rules(5) in seen[0] and seen[0].endswith(reply_tail(5))       # 判读原则与回复格式都不变
    d = run_stage3_case(doc, mode="llm", model="fake", llm_fn=lambda p: ('{"ranking": ["mysql"]}', {}), call_cells=cells)
    assert d["call_cells"] == cells and d["call_errors"] is True and _record(d)["call_errors"] is True
    d0 = run_stage3_case(doc, mode="llm", model="fake", llm_fn=lambda p: ('{"ranking": ["mysql"]}', {}))
    assert "call_cells" not in d0 and "call_errors" not in _record(d0)            # 不开开关：产物与记录都不带新键
    with pytest.raises(ValueError, match="只支持 mode=llm"):
        run_stage3_case(doc, mode="probed_llm", model="fake",
                        llm_fn=lambda p: ('{"ranking": ["mysql"]}', {}), call_cells=cells)


# ---------- model_select（两段式主方法：菜单点名 → 装栏 → 正式判读）----------

def _rr_cells(services):
    return {"rule_cells": {s: "UpLatency(x3)" for s in services},
            "sweep_cells": {s: "raw_q 1->2" for s in services},
            "log_cells": {s: "none" for s in services},
            "call_cells": {s: "err 0->1" for s in services}}


class _MenuFake:
    """两段假模型：菜单段回点名 JSON，判读段回合法榜单；记下每次收到的提示词。"""

    def __init__(self, wanted=("alert_rules", "sweep", "logs", "calls")):
        self.wanted = list(wanted)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if '"wanted"' in prompt:
            return json.dumps({"wanted": self.wanted}), {"input_tokens": 5, "output_tokens": 2}
        return json.dumps({"ranking": ["mysql", "api-gateway", "auth-service"]}), {"input_tokens": 7, "output_tokens": 3}


def test_parse_wanted_normalizes_and_fails_fast():
    assert parse_wanted('{"wanted": ["calls", "alert_rules"]}') == ["alert_rules", "calls"]
    assert parse_wanted('{"wanted": []}') == []
    for bad in ("not json", '{"wanted": ["sweep", "nope"]}', '{"wanted": ["sweep", "sweep"]}',
                '{"wanted": "sweep"}', '{"ranking": []}'):
        with pytest.raises(ValueError):
            parse_wanted(bad)


def test_model_select_two_call_flow_ranks_from_chosen_columns():
    doc = _s2_doc()
    cells = _rr_cells(doc["pool_services"])
    llm = _MenuFake()
    out = rerank_llm(doc, llm, k=5, branch_cells={"enrichment": "model_select", **cells})
    assert len(llm.prompts) == 2
    assert llm.prompts[0].startswith("You are triaging") and '"wanted"' in llm.prompts[0]   # 第一段：菜单点名
    assert "Evidence-layer verdict" in llm.prompts[1] and evidence_rules(5) in llm.prompts[1]  # 第二段：正式判读
    assert "UpLatency(x3)" in llm.prompts[1]                            # 点名的栏确实装进了第二段的表
    assert out["status"] == S3_OK and out["llm_calls"] == 2
    assert out["wanted"] == "alert_rules,sweep,logs,calls"
    assert out["usage"] == {"in": 12, "out": 5}                          # 两段用量合并


def test_model_select_empty_wanted_keeps_the_bare_table():
    doc = _s2_doc()
    cells = _rr_cells(doc["pool_services"])
    llm = _MenuFake(wanted=[])
    out = rerank_llm(doc, llm, k=5, branch_cells={"enrichment": "model_select", **cells})
    assert out["status"] == S3_OK and out["wanted"] == ""
    assert "UpLatency(x3)" not in llm.prompts[1]                         # 空点名：裸核表直判


def test_model_select_menu_parse_failure_is_visible():
    doc = _s2_doc()
    cells = _rr_cells(doc["pool_services"])
    calls = []

    def llm(prompt):
        calls.append(prompt)
        if '"wanted"' in prompt:
            return "I want everything!", {"input_tokens": 3, "output_tokens": 1}
        raise AssertionError("不应进入第二段")

    out = rerank_llm(doc, llm, k=5, branch_cells={"enrichment": "model_select", **cells})
    assert out["status"] == S3_PARSE_FAILED and len(calls) == 1          # 点名解析失败：可见失败，不进第二段
    assert "llm_calls" not in out and out["raw_head"].startswith("I want")


def test_model_select_call_count_reaches_the_case_record():
    doc = _s2_doc()
    cells = {"enrichment": "model_select", **_rr_cells(doc["pool_services"])}
    two = _record(run_stage3_case(doc, mode="llm", model="fake", llm_fn=_MenuFake(), k=5, branch_cells=cells))
    one = _record(run_stage3_case(doc, mode="llm", model="fake", llm_fn=lambda p: (GOOD_REPLY, {}), k=5))
    assert two["llm_calls"] == 2 and two["usage"] == {"in": 12, "out": 5}   # 两段式：逐案记录如实记 2 次调用
    assert one["llm_calls"] == 1                                            # 单次调用路径不变
    assert "llm_calls" not in run_stage3_case(doc, mode="llm", model="fake", llm_fn=lambda p: (GOOD_REPLY, {}), k=5)

    def llm(prompt):
        return "I want everything!", {"input_tokens": 3, "output_tokens": 1}

    d = run_stage3_case(doc, mode="llm", model="fake", llm_fn=llm, k=5, branch_cells=cells)
    assert d["status"] == S3_PARSE_FAILED and _record(d)["llm_calls"] == 1    # 点名段就失败：只调了 1 次
