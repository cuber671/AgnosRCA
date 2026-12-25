"""第一层组件单测（delta_rca；合成数据，零 LLM、零 Prometheus、零 GT）。

锁语义：压缩器确定性 / 次数与首末时间零丢失 / 首发序 / 框架文本零非拉丁；
调用器严格解析、名册映射、名册外 fail-visible、调用失败不崩；合并器成员规则
（A5 + B 榜外补到 8）、交错先验序、拓扑默认不注入、门控信号；契约校验；
驱动端到端（假 LLM + 假统计路）。
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.stage1_nomination.compress import SECTIONS, compress_alerts  # noqa: E402
from delta_rca.stage1_nomination.contract import SCHEMA, validate_pool     # noqa: E402
from delta_rca.stage1_nomination.fuse import fuse_pool                     # noqa: E402
from delta_rca.stage1_nomination.run_stage1 import run_stage1_case         # noqa: E402
from delta_rca.stage1_nomination.semantic import (                         # noqa: E402
    build_prompt, normalize_name, nominate_semantic, parse_candidates)
from delta_rca.stage1_nomination.topological import build_context          # noqa: E402

MEMBERS = ["edge", "api", "auth", "db", "cache", "dns", "otel"]
EDGES = [("edge", "api"), ("api", "auth"), ("auth", "db"), ("api", "cache")]
ROLES = {"edge": "business", "api": "business", "auth": "business", "db": "infra",
         "cache": "infra", "dns": "platform", "otel": "platform"}
T1, T2, T3 = "2026-01-01T00:01:00Z", "2026-01-01T00:02:00Z", "2026-01-01T00:03:00Z"


def _alert(svc, fired, rule="HTTPErrorRateHigh", resolved=None, sev="warning",
           observed=0.05, threshold=0.04, name_key="name", layer="http"):
    ent = [{"type": "service", name_key: svc}]
    return {"alert_id": f"ALT-{svc}-{fired}-{rule}", "fired_at": fired, "resolved_at": resolved,
            "rule_id": rule, "severity": sev, "status": "FIRING", "layer": layer,
            "entities": ent, "labels": {"service": svc},
            "signal": {"signal_name": "http_error_ratio", "observed_value": observed,
                       "threshold": threshold, "operator": ">", "unit": "ratio"}}


ALERTS = [  # 乱序给出：edge T2、api T1（两条，一条已恢复）、清单外实体一条
    _alert("edge", T2, rule="HTTPClientTransportFailure", sev="critical"),
    _alert("api", T3, resolved="2026-01-01T00:03:30Z", observed=0.06),
    _alert("api", T1, resolved="2026-01-01T00:01:15Z"),
    {"alert_id": "ALT-node", "fired_at": T1, "resolved_at": None, "rule_id": "NodePressure",
     "severity": "warning", "status": "FIRING", "entities": [{"type": "node", "name": "node-1"}],
     "labels": {"job": "node-exporter"}, "signal": {}},
]


def _ctx():
    return build_context(ALERTS, MEMBERS, EDGES)


# ---- 压缩器 ----

def test_compress_deterministic_sorted_and_lossless_counts():
    ctx = _ctx()
    c1 = compress_alerts(ALERTS, ctx, ROLES, window_start=T1)
    assert c1 == compress_alerts(list(reversed(ALERTS)), ctx, ROLES, window_start=T1)
    rows = [l for l in c1["text"].splitlines() if " | " in l]
    assert rows[0].startswith("api | HTTPErrorRateHigh x2 | 00:01:00..00:03:30")
    assert rows[0].endswith("| warning | 0.05>0.04 ratio")      # 最早一条的观测
    assert rows[1].startswith("edge | HTTPClientTransportFailure x1 | 00:02:00..00:02:00")
    assert c1["n_rows"] == 2 and c1["n_bearing"] == 2 and c1["n_alerts"] == 4


def test_compress_sections_and_no_cjk():
    # 默认只留时间表（附加小节实测有害）；显式开启才出现两个小节
    plain = compress_alerts(ALERTS, _ctx(), ROLES, window_start=T1)["text"]
    assert "# Static call relations" not in plain and "# Platform" not in plain
    text = compress_alerts(ALERTS, _ctx(), ROLES, window_start=T1, sections=SECTIONS)["text"]
    assert "api -> calls: [auth, cache]; called by: [edge]" in text
    assert "# Platform / infra members" in text and "db, cache, dns, otel" in text
    assert "outside the service inventory: 1" in text            # 清单外不静默丢
    assert all(ord(ch) < 128 for ch in text)                      # EN 载体零非拉丁
    rich = compress_alerts(ALERTS, _ctx(), ROLES, window_start=T1, rich=True)
    assert "HTTPErrorRateHigh[http/http_error_ratio] x2" in rich["text"] and rich["rich"]
    # 只留时间表 + 名序：无附加小节、首行为字典序最小的服务（api < edge）、无位置锚定
    tl = compress_alerts(ALERTS, _ctx(), ROLES, window_start=T1, sections=(), row_order="alpha")
    assert "# Static call relations" not in tl["text"] and "# Platform" not in tl["text"]
    assert [l for l in tl["text"].splitlines() if " | " in l][0].startswith("api |")
    with pytest.raises(ValueError):
        compress_alerts(ALERTS, _ctx(), ROLES, sections=("bogus",))
    with pytest.raises(ValueError):
        compress_alerts(ALERTS, _ctx(), ROLES, row_order="random")


# ---- 调用器 ----

def test_prompt_and_name_normalisation():
    assert normalize_name("service-Finance_Service ", MEMBERS + ["finance-service"]) == "finance-service"
    assert normalize_name("nope", MEMBERS) is None
    p = build_prompt("DATA", "neutral")
    assert "DATA" in p and p.index("DATA") < p.rindex("candidates")
    assert all(ord(ch) < 128 for ch in p)                          # EN 载体零非拉丁
    with pytest.raises(ValueError):
        build_prompt("DATA", "bogus")


def test_only_the_neutral_prompt_is_active_and_its_text_is_frozen():
    """现行提示词只有中性问法这一份，文本冻结（改一个字就是新版本）；引导版不再是可选项。"""
    import hashlib

    from delta_rca.stage1_nomination import semantic as S

    assert S.PROMPT_VARIANTS == ("neutral",) and S.DEFAULT_PROMPT_VARIANT == "neutral"
    head, tail = S._PROMPTS["neutral"]
    assert hashlib.sha256(head.encode("utf-8")).hexdigest()[:12] == "84894b4a1ffc"
    assert hashlib.sha256(tail.encode("utf-8")).hexdigest()[:12] == "951f087b5bbc"
    with pytest.raises(ValueError):
        build_prompt("DATA", "guided")


def test_archived_guided_prompt_is_intact_and_out_of_active_code():
    """没采用的引导版提示词原文存档在 archive/stage1_prompts/：指纹与指纹表一致，现役代码里没有它的原文。"""
    import hashlib

    arch = ROOT / "delta_rca/archive/stage1_prompts"
    table = json.loads((arch / "fingerprints.json").read_text(encoding="utf-8"))
    assert sorted(table) == sorted(p.name for p in arch.glob("*.txt")) == ["guided_head.txt", "guided_tail.txt"]
    for name, fp in table.items():
        assert hashlib.sha256((arch / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()[:12] == fp, name
    assert table == {"guided_head.txt": "b440e37ea4b3", "guided_tail.txt": "cd64e9ab481a"}
    src = (ROOT / "delta_rca/stage1_nomination/semantic.py").read_text(encoding="utf-8")
    assert "prime suspect" not in src and "guided" not in src.replace('stage1_prompts"', "")


def test_stage1_source_states_rules_not_results():
    """第一层源码的注释与说明只写规则：不出现分数、百分比、案例计数、真因、召回、实测叙述、批次名、产物目录名，
    也不出现系统里的服务名。取值的依据统一记在 README。"""
    import ast
    import io
    import re
    import tokenize

    from delta_rca.tests.test_adapter_and_generalization import FORBIDDEN_GEN3_TOKENS

    bad = [re.compile(rx) for rx in (r"AC@", r"\d+\s*%", r"\d+\s*案", r"(?<![-A-Za-z0-9])\d+/\d+", r"真因", r"召回",
                                       r"实测", r"批 delta", r"outputs/[A-Za-z0-9_]")]
    for py in sorted((ROOT / "delta_rca/stage1_nomination").glob("*.py")):
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src)
        texts = [ast.get_docstring(tree)] + [ast.get_docstring(n) for n in ast.walk(tree)
                                             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        texts += [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.COMMENT]
        for text in texts:
            if not text:
                continue
            for rx in bad:
                assert not rx.search(text), f"{py.name}: 注释或说明里出现 {rx.pattern!r}：{rx.search(text).group(0)!r}"
            for tok in FORBIDDEN_GEN3_TOKENS:
                assert tok not in text.lower(), f"{py.name}: 注释或说明里出现系统名 {tok!r}"


def test_parse_strict_json_fences_and_unknown_name():
    assert parse_candidates('```json\n{"candidates": ["api", "service-auth", "api"]}\n```', MEMBERS) == ["api", "auth"]
    with pytest.raises(ValueError):
        parse_candidates('{"candidates": ["api", "not-a-service"]}', MEMBERS)
    with pytest.raises(ValueError):
        parse_candidates("no json here", MEMBERS)
    assert len(parse_candidates('{"candidates": [%s]}' % ",".join(f'"{m}"' for m in MEMBERS), MEMBERS)) == 5


def test_nominate_semantic_statuses():
    ok = nominate_semantic("DATA", MEMBERS, lambda p: ('{"candidates": ["api", "auth"]}', {"input_tokens": 120, "output_tokens": 9}))
    assert ok["status"] == "OK" and ok["ranking"] == ["api", "auth"] and ok["usage"] == {"in": 120, "out": 9}
    bad = nominate_semantic("DATA", MEMBERS, lambda p: ("I think api", {}))
    assert bad["status"] == "A_PARSE_FAILED" and bad["ranking"] == []

    def boom(p):
        raise RuntimeError("endpoint down")
    fail = nominate_semantic("DATA", MEMBERS, boom)
    assert fail["status"] == "A_CALL_FAILED" and "endpoint down" in fail["error"]


# ---- 合并器 ----

def test_fuse_membership_order_metadata_and_c_default_off():
    ctx = _ctx()                                   # api/edge 带警；auth/cache/edge 静默候选
    a = ["api", "edge", "auth", "db", "dns"]
    b = ["cache", "api", "otel", "auth", "db", "edge"]
    out = fuse_pool(a, b, ctx, {"cache": 3.2, "api": 1.0})
    svc = [r["service"] for r in out["pool"]]
    assert svc == ["api", "edge", "auth", "db", "dns", "cache", "otel"]   # A5 + B 榜外补到 k（池不足 8）
    assert out["prior_order"] == ["api", "cache", "edge", "auth", "otel", "db", "dns"]  # 交错
    by = {r["service"]: r for r in out["pool"]}
    assert by["cache"]["paths"] == ["B"] and by["cache"]["rank"] == {"A": None, "B": 1, "C": None}
    assert by["cache"]["b_score"] == 3.2 and by["cache"]["bearing"] is False
    assert by["cache"]["topo_tag"] == "silent-callee"
    assert by["api"]["paths"] == ["A", "B"] and by["api"]["bearing"] is True
    assert by["api"]["first_onset"] == T1 and by["api"]["alert_count"] == 2
    assert out["gates"] == {"agree_top1": False, "n_paths_top1": 2}
    # 拓扑路默认不注入：池成员只能来自 A/B
    assert all("C" not in r["paths"] for r in out["pool"])


def test_fuse_k_cap_and_c_inject_switch():
    ctx = _ctx()
    a, b = ["edge", "api"], ["auth", "db", "cache", "dns", "otel", "api", "edge"]
    assert len(fuse_pool(a, b, ctx)["pool"]) == 7                  # A2 + B 榜外 5 → 不足 8 全收
    assert len(fuse_pool(a, b, ctx, k=20)["pool"]) == 7            # 硬上限不虚报
    on = fuse_pool(a, b, ctx, c_inject=True)
    # 静默候选（auth/cache）已被 B 覆盖 → 开关注入也不新增成员，但会给它们记 C 路名次
    assert [r["service"] for r in on["pool"]] == [r["service"] for r in fuse_pool(a, b, ctx)["pool"]]
    assert next(r for r in on["pool"] if r["service"] == "auth")["paths"] == ["B", "C"]
    on2 = fuse_pool(["edge"], ["api"], ctx, c_inject=True)
    assert [r["service"] for r in on2["pool"]] == ["edge", "api", "auth", "cache"]
    assert on2["pool"][2]["paths"] == ["C"] and on2["pool"][2]["rank"]["C"] == 1


# ---- 契约 ----

def _doc(pool, prior):
    return {"schema": SCHEMA, "session_id": "s", "model": "m", "k": 8, "pool": pool,
            "prior_order": prior, "gates": {"agree_top1": False, "n_paths_top1": 1},
            "status": {"A": "OK", "B": "OK", "C": "TAGS"}}


def test_contract_ok_and_fail_fast():
    rec = {"service": "api", "paths": ["A"], "rank": {"A": 1, "B": None, "C": None},
           "b_score": None, "bearing": True, "first_onset": T1, "alert_count": 1, "topo_tag": "isolated"}
    validate_pool(_doc([rec], ["api"]), MEMBERS)                   # 合法即过
    with pytest.raises(ValueError):
        validate_pool(_doc([rec, rec], ["api", "api"]), MEMBERS)   # 重复
    with pytest.raises(ValueError):
        validate_pool(_doc([rec], ["api", "edge"]), MEMBERS)       # 先验序非池排列
    bad = dict(rec, service="ghost")
    with pytest.raises(ValueError):
        validate_pool(_doc([bad], ["ghost"]), MEMBERS)             # 名册外
    bad2 = dict(rec, paths=["B"])
    with pytest.raises(ValueError):
        validate_pool(_doc([bad2], ["api"]), MEMBERS)              # 声称来自 B 却无名次


# ---- 驱动端到端 ----

def test_run_stage1_case_end_to_end(tmp_path):
    sd = tmp_path / "session-000000"
    sd.mkdir()
    (sd / "session-000000.alert-bundle.json").write_text(json.dumps({
        "observation_window": {"start": T1, "end": T3}, "alerts": ALERTS}), encoding="utf-8")
    stat_rec = {"status": "OK", "ranking": ["cache", "api", "otel", "auth", "db", "edge"],
                "scores": {"cache": 3.2}}
    doc = run_stage1_case(sd, llm_fn=lambda p: ('{"candidates": ["api", "edge"]}', {"input_tokens": 100}),
                          stat_rec=stat_rec, members=MEMBERS, edges=EDGES, roles=ROLES, model="fake")
    validate_pool(doc, MEMBERS)
    assert doc["schema"] == SCHEMA and doc["status"] == {"A": "OK", "B": "OK", "C": "TAGS"}
    assert doc["prior_order"][0] == "api" and doc["usage"]["in"] == 100
    assert doc["compressed"]["n_rows"] == 2
    off = run_stage1_case(sd, llm_fn=None, stat_rec=stat_rec, members=MEMBERS, edges=EDGES,
                          roles=ROLES, use_a=False, use_b=False)
    assert off["status"] == {"A": "A_OFF", "B": "B_OFF", "C": "TAGS"} and off["pool"] == []
