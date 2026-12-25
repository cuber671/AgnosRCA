"""裁判与故障类型目录单元测试（delta_rca/eval；纯合成目录，零 LLM / 零 GT）。

锁语义：
- 目录从 GT 条目构建：类型名 / 通俗写法 / 大类 / 案数；易混关系取对称闭包（GT 的清单是单向写的）
- 裁判是盲判：提示词里只有编号的说法和类型目录——没有服务名、没有事实表、没有真因（函数签名里就没有这些参数）
- 严格解析：按编号归位、须覆盖每条说法；只认目录内的类型名或 NONE；只有一条说法时才认裸标签
- 每案每遍一次调用（整份排序的说法一起判），默认判两遍、逐遍入档；不可用的说法（undetermined）不进提示词
- top1_alone：每遍另把第 1 名的说法单独再判一次入档（核对合判有没有被同案说法带偏）；第 1 名说法不可用时不做
- 第四层整案没有可用说法（调用 / 解析失败 / 载体违规）时裁判不调用模型，直接记 NONE 并标明原因
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from delta_rca.eval.fault_types import (                                    # noqa: E402
    build_catalog, entry_of, is_confusable, load_catalog,
)
from delta_rca.archive.stage4_judge import (                                   # noqa: E402
    JUDGE_CALL_FAILED, JUDGE_OK, JUDGE_PARSE_FAILED, NONE_LABEL, build_judge_prompt, judge_case,
    judge_statements, parse_judge,
)


def _e(ft, display, family, conf=(), fault_name=None):
    return {"fault_type": ft, "display": display, "fault_name": fault_name, "family": family,
            "confusable_with": list(conf)}


CAT = build_catalog([
    _e("mem_pressure", "Container memory pressure", "R", ["oom_quota"]),
    _e("oom_quota", "OOMKilled by memory quota", "R", ["mem_pressure"]),
    _e("oom_quota", "OOMKilled by memory quota", "R"),                      # 同一类型的第二案
    _e("cpu_cap", "CPU limit squeeze", "R", ["cpu_full"], fault_name="Container CPU Limit Squeeze"),
    _e("cpu_full", "CPU resource saturation", "R"),
    _e("net_loss", "Packet loss 10 percent", "N"),
])
NAMES = frozenset(CAT["types"])


def test_catalog_counts_families_and_symmetric_confusable():
    assert set(CAT["types"]) == {"mem_pressure", "oom_quota", "cpu_cap", "cpu_full", "net_loss"}
    assert CAT["types"]["oom_quota"]["cases"] == 2 and CAT["types"]["net_loss"]["cases"] == 1
    assert CAT["types"]["cpu_cap"]["fault_name"] == "Container CPU Limit Squeeze"
    assert CAT["types"]["mem_pressure"]["fault_name"] is None and CAT["types"]["net_loss"]["family"] == "N"
    assert is_confusable("mem_pressure", "oom_quota", CAT) and is_confusable("oom_quota", "mem_pressure", CAT)
    assert is_confusable("cpu_full", "cpu_cap", CAT)                        # GT 只在一侧写了清单：取对称闭包
    assert not is_confusable("net_loss", "oom_quota", CAT)
    with pytest.raises(ValueError):
        build_catalog([{"display": "no type key"}])
    gt_json = {"fault": {"display_name": "Packet loss 10 percent", "fault_name": "Packet Loss"},
               "grading": {"fault_type": "net_loss", "family": "F1", "confusable_with": ["net_delay"]}}
    assert entry_of(gt_json) == {"fault_type": "net_loss", "display": "Packet loss 10 percent",
                                 "fault_name": "Packet Loss", "family": "F1", "confusable_with": ["net_delay"]}


def test_load_catalog_reads_every_ground_truth_dir(tmp_path):
    for sid, ft in (("session-000001", "net_loss"), ("session-000002", "net_loss"), ("session-000003", "oom_quota")):
        d = tmp_path / f"{sid}__{ft}"
        d.mkdir()
        (d / "ground_truth.json").write_text(
            '{"fault": {"display_name": "D", "fault_name": null}, "grading": {"fault_type": "%s", "family": "F1"}}' % ft,
            encoding="utf-8")
    cat = load_catalog(tmp_path)
    assert cat["types"]["net_loss"]["cases"] == 2 and cat["types"]["oom_quota"]["cases"] == 1
    assert cat["sessions"] == {"session-000001": {"type": "net_loss", "family": "F1"},
                               "session-000002": {"type": "net_loss", "family": "F1"},
                               "session-000003": {"type": "oom_quota", "family": "F1"}}
    with pytest.raises(FileNotFoundError):
        load_catalog(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        load_catalog(tmp_path / "empty")


def test_judge_prompt_is_blind_ascii_and_lists_every_type():
    first = "memory usage climbed to the limit and the container was killed"
    prompt = build_judge_prompt([first, "latency rose"], CAT)
    assert prompt.isascii()
    assert f"1. {first}" in prompt and "2. latency rose" in prompt            # 说法按编号列出
    for name, meta in CAT["types"].items():
        assert name in prompt and meta["display"] in prompt                 # 每个类型名和通俗写法都在名单里
    assert NONE_LABEL in prompt and "strict JSON" in prompt and '"labels"' in prompt
    assert prompt.count('"n": ') == 2 and prompt.count(f'({CAT["types"]["cpu_cap"]["fault_name"]})') == 1
    assert set(inspect.signature(build_judge_prompt).parameters) == {"statements", "catalog"}   # 没有服务 / 表 / 真因参数
    with pytest.raises(ValueError):
        build_judge_prompt([], CAT)


def test_parse_judge_accepts_only_catalog_names_or_none():
    two = '{"labels": [{"n": 1, "type": "oom_quota"}, {"n": 2, "type": "NONE"}]}'
    assert parse_judge(two, NAMES, 2) == ["oom_quota", NONE_LABEL]
    swapped = '```json {"labels": [{"n": 2, "type": "cpu_cap"}, {"n": 1, "type": "net_loss"}]} ```'
    assert parse_judge(swapped, NAMES, 2) == ["net_loss", "cpu_cap"]        # 按编号归位，不看书写顺序
    assert parse_judge('{"labels": [{"n": 1, "type": "oom_quota"}]}', NAMES, 1) == ["oom_quota"]
    assert parse_judge('`cpu_cap`.', NAMES, 1) == ["cpu_cap"]               # 只有一条说法时裸标签也认（无歧义）
    for bad, n in (('{"labels": [{"n": 1, "type": "not_a_type"}]}', 1),
                   ('{"labels": [{"n": 1, "type": "oom_quota"}]}', 2),       # 缺第 2 条
                   ('{"labels": [{"n": 3, "type": "oom_quota"}]}', 2),       # 编号越界
                   ('{"labels": [{"n": 1, "type": "oom_quota"}, {"n": 1, "type": "NONE"}]}', 2),   # 同一条写两遍
                   ('{"labels": [{"n": true, "type": "oom_quota"}]}', 2),    # 编号不是整数
                   ('{"label": "oom_quota"}', 1), ("I cannot decide", 1),
                   ('{"type": "oom_quota"}', 2), ("`oom_quota`.", 2)):       # 多条说法不能靠旧格式 / 裸标签蒙混
        with pytest.raises(ValueError):
            parse_judge(bad, NAMES, n)


def test_judge_statements_ok_and_failed():
    calls = []

    def ok(p):
        calls.append(p)
        return '{"labels": [{"n": 1, "type": "oom_quota"}, {"n": 2, "type": "NONE"}]}', {"input_tokens": 40, "output_tokens": 3}
    res = judge_statements(["memory limit hit", "vague"], ok, CAT)
    assert res["status"] == JUDGE_OK and res["labels"] == ["oom_quota", NONE_LABEL]
    assert res["usage"] == {"in": 40, "out": 3} and res["prompt_chars"] > 0 and len(calls) == 1
    bad = judge_statements(["memory limit hit"], lambda p: ("no json", {}), CAT)
    assert bad["status"] == JUDGE_PARSE_FAILED and bad["labels"] == [NONE_LABEL] and bad["usage"] == {"in": 0, "out": 0}

    def boom(p):
        raise RuntimeError("endpoint down")
    failed = judge_statements(["memory limit hit"], boom, CAT)
    assert failed["status"] == JUDGE_CALL_FAILED and failed["labels"] == [NONE_LABEL]
    with pytest.raises(ValueError):
        judge_statements([], ok, CAT)


def _item(svc, fault):
    return {"service": svc, "fault": fault}


def _s4(items, status="OK", services=None):
    return {"schema": "delta_rca.stage4.faults@v1", "session_id": "s1",
            "services": services if services is not None else [x["service"] for x in items],
            "items": items, "status": status}


def test_judge_case_labels_every_item_twice_and_skips_unusable():
    prompts = []
    answers = iter(['{"labels": [{"n": 1, "type": "oom_quota"}, {"n": 2, "type": "net_loss"}]}',
                    '{"labels": [{"n": 1, "type": "mem_pressure"}, {"n": 2, "type": "NONE"}]}'])

    def llm(p):
        prompts.append(p)
        return next(answers), {"input_tokens": 10, "output_tokens": 1}
    doc = judge_case(_s4([_item("svc-a", "memory limit hit"), _item("svc-b", "undetermined"),
                          _item("svc-c", "packets dropped")]), llm, CAT, runs=2, model="judge-m")
    a, b, c = doc["items"]
    assert a["labels"] == ["oom_quota", "mem_pressure"] and a["statuses"] == [JUDGE_OK, JUDGE_OK] and a["skipped"] is None
    assert b["labels"] == [NONE_LABEL, NONE_LABEL] and b["statuses"] == [] and b["skipped"] == "undetermined"
    assert c["labels"] == ["net_loss", NONE_LABEL] and c["skipped"] is None
    assert doc["skipped"] is None and doc["runs"] == 2 and doc["model"] == "judge-m"
    assert len(prompts) == 2                                              # 每遍一次调用，不是每名一次
    assert "svc-a" not in prompts[0] and "undetermined" not in prompts[0]      # 裁判看不到服务名；不可用的说法不进提示词
    assert "1. memory limit hit" in prompts[0] and "2. packets dropped" in prompts[0]   # 可用的两条说法重新连号
    broken = judge_case(_s4([], status="S4_PARSE_FAILED", services=["svc-a"]), llm, CAT, runs=2)
    assert broken["skipped"] == "no_fault" and len(prompts) == 2
    assert broken["items"][0]["labels"] == [NONE_LABEL, NONE_LABEL] and broken["items"][0]["skipped"] == "no_fault"
    with pytest.raises(ValueError):
        judge_case(_s4([_item("svc-a", "x")]), llm, CAT, runs=0)


def test_judge_case_top1_alone_rejudges_rank_one_separately():
    prompts = []

    def llm(p):
        prompts.append(p)
        n = p.count('"n": ')
        labels = [{"n": i, "type": "oom_quota" if i == 1 else "NONE"} for i in range(1, n + 1)]
        return json.dumps({"labels": labels}), {"input_tokens": 5, "output_tokens": 1}
    doc = judge_case(_s4([_item("svc-a", "memory limit hit"), _item("svc-b", "latency rose")]),
                     llm, CAT, runs=2, top1_alone=True)
    assert len(prompts) == 4                                       # 每遍：合判 1 次 + 第 1 名单独判 1 次
    assert doc["items"][0]["labels"] == ["oom_quota", "oom_quota"]
    assert doc["items"][0]["labels_alone"] == ["oom_quota", "oom_quota"]
    assert "labels_alone" not in doc["items"][1]
    und = judge_case(_s4([_item("svc-a", "undetermined"), _item("svc-b", "latency rose")]),
                     llm, CAT, runs=2, top1_alone=True)
    assert len(prompts) == 6 and "labels_alone" not in und["items"][0]   # 第 1 名说法不可用：不单独判
    plain = judge_case(_s4([_item("svc-a", "memory limit hit")]), llm, CAT, runs=1)
    assert len(prompts) == 7 and "labels_alone" not in plain["items"][0]  # 默认不开
