"""第 0 步「目录自动合成」（delta_rca/stage0_catalog）的回归锁。

锁住的东西：
  1. 输出契约 fail-fast：字段不多不少、取值在枚举内、表达式只能引用本族实际采集到的指标名、归属方式在本族允许范围内、
     类别与说明纯 ASCII、没有悬空类别、信号名不重复；
  2. 提示词冻结（指纹）、纯 ASCII，且不含手写目录里的任何信号名 / 带下划线的类别名（合成不得抄手写目录）；例子是中性的、
     没有条数名额；「归属怎么认」由归属方式机械生成；历史版本原文存档完整；
  3. 系统相关的数字都不写死：参考时段自动取「全部抓取目标都在线」的最近一段；窗口上限由对比窗口长度推出；窗口下限由采集时
     量到的采样间隔推出；哪些清单成员有自己的抓取目标也是查出来的；接入事实文件只接受系统事实，写了别的直接报错；
  4. 表达式实测验证与数学体检：只保留「对系统能取到序列、且序列能归属到清单成员」的信号；数学健康、归属、时间尺度三条规则
     各自拦下什么样的公式，且不误伤健康期正常为 0 的信号与原始累积计数器；
  5. 状态事件覆盖：报出没有被状态事件类信号解析到的成员（没有自己抓取目标的成员不作要求）；
  6. 合成产物能被现行加载器加载，接入事实原样保留；
  7. 第 0 步代码不读手写目录、零浮点字面量、源码里不出现清单服务名，也不出现案例计数、批次名与时间戳；
  8. 端到端（假模型 + 假采集）：不调真实模型也能走通整条流程。
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import DEFAULT_OWNER_LABELS, default_adapter, load_adapter       # noqa: E402
from delta_rca.stage0_catalog import contract, prompt                                     # noqa: E402
from delta_rca.stage0_catalog.assemble import assemble_catalog, write_catalog           # noqa: E402
from delta_rca.stage0_catalog.contract import CatalogContractError, parse_catalog        # noqa: E402
from delta_rca.stage0_catalog.harvest import (_base, alive_segments, find_reference_window,     # noqa: E402
                                             format_facts, harvest_family, owner_label_names)
from delta_rca.stage0_catalog.prompt import build_prompt, owner_notes                        # noqa: E402
from delta_rca.stage0_catalog.run_stage0 import _load_synthesis, synthesize                  # noqa: E402
from delta_rca.stage0_catalog.verify import (rate_window_max, scraped_members,               # noqa: E402
                                            state_event_coverage, verify_signals, windowed_calls)

STAGE0 = ROOT / "delta_rca/stage0_catalog"
ARCHIVE = ROOT / "delta_rca/archive/stage0_prompts"
PLUMBING_FILE = ROOT / "delta_rca/configs/gen3_plumbing.yaml"
NOW = datetime(2026, 12, 10, 6, 0, 0, tzinfo=timezone.utc)


def _ts(minutes_ago: int) -> str:
    return (NOW - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
MEMBERS = ["svc-a", "svc-b", "db-x", "host-1"]
KNOWN = {"m_ready", "m_restarts_total", "m_lat_seconds", "other_metric"}


def _good(owner="application", metric="m_ready"):
    return {
        "groups": {"availability": "Is the owner up and ready to serve?"},
        "signals": [{"signal": "owner_ready", "expr": f'max by (application) ({metric})',
                     "owner_mode": owner, "tier": "primary", "unit": "bool", "profile": "bool_up",
                     "group": "availability", "desc": "1 while the owner reports itself ready"}],
    }


def _parse(doc, allowed=("application", "pod", "fixed:db-x")):
    return parse_catalog(json.dumps(doc), known_metrics=KNOWN, allowed_owner_modes=allowed, members=MEMBERS)


# ---------- 1. 输出契约 ----------

def test_contract_accepts_a_well_formed_catalog_and_normalizes_fields():
    out = _parse(_good())
    assert out["groups"] == {"availability": "Is the owner up and ready to serve?"}
    sig = out["signals"][0]
    assert tuple(sig) == contract.SIGNAL_KEYS                 # 字段顺序固定、不多不少
    assert sig["signal"] == "owner_ready" and sig["profile"] == "bool_up" and out["rejected"] == []


def test_contract_reads_json_wrapped_in_prose():
    out = parse_catalog("Here it is:\n```json\n" + json.dumps(_good()) + "\n```\nDone.",
                        known_metrics=KNOWN, allowed_owner_modes=("application",), members=MEMBERS)
    assert len(out["signals"]) == 1


@pytest.mark.parametrize("mutate, hint", [
    (lambda d: d.update(extra=1), "extra"),
    (lambda d: d["signals"][0].update(threshold=3), "threshold"),
    (lambda d: d["signals"][0].pop("desc"), "desc"),
    (lambda d: d["signals"][0].update(profile="sigma"), "profile"),
    (lambda d: d["signals"][0].update(tier="high"), "tier"),
    (lambda d: d["signals"][0].update(expr="max by (application) (not_collected_metric)"), "not_collected_metric"),
    (lambda d: d["signals"][0].update(owner_mode="fixed:svc-c"), "fixed"),
    (lambda d: d["signals"][0].update(desc="该服务是否就绪"), "ASCII"),
    (lambda d: d["signals"][0].update(group="nowhere"), "nowhere"),
    (lambda d: d.update(signals=[]), "signals"),
])
def test_contract_rejects_malformed_output(mutate, hint):
    """整份输出层面的不合规（未知字段、缺字段、空列表）照旧报错；单条信号的不合规在这里只有一条信号，
    全部被拒同样报错（走整族修正），原因里带原来的提示。"""
    doc = _good()
    if mutate is not None:
        mutate(doc)
    with pytest.raises(CatalogContractError) as ei:
        _parse(doc)
    assert hint in str(ei.value)


def test_contract_rejects_only_the_offending_signal_and_keeps_the_rest():
    """输出合约按信号级拒收：一条信号不合约（编造指标名、重名……）只拒这一条并说明原因，其余合格信号照常通过；
    全部被拒才报错。"""
    doc = _good()
    ok2 = dict(doc["signals"][0], signal="owner_restarts", expr="max by (application) (m_restarts_total)", unit="count",
               profile="restart_count", group="restarts", desc="restarts of the owner's process")
    bad = dict(doc["signals"][0], signal="made_up_latency", expr="histogram_quantile(0.95, sum by (le) (rate(not_collected_bucket[5m])))",
               unit="s", profile="latency", desc="latency")
    doc["groups"]["restarts"] = "Has the owner's process restarted?"
    doc["signals"] = [doc["signals"][0], bad, ok2, dict(ok2), "not an object"]
    out = _parse(doc)
    assert [s["signal"] for s in out["signals"]] == ["owner_ready", "owner_restarts"]
    assert out["groups"] == {"availability": "Is the owner up and ready to serve?", "restarts": "Has the owner's process restarted?"}
    rej = out["rejected"]
    assert [r["signal"] for r in rej] == ["made_up_latency", "owner_restarts", None]
    assert "not_collected_bucket" in rej[0]["reason"] and rej[0]["expr"].startswith("histogram_quantile")
    assert "重复" in rej[1]["reason"] and rej[2]["reason"].startswith("signals[4]")
    assert set(rej[0]) >= {"signal", "expr", "profile", "owner_mode", "reason"}      # 能直接进反馈修正的「被丢弃信号」清单
    with pytest.raises(CatalogContractError, match="没有一条信号通过合约.*not_collected_bucket"):
        _parse({"groups": doc["groups"], "signals": [bad, "x"]})


def test_contract_drops_and_reports_groups_that_have_no_signal():
    doc = _good()
    doc["groups"]["unused_group"] = "A question no signal answers?"
    out = _parse(doc)
    assert out["groups"] == {"availability": "Is the owner up and ready to serve?"}   # 孤立的类别不进目录
    assert out["orphan_groups"] == ["unused_group"]                                   # 但如实报告


def test_contract_rejects_owner_mode_outside_the_family_scope():
    with pytest.raises(CatalogContractError, match="owner_mode"):
        _parse(_good(owner="pod"), allowed=("application", "fixed:db-x"))
    with pytest.raises(CatalogContractError, match="owner_mode"):
        _parse(_good(owner="node"))
    assert _parse(_good(owner="fixed:db-x"), allowed=("application", "fixed:db-x"))["signals"][0]["owner_mode"] == "fixed:db-x"


def test_contract_rejects_text_without_json():
    with pytest.raises(CatalogContractError):
        parse_catalog("no json here", known_metrics=KNOWN, allowed_owner_modes=("application",), members=MEMBERS)


def test_contract_accepts_groups_defined_earlier_when_parsing_a_repair():
    """修正稿里没重新写的类别，沿用首轮已通过合约的类别；不给 extra_groups 时契约照旧。"""
    repair = json.dumps({"groups": {}, "signals": [_good()["signals"][0]]})
    with pytest.raises(CatalogContractError, match="groups"):
        parse_catalog(repair, known_metrics=KNOWN, allowed_owner_modes=("application",), members=MEMBERS)
    out = parse_catalog(repair, known_metrics=KNOWN, allowed_owner_modes=("application",), members=MEMBERS,
                        extra_groups={"availability": "Is the owner up and ready to serve?"})
    assert [s["signal"] for s in out["signals"]] == ["owner_ready"]


# ---------- 2. 提示词 ----------

FAMILY = {"name": "fam", "matches": ['{job=~"svc-a|svc-b"}'], "allowed_owner_modes": ["application", "pod"]}
FACTS = {"m_ready": {"type": "gauge", "unit": "", "help": "ready or not", "labels": ["application", "pod"],
                     "series": 12, "at0": 2, "at1": 10, "interval": 5,
                     "owner_samples": {"application": "svc-a", "pod": "svc-a-1"}},
         "m_restarts_total": {"type": "counter", "unit": "", "help": "restarts", "labels": ["pod"],
                              "series": 12, "at0": 12, "at1": 0, "interval": None, "owner_samples": {"pod": "svc-a-1"}}}
SERVICE_LIST = [("svc-a", "business"), ("db-x", "platform")]


def test_prompt_is_ascii_carries_the_harvested_facts_and_states_six_general_rules():
    """提示词 = 任务 + 六条通用规则（归属 / 状态事件 / 容量 / 时间尺度 / 预算 / 数学健康）+ 字段规则 + 本族接入事实 + 采集到的指标事实。
    例子是中性的（不点这套系统里的组件，也不照抄某一次出错的原样）；没有条数名额；窗口上限由接入事实推出；纯 ASCII；确定性。"""
    text = build_prompt(FAMILY, FACTS, SERVICE_LIST, rate_window="1m")
    assert text.isascii()
    for needle in ("m_ready", "m_restarts_total", "ready or not", "`application`, `pod`", "svc-a = business",
                   'Scrape targets: {job=~"svc-a|svc-b"}', "sample every 5s", "sampling interval not measured",
                   "no longer than 1m", "bool_up", "restart_count"):
        assert needle in text, needle
    for head in ("1. Ownership.", "2. State events.", "3. Capacity.", "4. Time scale.", "5. Budget.", "6. Soundness."):
        assert head in text, head
    assert "They do not depend on this particular system" in text
    assert "a property of its owner alone" in text and "as a call edge" in text                 # 规则 1 归属
    assert "that other candidate is the owner: give it a fixed owner_mode" in text              # 规则 1 归属（反向）
    assert "still up and doing its job" in text                                                # 规则 2 状态事件
    assert "usage divided by the limit or the maximum" in text                                 # 规则 3 容量
    assert "at least four samples of every metric it reads" in text                            # 规则 4 时间尺度
    assert "reports events that happened before the window" in text                            # 规则 4 时间尺度
    assert "only a handful of facts per candidate" in text                                    # 规则 5 预算
    assert "never a clamp whose bound is never reached" in text                               # 规则 6 数学健康
    for gone in ("registry's table", "compute, memory, connections", "1e9", "Choose at most", "outgoing calls",
                 "{cap}", "{allowed_modes}", "{rate_window}"):
        assert gone not in text, gone                   # 中性化：没有对着这套系统挑的例子，没有名额，占位符全部填上
    assert build_prompt(FAMILY, FACTS, SERVICE_LIST, rate_window="1m") == text                  # 确定性
    with pytest.raises(TypeError):                                        # 窗口上限是必填项：不给就生成不了提示词
        build_prompt(FAMILY, FACTS, SERVICE_LIST)


def test_owner_notes_are_generated_from_the_owner_modes():
    """「归属怎么认」不手写：按本族允许的归属方式逐个生成一句话；标签名取自接入事实声明，调用边的两个标签名写在归属方式里。"""
    modes = ["application", "pod", "job", "fixed:db-x", "edge:service->host"]
    notes = owner_notes(modes)
    assert [n.split("`")[1] for n in notes] == ["application", "pod", "job", "fixed:db-x", "edge:service->host"]
    assert "the owner is the value of the label `application`" in notes[0] and "label_replace" in notes[0]
    assert "a pod name begins with the name of the service that runs it" in notes[1]
    assert "label `job`" in notes[2]
    assert "describes the candidate `db-x` itself" in notes[3]
    assert "caller (label `service`) to the peer (label `host`)" in notes[4]
    custom = owner_notes(modes, {"application": "service_name", "job": "scrape_job", "pod": "workload"})
    assert "label `service_name`" in custom[0] and "label `workload`" in custom[1] and "label `scrape_job`" in custom[2]
    text = build_prompt({**FAMILY, "allowed_owner_modes": modes}, FACTS, SERVICE_LIST, rate_window="1m", owner_labels={
        "application": "service_name", "job": "scrape_job", "pod": "workload"})
    assert "- How the owner of a series is identified:\n" + "\n".join(f"  - {n}" for n in custom) + "\n" in text
    for mode in ("node", "edge:a-b"):
        with pytest.raises(ValueError, match="归属方式"):
            owner_notes([mode])


def test_prompt_texts_are_frozen():
    """冻结：改一个字就是新版本，须换指纹并重立预注册。"""
    assert prompt.PROMPT_VERSION == "stage0-catalog@v8"
    assert prompt.RULES_FINGERPRINT == hashlib.sha256((prompt.TASK_TEXT + prompt.FIELDS_TEXT).encode("utf-8")).hexdigest()[:12]
    assert prompt.RULES_FINGERPRINT == "967ad99393c1"
    assert prompt.REPAIR_FINGERPRINT == hashlib.sha256(prompt.REPAIR_TEXT.encode("utf-8")).hexdigest()[:12]
    assert prompt.REPAIR_FINGERPRINT == "652c1a2c11df"
    assert prompt.VERIFY_REPAIR_FINGERPRINT == hashlib.sha256(prompt.VERIFY_REPAIR_TEXT.encode("utf-8")).hexdigest()[:12]
    assert prompt.VERIFY_REPAIR_FINGERPRINT == "0c9abfe5cd64"
    assert prompt.rules_meta() == (prompt.PROMPT_VERSION, prompt.FIELDS_TEXT, prompt.RULES_FINGERPRINT)
    assert prompt.verify_repair_fingerprint() == prompt.VERIFY_REPAIR_FINGERPRINT


def test_repair_prompt_appends_the_error_and_the_previous_output():
    text = build_prompt(FAMILY, FACTS, SERVICE_LIST, rate_window="1m")
    rp = prompt.build_repair_prompt(text, "orphan group", '{"groups": {}}')
    assert rp.startswith(text) and rp.isascii() and "Validation error:\norphan group" in rp and '{"groups": {}}' in rp


def test_verify_repair_prompt_is_ascii_frozen_and_lists_every_rejection():
    """实测验证的反馈修正提示词：原提示词原文在前，后附通用要求 + 每条被丢弃信号的名称 / 表达式 / 物理类型 / 归属方式 / 原因 +
    上一次输出；纯 ASCII。"""
    text = build_prompt(FAMILY, FACTS, SERVICE_LIST, rate_window="1m")
    dropped = [{"signal": "scrape_ok", "expr": "sum by (service) (m_ready)", "profile": "bool_up",
                "owner_mode": "application", "reason": "no returned series resolves to a candidate service"}]
    rp = prompt.build_verify_repair_prompt(text, dropped, '{"groups": {}}')
    assert rp.startswith(text) and rp.isascii()
    line = ("- scrape_ok | expr: sum by (service) (m_ready) | profile: bool_up | owner_mode: application | "
            "reason: no returned series resolves to a candidate service")
    assert line in rp and rp.endswith('Your previous output:\n{"groups": {}}\n')
    assert "Keep every signal that passed" in rp and "Never derive it from how much another quantity" in rp
    assert "an own signal must return exactly one series per owner" in rp


def test_archived_prompt_versions_are_intact():
    """历史版本的原文只供复现已归档的合成结果：存档文件的指纹与指纹表一致，现行版本的文本与存档一致。"""
    table = json.loads((ARCHIVE / "fingerprints.json").read_text(encoding="utf-8"))
    assert sorted(table) == sorted(p.name for p in ARCHIVE.glob("*.txt"))
    assert table["fields_v8.txt"] == prompt.RULES_FINGERPRINT and table["task.txt"] == hashlib.sha256(
        prompt.TASK_TEXT.encode("utf-8")).hexdigest()[:12]
    assert (ARCHIVE / "fields_v8.txt").read_text(encoding="utf-8") == prompt.FIELDS_TEXT
    assert (ARCHIVE / "verify_repair_v5.txt").read_text(encoding="utf-8") == prompt.VERIFY_REPAIR_TEXT
    task = (ARCHIVE / "task.txt").read_text(encoding="utf-8")
    for name, fp in table.items():
        text = (ARCHIVE / name).read_text(encoding="utf-8")
        if name.startswith("fields_"):
            assert hashlib.sha256((task + text).encode("utf-8")).hexdigest()[:12] == fp, name
        else:
            assert hashlib.sha256(text.encode("utf-8")).hexdigest()[:12] == fp, name
    assert [table[f"fields_v{v}.txt"] for v in range(1, 9)] == [
        "ea10b387a75c", "d84978a70fef", "c95a289a655d", "3e13b9c22243", "fe57a3603836", "4cc1e9e48cb3", "868c15fd09dd",
        "967ad99393c1"]


def test_prompt_template_never_names_hand_catalog_entries():
    hand = default_adapter()
    src = (STAGE0 / "prompt.py").read_text(encoding="utf-8")
    for m in hand.metrics:
        assert not re.search(rf"(?<![a-z0-9_]){re.escape(m.signal)}(?![a-z0-9_])", src), m.signal
    for g in hand.metric_groups:
        if "_" in g:
            assert not re.search(rf"(?<![a-z0-9_]){re.escape(g)}(?![a-z0-9_])", src), g


def test_selector_builder_quotes_names_with_colons():
    assert _base("m_ready", '{job="x", namespace="ns"}') == '{__name__="m_ready", job="x", namespace="ns"}'
    assert _base("cluster:node_cpu:ratio", "{}") == '{__name__="cluster:node_cpu:ratio"}'
    with pytest.raises(ValueError, match="matches"):
        _base("m_ready", 'job="x"')


class _TimelineMeta:
    """假 Prometheus 的范围查询：按分钟给出各选择器的 up 序列。targets = {选择器: [(目标名, [(起, 止, 取值), ...])]}，
    起 / 止是「几分钟前」（(3000, 2940) = 3000 分钟前到 2940 分钟前，两头都算）；某个时刻该选择器没有任何目标时不返回序列。"""

    def __init__(self, targets: dict):
        self.targets, self.queries = targets, 0

    def rng(self, expr, start, end, step):
        assert expr.startswith("up") and step == "60s"
        self.queries += 1
        t0 = int(datetime.fromisoformat(start.replace("Z", "+00:00")).timestamp())
        t1 = int(datetime.fromisoformat(end.replace("Z", "+00:00")).timestamp())
        out = []
        for name, spans in self.targets.get(expr[2:], []):
            pts = []
            for k in range((t1 - t0) // 60 + 1):
                t = t0 + 60 * k
                off = (t - int(NOW.timestamp())) // 60
                value = next((v for a, b, v in spans if -a <= off <= -b), None)    # off = 相对 NOW 的分钟偏移（负数 = 过去）
                if value is not None:
                    pts.append([t, value])
            if pts:
                out.append({"metric": {"instance": name}, "values": pts})
        return out


def test_find_reference_window_takes_the_latest_stretch_where_every_target_is_up():
    """自动选参考时段：往回看，取「每个来源族都处在它通常的目标数上、且全部在线」的最近一段不短于验证时长的连续段；
    验证窗 = 它的最后 15 分钟，参考时刻 = 验证窗里居中的整分钟。"""
    early, late = (3000, 2940, "1"), (1500, 1440, "1")
    meta = _TimelineMeta({"a": [("t1", [early, late])], "b": [("t1", [(2995, 2945, "1"), (1505, 1430, "1")])]})
    assert find_reference_window(meta, ["a", "b"], now=NOW) == {
        "reference_time": _ts(1447), "start": _ts(1455), "end": _ts(1440), "targets": 2}
    assert meta.queries == 2 * (90 // 5)                            # 90 天分 18 块、每块两个选择器：整段查完再选，不找到就停


def test_find_reference_window_ignores_transient_extra_targets_and_requires_the_whole_system():
    """「通常有几个目标」取持续最久的数目：某来源族多出一个只存在两分钟的目标，不算；系统只剩一部分在线不算在线；
    找不到满足时长的一段就报错；回溯范围里没有任何 up 序列也报错。"""
    meta = _TimelineMeta({"a": [("t1", [(3000, 2940, "1")]), ("extra", [(2000, 1998, "1")])], "b": [("t1", [(3000, 2940, "1")])]})
    found = find_reference_window(meta, ["a", "b"], now=NOW, lookback_days=20)
    assert found["targets"] == 2 and found["end"] == _ts(2940)       # 多出的那个目标只在 2 分钟里存在：不影响「通常的目标数」
    partial = _TimelineMeta({"a": [("t1", [(3000, 2940, "1")])], "b": [("t1", [(3000, 2940, "1"), (5, 0, "1")])]})
    assert find_reference_window(partial, ["a", "b"], now=NOW, lookback_days=20)["end"] == _ts(2940)   # 现在只有 b 在线：不算
    with pytest.raises(ValueError, match="找不到"):
        find_reference_window(_TimelineMeta({"a": [("t1", [(5, 0, "1")])]}), ["a"], now=NOW, lookback_days=20)
    with pytest.raises(ValueError, match="up 序列"):
        find_reference_window(_TimelineMeta({"a": [("t1", [(3000, 2940, "1")])]}), ["a"], now=NOW, lookback_days=1)


def test_alive_segments_merges_selectors_and_ignores_those_without_up_series():
    meta = _TimelineMeta({"a": [("a1", [(10, 0, "1")])], "b": [("b1", [(7, 0, "1")])], "nobody": []})
    segs = alive_segments(meta, ["a", "b", "nobody"], _ts(10), _ts(0))
    assert [(x["minutes"], x["targets"]) for x in segs] == [(8, 2)]      # 两个选择器合并；没有 up 序列的选择器不参与


def test_harvest_measures_the_sampling_interval_of_every_metric():
    """采集时量每个指标的采样间隔：采样窗里一条序列的样本数换算成秒；当前没有序列（取不到样本）记 None，不下结论。"""
    class Meta(_FakeMeta):
        def count(self, expr, at=None):
            assert at == "2026-11-10T21:00:00Z"                          # 每一次计数都对着参考时刻
            if "count_over_time" in expr:
                return 8 if "m_restarts_total" in expr else 24
            return 0 if "other_metric" in expr else 12

    facts = harvest_family(Meta(), FAMILY, "2026-11-10T21:00:00Z")["metrics"]
    assert facts["m_ready"]["interval"] == 5 and facts["m_restarts_total"]["interval"] == 15
    assert facts["other_metric"]["interval"] is None and facts["other_metric"]["series"] == 0
    lines = format_facts(facts)
    assert "sample every 5s" in lines[0] and "sample every 15s" in lines[1] and "sampling interval not measured" in lines[2]


def test_format_facts_is_ascii_and_one_line_per_metric():
    lines = format_facts(FACTS)
    assert len(lines) == 2 and all("\n" not in ln and ln.isascii() for ln in lines)
    assert lines[0].startswith("m_ready |") and "series 12" in lines[0] and "at0 2" in lines[0]
    assert lines[0].index("sample every 5s") < lines[0].index("owner samples")


def test_owner_label_names_follow_the_declared_labels_and_the_edge_modes():
    assert owner_label_names(FAMILY) == ["application", "pod", "job", "container", "instance"]
    edge = {**FAMILY, "allowed_owner_modes": ["application", "edge:service->host", "fixed:db-x"]}
    assert owner_label_names(edge) == ["application", "pod", "job", "service", "host", "container", "instance"]
    assert owner_label_names(edge, {"application": "service", "job": "job", "pod": "pod"}) == [
        "service", "pod", "job", "host", "container", "instance"]       # 与调用边标签重名的只列一次


def test_selector_builder_quotes_names_with_colons():
    assert _base("m_ready", '{job="x", namespace="ns"}') == '{__name__="m_ready", job="x", namespace="ns"}'
    assert _base("cluster:node_cpu:ratio", "{}") == '{__name__="cluster:node_cpu:ratio"}'
    with pytest.raises(ValueError, match="matches"):
        _base("m_ready", 'job="x"')


# ---------- 3. 表达式实测验证与数学体检 ----------

class _FakeProm:
    def __init__(self, table):
        self.table = table

    def query_range(self, expr, start, end):
        if expr in self.table and isinstance(self.table[expr], Exception):
            raise self.table[expr]
        return self.table.get(expr, [])


def _sig(name, expr, mode, profile="bool_up"):
    return {"signal": name, "expr": expr, "owner_mode": mode, "tier": "primary", "unit": "bool", "profile": profile,
            "group": "availability", "desc": "d"}


def _mk(vals, app="svc-a"):
    return [{"metric": {"application": app}, "values": [(1000 + 60 * i, str(v)) for i, v in enumerate(vals)]}]


_COMMON = dict(start="s", end="e", job_aliases={})


def test_verify_keeps_only_signals_that_return_data_owned_by_a_member():
    prom = _FakeProm({
        "ok_app": [{"metric": {"application": "svc-a"}, "values": [[1, "1"]]}],
        "stranger": [{"metric": {"application": "not-a-member"}, "values": [[1, "1"]]}],
        "ok_pod": [{"metric": {"pod": "svc-b-7d9f-abcde"}, "values": [[1, "1"]]}],
        "boom": RuntimeError("bad_promql"),
    })
    res = verify_signals(prom, [_sig("a", "ok_app", "application"), _sig("b", "stranger", "application"),
                                _sig("c", "ok_pod", "pod"), _sig("d", "boom", "application"),
                                _sig("e", "missing", "application"), _sig("f", "ok_app", "fixed:db-x")],
                         MEMBERS, **_COMMON)
    assert [s["signal"] for s in res["kept"]] == ["a", "c", "f"]          # fixed:<清单成员> 只要取得到序列就归属该成员
    assert [s["owners"] for s in res["kept"]] == [["svc-a"], ["svc-b"], ["db-x"]]
    reasons = {d["signal"]: d["reason"] for d in res["dropped"]}
    assert "bad_promql" in reasons["d"] and "no series" in reasons["e"] and "candidate service" in reasons["b"]


def test_verify_without_sanity_keeps_every_resolvable_signal_and_sanity_needs_the_window_maximum():
    sigs = [_sig("dead_up", "dead_up", "application", "bool_up"),
            _sig("slow", "sum by (application) (rate(x_total[5m]))", "application", "rate_count")]
    prom = _FakeProm({"dead_up": _mk([0, 0, 0]), "sum by (application) (rate(x_total[5m]))": _mk([1, 2, 3])})
    assert len(verify_signals(prom, sigs, MEMBERS, **_COMMON)["kept"]) == 2          # 不做体检：能归属就留
    with pytest.raises(ValueError, match="窗口上限"):
        verify_signals(prom, sigs, MEMBERS, check_sanity=True, **_COMMON)             # 做体检必须给窗口上限
    assert verify_signals(prom, sigs, MEMBERS, check_sanity=True, max_rate_window="1m", **_COMMON)["kept"] == []


def test_sanity_math_health_rejects_dead_formulas_without_false_positives():
    """数学健康规则：拦掉全 NaN、bool_up 从未为正、按窗口算的重启计数每个采样点都为正、clamp_max(..., 0) 死公式、
    最外层 clamp 够不到界；不误伤健康期正常为 0 的错误率、瞬时略超 1 的占比、原始运行时间、贴着界的与够得到界的 clamp。"""
    inner = "sum by (application) (m_lat_seconds)"
    sigs = [
        {"signal": "ok_up", "expr": "e_ok_up", "owner_mode": "application", "profile": "bool_up"},
        {"signal": "bad_up", "expr": "e_bad_up", "owner_mode": "application", "profile": "bool_up"},
        {"signal": "ok_uptime", "expr": "e_ok_ut", "owner_mode": "application", "profile": "uptime_reset"},
        {"signal": "ok_err_zero", "expr": "e_ok_err", "owner_mode": "application", "profile": "ratio_err"},
        {"signal": "ok_cpu_burst", "expr": "e_ok_cpu", "owner_mode": "application", "profile": "ratio_res"},
        {"signal": "bad_nan", "expr": "e_bad_nan", "owner_mode": "application", "profile": "latency"},
        {"signal": "raw_restarts", "expr": "sum by (application) (m_restarts_total)", "owner_mode": "application", "profile": "restart_count"},
        {"signal": "windowed_zero", "expr": "sum by (application) (increase(m_restarts_total[5m]))", "owner_mode": "application", "profile": "restart_count"},
        {"signal": "windowed_one_restart", "expr": "sum by (application) (resets(m_uptime[5m]))", "owner_mode": "application", "profile": "restart_count"},
        {"signal": "uptime_growth", "expr": "sum by (application) (increase(m_uptime[5m]))", "owner_mode": "application", "profile": "restart_count"},
        {"signal": "bad_clamp0", "expr": "clamp_max(clamp_min(x / clamp_min(y, 1), 1), 0)", "owner_mode": "application", "profile": "ratio_res"},
        {"signal": "latency_floor_1e9", "expr": f"clamp_min({inner}, 1e9)", "owner_mode": "application", "profile": "latency"},
        {"signal": "ok_pinned_at_cap", "expr": "clamp_max(e_ratio_one, 1)", "owner_mode": "application", "profile": "ratio_res"},
        {"signal": "ok_pinned_at_floor", "expr": "clamp_min(e_zero, 0)", "owner_mode": "application", "profile": "ratio_err"},
        {"signal": "ok_reaches_bound", "expr": "clamp_max(e_cpu, 1)", "owner_mode": "application", "profile": "ratio_res"},
        {"signal": "ok_not_outermost", "expr": f"{inner} / clamp_max(e_denom, 1)", "owner_mode": "application", "profile": "latency"},
    ]
    data = {"e_ok_up": _mk([1, 1, 1]), "e_bad_up": _mk([0, 0, 0]), "e_ok_ut": _mk([100, 160, 220]), "e_ok_err": _mk([0, 0, 0]),
            "e_ok_cpu": _mk([0.2, 1.07, 0.5]), "e_bad_nan": _mk(["NaN", "NaN"]), "e_ratio_one": _mk([1, 1, 1]),
            "e_zero": _mk([0, 0, 0]), "e_cpu": _mk([0.2, 1.07, 0.5]), "e_denom": _mk([5, 5, 5]), inner: _mk([0.01, 0.02, 0.01]),
            "clamp_max(clamp_min(x / clamp_min(y, 1), 1), 0)": _mk([0, 0, 0]), f"clamp_min({inner}, 1e9)": _mk([1000000000.0] * 3),
            "clamp_max(e_ratio_one, 1)": _mk([1, 1, 1]), "clamp_min(e_zero, 0)": _mk([0, 0, 0]), "clamp_max(e_cpu, 1)": _mk([1, 1, 1]),
            f"{inner} / clamp_max(e_denom, 1)": _mk([0.01, 0.02, 0.01]),
            "sum by (application) (m_restarts_total)": _mk([2, 2, 2]),
            "sum by (application) (increase(m_restarts_total[5m]))": _mk([0, 0, 0]),
            "sum by (application) (resets(m_uptime[5m]))": _mk([0, 1, 0]),
            "sum by (application) (increase(m_uptime[5m]))": _mk([300, 300, 300])}
    prom = _FakeProm(data)
    r = verify_signals(prom, sigs, MEMBERS, check_sanity=True, max_rate_window="5m", **_COMMON)
    assert [s["signal"] for s in r["kept"]] == ["ok_up", "ok_uptime", "ok_err_zero", "ok_cpu_burst", "raw_restarts", "windowed_zero",
                                               "windowed_one_restart", "ok_pinned_at_cap", "ok_pinned_at_floor", "ok_reaches_bound",
                                               "ok_not_outermost"]
    dropped = {s["signal"]: s["reason"] for s in r["dropped"]}
    assert set(dropped) == {"bad_up", "bad_nan", "uptime_growth", "bad_clamp0", "latency_floor_1e9"}
    assert "bool_up" in dropped["bad_up"] and "finite" in dropped["bad_nan"]
    assert "restart_count" in dropped["uptime_growth"] and "a window reaches 0 while nothing restarts" in dropped["uptime_growth"]
    assert "clamp_max" in dropped["bad_clamp0"]
    assert "clamp_min(..., 1e9)" in dropped["latency_floor_1e9"] and "never reaches" in dropped["latency_floor_1e9"]


def test_sanity_ownership_rejects_an_own_signal_that_returns_several_series_per_owner():
    """归属规则：自身信号对同一个归属返回不止一条标签集不同的序列（如每个对端一条）→ 拒绝，并说明差在哪个标签（不带取值）。
    放行：每个归属一条；pod 归属下每个 pod 一条（多副本是不同的归属）；同一标签集的多段序列（窗内重启过）；调用边信号。"""
    pts = lambda v: [[i * 60, str(v)] for i in range(4)]                                   # noqa: E731
    per_owner = [{"metric": {"application": a}, "values": pts(1)} for a in ("svc-a", "svc-b", "host-1")]
    per_peer = [{"metric": {"application": "svc-a", "dependency": d}, "values": pts(1)} for d in ("svc-b", "db-x", "host-1")]
    split = [{"metric": {"application": "svc-a"}, "values": [[0, "5"], [60, "7"]]},
             {"metric": {"application": "svc-a"}, "values": [[300, "9"], [360, "11"]]}]     # 窗内重启过：同一条序列断成两段
    replicas = [{"metric": {"pod": p}, "values": pts(1)} for p in ("svc-b-7d9f-abcde", "svc-b-7d9f-fffff")]
    fixed_two = [{"metric": {"name": n}, "values": pts(1)} for n in ("count_a", "count_b")]
    edge_many = [{"metric": {"service": "svc-a", "host": h}, "values": pts(1)} for h in ("svc-b", "db-x")]
    prom = _FakeProm({"per_owner": per_owner, "per_peer": per_peer, "split": split, "replicas": replicas,
                      "fixed_two": fixed_two, "edge_many": edge_many})
    sigs = [_sig("one_per_owner", "per_owner", "application"), _sig("per_peer", "per_peer", "application"),
            _sig("split_segments", "split", "application"), _sig("replicas", "replicas", "pod"),
            _sig("fixed_two", "fixed_two", "fixed:db-x"), _sig("edge_many", "edge_many", "edge:service->host")]
    r = verify_signals(prom, sigs, MEMBERS, check_sanity=True, max_rate_window="1m", **_COMMON)
    assert [s["signal"] for s in r["kept"]] == ["one_per_owner", "split_segments", "replicas", "edge_many"]
    assert [d["signal"] for d in r["dropped"]] == ["per_peer", "fixed_two"]
    reasons = {d["signal"]: d["reason"] for d in r["dropped"]}
    assert "one series per owner" in reasons["per_peer"] and "dependency" in reasons["per_peer"]
    assert "one series per owner" in reasons["fixed_two"] and "name" in reasons["fixed_two"]
    assert "svc-a" not in reasons["per_peer"] and "svc-b" not in reasons["per_peer"]     # 原因只说条数与标签名，不带取值
    assert [s["signal"] for s in verify_signals(prom, sigs, MEMBERS, **_COMMON)["kept"]] == [s["signal"] for s in sigs]  # 不做体检：全留


def test_sanity_time_scale_bounds_every_windowed_call():
    """时间尺度规则：一切带窗口的函数（rate / irate / increase / resets / changes …）都有两条界——上限由对比窗口长度推出
    （不超过它的四分之一，取常见时长），下限由采集时量到的采样间隔推出（窗口至少装下 4 个样本）；没量到采样间隔的指标不设下限。"""
    assert rate_window_max("5m") == "1m" and rate_window_max("2m") == "30s" and rate_window_max("1m") == "15s"
    assert rate_window_max("4h") == "1h" and rate_window_max("8m") == "2m" and rate_window_max("3m") == "30s"
    with pytest.raises(ValueError, match="comparison_window"):
        rate_window_max("30s")
    assert windowed_calls("sum by (application) (rate(x_total[5m]) / irate(y[30s])) + increase(sum by (le) (z_bucket[2m]))") == [
        ("rate", "x_total[5m]", "5m"), ("irate", "y[30s]", "30s"), ("increase", "sum by (le) (z_bucket[2m])", "2m")]
    assert windowed_calls("max_over_time(x[5m:1m])") == [] and windowed_calls("rate(x[5m]) offset 1m") == [("rate", "x[5m]", "5m")]
    assert windowed_calls("max by (application) (m_ready)") == [] and windowed_calls("rate(x)") == []
    one = [{"metric": {"application": "svc-a"}, "values": [[i, "1"] for i in range(3)]}]
    exprs = {
        "slow_rate": "sum by (application) (rate(m_lat_seconds[5m]))",            # 超过上限
        "fine_rate": "sum by (application) (rate(m_lat_seconds[1m]))",            # 15 秒一个样本：1 分钟恰好 4 个
        "too_short": "sum by (application) (rate(m_lat_seconds[30s]))",           # 装不下 4 个样本
        "fast_metric_ok": "sum by (application) (rate(m_restarts_total[30s]))",    # 5 秒一个样本：30 秒有 6 个
        "fast_metric_short": "sum by (application) (rate(m_restarts_total[15s]))",
        "count_reset_long": "sum by (application) (resets(m_uptime[5m]))",         # 数事件的窗口同样受上限约束
        "count_reset_ok": "sum by (application) (resets(m_uptime[1m]))",
        "unknown_metric": "sum by (application) (rate(not_measured[15s]))",        # 没量到采样间隔：不设下限
        "no_window": "max by (application) (m_ready)",
    }
    sigs = [{"signal": n, "expr": e, "owner_mode": "application", "profile": "rate_count"} for n, e in exprs.items()]
    prom = _FakeProm({e: one for e in exprs.values()})
    r = verify_signals(prom, sigs, MEMBERS, check_sanity=True, max_rate_window="1m",
                       metric_intervals={"m_lat_seconds": 15, "m_restarts_total": 5}, **_COMMON)
    assert [s["signal"] for s in r["kept"]] == ["fine_rate", "fast_metric_ok", "count_reset_ok", "unknown_metric", "no_window"]
    reasons = {d["signal"]: d["reason"] for d in r["dropped"]}
    assert set(reasons) == {"slow_rate", "too_short", "fast_metric_short", "count_reset_long"}
    assert reasons["slow_rate"].startswith("the rate(...) window 5m is longer than the maximum 1m")
    assert "reports events that happened before the window" in reasons["slow_rate"]
    assert reasons["too_short"].startswith("the rate(...) window 30s holds fewer than 4 samples of m_lat_seconds (one sample every 15s)")
    assert "at least 60 seconds and at most 1m" in reasons["too_short"]
    assert "fewer than 4 samples of m_restarts_total (one sample every 5s)" in reasons["fast_metric_short"]
    assert reasons["count_reset_long"].startswith("the resets(...) window 5m is longer than the maximum 1m")
    assert len(verify_signals(prom, sigs, MEMBERS, **_COMMON)["kept"]) == len(exprs)          # 不做体检：全留


def test_scraped_members_are_the_candidates_that_have_their_own_scrape_target():
    """哪些清单成员有自己的抓取目标：看各来源族的 up 序列、按 job 归属（经别名）解析到谁；对不上候选的不算；查询出错的选择器跳过。"""
    series = lambda lbl: [{"metric": lbl, "values": [[1, "1"]]}]                            # noqa: E731
    prom = _FakeProm({'up{job="exp"}': series({"job": "exp"}), 'up{job="nobody"}': series({"job": "nobody"}),
                      'up{job="svc-a"}': series({"job": "svc-a"}), 'up{job="boom"}': RuntimeError("x")})
    got = scraped_members(prom, ['{job="exp"}', '{job="nobody"}', '{job="svc-a"}', '{job="boom"}'], MEMBERS,
                          start="s", end="e", job_aliases={"exp": "db-x"})
    assert got == {"db-x", "svc-a"}


def test_state_event_coverage_reports_members_no_state_event_signal_resolves_to():
    """状态事件覆盖（状态事件规则的不看任何案的检查）：清单里每个成员至少被一条状态事件类信号
    （bool_up / restart_count / uptime_reset）解析到，报出没被覆盖的成员。非状态事件类信号与调用边不计。"""
    series = lambda lbl: [{"metric": lbl, "values": [[1, "1"]]}]                            # noqa: E731
    prom = _FakeProm({"a": series({"application": "svc-a"}), "b": series({"job": "j1"}), "c": series({"pod": "svc-b-7d9f-abcde"}),
                      "d": series({"application": "db-x"}), "e": series({"service": "svc-a", "host": "db-x"}), "boom": RuntimeError("x")})
    sig = lambda n, mode, profile: {"signal": n, "expr": n, "owner_mode": mode, "profile": profile}   # noqa: E731
    cov = state_event_coverage(prom, [sig("a", "application", "bool_up"), sig("b", "job", "restart_count"),
                                      sig("c", "pod", "uptime_reset"), sig("d", "application", "ratio_res"),
                                      sig("e", "edge:service->host", "bool_up"), sig("boom", "application", "bool_up")],
                               MEMBERS, start="s", end="e", job_aliases={"j1": "db-x"})
    assert cov == {"members": 4, "covered": ["db-x", "svc-a", "svc-b"], "uncovered": ["host-1"]}
    assert state_event_coverage(_FakeProm({}), [], MEMBERS, start="s", end="e", job_aliases={})["uncovered"] == sorted(MEMBERS)


# ---------- 4. 产物可加载 ----------

PLUMBING = {
    "schema": "delta_rca.adapter@v2", "system_name": "toy", "inventory_path": "INVENTORY",
    "prometheus": {"default_endpoint": "http://prom:9090", "pod_info_query": 'kube_pod_info{namespace="ns"}',
                   "job_aliases": {"exp": "db-x"}},
    "elasticsearch": {"logs_index": "logs-*", "traces_index": "traces-*"},
    "alerts": {"rule_field": "rule_id"},
}


def _inventory(tmp_path):
    p = tmp_path / "inv.yaml"
    p.write_text(json.dumps({"members": [{"name": n, "role": "business"} for n in MEMBERS]}), encoding="utf-8")
    return p


def test_assembled_catalog_loads_and_keeps_the_plumbing(tmp_path):
    inv = _inventory(tmp_path)
    plumbing = dict(PLUMBING, inventory_path=str(inv))
    fam = [{"groups": {"availability": "Is the owner up and ready to serve?"},
            "kept": [{**_sig("owner_ready", "max by (application) (m_ready)", "application"), "owners": ["svc-a"], "n_series": 2}]}]
    doc = assemble_catalog(plumbing, fam)
    path = write_catalog(doc, tmp_path / "catalog_synth.yaml")
    adp = load_adapter(path)
    assert adp.system_name == "toy" and adp.job_aliases == {"exp": "db-x"} and adp.logs_index == "logs-*"
    assert adp.alerts.rule_field == "rule_id" and adp.inventory_path == inv
    assert [m.signal for m in adp.metrics] == ["owner_ready"]
    assert adp.metric_groups == {"availability": "Is the owner up and ready to serve?"}
    assert adp.metrics[0].rule.get("zero_dip") is True                    # bool_up 原型的语义开关由加载器给出
    fp1 = adp.telemetry_fingerprint
    fam2 = [{"groups": fam[0]["groups"], "kept": [dict(fam[0]["kept"][0], expr="min by (application) (m_ready)")]}]
    load_adapter(write_catalog(assemble_catalog(plumbing, fam2), tmp_path / "c2.yaml"))
    assert load_adapter(tmp_path / "c2.yaml").telemetry_fingerprint != fp1
    assert "synthesized" in (tmp_path / "catalog_synth.yaml").read_text(encoding="utf-8").splitlines()[0].lower()


def _fam(name, mode="application", signal="owner_ready"):
    return {"name": name, "groups": {"availability": "q"},
            "kept": [{**_sig(signal, "max by (application) (m_ready)", mode), "owners": ["svc-a"], "n_series": 2}]}


def test_assemble_prefixes_a_name_reused_by_another_family_and_fails_on_nothing_kept(tmp_path):
    plumbing = dict(PLUMBING, inventory_path=str(_inventory(tmp_path)))
    app, reg = _fam("app"), _fam("registry", "fixed:db-x")
    doc = assemble_catalog(plumbing, [app, reg])
    assert [m["signal"] for m in doc["metrics"]] == ["owner_ready", "registry_owner_ready"]   # 后一族加族名前缀
    assert reg["renamed"] == [{"from": "owner_ready", "to": "registry_owner_ready"}] and "renamed" not in app
    a, b = _fam("registry"), _fam("registry", "fixed:db-x")
    assert [m["signal"] for m in assemble_catalog(plumbing, [a, b])["metrics"]] == ["owner_ready", "registry_owner_ready"]
    long_sig = {**_sig("x" * 48, "max by (application) (m_ready)", "application"), "owners": ["svc-a"], "n_series": 2}
    with pytest.raises(ValueError, match="重复且无法加族名前缀"):
        assemble_catalog(plumbing, [{"name": "a", "groups": {"availability": "q"}, "kept": [long_sig]},
                                    {"name": "b", "groups": {"availability": "q"}, "kept": [dict(long_sig)]}])
    with pytest.raises(ValueError, match="no signal"):
        assemble_catalog(plumbing, [{"name": "app", "groups": {"availability": "q"}, "kept": []}])


# ---------- 5. 静态锁与接入事实 ----------

def _stage0_sources():
    return sorted(STAGE0.glob("*.py"))


def test_stage0_never_reads_the_hand_catalog():
    for py in _stage0_sources():
        src = py.read_text(encoding="utf-8")
        for banned in ("default_adapter(", "DEFAULT_ADAPTER_PATH", "gen3_adapter"):
            assert banned not in src, f"{py.name} 出现 {banned}"


def test_stage0_code_has_no_float_literals_and_names_no_service():
    inv = yaml.safe_load(default_adapter().inventory_path.read_text(encoding="utf-8"))
    names = {m["name"] for m in inv["members"]}
    for py in _stage0_sources():
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                if isinstance(node.value, float):
                    pytest.fail(f"{py.name}:{node.lineno} 出现浮点字面量 {node.value}")
                if isinstance(node.value, str):
                    for n in names:
                        assert not re.search(rf"(?<![a-z0-9-]){re.escape(n)}(?![a-z0-9-])", node.value), f"{py.name} 出现服务名 {n}"


def test_stage0_code_carries_no_case_counts_batch_names_or_timestamps():
    """第 0 步的源码（含注释与文档字符串）只描述规则是什么、为什么通用：不出现案例计数、不提真因行、不带批次名，
    也不写死任何时间戳（参考时段是查出来的）。"""
    for py in _stage0_sources():
        src = py.read_text(encoding="utf-8")
        assert not re.search(r"\d+\s*案", src), f"{py.name} 出现案例计数"
        for banned in ("真因行", "批 ", "实测："):
            assert banned not in src, f"{py.name} 出现「{banned}」"
        assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", src), f"{py.name} 写死了时间戳"


def test_synthesis_section_only_accepts_system_facts():
    """接入事实文件的 synthesis 段只放对比窗口长度与来源族（选择器 + 允许的归属方式）：名额、速率窗口、参考时刻、例外成员、
    经验说明……一律不收，写了就报错。"""
    fam = dict(FAMILY)
    ok = {"comparison_window": "5m", "families": [fam]}
    assert _load_synthesis({"synthesis": ok}, "p") == ("5m", [fam])
    for bad, hint in (({"families": [fam]}, "comparison_window"),
                      ({**ok, "rate_window": "1m"}, "未知字段"),
                      ({**ok, "reference_time": "2026-11-10T16:08:00Z"}, "未知字段"),
                      ({**ok, "no_availability": ["db-x"]}, "未知字段"),
                      ({**ok, "comparison_window": "5 minutes"}, "窗口"),
                      ({**ok, "comparison_window": "30s"}, "comparison_window"),
                      ({**ok, "families": [{**fam, "cap": 7}]}, "未知字段"),
                      ({**ok, "families": [{**fam, "owner_notes": "x"}]}, "未知字段"),
                      ({**ok, "families": [{k: v for k, v in fam.items() if k != "matches"}]}, "缺字段"),
                      ({**ok, "families": [fam, fam]}, "重名"),
                      ({**ok, "families": []}, "families")):
        with pytest.raises(ValueError, match=hint):
            _load_synthesis({"synthesis": bad}, "p")
    with pytest.raises(ValueError, match="synthesis"):
        _load_synthesis({}, "p")


def test_current_plumbing_file_only_carries_system_facts():
    text = PLUMBING_FILE.read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    assert set(raw["synthesis"]) == {"comparison_window", "families"} and raw["synthesis"]["comparison_window"] == "5m"
    assert all(set(f) == {"name", "matches", "allowed_owner_modes"} for f in raw["synthesis"]["families"])
    assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", text)            # 不写死时间戳
    assert rate_window_max(raw["synthesis"]["comparison_window"]) == "1m"
    adp = load_adapter(PLUMBING_FILE)
    assert len(adp.metrics) == 0 and adp.owner_labels == DEFAULT_OWNER_LABELS


# ---------- 6. 端到端（假模型 + 假采集） ----------

AT = "2026-11-10T21:00:00Z"


class _FakeMeta:
    """假采集：三个指标，采样窗里一条序列 24 个样本（= 每 5 秒一个）；不给在线时段（显式给了参考时刻时不会去查）。"""

    def metadata(self):
        return {"m_ready": [{"type": "gauge", "help": "ready or not", "unit": ""}],
                "m_restarts_total": [{"type": "counter", "help": "restarts", "unit": ""}]}

    def names(self, selector, at=None):
        return ["m_ready", "m_restarts_total", "other_metric"]

    def count(self, expr, at=None):
        if "count_over_time" in expr:
            return 24
        return 12 if "other_metric" not in expr else 0

    def instant(self, expr, at=None):
        if "count_over_time" in expr:
            return [{"metric": {"application": "svc-a"}, "value": [1, "24"]}]
        if "m_restarts_total" in expr:
            return [{"metric": {"pod": "svc-a-1", "instance": "1.2.3.4:80"}, "value": [1, "3"]}]
        return [{"metric": {"application": "svc-a", "pod": "svc-a-1"}, "value": [1, "1"]}]

    def rng(self, expr, start, end, step):
        raise AssertionError("显式给了参考时刻时不应查在线时段")


def _good_text() -> str:
    return "```json\n" + json.dumps({
        "groups": {"availability": "Is the owner up and ready to serve?",
                   "restarts": "Has the owner's process restarted?"},
        "signals": [
            {"signal": "owner_ready", "expr": "max by (application) (m_ready)", "owner_mode": "application",
             "tier": "primary", "unit": "bool", "profile": "bool_up", "group": "availability",
             "desc": "1 while the owner reports itself ready"},
            {"signal": "owner_restarts", "expr": "sum by (application) (increase(m_restarts_total[1m]))",
             "owner_mode": "application", "tier": "primary", "unit": "count", "profile": "restart_count",
             "group": "restarts", "desc": "restarts of the owner's process in the last minute"},
        ]}) + "\n```"


def _fake_llm(prompt_text: str):
    assert 'Scrape targets: {job=~"svc-a|svc-b"}' in prompt_text and "no longer than 1m" in prompt_text
    assert "m_ready" in prompt_text and "sample every 5s" in prompt_text
    return _good_text(), {"input_tokens": 1200, "output_tokens": 300}


def _plumbing(tmp_path, comparison_window="5m"):
    p = tmp_path / "plumbing.yaml"
    synthesis = {"comparison_window": comparison_window, "families": [dict(FAMILY, name="app")]}
    p.write_text(json.dumps(dict(PLUMBING, inventory_path=str(_inventory(tmp_path)), synthesis=synthesis)), encoding="utf-8")
    return p


def test_synthesize_end_to_end_with_fakes(tmp_path):
    prom = _FakeProm({"max by (application) (m_ready)": [{"metric": {"application": "svc-a"}, "values": [[1, "1"]]}],
                      'up{job=~"svc-a|svc-b"}': [{"metric": {"job": "svc-b"}, "values": [[1, "1"]]}]})   # 只有 svc-b 有自己的抓取目标
    out = synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=_fake_llm, meta=_FakeMeta(), prom=prom, at=AT)
    fam = out["families"][0]
    assert fam["status"] == "ok"
    assert [s["signal"] for s in fam["kept"]] == ["owner_ready"]
    assert [(d["signal"], "no series" in d["reason"]) for d in fam["dropped"]] == [("owner_restarts", True)]
    adp = load_adapter(out["catalog_path"])
    assert [m.signal for m in adp.metrics] == ["owner_ready"]
    assert adp.metric_groups == {"availability": "Is the owner up and ready to serve?"}      # 丢了全部信号的类别不进目录
    manifest = json.loads((tmp_path / "out" / "stage0_manifest.json").read_text(encoding="utf-8"))
    assert manifest["families"][0]["kept"] == 1 and manifest["families"][0]["dropped"] == 1
    assert manifest["families"][0]["usage"] == {"input_tokens": 1200, "output_tokens": 300}   # 用量入清单
    assert manifest["tokens"] == {"input": 1200, "output": 300}
    assert manifest["families"][0]["orphan_groups"] == [] and manifest["families"][0]["repaired"] is False
    assert (manifest["schema"], manifest["prompt_version"], manifest["rules_fingerprint"], manifest["sanity_rules"]) == (
        "delta_rca.stage0@v2", prompt.PROMPT_VERSION, prompt.RULES_FINGERPRINT, "v8")
    assert (manifest["rate_window"], manifest["reference_window_source"], manifest["reference_time"], manifest["verify_window"]) == (
        "1m", "given", AT, {"start": "2026-11-10T20:45:00Z", "end": AT})
    assert manifest["verify_repair"] is False and manifest["verify_repair_fingerprint"] is None
    cov = manifest["state_event_coverage"]
    assert (cov["members"], cov["covered"], cov["uncovered"]) == (4, ["svc-a"], ["db-x", "host-1", "svc-b"])
    assert cov["without_scrape_target"] == ["db-x", "host-1", "svc-a"] and cov["required_uncovered"] == ["svc-b"]
    assert (tmp_path / "out" / "raw_app.txt").is_file()                                  # 模型原文入档，便于回溯
    assert out["rate_window"] == "1m" and out["reference_window"]["source"] == "given"


def _bogus_text():
    """整份输出不合约（每一条信号都编造了指标名）：没有任何一条通过合约，走整族修正；只错一条的见信号级拒收的测试。"""
    doc = json.loads(_good_text().strip("```\njson").rsplit("```", 1)[0])
    for sig in doc["signals"]:
        sig["expr"] = "max by (application) (m_ready_bogus)"
    return json.dumps(doc)


def test_synthesize_records_a_family_whose_output_breaks_the_contract(tmp_path):
    calls = []

    def always_bogus(prompt_text: str):
        calls.append("repair" if "Validation rejected your previous output" in prompt_text else "first")
        return _bogus_text(), {"input_tokens": 1200, "output_tokens": 300}

    with pytest.raises(ValueError, match="no signal"):
        synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=always_bogus, meta=_FakeMeta(), prom=_FakeProm({}), at=AT)
    assert calls == ["first", "repair"]                                   # 至多一次修正调用
    manifest = json.loads((tmp_path / "out" / "stage0_manifest.json").read_text(encoding="utf-8"))
    fam = manifest["families"][0]
    assert fam["status"] == "failed" and "m_ready_bogus" in fam["error"] and "| repair:" in fam["error"]
    assert fam["repaired"] is False and manifest["tokens"] == {"input": 2400, "output": 600}
    assert not (tmp_path / "out" / "catalog_synth.yaml").exists()


def test_synthesize_repairs_a_rejected_output_once_and_reuses_it_on_resume(tmp_path):
    state = {"calls": 0}

    def fixable(prompt_text: str):
        if "Validation rejected your previous output" in prompt_text:
            assert "m_ready_bogus" in prompt_text and "Validation error:" in prompt_text      # 修正调用带着错误与上次输出
            return _fake_llm(prompt_text)
        state["calls"] += 1
        return _bogus_text(), {"input_tokens": 1000, "output_tokens": 100}

    prom = _FakeProm({"max by (application) (m_ready)": [{"metric": {"application": "svc-a"}, "values": [[1, "1"]]}]})
    out = synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=fixable, meta=_FakeMeta(), prom=prom, at=AT)
    fam = out["families"][0]
    assert fam["status"] == "ok" and fam["repaired"] is True and fam["usage"] == {"input_tokens": 2200, "output_tokens": 400}
    assert [m.signal for m in out["adapter"].metrics] == ["owner_ready"]
    assert (tmp_path / "out" / "raw_app_rejected.txt").is_file()                # 被拒的首稿另存
    assert json.loads((tmp_path / "out" / "raw_app.txt").read_text(encoding="utf-8").strip("```\njson").rsplit("```", 1)[0])
    assert "m_ready_bogus" in (tmp_path / "out" / "raw_app_rejected.txt").read_text(encoding="utf-8")

    def never(prompt_text: str):                                         # 第二次 --resume：已通过合约的族不再调用
        pytest.fail("resume 不应重新调用已通过的族")

    class Counting(_FakeMeta):
        hits = 0

        def names(self, selector, at=None):
            self.hits += 1
            return super().names(selector, at)

    meta = Counting()
    out2 = synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=never, meta=meta, prom=prom, at=AT, resume=True)
    assert out2["families"][0]["reused"] is True and state["calls"] == 1 and meta.hits == 0   # 采集结果也复用，不再查
    assert [m.signal for m in out2["adapter"].metrics] == ["owner_ready"]


def test_synthesize_refuses_to_resume_from_a_harvest_of_the_old_format(tmp_path):
    synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=_fake_llm, meta=_FakeMeta(), prom=_FakeProm({}), at=AT, dry_run=True)
    path = tmp_path / "out" / "harvest.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    for metric in doc["app"]["metrics"].values():
        metric.pop("interval")
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="现行格式"):
        synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=_fake_llm, meta=_FakeMeta(), prom=_FakeProm({}), at=AT, resume=True)


_REPAIR_MARK = "Execution check rejected some of the signals"


def _repair_text() -> str:
    doc = json.loads(_good_text().strip("```\njson").rsplit("```", 1)[0])
    doc["signals"] = [
        doc["signals"][0],                                                   # 首轮已通过的信号原样带回：应被忽略、不重复入库
        {"signal": "owner_restarts", "expr": "max by (application) (m_restarts_total)", "owner_mode": "application",
         "tier": "primary", "unit": "count", "profile": "restart_count", "group": "restarts",
         "desc": "cumulative restarts of the owner's process"},
        {"signal": "owner_ready_v2", "expr": "max by (application) (other_metric)", "owner_mode": "application",
         "tier": "primary", "unit": "bool", "profile": "bool_up", "group": "availability", "desc": "still no data"},
    ]
    return json.dumps(doc)


_REPAIR_PROM = {
    "max by (application) (m_ready)": [{"metric": {"application": "svc-a"}, "values": [[1, "1"]]}],
    "max by (application) (m_restarts_total)": [{"metric": {"application": "svc-a"}, "values": [[1, "3"]]}],
}


def test_synthesize_feeds_verification_failures_back_once_and_freezes_passing_signals(tmp_path):
    """验证反馈修正（--verify-repair）：验证有信号被丢弃时把原因告诉模型、让它重写一次，每族至多一次。
    首轮已通过的信号冻结在原位；修正稿里其余条目逐条重新验证，通过了才追加；替换后仍不通过的不再生效、不再调用。
    开关关着（默认）时不产生第二次调用；--resume 复用修正稿、不再花钱。"""
    calls: list[str] = []

    def llm(prompt_text: str):
        kind = "verify_repair" if _REPAIR_MARK in prompt_text else "first"
        calls.append(kind)
        if kind == "verify_repair":
            assert ("- owner_restarts | expr: sum by (application) (increase(m_restarts_total[1m])) | profile: restart_count"
                    " | owner_mode: application | reason: no series in the verification window") in prompt_text
            assert prompt_text.count("no longer than 1m") == 1             # 原提示词原文只出现一次、排在反馈之前
        return (_repair_text() if kind == "verify_repair" else _good_text()), {"input_tokens": 1000, "output_tokens": 100}

    prom = _FakeProm(_REPAIR_PROM)
    synthesize(_plumbing(tmp_path), tmp_path / "off", llm_fn=llm, meta=_FakeMeta(), prom=prom, at=AT)
    assert calls == ["first"]                                              # 默认关：验证失败直接丢弃，不产生第二次调用
    calls.clear()

    out = synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=llm, meta=_FakeMeta(), prom=prom, at=AT, verify_repair=True)
    fam = out["families"][0]
    assert calls == ["first", "verify_repair"]                             # 每族至多一次
    assert [s["signal"] for s in fam["kept"]] == ["owner_ready", "owner_restarts"]
    assert [d["signal"] for d in fam["dropped"]] == ["owner_restarts"]     # 首轮的丢弃记录照旧保留
    vr = fam["verify_repair"]
    assert vr["called"] is True and vr["status"] == "done" and vr["added"] == ["owner_restarts"] and vr["ignored"] == 1
    assert [x["signal"] for x in vr["failed_again"]] == ["owner_ready_v2"]
    assert fam["usage"] == {"input_tokens": 2000, "output_tokens": 200}   # 反馈调用的用量累加
    assert (tmp_path / "out" / "raw_app_vfix.txt").is_file()
    adp = load_adapter(out["catalog_path"])
    assert [m.signal for m in adp.metrics] == ["owner_ready", "owner_restarts"]
    assert adp.metric_groups == {"availability": "Is the owner up and ready to serve?",
                                 "restarts": "Has the owner's process restarted?"}
    manifest = json.loads((tmp_path / "out" / "stage0_manifest.json").read_text(encoding="utf-8"))
    assert manifest["verify_repair"] is True
    assert manifest["verify_repair_fingerprint"] == prompt.VERIFY_REPAIR_FINGERPRINT
    assert manifest["families"][0]["verify_repair"]["added"] == ["owner_restarts"]
    assert manifest["families"][0]["kept"] == 2 and manifest["tokens"] == {"input": 2000, "output": 200}

    def never(p):                                                          # --resume：复用首轮输出与修正稿，不再调用
        pytest.fail("resume 不应重新调用")
    out2 = synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=never, meta=_FakeMeta(), prom=prom,
                      at=AT, resume=True, verify_repair=True)
    f2 = out2["families"][0]
    assert f2["reused"] is True and f2["verify_repair"]["status"] == "reused"
    assert f2["verify_repair"]["added"] == ["owner_restarts"] and f2["usage"] == {"input_tokens": 2000, "output_tokens": 200}
    assert [m.signal for m in out2["adapter"].metrics] == ["owner_ready", "owner_restarts"]


def test_synthesize_records_a_repair_that_fails_without_losing_first_pass_signals(tmp_path):
    """修正稿调用失败或不合约：如实记录，首轮已通过的信号一条不丢，也不再调用。"""
    prom = _FakeProm(_REPAIR_PROM)

    def not_json(prompt_text: str):
        return ("sorry" if _REPAIR_MARK in prompt_text else _good_text()), {"input_tokens": 1000, "output_tokens": 100}

    out = synthesize(_plumbing(tmp_path), tmp_path / "a", llm_fn=not_json, meta=_FakeMeta(), prom=prom, at=AT, verify_repair=True)
    fa = out["families"][0]
    assert [s["signal"] for s in fa["kept"]] == ["owner_ready"]
    assert fa["verify_repair"]["status"] == "contract_failed" and fa["verify_repair"]["added"] == []

    def boom(prompt_text: str):
        if _REPAIR_MARK in prompt_text:
            raise RuntimeError("endpoint down")
        return _good_text(), {"input_tokens": 1000, "output_tokens": 100}

    fb = synthesize(_plumbing(tmp_path), tmp_path / "b", llm_fn=boom, meta=_FakeMeta(), prom=prom, at=AT,
                    verify_repair=True)["families"][0]
    assert [s["signal"] for s in fb["kept"]] == ["owner_ready"]
    assert fb["verify_repair"]["status"] == "call_failed" and "endpoint down" in fb["verify_repair"]["error"]
    assert fb["usage"] == {"input_tokens": 1000, "output_tokens": 100}


def test_synthesize_feeds_a_multi_series_rejection_back_and_keeps_the_replacement(tmp_path):
    """端到端（假模型 + 假采集）：对同一个归属返回多条序列的自身信号被体检丢弃，原因进反馈修正的提示词；
    模型改成每个归属一条后通过入库。"""
    per_peer = "sum by (application, dependency) (other_metric)"
    fixed = "max by (application) (other_metric)"
    prom = _FakeProm({**_REPAIR_PROM,
                      per_peer: [{"metric": {"application": "svc-a", "dependency": d}, "values": [[1, "0.5"]]} for d in ("svc-b", "db-x")],
                      fixed: [{"metric": {"application": "svc-a"}, "values": [[1, "2"]]}]})
    first = json.loads(_good_text().strip("```\njson").rsplit("```", 1)[0])
    first["signals"].append({"signal": "owner_peer_level", "expr": per_peer, "owner_mode": "application", "tier": "primary",
                             "unit": "count", "profile": "rate_count", "group": "availability", "desc": "level seen per peer"})
    replacement = {"groups": {}, "signals": [dict(first["signals"][-1], signal="owner_level", expr=fixed,
                                                   desc="level of the owner")]}

    def llm(prompt_text: str):
        if _REPAIR_MARK in prompt_text:
            assert "| reason: the expression returns several series for the same owner" in prompt_text
            assert "differing in labels: dependency" in prompt_text
            return json.dumps(replacement), {"input_tokens": 1000, "output_tokens": 100}
        return json.dumps(first), {"input_tokens": 1200, "output_tokens": 300}

    kept = [s["signal"] for s in synthesize(_plumbing(tmp_path), tmp_path / "v", llm_fn=llm, meta=_FakeMeta(), prom=prom,
                                            at=AT, verify_repair=True)["families"][0]["kept"]]
    assert kept == ["owner_ready", "owner_level"]
    out = synthesize(_plumbing(tmp_path), tmp_path / "v", llm_fn=lambda p: (_ for _ in ()).throw(AssertionError("不应调用")),
                     meta=_FakeMeta(), prom=prom, at=AT, verify_repair=True, resume=True)
    fam = out["families"][0]
    assert [(d["signal"], "one series per owner" in d["reason"]) for d in fam["dropped"]] == [("owner_restarts", False),
                                                                                              ("owner_peer_level", True)]
    assert fam["verify_repair"]["added"] == ["owner_level"] and fam["verify_repair"]["status"] == "reused"
    assert [m.signal for m in out["adapter"].metrics] == ["owner_ready", "owner_level"]


def test_synthesize_feeds_a_contract_rejected_signal_back_without_losing_the_valid_ones(tmp_path):
    """端到端：首轮输出里一条信号编造了指标名 → 不触发整族修正调用；其余信号照常实测验证；被拒的那条带着原因进反馈修正提示词
    （与实测验证丢弃的一起），模型换成合规的式子后通过入库；清单如实记录。"""
    bad = {"signal": "made_up_latency", "expr": "histogram_quantile(0.95, sum by (le) (rate(not_collected_bucket[5m])))",
           "owner_mode": "application", "tier": "primary", "unit": "s", "profile": "latency", "group": "availability", "desc": "latency"}
    calls: list[str] = []

    def llm(prompt_text: str):
        if _REPAIR_MARK in prompt_text:
            calls.append("repair")
            assert "- made_up_latency | expr: histogram_quantile(0.95, sum by (le) (rate(not_collected_bucket[5m])))" in prompt_text
            assert "| reason: output contract: " in prompt_text and "没有引用本族采集到的任何指标名" in prompt_text
            return _repair_text(), {"input_tokens": 1000, "output_tokens": 100}
        calls.append("first")
        doc = json.loads(_good_text().strip("```\njson").rsplit("```", 1)[0])
        doc["signals"].append(bad)
        return json.dumps(doc), {"input_tokens": 1200, "output_tokens": 300}

    prom = _FakeProm(_REPAIR_PROM)
    out = synthesize(_plumbing(tmp_path), tmp_path / "on", llm_fn=llm, meta=_FakeMeta(), prom=prom, at=AT, verify_repair=True)
    fam = out["families"][0]
    assert calls == ["first", "repair"] and fam["repair_calls"] == 0 and fam["repaired"] is False
    assert [s["signal"] for s in fam["kept"]] == ["owner_ready", "owner_restarts"]
    reasons = {d["signal"]: d["reason"] for d in fam["dropped"]}
    assert set(reasons) == {"made_up_latency", "owner_restarts"}
    assert reasons["made_up_latency"].startswith("output contract: ") and "没有引用" in reasons["made_up_latency"]
    assert fam["contract_rejected"] == ["made_up_latency"]
    assert fam["verify_repair"]["added"] == ["owner_restarts"] and [x["signal"] for x in fam["verify_repair"]["failed_again"]] == ["owner_ready_v2"]
    manifest = json.loads((tmp_path / "on" / "stage0_manifest.json").read_text(encoding="utf-8"))
    assert manifest["families"][0]["contract_rejected"] == ["made_up_latency"] and manifest["families"][0]["dropped"] == 2
    calls.clear()
    synthesize(_plumbing(tmp_path), tmp_path / "off", llm_fn=llm, meta=_FakeMeta(), prom=prom, at=AT)["families"][0]
    assert calls == ["first"]                                                   # 反馈开关关着：只拒那一条，不产生任何修正调用


def _rate_sig(name, expr):
    return {"signal": name, "expr": expr, "owner_mode": "application", "tier": "primary", "unit": "rate",
            "profile": "rate_count", "group": "availability", "desc": "rate seen by the owner"}


def test_synthesize_bounds_every_window_from_the_comparison_window_and_the_sampling_interval(tmp_path):
    """端到端：窗口上限由接入事实的对比窗口推出（5m → 1m），下限由采集时量到的采样间隔推出（每 5 秒一个样本 → 至少 20 秒）。
    超过上限的信号被丢弃、原因进反馈修正，改成合规窗口后通过；对比窗口更短时上限跟着变短。"""
    slow, short, good = ("sum by (application) (rate(m_restarts_total[5m]))", "sum by (application) (rate(m_restarts_total[15s]))",
                         "sum by (application) (rate(m_restarts_total[1m]))")
    one = [{"metric": {"application": "svc-a"}, "values": [[1, "0.1"]]}]
    prom = _FakeProm({**_REPAIR_PROM, slow: one, short: one, good: one})
    first = json.loads(_good_text().strip("```\njson").rsplit("```", 1)[0])
    first["signals"].append(_rate_sig("owner_rate", slow))
    calls: list[str] = []

    def llm(prompt_text: str):
        if _REPAIR_MARK in prompt_text:
            calls.append("repair")
            assert "| reason: the rate(...) window 5m is longer than the maximum 1m" in prompt_text
            return json.dumps({"groups": {}, "signals": [_rate_sig("owner_rate", good)]}), {"input_tokens": 1000, "output_tokens": 100}
        calls.append("first")
        return json.dumps(first), {"input_tokens": 1200, "output_tokens": 300}

    out = synthesize(_plumbing(tmp_path), tmp_path / "v", llm_fn=llm, meta=_FakeMeta(), prom=prom, at=AT, verify_repair=True)
    fam = out["families"][0]
    assert calls == ["first", "repair"] and out["rate_window"] == "1m"
    assert [s["signal"] for s in fam["kept"]] == ["owner_ready", "owner_rate"]
    assert [(d["signal"], d["reason"].startswith(("no series", "the rate(...) window 5m is longer"))) for d in fam["dropped"]] == [
        ("owner_restarts", True), ("owner_rate", True)]

    second = json.loads(_good_text().strip("```\njson").rsplit("```", 1)[0])
    second["signals"] = [_rate_sig("too_short", short), _rate_sig("too_long_now", good)]
    with pytest.raises(ValueError, match="no signal kept"):                 # 两条都被拦：没有任何信号通过
        synthesize(_plumbing(tmp_path, comparison_window="2m"), tmp_path / "v2",
                   llm_fn=lambda p: (json.dumps(second), {"input_tokens": 10, "output_tokens": 5}),
                   meta=_FakeMeta(), prom=prom, at=AT)
    fam2 = json.loads((tmp_path / "v2" / "parsed_app.json").read_text(encoding="utf-8"))
    assert rate_window_max("2m") == "30s" and fam2["kept"] == []
    reasons = {d["signal"]: d["reason"] for d in fam2["dropped"]}
    assert reasons["too_short"].startswith("the rate(...) window 15s holds fewer than 4 samples of m_restarts_total (one sample every 5s)")
    assert reasons["too_long_now"].startswith("the rate(...) window 1m is longer than the maximum 30s")


def test_synthesize_requires_every_family_to_be_observable_at_the_reference_time(tmp_path):
    """护栏：某个来源族在参考时刻没有任何指标（参考时段不对，或系统当时只有一部分在运行）→ 直接报错，不拿空壳去合成。"""
    class Empty(_FakeMeta):
        def names(self, selector, at=None):
            return []

    with pytest.raises(ValueError, match="没有任何指标"):
        synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=_fake_llm, meta=Empty(), prom=_FakeProm({}), at=AT)


def test_synthesize_derives_the_reference_window_when_none_is_given(tmp_path):
    """不给参考时刻：自动取「全部抓取目标都在线」的最近一段，验证窗 = 它的最后 15 分钟；采集的每一次计数都对着推出的参考时刻。"""
    class Meta(_TimelineMeta, _FakeMeta):
        pass

    meta = Meta({FAMILY["matches"][0]: [("t1", [(3000, 2940, "1")])]})
    out = synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=_fake_llm, meta=meta, prom=_FakeProm(
        {"max by (application) (m_ready)": [{"metric": {"application": "svc-a"}, "values": [[1, "1"]]}]}), now=NOW)
    ref = out["reference_window"]
    assert (ref["source"], ref["reference_time"], ref["start"], ref["end"]) == ("derived", _ts(2947), _ts(2955), _ts(2940))
    manifest = json.loads((tmp_path / "out" / "stage0_manifest.json").read_text(encoding="utf-8"))
    assert manifest["reference_window_source"] == "derived" and manifest["reference_time"] == _ts(2947)
    assert json.loads((tmp_path / "out" / "harvest.json").read_text(encoding="utf-8"))["app"]["at"] == _ts(2947)


def test_reference_time_must_carry_a_timezone(tmp_path):
    with pytest.raises(ValueError, match="时区"):
        synthesize(_plumbing(tmp_path), tmp_path / "out2", llm_fn=_fake_llm, meta=_FakeMeta(), prom=_FakeProm({}),
                   at="2026-11-10T21:00:00")


def test_synthesize_records_a_failed_model_call_and_goes_on(tmp_path):
    def flaky(prompt_text: str):
        if 'Scrape targets: {job="exp"}' in prompt_text:                 # 第二族（cache）的调用失败
            raise RuntimeError("SSL UNEXPECTED_EOF_WHILE_READING")
        return _fake_llm(prompt_text)

    path = _plumbing(tmp_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["synthesis"]["families"].append(dict(FAMILY, name="cache", matches=['{job="exp"}']))
    path.write_text(json.dumps(doc), encoding="utf-8")
    prom = _FakeProm({"max by (application) (m_ready)": [{"metric": {"application": "svc-a"}, "values": [[1, "1"]]}]})
    out = synthesize(path, tmp_path / "out", llm_fn=flaky, meta=_FakeMeta(), prom=prom, at=AT)
    assert [(f["name"], f["status"]) for f in out["families"]] == [("app", "ok"), ("cache", "call_failed")]
    assert "UNEXPECTED_EOF" in out["families"][1]["error"] and out["families"][1]["usage"] == {}
    assert [m.signal for m in out["adapter"].metrics] == ["owner_ready"]      # 失败的族不进目录，其余照常


def test_synthesize_dry_run_builds_prompts_without_calling_the_model(tmp_path):
    def never(_):
        pytest.fail("dry-run 不得调用模型")

    out = synthesize(_plumbing(tmp_path), tmp_path / "out", llm_fn=never, meta=_FakeMeta(), prom=_FakeProm({}), at=AT, dry_run=True)
    assert out["dry_run"] is True and out["families"][0]["metrics"] == 3 and out["rate_window"] == "1m"
    assert out["reference_window"] == {"reference_time": AT, "start": "2026-11-10T20:45:00Z", "end": AT, "source": "given"}
    assert (tmp_path / "out" / "harvest.json").is_file() and (tmp_path / "out" / "prompt_app.txt").is_file()
    assert not (tmp_path / "out" / "catalog_synth.yaml").exists()
