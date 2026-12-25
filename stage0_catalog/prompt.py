"""第 0 步的提示词（单源；EN 载体，纯 ASCII；文本冻结，指纹由单测锁定）。

只写通用的任务定义、六条规则与字段含义，再加上本族的接入事实和采集到的指标事实。不含任何系统专有的名字，也不含手写目录里的
信号名或类别名（单测静态锁定）。本族「归属怎么认」的说明由归属方式机械生成；系统相关的数字（窗口上限）由接入事实文件里的
对比窗口长度推出。提示词里没有「哪类信号更重要」的排序，也没有条数名额：选哪些信号、各归哪一类，交给模型。
历史版本的原文见 delta_rca/archive/stage0_prompts/（只供复现已归档的合成结果）。
"""
from __future__ import annotations

import hashlib

from delta_rca.adapter import (DEFAULT_OWNER_LABELS, OWNER_APPLICATION, OWNER_JOB, OWNER_POD, edge_labels,   # noqa: F401
                              validate_owner_mode)
from delta_rca.stage0_catalog.harvest import format_facts

PROMPT_VERSION = "stage0-catalog@v8"

TASK_TEXT = """You are writing one part of the evidence catalog of a monitored system.
An incident is diagnosed by listing candidate services and measuring, for each of them, how its signals changed \
between a baseline window and a fault window. Code evaluates the expressions you write and reports numbers only; it \
makes no judgement. Your job is to decide which signals are worth measuring for the candidates of one part of the \
system, so that a reader can tell whether a candidate is itself unhealthy or merely affected by something else."""
FIELDS_TEXT = """Return ONE JSON object and nothing else:
{"groups": {"<group>": "<one question this group answers about a candidate>"},
 "signals": [{"signal": "<name>", "expr": "<PromQL>", "owner_mode": "<mode>", "tier": "<primary|context>",
              "unit": "<unit>", "profile": "<profile>", "group": "<group>", "desc": "<one line>"}]}
Field rules:
- signal: a short snake_case ASCII name for the derived signal (not the raw metric name).
- expr: one PromQL expression, evaluated as a range query. Use only metric names from the list further down. Return \
exactly one series per owner: aggregate with `by (...)` so that every series carries the label that identifies its \
owner and no other label (several series for one owner are rejected). Guard divisions against zero denominators; keep \
ratios in [0, 1] (in PromQL, clamp_min(x, lo) raises x to at least lo and clamp_max(x, hi) lowers x to at most hi; a \
bound that the measured value never reaches hides the measurement, and never write clamp_max(x, 0)).
- owner_mode: how code decides which candidate a series belongs to. Allowed for this part: {allowed_modes}.
- tier: "primary" for signals that speak to the owner's own state, "context" for background signals. Both tiers are \
measured and shown; the tier is recorded with the signal.
- unit: a short ASCII unit (for example ratio, s, count, bytes, bool).
- profile: the physical kind of the signal, which decides how its change is measured and displayed:
    bool_up        a gauge that stays positive while the entity is healthy and reads 0 when it is down or unavailable
    restart_count  a counter that only rises when the process restarts
    uptime_reset   the process-uptime gauge itself: how long the process has been running. It drops when the process \
restarts, and the pipeline reports only that drop (the rising value is never listed), so use the raw gauge rather \
than a flag or a timestamp derived from it. A count of restarts or resets over a window has profile restart_count
    bool_flag      normally 0; a non-zero value means a condition is present
    ratio_err      share in [0, 1] of calls or samples that failed or were dropped
    ratio_res      share in [0, 1] of a capacity that is in use
    latency        a duration
    rate_count     a rate, or a count per window
    gauge_drop     a level that is normally non-zero and whose decreases matter
- group: one of the groups you define; a group name is short snake_case ASCII.
- desc: one English line (ASCII) saying what the signal measures for its owner. State facts, not verdicts.

A catalog has to satisfy six rules. They do not depend on this particular system.
1. Ownership. An own signal is a property of its owner alone. A measurement of what the owner observes about \
something outside itself -- for example the calls it makes to others: their latency, or the share of them that fail, \
as seen from its side -- describes that other thing: every user of a failing one shows it, so affected candidates \
look as guilty as the faulty one. Declare such a measurement as a call edge when the metric carries a per-peer label \
(an edge owner_mode); otherwise leave it out. Conversely, when a metric exported by one candidate describes another \
candidate (a platform or a dependency it reaches), that other candidate is the owner: give it a fixed owner_mode.
2. State events. Every candidate must have a signal that tells whether it is still up and doing its job, and a \
process must also have one that tells whether it restarted (profiles bool_up / restart_count / uptime_reset; these \
are the signals the pipeline reports as state events). For a member whose job is to hold or serve something, \
availability means it is still doing that job, not only that it answers a scrape or that its process is alive.
3. Capacity. For every resource the owner has a limit or a maximum for, measure the share of it that is in use -- \
usage divided by the limit or the maximum -- rather than the raw usage (profile ratio_res). When no limit is \
declared, use the maximum the owner itself is configured with; when there is neither, a raw level is acceptable.
4. Time scale. Whatever is computed over a window -- a rate, an increase, a count of resets -- must use a window that \
holds at least four samples of every metric it reads (the sampling interval of each metric is listed below) and that \
is no longer than {rate_window}: the baseline and the fault window are each only a few minutes long, so a longer \
window blurs a change and reports events that happened before the window.
5. Budget. The table lists only a handful of facts per candidate, and the signals measured for one candidate compete \
for that space. Prefer signals that stay flat while their owner is healthy and move when it is in trouble; a signal \
that moves in every window on every candidate takes that space without telling candidates apart, so if one is needed \
at all it belongs in tier context.
6. Soundness. Every expression must measure something real: use only metric names from the list, never a clamp whose \
bound is never reached, never a windowed restart count that stays positive while nothing restarts. Do not set \
thresholds, do not add fields. Every group must have at least one signal."""
RULES_FINGERPRINT = hashlib.sha256((TASK_TEXT + FIELDS_TEXT).encode("utf-8")).hexdigest()[:12]

# 输出合约不通过时的修正调用（至多一次）：原提示词原文不动，后面附上这段——校验错误 + 上一次输出。
REPAIR_TEXT = """

Validation rejected your previous output. Fix it and return the corrected JSON object only, under the same rules as \
above.
Validation error:
{error}
Your previous output:
{previous}
"""
REPAIR_FINGERPRINT = hashlib.sha256(REPAIR_TEXT.encode("utf-8")).hexdigest()[:12]


def build_repair_prompt(prompt_text: str, error: str, previous: str) -> str:
    return prompt_text + REPAIR_TEXT.format(error=error[:600], previous=previous)


# 实测验证有信号被丢弃时的反馈修正调用（至多一次；须 --verify-repair 开启）：原提示词原文不动，后面附上这段——
# 通用要求 + 每条被丢弃信号的名称 / 表达式 / 物理类型 / 归属方式 / 丢弃原因 + 上一次输出。
VERIFY_REPAIR_TEXT = """

Execution check rejected some of the signals in your previous output; each rejected signal is listed below with the \
reason. Return a corrected JSON object in the same format and under the same rules as above. Keep every signal that \
passed exactly as it is and replace only the rejected ones (a replacement may use another expression, owner_mode or \
profile, or be a different signal built from the metrics listed above); if a rejected signal cannot be fixed, leave \
it out. Requirements:
- every returned series must carry the label that identifies its owner (see owner_mode); when the raw metric uses \
another label, copy it with label_replace before aggregating; an own signal must return exactly one series per owner \
(aggregate away every other label), and a measurement of the calls the owner makes to others is not an own signal of \
the owner (declare it as a call edge, or leave it out);
- profile restart_count must count restarts: the raw cumulative restart counter itself, or a windowed count of \
restarts or resets. Never derive it from how much another quantity (such as uptime) grew;
- profile uptime_reset must be the process-uptime gauge itself (how long the process has been running); the pipeline \
reports only its drop at a restart and never lists the rising value, so use the raw gauge rather than a flag or a \
timestamp;
- clamp_min(x, lo) raises x to at least lo and clamp_max(x, hi) lowers x to at most hi: a bound that the inner \
expression never reaches leaves the signal equal to that bound (check the direction and the size of every clamp you \
write).
Rejected signals:
{rejected}
Your previous output:
{previous}
"""
VERIFY_REPAIR_FINGERPRINT = hashlib.sha256(VERIFY_REPAIR_TEXT.encode("utf-8")).hexdigest()[:12]


def verify_repair_fingerprint() -> str:
    return VERIFY_REPAIR_FINGERPRINT


def build_verify_repair_prompt(prompt_text: str, dropped: list[dict], previous: str) -> str:
    """首轮提示词原文 + 被丢弃信号清单（名称 | 表达式 | 物理类型 | 归属方式 | 原因）+ 上一次输出。确定性。"""
    rejected = "\n".join(
        f"- {d['signal']} | expr: {d['expr']} | profile: {d['profile']} | owner_mode: {d['owner_mode']} | reason: {d['reason']}"
        for d in dropped)
    return prompt_text + VERIFY_REPAIR_TEXT.format(rejected=rejected, previous=previous)


def rules_meta() -> tuple[str, str, str]:
    """返回 (prompt_version, fields_text, rules_fingerprint)。"""
    return PROMPT_VERSION, FIELDS_TEXT, RULES_FINGERPRINT


def owner_notes(allowed_owner_modes, owner_labels: dict[str, str] | None = None) -> list[str]:
    """本族每种归属方式「怎么认归属」的一句话，按归属方式机械生成（标签名取自接入事实声明；调用边的两个标签名写在归属方式里）。"""
    labels = owner_labels or DEFAULT_OWNER_LABELS
    notes = []
    for mode in allowed_owner_modes:
        validate_owner_mode(mode)
        if mode.startswith("edge:"):
            caller, peer = edge_labels(mode)
            notes.append(f"`{mode}`: the series belongs to the call from the caller (label `{caller}`) to the peer (label `{peer}`).")
        elif mode.startswith("fixed:"):
            notes.append(f"`{mode}`: the series describes the candidate `{mode.split(':', 1)[1]}` itself.")
        elif mode == OWNER_JOB:
            notes.append(f"`{mode}`: the owner is the scrape job of the series (label `{labels[OWNER_JOB]}`); aggregate by that label.")
        elif mode == OWNER_POD:
            notes.append(f"`{mode}`: the owner is the pod that exports the series (label `{labels[OWNER_POD]}`); a pod name begins with the "
                         f"name of the service that runs it. Aggregate by that label.")
        else:
            notes.append(f"`{mode}`: the owner is the value of the label `{labels[OWNER_APPLICATION]}`. When a metric carries the same "
                         f"information under another label, copy it into `{labels[OWNER_APPLICATION]}` with label_replace and then aggregate "
                         f"by it.")
    return notes


def build_prompt(family: dict, facts: dict, members, *, rate_window: str, owner_labels: dict[str, str] | None = None) -> str:
    """一个来源族的提示词：固定文本（任务 + 规则 + 字段）+ 本族接入事实（抓取目标、归属说明、候选清单）+ 采集到的指标事实。确定性。
    rate_window：窗口上限（由接入事实文件的对比窗口长度推出），系统相关的数字不写死在提示词里。"""
    if not rate_window:
        raise ValueError("build_prompt 需要窗口上限（由接入事实文件的 comparison_window 推出）：系统相关的数字不写进提示词")
    _, fields_text, _ = rules_meta()
    allowed = ", ".join(f"`{m}`" for m in family["allowed_owner_modes"])
    text = "\n\n".join([
        TASK_TEXT,
        fields_text.replace("{allowed_modes}", allowed).replace("{rate_window}", rate_window),
        "This part of the system\n"
        f"- Scrape targets: {' '.join(family['matches'])}\n"
        "- How the owner of a series is identified:\n"
        + "\n".join(f"  - {line}" for line in owner_notes(family["allowed_owner_modes"], owner_labels)) + "\n"
        "- Candidate services (name = role):\n" + "\n".join(f"  {name} = {role}" for name, role in members),
        "Metrics collected in this part. One line per metric: "
        "name | type | unit | help | labels | series (at0 = series reading 0, at1 = series reading 1) | sampling interval | "
        "owner-label samples\n"
        + "\n".join(format_facts(facts)),
    ])
    if not text.isascii():
        raise ValueError("提示词必须是纯 ASCII（接入事实文件或元数据含非 ASCII 字符）")
    return text + "\n"
