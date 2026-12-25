"""第 0 步的输出契约（delta_rca/stage0_catalog；fail-fast，不静默兜底）。

模型对一个「来源族」只输出一个 JSON 对象：{"groups": {类别名: 该类回答的问题}, "signals": [{...}]}。这里逐项核对：
字段不多不少、取值在枚举内、表达式至少引用一个本族实际采集到的指标名、归属方式在本族允许的范围内
（fixed 的对象必须是清单成员）、类别名与说明是纯 ASCII、信号名不重复。
整份输出层面的不合规（找不到 JSON、字段不对、signals 为空）直接报错——调用方把这一族记为失败（或至多一次修正调用）、原文入档。
单条信号的不合规按信号级拒收：只拒这一条、写明原因，其余合格信号照常通过，被拒的条目在 rejected 里如实报告并交给实测反馈修正
去替换；全部信号都被拒才报错。「没有任何信号的类别」：无害的格式瑕疵，剔除后在 orphan_groups 里如实报告。
"""
from __future__ import annotations

import json
import re

from delta_rca.adapter import (OWNER_APPLICATION, OWNER_EDGE, OWNER_JOB, OWNER_POD, PROFILE_RULES,   # noqa: F401  (重导出)
                              validate_owner_mode)

TIERS = ("primary", "context")
TOP_KEYS = ("groups", "signals")
SIGNAL_KEYS = ("signal", "expr", "owner_mode", "tier", "unit", "profile", "group", "desc")
MAX_NAME_CHARS = 48
MAX_UNIT_CHARS = 16
MAX_DESC_CHARS = 160
_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
_METRIC_TOKEN_RE = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")


class CatalogContractError(ValueError):
    """模型输出不合约。"""


def check_owner_mode(mode: str, allowed_owner_modes, members) -> str:
    """归属方式必须是已知写法，且在本族允许的几种之内；fixed:<对象> 的对象必须是清单成员。原样返回。"""
    allowed = list(allowed_owner_modes)
    try:
        validate_owner_mode(mode)
    except ValueError:
        raise CatalogContractError(
            f"owner_mode {mode!r} 不是已知的归属方式（可选 application / job / pod / edge:<调用方标签>-><被调方标签> / fixed:<成员>）"
        ) from None
    if mode.startswith("fixed:"):
        if mode not in allowed or mode.split(":", 1)[1] not in set(members):
            raise CatalogContractError(f"owner_mode {mode!r} 不合法：本族允许 {allowed}，fixed 的对象必须是清单成员")
    elif mode not in allowed:
        raise CatalogContractError(f"owner_mode {mode!r} 不在本族允许的范围内：{allowed}")
    return mode


def _ascii_line(value, what: str, limit: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CatalogContractError(f"{what} 不能为空")
    text = " ".join(value.split())
    if not text.isascii():
        raise CatalogContractError(f"{what} 必须是纯 ASCII（英文载体）：{value!r}")
    if len(text) > limit:
        raise CatalogContractError(f"{what} 超过 {limit} 个字符：{text[:60]!r}")
    return text


def parse_catalog(text: str, *, known_metrics, allowed_owner_modes, members, extra_groups: dict[str, str] | None = None) -> dict:
    """模型原文 → {"groups": {类别: 问题}, "signals": [{SIGNAL_KEYS}]}（字段顺序固定）。不合约即报错。
    extra_groups（验证反馈修正时传入首轮已通过合约的类别）：修正稿里没重新写的类别沿用它们，此时修正稿的 groups 可以为空。"""
    s = text.strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        raise CatalogContractError("输出里找不到 JSON 对象")
    try:
        doc = json.loads(s[i:j + 1])
    except json.JSONDecodeError as ex:
        raise CatalogContractError(f"JSON 解析失败：{ex}") from None
    if not isinstance(doc, dict):
        raise CatalogContractError("输出必须是一个 JSON 对象")
    unknown = sorted(set(doc) - set(TOP_KEYS))
    if unknown:
        raise CatalogContractError(f"输出有未知字段：{unknown}（只允许 groups 与 signals）")
    missing = [k for k in TOP_KEYS if k not in doc]
    if missing:
        raise CatalogContractError(f"输出缺字段：{missing}")

    raw_groups = doc["groups"]
    if not isinstance(raw_groups, dict) or (not raw_groups and not extra_groups):
        raise CatalogContractError("groups 必须是非空对象：{类别名: 该类回答的问题}")
    groups: dict[str, str] = {}
    for g, q in raw_groups.items():
        name = _ascii_line(g, "类别名", MAX_NAME_CHARS)
        if not _NAME_RE.fullmatch(name):
            raise CatalogContractError(f"类别名必须是 snake_case ASCII：{g!r}")
        groups[name] = _ascii_line(q, f"类别 {name} 的问题", MAX_DESC_CHARS)
    for g, q in (extra_groups or {}).items():                 # 首轮已通过合约的类别：修正稿没重写的沿用
        groups.setdefault(g, q)

    raw_signals = doc["signals"]
    if not isinstance(raw_signals, list) or not raw_signals:
        raise CatalogContractError("signals 必须是非空列表")
    known = set(known_metrics)
    signals, rejected, seen = [], [], set()
    for k, sig in enumerate(raw_signals):
        try:
            signals.append(_parse_signal(sig, k, groups=groups, known=known, allowed_owner_modes=allowed_owner_modes,
                                         members=members, seen=seen))
        except CatalogContractError as ex:                      # 这一条不合约：只拒这一条，原因如实带走
            rejected.append(_rejected(sig, str(ex)))
    if rejected and not signals:
        raise CatalogContractError(f"没有一条信号通过合约（共 {len(raw_signals)} 条）：" + " | ".join(r["reason"] for r in rejected))
    # 没有任何信号的类别：不进目录并如实报告（与拼目录时「信号被实测验证丢光的类别不进目录」同一处理），不判整族失败
    orphans = sorted(set(groups) - {s["group"] for s in signals})
    return {"groups": {g: q for g, q in groups.items() if g not in orphans}, "signals": signals,
            "orphan_groups": orphans, "rejected": rejected}


def _rejected(sig, reason: str) -> dict:
    """被合约拒收的一条信号：名称 / 表达式 / 物理类型 / 归属方式（取不到时为 None）+ 原因——与实测验证丢弃的条目同一形状，
    可以直接进反馈修正的「被丢弃信号」清单。"""
    src = sig if isinstance(sig, dict) else {}
    name = src.get("signal")
    return {"signal": name if isinstance(name, str) else None, "expr": src.get("expr"), "profile": src.get("profile"),
            "owner_mode": src.get("owner_mode"), "reason": reason}


def _parse_signal(sig, k: int, *, groups, known, allowed_owner_modes, members, seen) -> dict:
    """核对并规范化一条信号；这一条不合约就报错（调用方按信号级拒收）。"""
    if not isinstance(sig, dict):
        raise CatalogContractError(f"signals[{k}] 必须是对象")
    extra = sorted(set(sig) - set(SIGNAL_KEYS))
    if extra:
        raise CatalogContractError(f"signals[{k}] 有未知字段：{extra}（目录里不放判读门槛，只允许 {list(SIGNAL_KEYS)}）")
    lack = [key for key in SIGNAL_KEYS if key not in sig]
    if lack:
        raise CatalogContractError(f"signals[{k}] 缺字段：{lack}")
    name = sig["signal"]
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name) or len(name) > MAX_NAME_CHARS:
        raise CatalogContractError(f"signal 必须是 snake_case ASCII 且不超过 {MAX_NAME_CHARS} 个字符：{name!r}")
    if name in seen:
        raise CatalogContractError(f"signal 重复：{name}")
    seen.add(name)
    expr = sig["expr"]
    if not isinstance(expr, str) or not expr.strip() or "\n" in expr or not expr.isascii():
        raise CatalogContractError(f"信号 {name!r} 的 expr 必须是单行 ASCII 的 PromQL")
    tokens = set(_METRIC_TOKEN_RE.findall(expr))
    if not (tokens & known):
        raise CatalogContractError(f"信号 {name!r} 的表达式没有引用本族采集到的任何指标名（引用了 {sorted(tokens)}）")
    mode = check_owner_mode(sig["owner_mode"], allowed_owner_modes, members)
    if sig["tier"] not in TIERS:
        raise CatalogContractError(f"信号 {name!r} 的 tier 必须是 {TIERS}：{sig['tier']!r}")
    if sig["profile"] not in PROFILE_RULES:
        raise CatalogContractError(f"信号 {name!r} 的 profile 必须是 {tuple(PROFILE_RULES)}：{sig['profile']!r}")
    if sig["group"] not in groups:
        raise CatalogContractError(f"信号 {name!r} 的类别 {sig['group']!r} 不在 groups 里（可选 {sorted(groups)}）")
    return {
        "signal": name, "expr": " ".join(expr.split()), "owner_mode": mode, "tier": sig["tier"],
        "unit": _ascii_line(sig["unit"], f"信号 {name} 的 unit", MAX_UNIT_CHARS), "profile": sig["profile"],
        "group": sig["group"], "desc": _ascii_line(sig["desc"], f"信号 {name} 的 desc", MAX_DESC_CHARS),
    }
