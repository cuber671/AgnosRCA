"""A 路调用器（delta_rca 第一层）：压缩时间表 → 1 次无思考调用 → A 榜（≤5）。GT 盲。

只问「谁可疑」，不问机制、不要理由——机制留给第三层的对比裁决。输出严格 JSON；名册外名字按零样本同款
变体规则映射（service- 前缀 / 下划线-连字符 / 大小写），映射不了即 fail-visible
（A_PARSE_FAILED，A 榜置空，候选池退化为 B 路 + 结构，不静默兜底）。
LLM 客户端注入（llm_fn(prompt) -> (text, usage)），本模块不绑端点。
载体 EN：框架文本零非拉丁字符（单测锁）；数据行本就是 ASCII 标识符。
"""
from __future__ import annotations

import json

A_OK, A_PARSE_FAILED, A_CALL_FAILED, A_OFF = "OK", "A_PARSE_FAILED", "A_CALL_FAILED", "A_OFF"
A_CAP = 5

# 提示词只有中性问法这一份。历史上试过、没有采用的引导版原文存档在 delta_rca/archive/stage1_prompts/，
# 当初怎么取舍的记在 README 的「第一层选型记录」里；代码里只留现行的规则。
PROMPT_VARIANTS = ("neutral",)
DEFAULT_PROMPT_VARIANT = "neutral"
_PROMPTS = {
    "neutral": (
        "You are given the alert timeline of a microservice incident.\n\n",
        "\n\nBased on the alert timeline above, what is the most likely root cause? "
        "List up to five candidate services, most likely first. Reply with strict JSON "
        'only, no explanations: {"candidates": ["<service>", "<service>", ...]}',
    ),
}


def build_prompt(compressed_text: str, variant: str = DEFAULT_PROMPT_VARIANT) -> str:
    if variant not in _PROMPTS:
        raise ValueError(f"未知提示词变体：{variant!r}（可选 {PROMPT_VARIANTS}）")
    head, tail = _PROMPTS[variant]
    return head + compressed_text + tail


def normalize_name(name: str, members) -> str | None:
    """'service-Order_Service ' → 'order-service'（清单内规范名）；不在清单返回 None。"""
    n = str(name).strip().strip("\"'`").lower().removeprefix("service-").replace("_", "-")
    for m in members:
        if m.lower() == n:
            return m
    return None


def parse_candidates(text: str, members) -> list[str]:
    """严格解析 {candidates: [...]}（容忍 ```json 围栏与前后散文）；名册外即抛错。"""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"回复里没有 JSON 对象：{text[:120]!r}")
    obj = json.loads(text[start:end + 1])
    cands = obj.get("candidates") if isinstance(obj, dict) else None
    if not isinstance(cands, list) or not cands:
        raise ValueError(f"缺 candidates 列表：{text[:120]!r}")
    out: list[str] = []
    for c in cands:
        n = normalize_name(c, members)
        if n is None:
            raise ValueError(f"名册外候选：{c!r}")
        if n not in out:
            out.append(n)
    return out[:A_CAP]


def _usage(u: dict | None) -> dict:
    u = u or {}
    return {"in": int(u.get("input_tokens") or 0), "out": int(u.get("output_tokens") or 0)}


def nominate_semantic(compressed_text: str, members, llm_fn,
                      variant: str = DEFAULT_PROMPT_VARIANT) -> dict:
    """一次调用 → {status, ranking, usage, prompt_chars, variant, error?, raw_head?}。"""
    prompt = build_prompt(compressed_text, variant)
    base = {"prompt_chars": len(prompt), "variant": variant}
    try:
        raw, usage = llm_fn(prompt)
    except Exception as ex:                           # 端点/网络失败：fail-visible 不崩
        return {**base, "status": A_CALL_FAILED, "ranking": [], "usage": {},
                "error": repr(ex)[:200]}
    try:
        ranking = parse_candidates(raw, members)
    except (ValueError, json.JSONDecodeError) as ex:  # 解析失败：fail-visible 不崩
        return {**base, "status": A_PARSE_FAILED, "ranking": [], "usage": _usage(usage),
                "error": repr(ex)[:200], "raw_head": str(raw)[:300]}
    return {**base, "status": A_OK, "ranking": ranking, "usage": _usage(usage)}
