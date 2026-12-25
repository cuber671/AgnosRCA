"""第三层 LLM 全池对比重排调用器（delta_rca；GT 盲、fail-visible、逆向多候选 JSON 解析）。

LLM 客户端注入（llm_fn(prompt) -> (text, usage)），本模块不绑端点。
解析采用「逆向多候选 raw_decode + 严格池内契约校验」：
- 从文本末尾向前扫描所有 `{...}` JSON 对象，优先取最后一个合法且满足池内契约的裁决对象；
  即便模型在前文分析中夹带花括号日志片段或说明，也能稳定提取末尾裁决 JSON；
- 容忍 ```json 围栏与服务名轻度变体（service- 前缀 / 下划线 / 大小写）；
- 若全篇无任何满足池内契约的 JSON（含池外虚构名），直接 fail-visible（S3_PARSE_FAILED）；
- 模型出榜前写下的文字（listwise_reason 的一句话、listwise_causal 的因果梳理）原样收进 reason 字段入档，
  供逐案复盘；只收纳不解读，不参与排序，字符串里夹了未转义引号等格式错误仍按解析失败如实报错。
- listwise_check 变体：ranking 之前必须先有覆盖全池的小格表（checks），与 ranking 在同一个 JSON 对象里；
  小格表只读不解读、不参与排序（终榜一律取模型的 ranking），规则单源在 contract.normalize_checks。

提示词（2026-12-11 起）= 事实表 + 证据判决段（append_verdict_block，表后、原则前）+ 判读原则 + 回复格式；
补查 / 菜单两种模式的表仍是纯事实表，不加判决段。
"""
from __future__ import annotations

import json
from typing import Any

from delta_rca.stage1_nomination.semantic import normalize_name
from delta_rca.stage2_distill.table import TABLE_VIEW
from delta_rca.stage3_rerank.contract import CHECK_VARIANT, normalize_checks

from .prompt import (
    DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, MODEL_MENU_FAMILIES,
    append_model_families_table, append_verdict_block, build_rerank_prompt, build_rerank_table,
    model_menu_prompt,
)

S3_OK = "OK"
S3_PARSE_FAILED = "S3_PARSE_FAILED"
S3_CALL_FAILED = "S3_CALL_FAILED"

# listwise_causal 变体里模型出榜前写下的因果梳理（键顺序：contenders → ruled_out → source → ranking）
CAUSAL_KEYS = ("contenders", "ruled_out", "source")
REASON_CHARS = 4000             # 入档文字上限（工程预算，字符）


def _short(v: Any, n: int) -> Any:
    """因果梳理逐字段截断（字符串 / 列表 / 字典各设上限），保证入档的仍是合法 JSON。"""
    if isinstance(v, str):
        return v[:n]
    if isinstance(v, list):
        return [_short(x, n) for x in v[:8]]
    if isinstance(v, dict):
        return {str(key)[:60]: _short(val, n) for key, val in list(v.items())[:8]}
    return v


def _written_analysis(obj: dict[str, Any]) -> str | None:
    """listwise_causal：模型在 ranking 之前写下的因果梳理，原样收成一段 JSON 文本入档（逐案复盘用）；
    只收纳不解读。模型没写（或写在了另一个对象里）返回 None。"""
    keys = [key for key in CAUSAL_KEYS if key in obj]
    if not keys:
        return None
    return json.dumps({key: _short(obj[key], 400) for key in keys}, ensure_ascii=True)


def extract_json_objects_reverse(text: str) -> list[dict[str, Any]]:
    """从右往左扫描文本中的合法 JSON dict 对象（末尾裁决优先，免疫前文花括号干扰）。"""
    dec = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int]] = set()
    # 按 `{` 出现位置倒序尝试 raw_decode；跳过已被外层已解析对象包裹的重复片段仅作为备选保留
    brace_positions = [i for i, ch in enumerate(text) if ch == "{"]
    for pos in reversed(brace_positions):
        try:
            obj, end_rel = dec.raw_decode(text[pos:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        span = (pos, pos + end_rel)
        if span not in seen_spans:
            seen_spans.add(span)
            objs.append(obj)
    return objs


def _validated_obj(
    obj: dict[str, Any], pool_services: list[str], k: int, *, require_checks: bool = False,
) -> tuple[list[str], str | None, list[dict] | None]:
    raw = obj.get("ranking")
    if not isinstance(raw, list) or not raw:
        raise ValueError("缺 ranking 列表")
    out: list[str] = []
    for item in raw:
        n = normalize_name(item, pool_services)
        if n is None:
            raise ValueError(f"候选池外服务：{item!r}（合法池：{pool_services}）")
        if n not in out:
            out.append(n)
    if not out:
        raise ValueError("解析后 ranking 为空")
    # listwise_check：格表必须与 ranking 同在一个对象里、覆盖全池、字段合法（漏行或写坏 → 这个对象不合格）
    checks = normalize_checks(obj.get("checks"), pool_services) if require_checks else None
    reason = obj.get("reason")
    if reason is None:
        reason = _written_analysis(obj)          # listwise_causal：出榜前写下的因果梳理
    return out[:k], (str(reason)[:REASON_CHARS] if reason is not None else None), checks


def _validate_ranking_obj(obj: dict[str, Any], pool_services: list[str], k: int) -> tuple[list[str], str | None]:
    """只验榜（不带格表）：补查第 1 步的直判出口沿用这一份。"""
    ranking, reason, _ = _validated_obj(obj, pool_services, k)
    return ranking, reason


def parse_ranking(text: str, pool_services: list[str], k: int = 5) -> tuple[list[str], str | None]:
    """逆向多候选解析 {"ranking": [...], "reason"?}（或 listwise_causal 的 contenders / ruled_out / source + ranking）；
    优先取最后一个满足池内契约的 JSON。"""
    objs = extract_json_objects_reverse(text)
    if not objs:
        raise ValueError(f"回复里没有合法 JSON 对象：{text[:120]!r}")
    last_err: Exception | None = None
    for obj in objs:
        try:
            ranking, reason, _ = _validated_obj(obj, pool_services, k)
            return ranking, reason
        except ValueError as ex:
            last_err = ex
    raise ValueError(f"无满足池内契约的 ranking JSON（{last_err}）：{text[:120]!r}")


def parse_checklist_ranking(text: str, pool_services: list[str], k: int = 5) -> tuple[list[str], list[dict]]:
    """listwise_check 专用解析：同一个 JSON 对象里先 checks（覆盖全池）后 ranking；从末尾向前取第一个两者都合格的对象。
    榜与格表拆成两个对象、格表漏行、字段写坏都不合格——全篇没有合格对象即解析失败（代码不补格、不补位）。"""
    objs = extract_json_objects_reverse(text)
    if not objs:
        raise ValueError(f"回复里没有合法 JSON 对象：{text[:120]!r}")
    last_err: Exception | None = None
    for obj in objs:
        try:
            ranking, _, checks = _validated_obj(obj, pool_services, k, require_checks=True)
            return ranking, checks or []
        except ValueError as ex:
            last_err = ex
    raise ValueError(f"无满足池内契约且格表覆盖全池的 JSON（{last_err}）：{text[:120]!r}")


def parse_wanted(text: str) -> list[str]:
    """model_select 第一段的点名解析：只认 {"wanted": [四栏名子集]}；非法 JSON / 越界名 / 重复名 /
    非列表即抛错（该案按解析失败如实入账，代码不补选、不重试）；合法时按固定装栏顺序归一。"""
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError(f"点名不是合法 JSON：{text[:120]!r}") from None
    wanted = d.get("wanted") if isinstance(d, dict) else None
    if (not isinstance(wanted, list) or any(w not in MODEL_MENU_FAMILIES for w in wanted)
            or len(set(wanted)) != len(wanted)):
        raise ValueError('点名格式非法：需 {"wanted": [四栏名子集]}')
    return [w for w in MODEL_MENU_FAMILIES if w in set(wanted)]


def _usage(u: dict | None) -> dict:
    u = u or {}
    return {"in": int(u.get("input_tokens") or 0), "out": int(u.get("output_tokens") or 0)}


def rerank_llm(
    stage2_doc: dict,
    llm_fn,
    *,
    k: int = 5,
    variant: str = DEFAULT_PROMPT_VARIANT,
    table_order: str = DEFAULT_TABLE_ORDER,
    call_cells: dict[str, str] | None = None,
    rule_cells: dict[str, str] | None = None,
    branch_cells: dict | None = None,
) -> dict:
    """单案 LLM 全池对比重排（表 = 事实表 + 证据判决段，终榜由模型给出）。
    call_cells / rule_cells / branch_cells（扩展栏）：每行末尾追加对应扩展列。两条路径：
    - branch_cells["enrichment"] == "model_select"（现役主方法，两段式）：先给 9 列裸核表 + 菜单让模型点名
      （{"wanted"}，严格 JSON；解析失败 = 该案解析失败，代码不补选、不重试），装上点名的栏后按正式判读
      （判决段方向尾巴 + 四条原则照常）；两段用量合并、llm_calls=2、点名入档；
    - 其余：分支栏由调用方预先给入（代码定向的历史策略，或消融 / 复现自备的栏），单次调用。
    判决段由 append_verdict_block 接在表后、判读原则之前（prompt.py 单源）。"""
    model_select = branch_cells is not None and branch_cells.get("enrichment") == "model_select"
    menu_usage: dict = {}
    wanted_out: list[str] | None = None
    if model_select:
        from .routing import ENRICH_MODEL_SELECT                              # 延迟导入：防循环
        assert branch_cells.get("enrichment") == ENRICH_MODEL_SELECT
        tbl9 = build_rerank_table(stage2_doc, order=table_order)
        menu_p = model_menu_prompt(tbl9["text"])
        try:
            raw1, usage1 = llm_fn(menu_p)
        except Exception as ex:
            return {"variant": variant, "table_order": table_order, "table_view": TABLE_VIEW,
                    "prompt_chars": len(menu_p), "table_chars": tbl9["chars"],
                    "status": S3_CALL_FAILED, "ranking": [], "usage": {}, "error": repr(ex)[:200]}
        try:
            wanted_out = parse_wanted(raw1)
        except (ValueError, json.JSONDecodeError) as ex:
            return {"variant": variant, "table_order": table_order, "table_view": TABLE_VIEW,
                    "prompt_chars": len(menu_p), "table_chars": tbl9["chars"],
                    "status": S3_PARSE_FAILED, "ranking": [], "usage": _usage(usage1),
                    "error": repr(ex)[:200], "raw_head": str(raw1)[:300]}
        menu_usage = _usage(usage1)
        tbl = append_verdict_block(
            append_model_families_table(tbl9, stage2_doc, wanted=wanted_out,
                                        rule_cells=branch_cells.get("rule_cells"),
                                        sweep_cells=branch_cells.get("sweep_cells"),
                                        log_cells=branch_cells.get("log_cells"),
                                        call_cells=branch_cells.get("call_cells")),
            stage2_doc, order=table_order,
        )
    else:
        tbl = append_verdict_block(
            build_rerank_table(stage2_doc, order=table_order, call_cells=call_cells,
                               rule_cells=rule_cells, branch_cells=branch_cells),
            stage2_doc, order=table_order,
        )
    prompt = build_rerank_prompt(tbl["text"], k=k, variant=variant)
    pool_services = list(stage2_doc["pool_services"])
    check = variant == CHECK_VARIANT
    base = {
        "variant": variant, "table_order": table_order, "table_view": TABLE_VIEW,
        "prompt_chars": len(prompt), "table_chars": tbl["chars"],
    }
    if model_select:
        base["llm_calls"] = 2
        base["wanted"] = ",".join(wanted_out)
    try:
        raw, usage = llm_fn(prompt)
    except Exception as ex:
        fail_usage = dict(menu_usage)
        return {**base, "status": S3_CALL_FAILED, "ranking": [], "usage": fail_usage,
                "error": repr(ex)[:200]}
    try:
        if check:
            ranking, checks = parse_checklist_ranking(raw, pool_services, k=k)
            reason = None
        else:
            ranking, reason = parse_ranking(raw, pool_services, k=k)
            checks = None
    except (ValueError, json.JSONDecodeError) as ex:
        merged_usage = {"in": menu_usage["in"] + _usage(usage)["in"],
                        "out": menu_usage["out"] + _usage(usage)["out"]} if model_select else _usage(usage)
        return {**base, "status": S3_PARSE_FAILED, "ranking": [], "usage": merged_usage,
                "error": repr(ex)[:200], "raw_head": str(raw)[:300]}
    out = {**base, "status": S3_OK, "ranking": ranking, "usage": _usage(usage)}
    if model_select:
        out["usage"] = {"in": menu_usage["in"] + out["usage"]["in"],
                        "out": menu_usage["out"] + out["usage"]["out"]}
    if check:
        out["checks"] = checks
    if reason is not None:
        out["reason"] = reason
    return out
