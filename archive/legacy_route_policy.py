"""已移出的代码定向分流策略 structured_multimodal（留档；现行管线不导入本模块）。

它是什么：delta_rca 第三层在 2026-12-12 之前的主方法。按表里有没有系统声明的状态事件分流——
state_event 路追加告警规则名栏，no_state_event 路追加盲扫 / 日志 / 调用边错误三栏（即下表）。

为什么移出：同日被「模型自选补栏」取代（run_stage3 --route-policy model_select，两段式：模型先看裸核表在
四个家族里点名，再装栏判读）。两者实测同分（MiniMax-M3 × 142 案，k_max=10 + 判决段方向尾巴口径：
代码定向两跑 AC@1 119 / 117，模型自选两跑 120 / 116，均值都是 118.0），取舍与消融见
delta_rca/ablations/CATALOG.md「分流 / 补栏」。按该口径测得的消融行（去补栏、不分流等）数字仍然有效，
但那些归档运行不能再被现行代码冻结 / 重放。

怎么复现旧口径：把下面的条目加回 delta_rca/stage3_rerank/routing.py 的 ROUTE_POLICIES，再跑
run_stage3.py --route-policy structured_multimodal。enrichment_for 是当时「某一路补哪类栏」的映射，
留在这里供核对（eval/branch2_multimodal_dryrun.py 的离线体检走的是同一组映射）。
"""
from __future__ import annotations

ROUTE_STATE_EVENT = "state_event"
ROUTE_NO_STATE_EVENT = "no_state_event"

ENRICH_ALERT_RULES = "alert_rules"
ENRICH_MULTIMODAL = "multimodal"

# 当日在 ROUTE_POLICIES 里的原条目（键为结构路由，值为该路追加的栏类型）
STRUCTURED_MULTIMODAL = {
    ROUTE_STATE_EVENT: ENRICH_ALERT_RULES,
    ROUTE_NO_STATE_EVENT: ENRICH_MULTIMODAL,
}


def enrichment_for(route: str) -> str:
    """旧策略下某一路补哪类栏；未知路由报错。"""
    if route not in STRUCTURED_MULTIMODAL:
        raise ValueError(f"未知结构路由：{route!r}（可选 {tuple(STRUCTURED_MULTIMODAL)}）")
    return STRUCTURED_MULTIMODAL[route]
