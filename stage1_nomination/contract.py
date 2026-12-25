"""第一层输出契约（Stage-1 → Stage-2/3）：pool.json 的字段与校验。fail-fast 优先于
静默退化——形状不对直接抛错，不悄悄兜底。运行时 GT 盲（契约里没有任何 GT 字段）。
"""
from __future__ import annotations

from .fuse import K_CAP, PATHS

SCHEMA = "delta_rca.stage1.pool@v1"
REQUIRED_CASE = ("schema", "session_id", "model", "k", "pool", "prior_order", "gates", "status")
REQUIRED_REC = ("service", "paths", "rank", "b_score", "bearing", "first_onset",
                "alert_count", "topo_tag")


def validate_pool(doc: dict, members) -> None:
    """逐项校验 pool 文档；任何不合契约处抛 ValueError（带定位信息）。"""
    missing = [key for key in REQUIRED_CASE if key not in doc]
    if missing:
        raise ValueError(f"pool 缺字段：{missing}")
    if doc["schema"] != SCHEMA:
        raise ValueError(f"schema 版本不符：{doc['schema']!r}（期望 {SCHEMA!r}）")
    pool = doc["pool"]
    svcs = [r["service"] for r in pool]
    if len(svcs) != len(set(svcs)):
        raise ValueError(f"候选重复：{svcs}")
    if len(svcs) > K_CAP:
        raise ValueError(f"候选池超上限：{len(svcs)} > {K_CAP}")
    member_set = set(members)
    for r in pool:
        miss = [key for key in REQUIRED_REC if key not in r]
        if miss:
            raise ValueError(f"{r.get('service')!r} 缺字段：{miss}")
        if r["service"] not in member_set:
            raise ValueError(f"名册外候选：{r['service']!r}")
        if not r["paths"] or not set(r["paths"]) <= set(PATHS):
            raise ValueError(f"{r['service']} 的 paths 非法：{r['paths']!r}")
        for p in r["paths"]:
            if r["rank"].get(p) is None:
                raise ValueError(f"{r['service']} 声称来自 {p} 但无该路名次")
        if not r["bearing"] and r["alert_count"] != 0:
            raise ValueError(f"{r['service']} 非带警却 alert_count={r['alert_count']}")
    if sorted(doc["prior_order"]) != sorted(svcs):
        raise ValueError("prior_order 必须是候选池的一个排列")
    g = doc["gates"]
    if not isinstance(g.get("agree_top1"), bool) or not isinstance(g.get("n_paths_top1"), int):
        raise ValueError(f"gates 字段类型不符：{g!r}")
