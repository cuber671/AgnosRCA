"""第二层输出契约校验（delta_rca.stage2.distilled@v1；fail-fast，不静默修复）。"""
from __future__ import annotations

from .delta import ALL_STATUSES
from .distill import K_MAX

SCHEMA = "delta_rca.stage2.distilled@v1"
REQUIRED_TOP = (
    "schema", "session_id", "window", "baseline_window", "k", "pool_services",
    "added_services", "candidates", "active_edges", "edge_magnitudes", "flat_total",
    "table", "config",
)
REQUIRED_CAND = (
    "service", "role", "stage1", "stage2_added", "n_observed",
    "own_deltas", "magnitudes", "edges_in_new", "edges_out_new",
)


def validate_distilled(doc: dict, members, candidate_flags: dict[str, bool] | None = None) -> None:
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"schema 不符：{doc.get('schema')!r} != {SCHEMA!r}")
    miss = [k for k in REQUIRED_TOP if k not in doc]
    if miss:
        raise ValueError(f"缺顶层字段：{miss}")

    mset = set(members)
    cands = doc["candidates"]
    k_cap = int((doc.get("config") or {}).get("k_max") or K_MAX)
    if not isinstance(cands, list) or len(cands) > max(K_MAX, k_cap):
        raise ValueError(f"候选池非法或超上限 {k_cap}：{len(cands) if isinstance(cands, list) else type(cands)}")
    if doc["k"] != len(cands):
        raise ValueError(f"k={doc['k']} 与 len(candidates)={len(cands)} 不一致")

    seen = []
    for c in cands:
        cmiss = [k for k in REQUIRED_CAND if k not in c]
        if cmiss:
            raise ValueError(f"候选缺字段：{cmiss}")
        s = c["service"]
        if s not in mset:
            raise ValueError(f"候选不在清单：{s!r}")
        if s in seen:
            raise ValueError(f"候选重复：{s!r}")
        seen.append(s)
        if c["stage2_added"] and candidate_flags is not None and not candidate_flags.get(s, True):
            raise ValueError(f"非候选成员（candidate=false）被第二层误补入池：{s!r}")
        for item in c["own_deltas"]:
            if item.get("status") not in ALL_STATUSES:
                raise ValueError(f"非法 status：{item.get('status')!r}")
        od = c.get("on_demand_facts")
        if od is not None:
            # 按需补查事实（适配器 on_demand）：与表内清单同一把尺子，但绝不进表——两边不许出现同一个信号
            if not isinstance(od, list):
                raise ValueError(f"on_demand_facts 非法：{od!r}")
            od_names = {item.get("signal") for item in od}
            for item in od:
                if item.get("status") not in ALL_STATUSES:
                    raise ValueError(f"非法 status（on_demand_facts）：{item.get('status')!r}")
            both = {str(x) for x in od_names & {x.get("signal") for x in c["own_deltas"]}}
            if both:
                raise ValueError(f"按需补查信号不该同时出现在表内清单里：{sorted(both)}")

    if doc["pool_services"] != seen:
        raise ValueError("pool_services 与 candidates 顺序/集合不一致")

    tbl = doc["table"]
    if not isinstance(tbl, dict) or not isinstance(tbl.get("text"), str) or not tbl["text"]:
        raise ValueError("table.text 缺失或为空")
    if not all(ord(ch) < 128 for ch in tbl["text"]):
        raise ValueError("table.text 含非 ASCII 字符（违反 EN 载体契约）")
