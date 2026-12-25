"""候选池合并器（delta_rca 第一层）：A/B 榜 → 候选池 + 先验序 + 逐候选元数据。

合并规则（取值的依据与灵敏度曲线记在 README 的「第一层选型记录」里，代码只留规则本身）：
- 成员 = A 榜前 A_CAP 个全收 + B 榜里 A 没有的候选按 B 序补到 K_NOM（硬上限 K_CAP）。
- 先验序 = 交错 A1、B1、A2、B2…（限成员内）。
- 拓扑路默认不注入，只给标签；c_inject=True 显式开（至多注入 C_CAP 个静默候选）。
每个候选保留来源通路、各路名次、B 分、结构特征、方向标签——第三层先验校准
的输入（不丢「谁从哪条路来」）。确定性、GT 盲。
"""
from __future__ import annotations

K_NOM, K_CAP, A_CAP, C_CAP = 8, 10, 5, 3   # 容量护栏；取值有覆盖率曲线支撑、不在尖点上（见模块头所指 README 一节）
PATHS = ("A", "B", "C")


def fuse_pool(a: list[str], b: list[str], ctx: dict, b_scores: dict | None = None, *,
              k: int = K_NOM, c_inject: bool = False) -> dict:
    """返回 {k, pool: [候选记录], prior_order: [服务], gates: {agree_top1, n_paths_top1}}。"""
    k = min(k, K_CAP)
    prof, tags = ctx["profile"], ctx["topo"]["tags"]
    silent_tag = {n: t for n, t in ctx["topo"]["silent"]}
    c = [n for n, _ in ctx["topo"]["silent"][:C_CAP]] if c_inject else []

    members_pool = list(a[:A_CAP])
    for x in [y for y in b if y not in members_pool] + [y for y in c if y not in members_pool]:
        if len(members_pool) >= k:
            break
        if x not in members_pool:
            members_pool.append(x)

    seq: list[str] = []                               # 交错先验序
    for i in range(max(len(a), len(b), 1)):
        if i < len(a):
            seq.append(a[i])
        if i < len(b):
            seq.append(b[i])
    pool_set = set(members_pool)
    prior = []
    for x in seq + members_pool:
        if x in pool_set and x not in prior:
            prior.append(x)

    rank_a = {x: i + 1 for i, x in enumerate(a)}
    rank_b = {x: i + 1 for i, x in enumerate(b)}
    rank_c = {n: i + 1 for i, (n, _) in enumerate(ctx["topo"]["silent"][:C_CAP])}
    recs = []
    for x in members_pool:
        rank = {"A": rank_a.get(x), "B": rank_b.get(x),
                "C": rank_c.get(x) if c_inject else None}
        p = prof.get(x)
        recs.append({
            "service": x,
            "paths": [q for q in PATHS if rank[q] is not None],
            "rank": rank,
            "b_score": (b_scores or {}).get(x),
            "bearing": p is not None,
            "first_onset": p["first"] if p else None,
            "alert_count": p["count"] if p else 0,
            "topo_tag": tags.get(x) or silent_tag.get(x),
        })
    top1 = prior[0] if prior else None
    gates = {"agree_top1": bool(a and b and a[0] == b[0]),
             "n_paths_top1": next((len(r["paths"]) for r in recs if r["service"] == top1), 0)}
    return {"k": k, "pool": recs, "prior_order": prior, "gates": gates}
