"""第三层输出契约校验（fail-fast）。

第三层拆成两步，产物契约互相不可冒充：
  - 初排 shortlist@v2（mode=coarse）：全表 → 表内全部候选的初步顺位（只排序、不淘汰）+ 每个候选一句事实；k 只是交卷时的
    截断长度，名单长度 = 表内候选数；status=OK 时名单必须是表内全部候选的完整排列，appended 是模型漏排、由代码按表内行序
    补在末尾的那几个（批 delta-coarse-nocut 之前的 v1 = 砍到 k 行的旧版粗选，精排类模式读存档时一律拒绝）；
  - 精排 fine@v1（mode=fine）：只在粗选名单内定最终名次——status=OK 时终榜必须是名单的完整排列
    （无缺漏 / 无重复 / 无编造），榜的长度 = 名单人数（交卷取前 k）；粗选失败的案子没有名单可排，如实记 S3_NO_SHORTLIST；
  - 终榜 ranking@v1（mode=llm / probed_llm / menu_llm）：全池一次给出最终排序（不经粗选）；
    menu_llm 先让模型看补查菜单点名要看内部状态的候选，再出终榜（至多 2 次调用）；
  - 两步主线 fine_menu@v1（mode=fine_menu）：粗选（带点名补查）→ 精排（带补查块）一气呵成（至多 2 次调用）；
    名单契约同 coarse，点名只能点名单内服务，终榜契约同 fine。
  - 因果假设精排 hypo_fine@v1（mode=hypo_fine）：与 fine 同样的输入（粗选名单内定最终名次），只是榜前先写
    逐候选的因果角色假设（source / dragged / minor / contested）与三维横向对比；status=OK 时假设必须覆盖名单上的
    每个候选、角色取自词表 HYPO_ROLES，终榜契约同 fine；失败态榜与假设都为空（代码不补假设、不补位）。
  - 先出榜后补缺口 gap_fine@v1（mode=gap_fine）：与 fine 同样的输入；status=OK 时 initial_ranking（只凭表的榜）与
    ranking（终榜）都必须是名单的完整排列；gaps 每条是名单内两个候选；requests 每条挂在一条缺口上、只点该缺口的
    那两个候选、工具取自 REQUEST_TOOLS；facts 与 requests 一一对应（每条补查一条结果，取不到如实记 unavailable）；
    第 2 步成功时 checks 必须覆盖每条缺口，第 2 步失败时终榜沿用 initial_ranking 且不带 checks；
    第 1 步失败时两份榜、缺口、补查、事实、核对全空（代码不补位）。
  - 因果对位精排 causal_fine@v1（mode=causal_fine）：结构同 gap_fine（两份榜、缺口、补查、事实、核对的契约都一样），
    另带榜后因果定位：initial_causal / causal 是模型给只凭表的榜 / 终榜前 causal_expected 名写的定位（每人至多一条：
    关系取自词表 CAUSAL_RELATIONS + 一句话依据 / 缺口），各自只许写自己那份榜前 causal_expected 名以内的候选；
    写坏的定位逐条丢弃留痕（causal_dropped，标出自第几步，第 2 步的留痕只在第 2 步成功时才有）；
    定位可以少写、可以不写（覆盖与否由评价去数），榜有效就不因定位缺漏而整案作废；
    失败态两份榜与定位都为空、causal_expected = 0（代码不补位、不补定位）。
"""
from __future__ import annotations

from typing import Any

from delta_rca.stage1_nomination.semantic import normalize_name

RANKING_SCHEMA = "delta_rca.stage3.ranking@v1"
SHORTLIST_SCHEMA = "delta_rca.stage3.shortlist@v2"
FINE_SCHEMA = "delta_rca.stage3.fine@v1"
FINE_MENU_SCHEMA = "delta_rca.stage3.fine_menu@v1"
HYPO_FINE_SCHEMA = "delta_rca.stage3.hypo_fine@v1"
GAP_FINE_SCHEMA = "delta_rca.stage3.gap_fine@v1"
CAUSAL_FINE_SCHEMA = "delta_rca.stage3.causal_fine@v1"
SCHEMA = RANKING_SCHEMA                      # 终榜契约的历史别名（既有调用方沿用）
REQUIRED_TOP = ("schema", "session_id", "mode", "model", "k", "pool_services", "ranking", "status")
REQUIRED_SHORTLIST = ("schema", "session_id", "mode", "k", "pool_services", "table_services", "shortlist", "appended",
                      "repair", "status")
REQUIRED_FINE = ("schema", "session_id", "mode", "model", "k", "pool_services", "shortlist", "ranking", "status")
REQUIRED_FINE_MENU = ("schema", "session_id", "mode", "model", "k", "pool_services", "shortlist",
                      "requests", "ranking", "status")
REQUIRED_HYPO_FINE = (*REQUIRED_FINE, "hypotheses", "comparison")
REQUIRED_GAP_FINE = (*REQUIRED_FINE, "initial_ranking", "gaps", "requests", "rejected_requests", "facts", "checks",
                     "step2_status", "supplemented")
REQUIRED_CAUSAL_FINE = (*REQUIRED_GAP_FINE, "initial_causal", "causal", "causal_expected", "causal_dropped")
# 方法路径只有 LLM 给出的几种：llm / probed_llm / menu_llm 出终榜，coarse 出初步顺位，
# fine / hypo_fine / gap_fine / causal_fine 在名单内定名次，fine_menu = 粗选带点名 + 精排带补查（零 LLM 对照打分器已随批 delta-sigma-only 删除）
RANKING_MODES = frozenset({"llm", "probed_llm", "menu_llm"})
SHORTLIST_MODES = frozenset({"coarse"})
FINE_MODES = frozenset({"fine"})
FINE_MENU_MODES = frozenset({"fine_menu"})
HYPO_FINE_MODES = frozenset({"hypo_fine"})
GAP_FINE_MODES = frozenset({"gap_fine"})
CAUSAL_FINE_MODES = frozenset({"causal_fine"})
VALID_MODES = (RANKING_MODES | SHORTLIST_MODES | FINE_MODES | FINE_MENU_MODES | HYPO_FINE_MODES | GAP_FINE_MODES
               | CAUSAL_FINE_MODES)
# 因果角色假设的词表（通用因果角色，按调用方向定义，不含任何系统 / 领域词）：
#   source    自身变化是故障起点，其他候选的变化可以读成与它有关的调用的后果
#   dragged   自身变化是另一个候选的变化通过两者之间的调用带来的后果
#   minor     自身变化小，且没有变化调用边把它与其他候选连起来
#   contested 表里的事实定不下来它是 source 还是被连累
HYPO_ROLES = frozenset({"source", "dragged", "minor", "contested"})
# 先出榜后补缺口的补查工具词表（通用数据族，不含任何系统 / 领域词；inside_state 仅当第二层产物带按需事实时才声明）：
#   inside_state  候选自身内部、表里没有的事实（第二层产物里的按需事实）
#   logs          候选的日志模板（警告及以上）
#   edge          两个候选之间一条调用边的明细
REQUEST_TOOLS = frozenset({"inside_state", "logs", "edge"})
# 榜后因果定位的关系词表（通用因果关系，不含任何系统 / 领域词；按调用方向与自身变化定义）：
#   self_change  自身信号变了，它在这场故障里的角色从这里开始
#   dragged      它的失败 / 变慢落在与另一个自身也变了的候选相关的调用上，是被那个候选拖累的
#   unsettled    表里的事实定不下它和对照的那个候选谁推谁
CAUSAL_RELATIONS = frozenset({"self_change", "dragged", "unsettled"})
FACT_STATUS = frozenset({"ok", "unavailable"})        # 每条补查的结果状态：取到 / 取不到（取不到也是客观状态）
STEP2_NOT_NEEDED = "NOT_NEEDED"                        # 没有合法补查：不做第 2 步
S3_OVERREACH = "S3_OVERREACH"                # 仅因果对位精排：第 2 步换了不该换的位置（越界），整份第 2 步不采纳
STEP2_STATUS = frozenset({"OK", "S3_CALL_FAILED", "S3_PARSE_FAILED", S3_OVERREACH, STEP2_NOT_NEEDED})
VALID_STATUS = frozenset({"OK", "S3_PARSE_FAILED", "S3_CALL_FAILED"})
S3_NO_SHORTLIST = "S3_NO_SHORTLIST"          # 仅精排：粗选没给出名单，无榜可排
FINE_STATUS = VALID_STATUS | frozenset({S3_NO_SHORTLIST})
# 小格表回复格式（listwise_check；仅 mode=llm）：出榜前先给表内每个候选填三格，三格都是「这一行列没列出某类事实」的读数：
#   state_event  该候选行列出了状态事件（[reached 0] / [restarted] / [from 0]）
#   own_change   该候选行列出了至少一条自身信号的变化
#   calls        该候选的调用边两列里列出了变化的调用：none / in（只有入向）/ out（只有出向）/ both
CHECK_VARIANT = "listwise_check"
CHECK_BOOLS = ("state_event", "own_change")
CALL_VALUES = frozenset({"none", "in", "out", "both"})


def _check_common(
    doc: dict, schema: str, required: tuple[str, ...], modes: frozenset[str],
    statuses: frozenset[str] = VALID_STATUS,
) -> set[str]:
    if doc.get("schema") != schema:
        raise ValueError(f"schema 不符：{doc.get('schema')!r} != {schema!r}")
    miss = [k for k in required if k not in doc]
    if miss:
        raise ValueError(f"缺顶层字段：{miss}")
    if doc["mode"] not in modes:
        raise ValueError(f"非法 mode：{doc['mode']!r}（本契约只接受 {sorted(modes)}）")
    if doc["status"] not in statuses:
        raise ValueError(f"非法 status：{doc['status']!r}")
    return set(doc["pool_services"])


def _check_services(doc: dict, key: str, pool: set[str], *, bounded: bool = True) -> None:
    """池内服务列表的基本检查：是列表、不重复、都在池内、OK 态非空。bounded=True 另要求长度 ≤ k（终榜类）；
    读初排名单的模式（fine / hypo_fine / gap_fine）里名单与榜的长度 = 名单人数，可以长于 k（交卷取前 k），不再按 k 截。"""
    lst = doc[key]
    if not isinstance(lst, list) or (bounded and len(lst) > int(doc["k"])):
        raise ValueError(f"{key} 长度超限或非法：{lst!r}")
    if len(set(lst)) != len(lst):
        raise ValueError(f"{key} 含重复服务：{lst!r}")
    bad = [s for s in lst if s not in pool]
    if bad:
        raise ValueError(f"{key} 含候选池外服务：{bad!r}")
    if doc["status"] == "OK" and not lst and pool:
        raise ValueError(f"status=OK 但 {key} 为空")


def normalize_checks(raw: Any, pool_services: list[str]) -> list[dict]:
    """小格表（listwise_check）的解析与校验合一：每条 {service, state_event, own_change, calls}，服务名轻度变体归一，
    两个布尔格必须是布尔值，calls 取自 CALL_VALUES；必须恰好覆盖候选池（每个候选一条、不重复）；按表内行序归位返回。
    任何一条不合法即抛 ValueError——代码不补格、不补行。对已归位的格表再跑一遍结果不变（契约校验复用同一份规则）。"""
    if not isinstance(raw, list):
        raise ValueError(f"缺 checks 列表：{raw!r}")
    out: list[dict] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict) or "service" not in item:
            raise ValueError(f"checks 条目非法：{item!r}")
        svc = normalize_name(item["service"], pool_services)
        if svc is None or svc in seen:
            raise ValueError(f"checks 条目的服务不在候选池内或重复：{item['service']!r}（合法池：{pool_services}）")
        if any(not isinstance(item.get(f), bool) for f in CHECK_BOOLS):
            raise ValueError(f"{svc} 的 state_event / own_change 须为 true 或 false：{item!r}")
        if item.get("calls") not in CALL_VALUES:
            raise ValueError(f"{svc} 的 calls 须取 {sorted(CALL_VALUES)}：{item.get('calls')!r}")
        seen.add(svc)
        out.append({"service": svc, **{f: item[f] for f in CHECK_BOOLS}, "calls": item["calls"]})
    missing = sorted(set(pool_services) - seen)
    if missing:
        raise ValueError(f"checks 没有覆盖表内每个候选：缺 {missing}")
    order = {s: i for i, s in enumerate(pool_services)}
    return sorted(out, key=lambda c: order[c["service"]])


def validate_ranking(doc: dict, pool_services: list[str] | None = None) -> None:
    """终榜契约（delta_rca.stage3.ranking@v1）：mode 只接受 llm / probed_llm / menu_llm。
    variant=listwise_check 时另查小格表：OK 态必须恰好覆盖全池（normalize_checks），其余状态不许带格表。"""
    pool = _check_common(doc, RANKING_SCHEMA, REQUIRED_TOP, RANKING_MODES)
    pool = set(pool_services) if pool_services is not None else pool
    _check_services(doc, "ranking", pool)
    if doc.get("variant") == CHECK_VARIANT:
        if doc["status"] == "OK":
            if not pool:
                raise ValueError("status=OK 但候选池为空，无格可填")
            normalize_checks(doc.get("checks"), list(pool_services) if pool_services is not None else sorted(pool))
        elif doc.get("checks"):
            raise ValueError(f"status={doc['status']} 却带着 checks：{doc['checks']!r}")
    if "route" in doc or "enrichment" in doc:
        from delta_rca.stage3_rerank.routing import ENRICHMENTS, ENRICH_MODEL_SELECT, ROUTES  # 延迟导入：用到扩展栏时才载入
        if "route" in doc and doc["route"] not in ROUTES:
            raise ValueError(f"非法结构路由 route：{doc['route']!r}（可选 {ROUTES}）")
        if "enrichment" in doc and doc["enrichment"] not in ENRICHMENTS + (ENRICH_MODEL_SELECT,):
            raise ValueError(f"非法分支扩展 enrichment：{doc['enrichment']!r}（可选 {ENRICHMENTS + (ENRICH_MODEL_SELECT,)}）")


def validate_shortlist(doc: dict, pool_services: list[str] | None = None) -> None:
    """初排契约（delta_rca.stage3.shortlist@v2）：mode 只接受 coarse。table_services = 表内候选（池内、不重复）；
    status=OK 时 shortlist 必须是表内全部候选的完整排列（不淘汰任何一行），appended（代码补在末尾的那几个）
    必须恰是名单尾部、按表内行序；repair 记模型写出的表外名字（列表）与重复个数（非负整数）。
    失败态名单与补位为空（失败不兜底成名单），表内有谁照实入档。"""
    pool = _check_common(doc, SHORTLIST_SCHEMA, REQUIRED_SHORTLIST, SHORTLIST_MODES)
    pool = set(pool_services) if pool_services is not None else pool
    rows, sl, ap = doc["table_services"], doc["shortlist"], doc["appended"]
    if not isinstance(rows, list) or any(s not in pool for s in rows) or len(set(rows)) != len(rows):
        raise ValueError(f"table_services 非法（须是池内不重复的服务）：{rows!r}")
    if not isinstance(ap, list):
        raise ValueError(f"appended 非法：{ap!r}")
    repair = doc["repair"]
    if (not isinstance(repair, dict) or not isinstance(repair.get("unknown"), list)
            or not _is_index(repair.get("duplicates"))):
        raise ValueError(f"repair 非法（unknown 须是列表、duplicates 须是非负整数）：{repair!r}")
    if doc["status"] == "OK":
        if not rows:
            raise ValueError("status=OK 但 table_services 为空（表里没有候选行）")
        if not isinstance(sl, list) or len(set(sl)) != len(sl) or sorted(sl) != sorted(rows):
            raise ValueError(f"status=OK 但 shortlist 不是表内全部候选的完整排列：{sl!r}（表内 {rows!r}）")
        if len(set(ap)) != len(ap) or sl[len(sl) - len(ap):] != ap or [s for s in rows if s in set(ap)] != ap:
            raise ValueError(f"appended 必须恰是名单尾部、按表内行序：{ap!r}（名单 {sl!r}）")
    elif sl or ap:
        raise ValueError(f"status={doc['status']} 但 shortlist / appended 非空：{sl!r} {ap!r}")


def validate_fine(doc: dict, pool_services: list[str] | None = None) -> None:
    """精排契约（delta_rca.stage3.fine@v1）：mode 只接受 fine；shortlist 是粗选的有序名单（池内、不重复，长度 = 名单人数，
    可以长于 k）；status=OK 时 ranking 必须是 shortlist 的完整排列，其余状态 ranking 为空（失败不兜底成榜）。"""
    pool = _check_common(doc, FINE_SCHEMA, REQUIRED_FINE, FINE_MODES, FINE_STATUS)
    pool = set(pool_services) if pool_services is not None else pool
    _check_services(doc, "shortlist", pool, bounded=False)
    rk = doc["ranking"]
    if not isinstance(rk, list):
        raise ValueError(f"ranking 非法：{rk!r}")
    if doc["status"] == "OK":
        if not doc["shortlist"]:
            raise ValueError("status=OK 但 shortlist 为空，无榜可排")
        if sorted(rk) != sorted(doc["shortlist"]):
            raise ValueError(f"status=OK 但 ranking 不是 shortlist 的完整排列：{rk!r}（名单 {doc['shortlist']!r}）")
    elif rk:
        raise ValueError(f"status={doc['status']} 但 ranking 非空：{rk!r}")


def validate_hypo_fine(doc: dict, pool_services: list[str] | None = None) -> None:
    """因果假设精排契约（delta_rca.stage3.hypo_fine@v1）：mode 只接受 hypo_fine；名单契约同 fine；
    status=OK 时 ranking 必须是 shortlist 的完整排列，hypotheses 必须与名单一一对应（每个候选恰好一条、角色取自
    HYPO_ROLES、每个假设带 role 与 service 两个键）；其余状态 ranking 与 hypotheses 都为空（失败不兜底成榜、不补假设）。"""
    pool = _check_common(doc, HYPO_FINE_SCHEMA, REQUIRED_HYPO_FINE, HYPO_FINE_MODES, FINE_STATUS)
    pool = set(pool_services) if pool_services is not None else pool
    _check_services(doc, "shortlist", pool, bounded=False)
    rk = doc["ranking"]
    if not isinstance(rk, list):
        raise ValueError(f"ranking 非法：{rk!r}")
    hyps = doc["hypotheses"]
    if not isinstance(hyps, list):
        raise ValueError(f"hypotheses 非法：{hyps!r}")
    if not isinstance(doc["comparison"], dict):
        raise ValueError(f"comparison 不是字典：{doc['comparison']!r}")
    chosen = set(doc["shortlist"])
    if doc["status"] == "OK":
        if not chosen:
            raise ValueError("status=OK 但 shortlist 为空，无榜可排")
        if sorted(rk) != sorted(doc["shortlist"]):
            raise ValueError(f"status=OK 但 ranking 不是 shortlist 的完整排列：{rk!r}（名单 {doc['shortlist']!r}）")
        seen: set[str] = set()
        for h in hyps:
            if not isinstance(h, dict) or not isinstance(h.get("service"), str):
                raise ValueError(f"hypotheses 条目非法：{h!r}")
            if h["service"] not in chosen:
                raise ValueError(f"hypotheses 含 shortlist 外服务：{h['service']!r}（名单 {sorted(chosen)}）")
            if h["service"] in seen:
                raise ValueError(f"hypotheses 含重复服务：{h['service']!r}")
            if h.get("role") not in HYPO_ROLES:
                raise ValueError(f"角色不在词表 {sorted(HYPO_ROLES)}：{h.get('role')!r}（{h['service']}）")
            seen.add(h["service"])
        if seen != chosen:
            raise ValueError(f"status=OK 但 hypotheses 没有覆盖名单上的每个候选：缺 {sorted(chosen - seen)}")
    elif rk or hyps:
        raise ValueError(f"status={doc['status']} 但 ranking / hypotheses 非空：{rk!r} {hyps!r}")


def _is_index(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def validate_gap_fine(doc: dict, pool_services: list[str] | None = None) -> None:
    """先出榜后补缺口契约（delta_rca.stage3.gap_fine@v1）：mode 只接受 gap_fine；名单契约同 fine；
    status=OK 时 initial_ranking 与 ranking 都是名单的完整排列，gaps 每条是名单内两个不同的候选，
    requests 每条挂在一条缺口上、只点该缺口的那两个候选、工具取自 REQUEST_TOOLS 且不重复，facts 与 requests
    一一对应（状态取自 FACT_STATUS）；第 2 步成功时 checks 覆盖每条缺口，否则终榜沿用 initial_ranking 且无 checks；
    status 非 OK 时两份榜与全部过程记录为空（失败不兜底成榜、不补缺口）。"""
    pool = _check_common(doc, GAP_FINE_SCHEMA, REQUIRED_GAP_FINE, GAP_FINE_MODES, FINE_STATUS)
    pool = set(pool_services) if pool_services is not None else pool
    _check_services(doc, "shortlist", pool, bounded=False)
    _check_services(doc, "initial_ranking", pool, bounded=False)
    rk = doc["ranking"]
    if not isinstance(rk, list):
        raise ValueError(f"ranking 非法：{rk!r}")
    if not isinstance(doc["supplemented"], bool):
        raise ValueError(f"supplemented 非布尔：{doc['supplemented']!r}")
    if doc["step2_status"] not in STEP2_STATUS:
        raise ValueError(f"step2_status 非法：{doc['step2_status']!r}（合法 {sorted(STEP2_STATUS)}）")
    for key in ("gaps", "requests", "rejected_requests", "facts", "checks"):
        if not isinstance(doc[key], list):
            raise ValueError(f"{key} 非法：{doc[key]!r}")
    gaps, reqs, facts, checks = doc["gaps"], doc["requests"], doc["facts"], doc["checks"]
    chosen = set(doc["shortlist"])
    for i, g in enumerate(gaps):
        if not isinstance(g, dict) or not isinstance(g.get("between"), list) or len(g["between"]) != 2:
            raise ValueError(f"gaps[{i}] 非法（between 须是两个候选）：{g!r}")
        if not all(isinstance(x, str) for x in g["between"]) or len(set(g["between"])) != 2:
            raise ValueError(f"gaps[{i}].between 须是两个不同的候选：{g['between']!r}")
        for key in ("undecided", "settling"):
            if not isinstance(g.get(key), str):
                raise ValueError(f"gaps[{i}].{key} 非法：{g.get(key)!r}")
        if doc["status"] == "OK" and not set(g["between"]) <= chosen:
            raise ValueError(f"gaps[{i}] 含 shortlist 外服务：{g['between']!r}（名单 {sorted(chosen)}）")
    seen_req: set[tuple] = set()
    for i, r in enumerate(reqs):
        if not isinstance(r, dict) or r.get("tool") not in REQUEST_TOOLS or not _is_index(r.get("gap")):
            raise ValueError(f"requests[{i}] 非法：{r!r}")
        if r["gap"] >= len(gaps) or not isinstance(r.get("args"), dict):
            raise ValueError(f"requests[{i}] 的 gap / args 非法：{r!r}")
        args = r["args"]
        keys = ("src", "dst") if r["tool"] == "edge" else ("service",)
        names = [args.get(x) for x in keys]
        if set(args) != set(keys) or not all(isinstance(x, str) for x in names) or len(set(names)) != len(names):
            raise ValueError(f"requests[{i}] 的 args 非法（{r['tool']} 须给 {keys}）：{args!r}")
        if not set(names) <= set(gaps[r["gap"]]["between"]):
            raise ValueError(f"requests[{i}] 点了该缺口那两个候选以外的服务：{args!r}（缺口 {gaps[r['gap']]['between']!r}）")
        if (r["tool"], tuple(names)) in seen_req:
            raise ValueError(f"requests[{i}] 重复：{r!r}")
        seen_req.add((r["tool"], tuple(names)))
    if len(facts) != len(reqs):
        raise ValueError(f"facts 须与 requests 一一对应：{len(facts)} 条结果对 {len(reqs)} 条补查")
    for i, f in enumerate(facts):
        if not isinstance(f, dict) or f.get("status") not in FACT_STATUS or not isinstance(f.get("text"), str):
            raise ValueError(f"facts[{i}] 非法：{f!r}")
        if (f.get("tool"), f.get("args"), f.get("gap")) != (reqs[i]["tool"], reqs[i]["args"], reqs[i]["gap"]):
            raise ValueError(f"facts[{i}] 与 requests[{i}] 不是同一条补查：{f!r}")
    seen_gap: set[int] = set()
    for i, c in enumerate(checks):
        if not isinstance(c, dict) or not _is_index(c.get("gap")) or c["gap"] >= len(gaps):
            raise ValueError(f"checks[{i}] 引用了不存在的缺口：{c!r}")
        if c["gap"] in seen_gap:
            raise ValueError(f"checks[{i}] 对同一条缺口核对两次：{c!r}")
        if c.get("settled") not in frozenset({"yes", "no"}) or not isinstance(c.get("reading"), str):
            raise ValueError(f"checks[{i}] 非法：{c!r}")
        seen_gap.add(c["gap"])
    if doc["status"] == "OK":
        if not chosen:
            raise ValueError("status=OK 但 shortlist 为空，无榜可排")
        for key in ("initial_ranking", "ranking"):
            if sorted(doc[key]) != sorted(doc["shortlist"]):
                raise ValueError(f"status=OK 但 {key} 不是 shortlist 的完整排列：{doc[key]!r}（名单 {doc['shortlist']!r}）")
        if doc["supplemented"] != bool(reqs) or (not reqs) != (doc["step2_status"] == STEP2_NOT_NEEDED):
            raise ValueError(f"补查记录与 supplemented / step2_status 不一致：{len(reqs)} 条补查，"
                             f"supplemented={doc['supplemented']!r}，step2_status={doc['step2_status']!r}")
        if doc["step2_status"] == "OK":
            if seen_gap != set(range(len(gaps))):
                raise ValueError(f"第 2 步成功但 checks 没有覆盖每条缺口：缺 {sorted(set(range(len(gaps))) - seen_gap)}")
        elif checks:
            raise ValueError(f"step2_status={doc['step2_status']} 但 checks 非空：{checks!r}")
        elif rk != doc["initial_ranking"]:
            raise ValueError(f"step2_status={doc['step2_status']} 时终榜须沿用 initial_ranking：{rk!r}")
    elif rk or doc["initial_ranking"] or gaps or reqs or facts or checks:
        raise ValueError(
            f"status={doc['status']} 但两份榜 / 缺口 / 补查 / 事实 / 核对非空：{rk!r} {doc['initial_ranking']!r}")
    elif doc["supplemented"] or doc["step2_status"] != STEP2_NOT_NEEDED:
        raise ValueError(f"status={doc['status']} 但 supplemented / step2_status 非初始值："
                         f"{doc['supplemented']!r} {doc['step2_status']!r}")
    for item in doc["rejected_requests"]:
        if not isinstance(item, dict) or item.get("kind") not in ("gap", "request") or not isinstance(item.get("reason"), str):
            raise ValueError(f"rejected_requests 条目非法：{item!r}")


def _check_causal_notes(doc: dict, key: str, ranking_key: str) -> None:
    """一份榜后因果定位的形状检查：每条 {service, relation, basis}，service 是这份榜前 causal_expected 名以内的候选、
    至多一条，relation 取自 CAUSAL_RELATIONS。可以少写、可以不写，但不许写错。"""
    notes, rk, expected = doc[key], doc[ranking_key], doc["causal_expected"]
    if not isinstance(notes, list):
        raise ValueError(f"{key} 非法（须是列表）：{notes!r}")
    seen: set[str] = set()
    for c in notes:
        if not isinstance(c, dict) or not isinstance(c.get("service"), str):
            raise ValueError(f"{key} 条目非法：{c!r}")
        if c["service"] in seen:
            raise ValueError(f"{key} 对同一候选写了两条：{c['service']!r}")
        if c.get("relation") not in CAUSAL_RELATIONS:
            raise ValueError(f"关系不在词表 {sorted(CAUSAL_RELATIONS)}：{c.get('relation')!r}（{c['service']}）")
        if not isinstance(c.get("basis"), str):
            raise ValueError(f"{key} 的 basis 非法：{c!r}")
        seen.add(c["service"])
        if c["service"] not in set(rk[:expected]):
            raise ValueError(f"{key} 只许写 {ranking_key} 前 causal_expected（{expected}）名：{c['service']!r}（榜 {rk!r}）")


def validate_causal_fine(doc: dict, pool_services: list[str] | None = None) -> None:
    """因果对位精排契约（delta_rca.stage3.causal_fine@v1）：mode 只接受 causal_fine。
    结构部分与 gap_fine@v1 完全相同（名单、两份榜、缺口、补查、事实、核对、第 2 步状态），直接按那份契约校验，
    不另抄一遍规则；另查榜后因果定位（_check_causal_notes）、causal_expected = min(k, 名单人数) 与丢弃留痕
    causal_dropped（每条 {step, service, reason}，step ∈ {1, 2}）；step2_status=S3_OVERREACH（第 2 步换了不该换的位置）时
    必须带 step2_rejected（模型那份被拒的榜、定位与核对，只作留痕，不计入成绩），其余状态不许带。
    status 非 OK 时两份榜、定位、留痕都为空、causal_expected = 0（失败不兜底成榜、不补定位）。"""
    _check_common(doc, CAUSAL_FINE_SCHEMA, REQUIRED_CAUSAL_FINE, CAUSAL_FINE_MODES, FINE_STATUS)
    validate_gap_fine({**doc, "schema": GAP_FINE_SCHEMA, "mode": "gap_fine"}, pool_services)
    expected, dropped = doc["causal_expected"], doc["causal_dropped"]
    if not _is_index(expected):
        raise ValueError(f"causal_expected 非法（须是非负整数）：{expected!r}")
    if not isinstance(dropped, list):
        raise ValueError(f"causal_dropped 非法（须是列表）：{dropped!r}")
    for x in dropped:
        if (not isinstance(x, dict) or set(x) != {"step", "service", "reason"} or not _is_index(x.get("step"))
                or x["step"] not in (1, 2) or not isinstance(x.get("service"), str) or not isinstance(x.get("reason"), str)
                or (x["step"] == 2 and doc["step2_status"] != "OK")):
            raise ValueError(
                f"causal_dropped 条目非法（须是 {{step, service, reason}}，step 1 或 2，第 2 步的留痕只在第 2 步成功时才有）：{x!r}")
    rej = doc.get("step2_rejected")
    if doc["step2_status"] == S3_OVERREACH:
        if (not isinstance(rej, dict) or set(rej) != {"ranking", "causal", "checks"}
                or not isinstance(rej["ranking"], list) or sorted(rej["ranking"]) != sorted(doc["shortlist"])
                or not isinstance(rej["causal"], list) or not isinstance(rej["checks"], list)):
            raise ValueError(f"step2_rejected 非法（越界被拒时须留模型那份榜 / 定位 / 核对）：{rej!r}")
    elif rej is not None:
        raise ValueError(f"step2_status={doc['step2_status']} 却带着 step2_rejected（只有越界被拒时才留）")
    if doc["status"] == "OK":
        _check_causal_notes(doc, "initial_causal", "initial_ranking")
        _check_causal_notes(doc, "causal", "ranking")
        if expected != min(int(doc["k"]), len(doc["shortlist"])):
            raise ValueError(f"causal_expected 应为 min(k, 名单人数) = {min(int(doc['k']), len(doc['shortlist']))}：{expected!r}")
    elif doc["initial_causal"] or doc["causal"] or dropped or expected:
        raise ValueError(
            f"status={doc['status']} 但 initial_causal / causal / causal_dropped 非空或 causal_expected 非零："
            f"{doc['initial_causal']!r} {doc['causal']!r} {expected!r}")


def validate_fine_menu(doc: dict, pool_services: list[str] | None = None) -> None:
    """两步主线契约（delta_rca.stage3.fine_menu@v1）：shortlist 契约同 coarse（池内、不重复、≤ k）；
    requests 只能点名单内服务且不重复；status=OK 时 ranking 必须是 shortlist 的完整排列，
    其余状态 ranking 为空（失败不兜底成榜）。"""
    pool = _check_common(doc, FINE_MENU_SCHEMA, REQUIRED_FINE_MENU, FINE_MENU_MODES)
    pool = set(pool_services) if pool_services is not None else pool
    _check_services(doc, "shortlist", pool)
    rk = doc["ranking"]
    if not isinstance(rk, list):
        raise ValueError(f"ranking 非法：{rk!r}")
    chosen = set(doc["shortlist"])
    reqs = doc["requests"]
    if not isinstance(reqs, list):
        raise ValueError(f"requests 非法：{reqs!r}")
    seen: set[str] = set()
    for item in reqs:
        if not isinstance(item, dict) or not isinstance(item.get("service"), str):
            raise ValueError(f"requests 条目非法：{item!r}")
        svc = item["service"]
        if svc not in chosen:
            raise ValueError(f"requests 含 shortlist 外服务：{svc!r}（名单 {sorted(chosen)}）")
        if svc in seen:
            raise ValueError(f"requests 含重复服务：{svc!r}")
        seen.add(svc)
    if doc["status"] == "OK":
        if not doc["shortlist"]:
            raise ValueError("status=OK 但 shortlist 为空，无榜可排")
        if sorted(rk) != sorted(doc["shortlist"]):
            raise ValueError(f"status=OK 但 ranking 不是 shortlist 的完整排列：{rk!r}（名单 {doc['shortlist']!r}）")
    elif rk:
        raise ValueError(f"status={doc['status']} 但 ranking 非空：{rk!r}")
