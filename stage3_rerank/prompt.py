"""第三层表行序与提示词构造（delta_rca；EN 载体，ASCII-only）。

核心设计：
1. 行序不替模型排序：默认按进入候选池的先后（table_order="pool"：第一层池序 + 第二层补盲追加），
   不再按任何代码分档重排；支持 alpha（纯字母序）作位置锚定消融。
2. 判读原则与「只摆事实」表配套：四条原则（状态跃变与渐变偏离按属性分层、调用传播方向、
   单一维度只算线索须交叉印证、只从第一列选）只教读法，不引用任何判决词或档位标签；下结论的是模型。
   原则按信号属性分层表述并带单一印证底线（不带任何针对错案的防御口令）；历史实验线原则原文见 delta_rca/archive/legacy_rules.py。
   各条原则怎么定下来的见 README「判读原则去错案痕迹化」「方法学披露」两节。
3. 三种模型可见提示词共用同一份判读原则（evidence_rules，字节级相同）：一次过堂（build_rerank_prompt）、
   模型自主补查的第 1 步与终判（stage3_rerank.probed_rerank）。补查模式只在原则之后追加「怎么用探针」的
   机制说明——模式之间的差别只在机制，不在判读口径（M3 实测：口径不一致时直判案少对 8 案）。
4. 回复格式四个变体（reply_tail，一次过堂与补查终判共用同一份）：listwise（默认，直接出榜）、listwise_reason
   （先用一句话对比前两名）、listwise_causal（出榜前先写因果梳理，键顺序固定「先对账、后点名」：逐个 contender
   写支持 / 像下游后果的理由 → 排除谁 → 点名源头及传播 → 终榜）、listwise_check（出榜前先给表内每个候选填一张
   小格表：状态事件 / 自身变化 / 调用边方向，三格都是「这一行列没列出某类事实」的读数；只支持一次过堂）。
   变体只规定写什么、按什么顺序写，不带判读口径。
5. 证据判决段（2026-12-11 并入一次过堂主方法，append_verdict_block）：事实表（含分流追加栏）之后、判读原则之前，
   按候选自己可比事实里最大的显著性从高到低排一张榜——分数是第 6 列里已经印着的数，不设门槛、不贴标签、
   不含任何表外新信息；2026-12-11 每行再追加该候选最强可比变化调用边的方向尾巴（| in<-caller / | out->callee，
   方向本就在表内调用列，判决段只是复述并呼应判读原则第 2 条）。消融实测（MiniMax-M3 × 142 案）：带判决段两跑
   AC@1 117/117，无判决段 112/111；同一段分数清单不按可疑度排序时回到 112——承重的是排序，不是「表后多一段字」；
   方向尾巴实测（k_max=10 口径）AC@1 122，对新基线 113/118 配对净 +9/+4，增益集中在无事件案（66%→77%）
   （对照实验的旧臂实现已移入仓库归档目录；批次记录待写 README）。
"""
from __future__ import annotations

from delta_rca.policy import RESTARTED, ZERO_DIP                                # noqa: F401（判决段打分用）
from delta_rca.stage2_distill.table import _fnum, _sig_z, render_table          # 显著性尺子单源在第二层表

TABLE_ORDERS = ("pool", "alpha")
PROMPT_VARIANTS = ("listwise", "listwise_reason", "listwise_causal", "listwise_check")
DEFAULT_TABLE_ORDER = "pool"
DEFAULT_PROMPT_VARIANT = "listwise"

PROMPT_HEAD = (
    "You are reranking root-cause candidates for a microservice incident using a "
    "dual-window delta evidence table (fault window vs preceding baseline window)."
)


def order_candidates_for_view(candidates: list[dict], order: str = DEFAULT_TABLE_ORDER) -> list[dict]:
    if order not in TABLE_ORDERS:
        raise ValueError(f"未知表行序：{order!r}（可选 {TABLE_ORDERS}）")
    if order == "alpha":
        return sorted(candidates, key=lambda c: c["service"])
    return list(candidates)


def build_rerank_table(
    stage2_doc: dict, order: str = DEFAULT_TABLE_ORDER, *,
    call_cells: dict[str, str] | None = None,
    rule_cells: dict[str, str] | None = None,
    branch_cells: dict | None = None,
) -> dict:
    """按指定行序渲染第二层「只摆事实」表（每候选一行、无判决词；旧版产物缺变化量清单时 fail-fast）。
    call_cells（--call-errors 均匀对照）、rule_cells 与 branch_cells（--route-policy 各分支扩展栏；现行主方法走 branch_cells），
    不给时行为不变；给了则在每行末尾追加对应列，原 9 列逐字节不动；不同传参口径互斥。"""
    n_given = sum(x is not None for x in (call_cells, rule_cells, branch_cells))
    if n_given > 1:
        raise ValueError("call_cells / rule_cells / branch_cells 不能同时传入（每案只按单一路由口径追加列）")
    doc = {**stage2_doc, "candidates": order_candidates_for_view(stage2_doc["candidates"], order)}
    if n_given == 0:
        return render_table(doc)
    if branch_cells is not None:
        from delta_rca.stage3_rerank.routing import render_routed_table              # 延迟导入：用到扩展栏时才载入
        return render_routed_table(
            doc, branch_cells["enrichment"],
            rule_cells=branch_cells.get("rule_cells"),
            call_cells=branch_cells.get("call_cells"),
            sweep_cells=branch_cells.get("sweep_cells"),
            log_cells=branch_cells.get("log_cells"),
        )
    if rule_cells is not None:
        from delta_rca.stage3_rerank.routing import render_alert_rule_table          # 延迟导入：用到扩展栏时才载入
        return render_alert_rule_table(doc, rule_cells)
    from delta_rca.stage3_rerank.content_table import render_call_error_table      # 延迟导入：用到扩展栏时才载入
    return render_call_error_table(doc, call_cells)


# 判读原则（只教读法，不带判决词 / 档位标签 / 门槛）：一次过堂与补查共用同一份，按信号属性分层表述。

RULE_STATE_VS_GRADUAL = (
    "1. State-transition vs gradual deviation: a candidate whose own signals show a state change "
    "([reached 0]: its process or endpoint was down; [restarted]: a declared restart or reset; "
    "[from 0]: appeared only in the fault window) is read before any gradual numeric change, and state "
    "events are never compared by size against gradual changes. Among candidates with only gradual "
    "deviations, judge how far each signal moved relative to its own baseline scale (Nx scale, the ratio x "
    "for counts, per-call error rate for dependency calls). Flat lines (zero change) are not listed, "
    "only counted.\n"
)

RULE_PROPAGATION_DIRECTION = (
    "2. Propagation direction: when calls from A to B start failing or slowing (calls out of A / "
    "calls into B), caller A is usually a downstream victim and callee B is closer to the root cause, "
    "especially when B's own signals also moved.\n"
)

RULE_CORROBORATION = (
    "3. Corroboration: any single dimension - a state change, magnitude, significance, or alert timing - "
    "is only a clue. A candidate ranks higher only when such a clue is corroborated by another kind of "
    "evidence visible in the table: propagation direction (its callees failing behind it), or several of "
    "its own signals moving together.\n"
)

def calibrated_list_rule(k: int) -> str:
    # 「top 3-5」的依据：评价指标是 AC@1 / AC@3 / AC@5（前 1、3、5 名的命中率），所以要求前 3~5 名装下全部强候选——
    # 这里是把评分口径告诉模型。
    return (
        f"4. Calibrated top-{k} list: choose ONLY from service names in the first column of the candidate table; "
        f"output {k} distinct services ordered by likelihood so that all strong contenders appear "
        "in the top 3-5.\n"
    )


def evidence_rules(k: int) -> str:
    """判读原则的完整文本：一次过堂、补查第 1 步、补查终判共用（字节级相同）。"""
    return (
        f"\n\nRank the top {k} most likely ROOT CAUSE services from the candidate table above, "
        "most likely first, following four evidence rules:\n"
        + RULE_STATE_VS_GRADUAL
        + RULE_PROPAGATION_DIRECTION
        + RULE_CORROBORATION
        + calibrated_list_rule(k)
    )


def reply_tail(k: int, variant: str = DEFAULT_PROMPT_VARIANT) -> str:
    """回复格式要求（严格 JSON）；listwise_reason 变体要求先用一句话对比前两名；
    listwise_causal 变体要求出榜前先写因果梳理（键顺序固定，推理字段全部排在 ranking 之前）；
    listwise_check 变体要求出榜前先给表内每个候选填一张小格表（checks 排在 ranking 之前）。"""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"未知提示词变体：{variant!r}（可选 {PROMPT_VARIANTS}）")
    if variant == "listwise":
        return (
            'Reply with strict JSON only, no explanations: '
            '{"ranking": ["<service1>", "<service2>", "<service3>", "<service4>", "<service5>"]}'
        )
    if variant == "listwise_reason":
        return (
            'Reply with strict JSON only, writing one concise sentence comparing the top 2 contenders '
            'FIRST before emitting the ranking: '
            '{"reason": "<one concise sentence comparing rank 1 vs runner-up>", '
            '"ranking": ["<service1>", "<service2>", "<service3>", "<service4>", "<service5>"]}'
        )
    if variant == "listwise_check":
        # listwise_check：先逐行读、后出榜——给表内每个候选填三格（都是「这一行列没列出某类事实」的读数，不是判决），
        # 格表排在 ranking 之前，这样终榜是在逐行看过每一类事实之后写出来的。只规定填什么，不带判读口径。
        seats = ", ".join(f'"<service{i}>"' for i in range(1, k + 1))
        return (
            "Before you rank, fill in a checklist with one entry per candidate row of the table, reading only that "
            "candidate's own row; then reply with strict JSON only, no explanations, with these keys in this exact order:\n"
            '{"checks": [{"service": "<candidate>", "state_event": <true or false: its row lists [reached 0], '
            '[restarted] or [from 0]>, "own_change": <true or false: its row lists at least one of its own signals that '
            'moved>, "calls": <"none", "in", "out" or "both": which of its call columns list a changed call>}, {...}, ...],\n'
            f'"ranking": [{seats}]}}\n'
            'Rules for the JSON: "checks" has exactly one entry for every service in the first column of the table, '
            'leave none out; fill in every entry before writing "ranking"; '
            f'"ranking" lists {k} distinct services taken from the first column of the table.'
        )
    # listwise_causal：先对账、后点名——先把前几名各自的支持 / 反对理由写完，再排除、再点名源头，终榜放最后，
    # 这样终榜是在逐个比较之后写出来的，而不是先有第一印象再找理由。只规定写什么、按什么顺序写，不带判读口径。
    seats = ", ".join(f'"<service{i}>"' for i in range(1, k + 1))
    return (
        "Reason in writing before you rank, then reply with strict JSON only (plain text inside strings; no line "
        "breaks and no quotation marks inside strings), with these keys in this exact order:\n"
        '{"contenders": [{"service": "<candidate>", "for": "<its most direct change of its own, as numbers from '
        'the table>", "against": "<why it could instead be a downstream effect of another candidate>"}, {...}, {...}],\n'
        '"ruled_out": "<which contenders are more likely downstream effects, and of which candidate>",\n'
        '"source": "<the candidate whose own change best explains the other contenders, and how its effect reached them>",\n'
        f'"ranking": [{seats}]}}\n'
        "Rules for the JSON: list the 2-3 strongest contenders, one entry each, every service taken from the first "
        'column of the table; fill in "ruled_out" and "source" only after every contender entry is complete; '
        f'"ranking" puts the candidate named in "source" first and lists {k} distinct services.'
    )


def build_rerank_prompt(table_text: str, k: int = 5, variant: str = DEFAULT_PROMPT_VARIANT) -> str:
    """一次过堂提示词 = 任务说明 + 只摆事实表 + 三条判读原则 + 回复格式。"""
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"未知提示词变体：{variant!r}（可选 {PROMPT_VARIANTS}）")
    return PROMPT_HEAD + "\n\n" + table_text + evidence_rules(k) + reply_tail(k, variant)


# 证据判决段：构造只认第一列与显著性两样，是与事实表同一把尺子的再陈述（不是新的统计量）。

VERDICT_SEP = "\n\n"                  # 判决段与事实表之间的空行（表后、判读原则之前）
VERDICT_HEAD = (
    "Evidence-layer verdict, most suspicious first (the number is the largest z among that candidate's own "
    "comparable signals; the arrow shows its strongest changed call edge: a caller whose calls out are failing "
    "is usually a downstream victim, while the callee is closer to the root cause):"
)
VERDICT_NO_Z = "no comparable z"      # 算不出显著性的候选在判决段里的写法
VERDICT_LEAD = VERDICT_SEP + VERDICT_HEAD


def verdict_score(cand: dict) -> float | None:
    """候选的分数 = 它自己可比事实里最大的显著性（与第 6 列装填同一把尺子）。状态事件与从零出现不在可比事实里，
    不参与打分；一条可比显著性都算不出为 None。"""
    zs = [z for z in (_sig_z(s) for s in cand["own_deltas"]
                      if s.get("status") not in (ZERO_DIP, RESTARTED) and not s.get("from_zero"))
          if z is not None]
    return max(zs) if zs else None


def verdict_ranking(candidates: list[dict]) -> list[tuple[str, float | None]]:
    """判决段的榜：分数从高到低；同分保持给定（表）行序；算不出显著性的排最后。"""
    scored = [(c["service"], verdict_score(c)) for c in candidates]
    order = sorted(range(len(scored)), key=lambda i: (scored[i][1] is None, -(scored[i][1] or 0), i))
    return [scored[i] for i in order]


def _verdict_edge_note(cand: dict) -> str:
    """判决段的方向尾巴：该候选最强可比变化调用边（edges_in_new ∪ edges_out_new 里 z 非空且非 from_zero
    的边取 z 最大者，同分保持归档顺序）→「| in<-caller」/「| out->callee」；没有可比边则空串。
    方向信息本就在表的调用列里，判决段只是复述（呼应判读原则第 2 条；2026-12-11 实测 +6.5，见 README）。"""
    best = None                                                    # (z, 方向串)，同分保留先到者
    for tag, edges in (("in", cand.get("edges_in_new") or ()), ("out", cand.get("edges_out_new") or ())):
        for e in edges:
            if not isinstance(e, dict) or e.get("z") is None or e.get("from_zero"):
                continue
            arrow = (f"| in<-{e['caller']}" if tag == "in" else f"| out->{e['callee']}")
            if best is None or e["z"] > best[0]:
                best = (e["z"], arrow)
    return "" if best is None else f" {best[1]}"


def verdict_block(candidates: list[dict]) -> str:
    """判决段文本：段首一句 + 每候选一行「N. 服务 (zX | in<-…/out->…)」（z 就是第 6 列里已经印着的显著性，
    尾巴是最强变化调用边的方向；排序只看 z，尾巴不动序）。"""
    by_svc = {c["service"]: c for c in candidates}
    lines = [VERDICT_HEAD]
    lines += [f"{rank}. {svc}" + (f" (z{_fnum(z)})" if z is not None else f" ({VERDICT_NO_Z})")
              + _verdict_edge_note(by_svc[svc])
              for rank, (svc, z) in enumerate(verdict_ranking(candidates), 1)]
    return "\n".join(lines)


def append_verdict_block(table: dict, stage2_doc: dict, order: str = DEFAULT_TABLE_ORDER) -> dict:
    """一次过堂主方法的模型可见表 = 事实表（含分流追加栏，逐字节不动地放前面）+ 判决段。"""
    text = table["text"] + VERDICT_SEP + verdict_block(order_candidates_for_view(stage2_doc["candidates"], order))
    return {**table, "text": text, "chars": len(text), "est_tokens": max(1, round(len(text) / 4))}


def split_verdict_block(prompt: str, *, k: int) -> tuple[str, str]:
    """把带判决段的提示词拆成（去掉判决段的提示词, 判决段）；前一项 = 只摆事实表的提示词，逐字节。"""
    try:
        start = prompt.index(VERDICT_LEAD)
        end = prompt.index(evidence_rules(k), start)
    except ValueError:
        raise ValueError("提示词里找不到判决段，或判决段后面不是判读原则") from None
    return prompt[:start] + prompt[end:], prompt[start + len(VERDICT_SEP):end]


# 补栏决定权菜单（2026-12-11 采纳进主方法，model_select 策略）：第一段给裸核表 + 四栏菜单，模型点名要哪些
# 附加栏；装栏后按正式判读出榜。方向与分工哲学一致——判断（要什么证据）归模型，机械装栏归代码。

MODEL_MENU_HEAD = (
    "You are triaging a microservice incident. Below is the facts table (9 core columns, measurement only); "
    "four extra column families can be appended on your request:\n"
    "- alert_rules: the alert rule names that fired for the candidates\n"
    "- sweep: raw metric sweep (blind scan) for candidates\n"
    "- logs: high-density log summaries per candidate\n"
    "- calls: call-edge error grouping per candidate\n"
)
MODEL_MENU_INSTRUCTION = (
    'Choose which families you need before any ranking. Reply with strict JSON only, no explanations: '
    '{"wanted": ["<family>", ...]} - "wanted" lists only family names from the menu above (it may be empty).'
)
MODEL_MENU_FAMILIES = ("alert_rules", "sweep", "logs", "calls")   # 装栏固定顺序（与点名顺序无关）


def model_menu_prompt(table9_text: str) -> str:
    """model_select 第一段提示词：裸核表 + 菜单 + 点名指令（不排名、不教读法——第一段只做选择）。"""
    return MODEL_MENU_HEAD + "\n\n" + table9_text + "\n\n" + MODEL_MENU_INSTRUCTION


def append_model_families_table(tbl9: dict, stage2_doc: dict, *, wanted,
                                rule_cells=None, sweep_cells=None, log_cells=None, call_cells=None) -> dict:
    """把模型点名的栏装上（固定顺序；渲染件与正式分支同源 _append_columns）。点名空集时原样返回裸核表；
    点名了数据缺失的栏即抛错（两半归档都不含 = 数据面不对，不静默降级）。"""
    wanted = tuple(w for w in MODEL_MENU_FAMILIES if w in set(wanted))
    if not wanted:
        return tbl9
    from .routing import (                                               # 延迟导入：防循环（routing 不依赖本模块）
        CALL_HEAD, LOG_SUMMARY_HEAD, RULE_HEAD, SWEEP_HEAD,
        _RULE_LEGEND as RULE_LEGEND, _append_columns as APPEND_COLUMNS,
        multimodal_legend, smoothing_span,
    )
    heads_all = {"alert_rules": RULE_HEAD, "sweep": SWEEP_HEAD,
                 "logs": LOG_SUMMARY_HEAD, "calls": CALL_HEAD}
    cells_map = {"alert_rules": rule_cells, "sweep": sweep_cells,
                 "logs": log_cells, "calls": call_cells}
    heads_w, rows_w = [], []
    for fam in wanted:
        if cells_map[fam] is None:
            raise ValueError(f"模型点名了 {fam} 但该栏数据缺失：两半归档都不含此栏")
        heads_w.append(heads_all[fam])
        rows_w.append(cells_map[fam])
    legend = (RULE_LEGEND if "alert_rules" in wanted else "")
    if any(f in wanted for f in ("sweep", "logs", "calls")):
        legend += multimodal_legend(smoothing_span())
    svc_order = [c["service"] for c in stage2_doc["candidates"]]
    cells_by_svc = {svc: [rows_w[i][svc] for i in range(len(rows_w))] for svc in svc_order}
    return APPEND_COLUMNS(stage2_doc, heads_w, legend, cells_by_svc)
