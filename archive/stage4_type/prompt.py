"""第四层故障说法提示词（delta_rca；EN 载体，ASCII-only）。

第四层是独立的一步：读第三层同一张「只摆事实」表和整份终榜，让模型用自己的话逐名说出每个服务出了什么故障
（一次调用；要带故障类型的根因排序就要这一步）。
- 不给故障类型名单、不给任何类别词表：名单等于把答案空间漏给模型。第四层只交表和被问的服务名；
  把说法归到标准类型名这一步在评价侧由裁判完成（eval/stage4_judge.py），运行时 GT 盲。
- 说到表里看得出的那一步为止：表只显示某个量动了就只说动了，不替表往下猜原因；表里看不出来答 undetermined。
- 写给只看这句话、看不到表的人看：裁判只读这句话，所以说法必须自足——说机制，不引用表内记号或列。
- 说法用英文（回复格式里明写）：说法要交给裁判、也要进论文，第四层产物与裁判提示词都是 EN 载体；
  模型写了别的语言由契约检查记为 S4_NON_ENGLISH（见 describe.py），不靠「提示词是英文所以多半是英文」。
与第三层的关系：表渲染复用第三层的 build_rerank_table（同一张表、同一种行序）；判读原则各管各的——
第三层的原则教怎么排名次，这里只问每个服务出了什么故障，不引用。
提示词冻结后才跑批；跑后不按结果改词（改词 = 新一轮带标签迭代，须重立预注册）。
"""
from __future__ import annotations

PROMPT_HEAD = (
    "You are stating what went wrong with services during a microservice incident, using a "
    "dual-window delta evidence table (fault window vs preceding baseline window)."
)

UNDETERMINED = "undetermined"        # 表里看不出来时的合法回答（不是失败）

TYPE_RULES = (
    "Rules for each fault statement:\n"
    "1. Say only what that service's own row in the table shows: what changed and in what way - a state "
    "event (it went down, or it restarted), or a gradual change of some quantity.\n"
    "2. Do not go further than the table: if the table only shows that a quantity moved, say that; do not "
    "name an underlying cause the table cannot show.\n"
    "3. Be as specific as the facts allow, and no more specific.\n"
    "4. Write it for a reader who sees only your sentence, not the table: name the mechanism in plain words, "
    "without table notation or column references.\n"
    f'5. If a service\'s row does not show what went wrong, answer "{UNDETERMINED}" for that service.\n'
    "6. Judge each service on its own row; give one entry per listed service, in the same order.\n"
)

_REPLY_SEAT = ('{"service": "<service>", "fault": "<its fault, in a few words>", '
               '"basis": "<the facts from its row that support this, as numbers>"}')


def build_type_prompt(table_text: str, services: list[str]) -> str:
    """第四层提示词 = 任务说明 + 只摆事实表（第三层同一张）+ 逐名发问 + 描述规则 + 回复格式（一名一个回复位）。"""
    if (not services or len(set(services)) != len(services)
            or any(not isinstance(s, str) or not s for s in services)):
        raise ValueError(f"被问的服务名单非法（须非空、不重复的字符串）：{services!r}")
    listed = ", ".join(f'"{s}"' for s in services)
    how = "the service" if len(services) == 1 else "the services"
    order = "was ranked first" if len(services) == 1 else "were ranked in this order, most likely first"
    seats = ", ".join(_REPLY_SEAT for _ in services)
    return (
        PROMPT_HEAD + "\n\n" + table_text
        + f"\n\nThe candidate table above was used to rank root-cause candidates; {how} {listed} {order}. "
          "State the fault of each listed service in your own words.\n\n"
        + TYPE_RULES
        + "Reply in English with strict JSON only, no explanations, one entry per listed service in the same order: "
          + f'{{"faults": [{seats}]}}'
    )
