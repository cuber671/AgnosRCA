"""第四层产物契约校验（fail-fast）。

第四层是独立产物（delta_rca.stage4.faults@v1），与第三层终榜契约互相不可冒充。一份产物对应一份终榜：
services = 被问的服务（那份终榜的顺序）；items = 逐名的说法（{service, fault, basis?}）。
  status=OK         items 与 services 逐个对应、同序、说法非空（表里看不出来时为 undetermined）
  S4_PARSE_FAILED   回复里没有覆盖每个所问服务的合法 faults JSON；items 为空
  S4_NON_ENGLISH    任何一名说法里的字母不是拉丁字母（EN 载体违规；标点、数字、符号不限）；items 为空
  S4_CALL_FAILED    调用异常；items 为空
  S4_NO_TOP1        第三层终榜没有可问的服务（终榜失败或为空）；services 与 items 都为空
失败不兜底成说法（代码不替模型写故障、不补缺的名次，也不替它翻译）。
"""
from __future__ import annotations

SCHEMA = "delta_rca.stage4.faults@v1"
MODE = "fault"
REQUIRED = ("schema", "session_id", "mode", "model", "services", "items", "status")
S4_OK = "OK"
S4_PARSE_FAILED = "S4_PARSE_FAILED"
S4_NON_ENGLISH = "S4_NON_ENGLISH"
S4_CALL_FAILED = "S4_CALL_FAILED"
S4_NO_TOP1 = "S4_NO_TOP1"
VALID_STATUS = frozenset({S4_OK, S4_PARSE_FAILED, S4_NON_ENGLISH, S4_CALL_FAILED, S4_NO_TOP1})


def _valid_services(services) -> bool:
    return (isinstance(services, list) and all(isinstance(s, str) and s for s in services)
            and len(set(services)) == len(services))


def validate_fault(doc: dict, pool_services: list[str] | None = None) -> None:
    """第四层契约：mode 固定 fault；services 是不重复的服务名列表；items 每条带 service / fault 字符串。
    OK 态：items 与 services 逐个对应、同序、说法非空（给了候选池时 services 都在池内）；
    其余状态 items 为空；services 为空当且仅当 S4_NO_TOP1。"""
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"schema 不符：{doc.get('schema')!r} != {SCHEMA!r}")
    miss = [k for k in REQUIRED if k not in doc]
    if miss:
        raise ValueError(f"缺顶层字段：{miss}")
    if doc["mode"] != MODE:
        raise ValueError(f"非法 mode：{doc['mode']!r}（本契约只接受 {MODE!r}）")
    if doc["status"] not in VALID_STATUS:
        raise ValueError(f"非法 status：{doc['status']!r}")
    services, items = doc["services"], doc["items"]
    if not _valid_services(services):
        raise ValueError(f"services 非法（须是不重复的非空服务名列表）：{services!r}")
    if not isinstance(items, list):
        raise ValueError(f"items 非法（须是列表）：{items!r}")
    for it in items:
        if (not isinstance(it, dict) or not isinstance(it.get("service"), str)
                or not isinstance(it.get("fault"), str)):
            raise ValueError(f"items 条目非法（须带 service / fault 字符串）：{it!r}")
    if doc["status"] == S4_OK:
        if not services:
            raise ValueError("status=OK 但 services 为空（没有可问的服务）")
        if [it["service"] for it in items] != services:
            raise ValueError(f"status=OK 但 items 没有按所问服务逐个对应、同序：{[it['service'] for it in items]!r}"
                             f"（所问 {services!r}）")
        if any(not it["fault"].strip() for it in items):
            raise ValueError("status=OK 但有说法为空")
        if pool_services is not None:
            bad = [s for s in services if s not in pool_services]
            if bad:
                raise ValueError(f"status=OK 但所问服务不在第二层候选池内：{bad!r}")
    elif items:
        raise ValueError(f"status={doc['status']} 但 items 非空：{items!r}")
    if (doc["status"] == S4_NO_TOP1) != (not services):
        raise ValueError(f"status={doc['status']} 与 services={services!r} 不一致（只有 S4_NO_TOP1 态 services 为空）")
