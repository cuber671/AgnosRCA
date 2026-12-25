"""第三层驱动·归档版（历史实验线驱动；现役驱动见 delta_rca/stage3_rerank/run_stage3.py）。

第三层拆成两步，各存各的产物：
  - coarse     : 初排——读全表，给表内每一个候选一个初步顺位 + 一句事实（只排序、不淘汰；1 次调用）；交卷时再取前 k。
                 产物契约 delta_rca.stage3.shortlist@v2（名单 = 表内全部候选的完整排列），评测口径 = 名单覆盖 / 初步顺位
                 前 1 / 前 3 / 前 k 覆盖（archive/coarse_eval.py）；批 delta-coarse-nocut 之前砍到 k 行的 v1 存档被精排类模式拒绝
  - fine       : 精排——读初排存档，只在名单内定最终名次（纠偏而非重洗；1 次调用）；榜的长度 = 名单人数；
                 产物契约 delta_rca.stage3.fine@v1，评测口径 = AC@1 / AC@3 + 挽回 / 误杀配对（archive/fine_eval.py）
  - llm        : 全量一次过堂 LLM 对比重排（无补查）——终榜
  - probed_llm : 全量 LLM，每案由模型自主决定直接输出终榜（1 次调用）或点单 1~2 个探针后再判（2 次调用）
  - menu_llm   : 全量 LLM，先看补查菜单点名要看内部状态的候选（可一个不点），再出终榜
                 （每案 2 次调用；补查块取自第二层产物里的按需事实，不查 Prom / ES）
  - fine_menu  : 两步主线——粗选带点名（全表 → 名单 + 入选事实 + 点名名单内候选，1 次调用），
                 精排带补查块（名单内定最终名次，第 2 次调用）；AC@5 由粗选锁定
  - hypo_fine  : 因果假设精排——读粗选存档，只在名单内定最终名次；榜前先写逐候选的因果角色假设
                 （source / dragged / minor / contested）与三维横向对比，再做纠偏（1 次调用；纯表内、不补查）；
                 产物契约 delta_rca.stage3.hypo_fine@v1，评测口径同精排 + 角色假设摆事实（archive/hypo_fine_eval.py）
  - gap_fine   : 先出榜后补缺口——读粗选存档，只在名单内定最终名次；第 1 次调用只凭表出榜并在榜后写缺口
                 （哪两个候选的先后表里定不下来）与补查请求，没有缺口即结束；有则按硬预算取表里没有的事实
                 （日志 / 调用边走探针，节点自身状态取自第二层产物的按需事实），第 2 次调用逐条对位后再出终榜
                 （至多 2 次调用）；产物契约 delta_rca.stage3.gap_fine@v1，评测口径 = archive/gap_fine_eval.py
  - causal_fine: 因果对位精排——读初排存档，只在名单内定最终名次；每案至多 2 次调用，顺序不可反。
                 第 1 次只凭表：先出榜，再给终榜前 k 名写因果定位（自身变化驱动 / 被另一个候选拖累 / 表里定不下来），
                 对定不下来的那几对写缺口并按硬预算补查表里没有的事实（日志 / 调用边走探针，节点自身状态取自
                 第二层产物的按需事实）；没有定不下来的就结束。有补查则第 2 次先逐条核对、后出终榜、最后重写定位，
                 只在事实定下来的那一对之间换位。判读原则 = 两条共用读法 + 三组因果对照 + 只做局部换位的克制纠偏；
                 产物契约 delta_rca.stage3.causal_fine@v1，评测口径 = archive/causal_fine_eval.py

输入是第二层的「只摆事实」表（每候选一行、无判决词、按入池先后排）；精排另读初排存档。零 LLM 对照打分器、候选分档与
门控均已删除。--mode 必须显式给出（各模式都会调用 LLM，跑批须授权）。

用法：
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    no_proxy='*' NO_PROXY='*' .venv/bin/python delta_rca/archive/run_stage3_legacy.py \
    --stage2-dir delta_rca/outputs/stage2_m3_gen_v2 \
    --out delta_rca/outputs/stage3_m3_gen_v2_probed --mode probed_llm --model MiniMax-M3 --workers 3
  # 精排：吃初排存档（第二层目录取初排存档里记录的那个，也可用 --stage2-dir 显式给出同一个目录）
  ... run_stage3_legacy.py --coarse-dir delta_rca/outputs/<初排目录> \
    --out delta_rca/outputs/<精排目录> --mode fine --model MiniMax-M3 --effort none --workers 3
  # 因果对位精排：同样吃初排存档；补查走 ES 只读探针（日志 / 调用边）。单变量对照纯精排——同一份名单、同一批行文
  ... run_stage3_legacy.py --coarse-dir delta_rca/outputs/<初排目录> \
    --out delta_rca/outputs/<目录> --mode causal_fine --model MiniMax-M3 --effort none --workers 3
  # 因果假设精排：同样吃初排存档（单变量对照纯精排——同一份名单、同一批行文）
  ... run_stage3_legacy.py --coarse-dir delta_rca/outputs/<初排目录> \
    --out delta_rca/outputs/<目录> --mode hypo_fine --model MiniMax-M3 --effort none --workers 3
  # 先出榜后补缺口：同样吃初排存档；补查走 ES 只读探针（日志 / 调用边）
  ... run_stage3_legacy.py --coarse-dir delta_rca/outputs/<初排目录> \
    --out delta_rca/outputs/<目录> --mode gap_fine --model MiniMax-M3 --effort none --workers 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                        # noqa: E402
from delta_rca.policy import DEFAULT_GUARDRAILS                                   # noqa: E402
from delta_rca.stage1_nomination.statistical import _guard_out                    # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, build_es_client            # noqa: E402
from delta_rca.stage2_distill.table import TABLE_VIEW                             # noqa: E402
from delta_rca.archive.causal_fine import (                                          # noqa: E402
    CAUSAL_FINE_MODE, causal_fine_doc, rerank_causal_fine_llm,
)
from delta_rca.archive.coarse import select_coarse_llm, shortlist_doc                  # noqa: E402
from delta_rca.stage3_rerank.contract import (                                       # noqa: E402
    SCHEMA, VALID_MODES, validate_causal_fine, validate_fine, validate_fine_menu, validate_gap_fine,
    validate_hypo_fine, validate_ranking, validate_shortlist,
)
from delta_rca.archive.fine import fine_doc, rerank_fine_llm                          # noqa: E402
from delta_rca.archive.fine_menu import FINE_MENU_MODE, fine_menu_doc, rerank_fine_menu_llm        # noqa: E402
from delta_rca.archive.gap_fine import (                                             # noqa: E402
    GAP_FINE_MODE, gap_fine_doc, rerank_gap_fine_llm, require_environment,
)
from delta_rca.archive.hypo_fine import HYPO_FINE_MODE, hypo_fine_doc, rerank_hypo_fine_llm        # noqa: E402
from delta_rca.stage3_rerank.menu_rerank import MENU_MODE, rerank_menu_llm                  # noqa: E402
from delta_rca.stage3_rerank.probed_rerank import rerank_probed_llm               # noqa: E402
from delta_rca.stage3_rerank.probes import PROBE_VIEW, ProbeContext               # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                      # noqa: E402
    DEFAULT_PROMPT_VARIANT, DEFAULT_TABLE_ORDER, PROMPT_VARIANTS, TABLE_ORDERS,
)
from delta_rca.stage3_rerank.rerank import rerank_llm                             # noqa: E402

LLM_MODES = ("llm", "probed_llm", "menu_llm", "coarse", "fine", "fine_menu", HYPO_FINE_MODE, GAP_FINE_MODE, CAUSAL_FINE_MODE)
PROBE_MODES = ("probed_llm",)
MENU_MODES = (MENU_MODE, FINE_MENU_MODE)
SHORTLIST_MODES = ("coarse",)
FINE_MODES = ("fine",)                     # 纯精排；HYPO_FINE_MODES = 因果假设精排；GAP_FINE_MODES = 先出榜后补缺口
HYPO_FINE_MODES = (HYPO_FINE_MODE,)        # CAUSAL_FINE_MODES = 因果对位精排（四个都读初排存档，产物契约各管各的）
GAP_FINE_MODES = (GAP_FINE_MODE,)
CAUSAL_FINE_MODES = (CAUSAL_FINE_MODE,)
READER_MODES = FINE_MODES + HYPO_FINE_MODES + GAP_FINE_MODES + CAUSAL_FINE_MODES      # 读初排存档、只在名单内定名次的模式


def run_stage3_case(
    stage2_doc: dict,
    *,
    mode: str,
    llm_fn=None,
    probe_ctx: ProbeContext | None = None,
    coarse_doc: dict | None = None,
    model: str = "",
    k: int = 5,
    variant: str = DEFAULT_PROMPT_VARIANT,
    table_order: str = DEFAULT_TABLE_ORDER,
    adapter=None,
) -> dict:
    """单案第三层重排 + 契约校验。GT 盲。表 = 第二层「只摆事实」表（唯一实现，无显示规则开关）；
    mode=fine / hypo_fine / gap_fine / causal_fine 另需初排存档文档 coarse_doc（k 取自它），只在名单内定名次；
    mode=gap_fine 另需 probe_ctx（日志 / 调用边探针取数）与适配器（节点自身状态；空 = 默认适配器）；
    mode=menu_llm 另需适配器（菜单从目录渲染；空 = 默认适配器）。"""
    if mode == "llm":
        if llm_fn is None:
            raise ValueError("mode=llm 必须提供 llm_fn")
        res = rerank_llm(stage2_doc, llm_fn, k=k, variant=variant, table_order=table_order)
        doc = {
            "schema": SCHEMA, "session_id": stage2_doc["session_id"],
            "mode": "llm", "model": model, "k": k,
            "variant": variant, "table_order": table_order, "table_view": TABLE_VIEW,
            "pool_services": list(stage2_doc["pool_services"]),
            "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
            "ranking": res["ranking"], "status": res["status"],
            "usage": res["usage"], "prompt_chars": res["prompt_chars"],
            "table_chars": res["table_chars"],
        }
        for opt in ("reason", "error", "raw_head"):
            if opt in res:
                doc[opt] = res[opt]
    elif mode == "probed_llm":
        if llm_fn is None or probe_ctx is None:
            raise ValueError("mode=probed_llm 必须提供 llm_fn 与 probe_ctx")
        res = rerank_probed_llm(
            stage2_doc, llm_fn, probe_ctx, k=k, variant=variant, table_order=table_order,
        )
        doc = {
            "schema": SCHEMA, "session_id": stage2_doc["session_id"],
            "mode": "probed_llm", "model": model, "k": k,
            "variant": variant, "table_order": table_order, "table_view": TABLE_VIEW,
            "probe_view": res["probe_view"],
            "pool_services": list(stage2_doc["pool_services"]),
            "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
            "ranking": res["ranking"], "status": res["status"],
            "usage": res["usage"], "prompt_chars": res.get("prompt_chars", 0),
            "table_chars": res.get("table_chars", 0),
            "probed": res["probed"], "probe_calls": res["probe_calls"],
            "llm_calls": res["llm_calls"],
        }
        for opt in ("reason", "error", "raw_head", "probe_chars"):
            if opt in res:
                doc[opt] = res[opt]
    elif mode == MENU_MODE:
        if llm_fn is None:
            raise ValueError("mode=menu_llm 必须提供 llm_fn")
        res = rerank_menu_llm(stage2_doc, llm_fn, k=k, variant=variant, table_order=table_order, adapter=adapter)
        doc = {
            "schema": SCHEMA, "session_id": stage2_doc["session_id"],
            "mode": MENU_MODE, "model": model, "k": k,
            "variant": variant, "table_order": table_order, "table_view": TABLE_VIEW,
            "pool_services": list(stage2_doc["pool_services"]),
            "stage1_prior_order": list(stage2_doc.get("stage1_prior_order") or []),
            "requests": res["requests"], "ranking": res["ranking"], "status": res["status"],
            "usage": res["usage"], "prompt_chars": res["prompt_chars"],
            "table_chars": res["table_chars"], "menu_chars": res["menu_chars"],
            "supplement_chars": res["supplement_chars"], "request_trace": res["request_trace"],
            "rejected_requests": res["rejected_requests"], "llm_calls": res["llm_calls"],
        }
        for opt in ("open", "reason", "error", "raw_head"):
            if opt in res:
                doc[opt] = res[opt]
    elif mode == "coarse":
        if llm_fn is None:
            raise ValueError("mode=coarse 必须提供 llm_fn")
        res = select_coarse_llm(stage2_doc, llm_fn, k=k, table_order=table_order)
        doc = shortlist_doc(stage2_doc, res, model=model, k=k)
    elif mode == "fine":
        if llm_fn is None or coarse_doc is None:
            raise ValueError("mode=fine 必须提供 llm_fn 与 coarse_doc（粗选存档文档）")
        doc = fine_doc(stage2_doc, rerank_fine_llm(stage2_doc, coarse_doc, llm_fn), model=model)
    elif mode == HYPO_FINE_MODE:
        if llm_fn is None or coarse_doc is None:
            raise ValueError("mode=hypo_fine 必须提供 llm_fn 与 coarse_doc（粗选存档文档）")
        doc = hypo_fine_doc(stage2_doc, rerank_hypo_fine_llm(stage2_doc, coarse_doc, llm_fn), model=model)
    elif mode == GAP_FINE_MODE:
        if llm_fn is None or coarse_doc is None:
            raise ValueError("mode=gap_fine 必须提供 llm_fn 与 coarse_doc（粗选存档文档）")
        doc = gap_fine_doc(stage2_doc, rerank_gap_fine_llm(stage2_doc, coarse_doc, llm_fn, probe_ctx=probe_ctx,
                                                           adapter=adapter), model=model)
    elif mode == CAUSAL_FINE_MODE:
        if llm_fn is None or coarse_doc is None:
            raise ValueError("mode=causal_fine 必须提供 llm_fn 与 coarse_doc（初排存档文档）")
        doc = causal_fine_doc(stage2_doc, rerank_causal_fine_llm(stage2_doc, coarse_doc, llm_fn, probe_ctx=probe_ctx,
                                                                 adapter=adapter), model=model)
    elif mode == FINE_MENU_MODE:
        if llm_fn is None:
            raise ValueError("mode=fine_menu 必须提供 llm_fn")
        res = rerank_fine_menu_llm(stage2_doc, llm_fn, k=k, table_order=table_order, adapter=adapter)
        doc = fine_menu_doc(stage2_doc, res, model=model, k=k)
    else:
        raise ValueError(f"未知 mode：{mode!r}（可选 {sorted(VALID_MODES)}；零 LLM 对照打分器已删除）")
    validator = (validate_shortlist if mode in SHORTLIST_MODES
                 else validate_fine if mode in FINE_MODES
                 else validate_hypo_fine if mode == HYPO_FINE_MODE
                 else validate_gap_fine if mode == GAP_FINE_MODE
                 else validate_causal_fine if mode == CAUSAL_FINE_MODE
                 else validate_fine_menu if mode == FINE_MENU_MODE
                 else validate_ranking)
    validator(doc, stage2_doc["pool_services"])
    return doc


def _positions_changed(before: list, after: list) -> int:
    """两份等长的榜之间换了人的位置数（榜为空或不是等长排列时记 0）。只数、不判。"""
    return sum(1 for a, b in zip(before, after) if a != b) if before and len(before) == len(after) else 0


def _record(doc: dict) -> dict:
    rec = {
        "session_id": doc["session_id"], "mode": doc["mode"], "model": doc["model"],
        "status": doc["status"], "k": doc["k"], "pool_size": len(doc["pool_services"]),
        "pool_services": doc["pool_services"], "usage": doc.get("usage") or {},
        "prompt_chars": doc.get("prompt_chars", 0), "error": doc.get("error"),
    }
    if doc["mode"] in SHORTLIST_MODES:
        rec["shortlist"] = doc["shortlist"]                     # 表内全部候选的初步顺位（只排序、不淘汰）
        rec["table_services"] = doc["table_services"]
        rec["appended"] = doc["appended"]                       # 模型漏排、由代码补在末尾的候选
        rec["n_appended"] = len(doc["appended"])
        rec["n_unknown"] = len(doc["repair"]["unknown"])
        rec["n_duplicates"] = int(doc["repair"]["duplicates"])
        rec["llm_calls"] = 1
    elif doc["mode"] in FINE_MODES or doc["mode"] in HYPO_FINE_MODES:
        rec["shortlist"] = doc["shortlist"]                      # 初步顺位（粗选名单），配对评价用
        rec["ranking"] = doc["ranking"]
        rec["llm_calls"] = doc["llm_calls"]
    elif doc["mode"] in GAP_FINE_MODES or doc["mode"] in CAUSAL_FINE_MODES:
        rec.update(
            shortlist=doc["shortlist"], initial_ranking=doc["initial_ranking"], ranking=doc["ranking"],
            llm_calls=doc["llm_calls"], n_gaps=len(doc["gaps"]), n_requests=len(doc["requests"]),
            n_rejected=len(doc["rejected_requests"]), n_unavailable=sum(1 for f in doc["facts"] if f["status"] != "ok"),
            n_ok=sum(1 for f in doc["facts"] if f["status"] == "ok"), supplemented=doc["supplemented"],
            step2_status=doc["step2_status"], tools=list(dict.fromkeys(f["tool"] for f in doc["facts"])),
        )
        if doc["mode"] in CAUSAL_FINE_MODES:                          # 榜后因果定位（各自那份榜的前 k 名：关系 + 一句话依据 / 缺口）
            rel = {c["service"]: c["relation"] for c in doc["causal"]}
            rel0 = {c["service"]: c["relation"] for c in doc["initial_causal"]}
            rec.update(
                initial_causal=doc["initial_causal"], causal=doc["causal"], causal_expected=doc["causal_expected"],
                n_initial_causal=len(doc["initial_causal"]), n_causal=len(doc["causal"]),
                n_dropped=len(doc["causal_dropped"]),
                n_moved_initial=_positions_changed(doc["shortlist"], doc["initial_ranking"]),   # 初步顺位 → 只凭表的榜
                n_moved_final=_positions_changed(doc["initial_ranking"], doc["ranking"]),       # 只凭表的榜 → 终榜
                initial_top1_relation=rel0.get(doc["initial_ranking"][0]) if doc["initial_ranking"] else None,
                top1_relation=rel.get(doc["ranking"][0]) if doc["ranking"] else None,
                n_overreach=int(doc["step2_status"] == "S3_OVERREACH"),       # 第 2 步换了不该换的位置、被拒：按只凭表的榜计
            )
    elif doc["mode"] == FINE_MENU_MODE:
        rec["shortlist"] = doc["shortlist"]                      # 初步顺位（粗选名单），配对评价用
        rec["ranking"] = doc["ranking"]
        rec["requests"] = doc.get("requests") or []
        rec["n_requests"] = len(doc.get("requests") or ())
        rec["supplement_chars"] = doc.get("supplement_chars", 0)
        rec["llm_calls"] = doc.get("llm_calls", 0)
    else:
        rec["ranking"] = doc["ranking"]
    if doc["mode"] in PROBE_MODES:
        rec["probed"] = doc.get("probed", False)
        rec["llm_calls"] = doc.get("llm_calls", 0)
        rec["n_probes"] = len(doc.get("probe_calls") or ())
    elif doc["mode"] in MENU_MODES:
        rec["requests"] = doc.get("requests") or []
        rec["n_requests"] = len(doc.get("requests") or ())
        rec["supplement_chars"] = doc.get("supplement_chars", 0)
        rec["llm_calls"] = doc.get("llm_calls", 0)
    elif doc["mode"] == "llm":
        rec["llm_calls"] = 1
    return rec


def _parse_session_filter(spec: str) -> set[str] | None:
    if not spec:
        return None
    p = Path(spec)
    if p.exists() and p.is_file():
        return {l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
    return {x.strip() for x in spec.split(",") if x.strip()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage2-dir", default="",
                    help="第二层蒸馏目录（相对仓库根）；读初排存档的模式（fine / hypo_fine / gap_fine / causal_fine）以外必填，"
                         "可省略（取初排存档记录的目录）")
    ap.add_argument("--coarse-dir", default="",
                    help="初排产物目录（相对仓库根）；--mode fine / hypo_fine / gap_fine / causal_fine 必填："
                         "精排只在该名单内定名次")
    ap.add_argument("--out", required=True, help="输出目录（须在 delta_rca/outputs/ 下）")
    ap.add_argument(
        "--mode", required=True, choices=sorted(VALID_MODES),
        help="coarse=初排（读全表，给表内每个候选一个初步顺位；只排序、不淘汰）；"
             "fine=精排（读 --coarse-dir 的名单，纠偏而非重洗）；"
             "llm=全量一次过堂终榜；probed_llm=全量 LLM 自主决定直判或单轮补查；"
             "menu_llm=全量 LLM 先看菜单点名补查运行时状态再出终榜；"
             "hypo_fine=因果假设精排（读 --coarse-dir 的名单，榜前先写逐候选角色假设与三维对比，纯表内）；"
             "gap_fine=先出榜后补缺口（读 --coarse-dir 的名单；榜后写缺口、按硬预算补查表里没有的事实、对位后再出榜）；"
             "causal_fine=因果对位精排（读 --coarse-dir 的名单；先出榜，榜后给前 k 名标关系，定不下来的补查、"
             "对位后实锤才换位；两条共用读法 + 三组因果对照 + 只做局部换位）；"
             "fine_menu=两步主线：粗选带点名→精排带补查（各模式都会调用 LLM，跑批须授权）",
    )
    ap.add_argument("--model", default="MiniMax-M3")
    ap.add_argument("--effort", default="", help="传给 call_llm；空=端点默认")
    ap.add_argument("--variant", default=DEFAULT_PROMPT_VARIANT, choices=PROMPT_VARIANTS)
    ap.add_argument("--table-order", default=DEFAULT_TABLE_ORDER, choices=TABLE_ORDERS)
    ap.add_argument("--adapter", default="", help="外部系统适配器 YAML（补查 / 点名补查 / 先出榜后补缺口 / 因果对位精排模式用；空=默认）")
    ap.add_argument("--prom-endpoint", default="")
    ap.add_argument("--sessions", default="", help="仅跑指定案号（逗号分隔或每行一案号的文件路径）")
    ap.add_argument("--k", type=int, default=DEFAULT_GUARDRAILS.top_k)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    if (a.mode in READER_MODES) != bool(a.coarse_dir):
        ap.error("--coarse-dir 只用于 --mode fine / hypo_fine / gap_fine / causal_fine，且这四个模式必须给出 --coarse-dir"
                 "（初排产物目录）")
    coarse_dir = coarse_cfg = None
    if a.coarse_dir:
        coarse_dir = ROOT / a.coarse_dir
        if not (coarse_dir / "config.json").exists():
            raise FileNotFoundError(f"粗选目录不存在或缺 config.json：{coarse_dir}")
        coarse_cfg = json.loads((coarse_dir / "config.json").read_text(encoding="utf-8"))
        if coarse_cfg.get("mode") != "coarse":
            raise ValueError(f"{a.coarse_dir} 不是粗选产物（mode={coarse_cfg.get('mode')!r}）")
        if not a.stage2_dir:
            a.stage2_dir = coarse_cfg.get("stage2_dir") or ""
        elif a.stage2_dir != coarse_cfg.get("stage2_dir"):
            raise ValueError(f"--stage2-dir {a.stage2_dir!r} 与粗选存档记录的第二层目录 "
                             f"{coarse_cfg.get('stage2_dir')!r} 不一致（精排行文须与粗选看到的表同源）")
    if not a.stage2_dir:
        ap.error("需要 --stage2-dir（或改用 --mode fine / hypo_fine / causal_fine --coarse-dir <初排目录>）")
    s2_dir = ROOT / a.stage2_dir
    if not s2_dir.exists():
        raise FileNotFoundError(f"第二层目录不存在：{s2_dir}")
    out_dir = _guard_out(ROOT / a.out)
    for src in (s2_dir, coarse_dir):
        if src is not None and out_dir.resolve() == src.resolve():
            raise ValueError(f"输出目录不能与输入目录相同（会覆盖输入产物）：{out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    in_files = sorted((coarse_dir or s2_dir).glob("session-*.json"))
    sess_filter = _parse_session_filter(a.sessions)
    if sess_filter is not None:
        in_files = [p for p in in_files if p.stem in sess_filter]
    if a.limit:
        in_files = in_files[:a.limit]
    if not in_files:
        raise ValueError(f"{coarse_dir or s2_dir} 下无匹配的 session-*.json")

    sys.path.insert(0, str(ROOT / "baselines/zeroshot"))
    import run_zeroshot                                          # 只读复用传输层
    key = run_zeroshot._load_api_key()
    effort = a.effort or None
    llm_fn = lambda p: run_zeroshot.call_llm(p, key, a.model, effort)  # noqa: E731
    model_tag = a.model + ("/" + a.effort if a.effort else "")

    adp = members = roles = deps = prom = es = None
    if a.mode in MENU_MODES:
        adp = load_adapter(a.adapter or None)
    if a.mode in PROBE_MODES or a.mode in GAP_FINE_MODES or a.mode in CAUSAL_FINE_MODES:   # 要取数的模式：适配器 + 只读数据源
        adp = load_adapter(a.adapter or None)
        members, roles, _, deps = adp.load_inventory()
        prom = PromClient(a.prom_endpoint or adp.prom_endpoint)
        es = build_es_client()

    todo = [p for p in in_files if not (a.resume and (out_dir / p.name).exists())]
    t0 = time.time()

    def work(p: Path) -> dict:
        s2_doc = json.loads(p.read_text(encoding="utf-8"))
        coarse_doc = pctx = None
        if a.mode in READER_MODES:
            coarse_doc, s2_path = s2_doc, s2_dir / p.name      # 精排一案两份输入：粗选存档 + 同案第二层产物（行文出处）
            if not s2_path.exists():
                raise FileNotFoundError(f"精排需要同案第二层产物：{s2_path}")
            s2_doc = json.loads(s2_path.read_text(encoding="utf-8"))
        if a.mode in PROBE_MODES or a.mode in GAP_FINE_MODES or a.mode in CAUSAL_FINE_MODES:
            pctx = ProbeContext(
                session_id=s2_doc["session_id"],
                window=s2_doc["window"], baseline_window=s2_doc["baseline_window"],
                pool_services=s2_doc["pool_services"], members=members, roles=roles,
                dependencies=deps, prom=prom, es=es, stage2_doc=s2_doc, adapter=adp,
            )
        doc = run_stage3_case(
            s2_doc, mode=a.mode, llm_fn=llm_fn, probe_ctx=pctx, coarse_doc=coarse_doc, model=model_tag,
            k=a.k, variant=a.variant, table_order=a.table_order, adapter=adp,
        )
        (out_dir / p.name).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        return doc

    docs = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            futs = [ex.submit(work, p) for p in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                doc = fut.result()
                docs.append(doc)
                top = (doc.get("ranking") or doc.get("shortlist") or [])[:3]
                extra = (
                    f" probed={int(doc['probed'])}({len(doc.get('probe_calls') or ())})"
                    if a.mode in PROBE_MODES else ""
                )
                if a.mode in GAP_FINE_MODES or a.mode in CAUSAL_FINE_MODES:
                    extra = (f" gaps={len(doc['gaps'])} req={len(doc['requests'])} ok={sum(1 for f in doc['facts'] if f['status'] == 'ok')}"
                             f"/{len(doc['facts'])} step2={doc['step2_status']}")
                if a.mode in MENU_MODES:
                    extra = f" requests={[r['service'] for r in doc.get('requests') or ()]}"
                print(f"[stage3] {i}/{len(todo)} {doc['session_id']} st={doc['status']} "
                      f"top3={top} in={(doc.get('usage') or {}).get('in', 0)}{extra}", flush=True)
    finally:
        if es is not None:
            es.close()

    if a.resume:
        allowed = {p.name for p in in_files}
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("session-*.json")) if p.name in allowed]
    else:
        docs.sort(key=lambda d: d["session_id"])

    recs = [_record(d) for d in docs]
    (out_dir / "run_records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8"
    )
    (out_dir / "config.json").write_text(json.dumps({
        "stage2_dir": a.stage2_dir, "coarse_dir": a.coarse_dir, "mode": a.mode, "model": model_tag,
        "variant": a.variant, "table_order": a.table_order, "table_view": TABLE_VIEW,
        "probe_view": PROBE_VIEW,
        "k": docs[0]["k"] if a.mode in READER_MODES and docs else a.k, "n": len(recs),
        "elapsed_s": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    st_cnt = {}
    for r in recs:
        st_cnt[r["status"]] = st_cnt.get(r["status"], 0) + 1
    used = [r["usage"] for r in recs if r.get("usage")]
    in_sum = sum(u.get("in", 0) for u in used)
    out_sum = sum(u.get("out", 0) for u in used)
    pchars_sum = sum(int(r.get("prompt_chars") or 0) for r in recs)
    calls_sum = sum(int(r.get("llm_calls") or 0) for r in recs)
    p_info = ""
    if a.mode in SHORTLIST_MODES:
        with_reason = sum(1 for r in recs if (json.loads((out_dir / f"{r['session_id']}.json").read_text(encoding="utf-8")).get("reasons") or {}))
        n_app = sum(1 for r in recs if r.get("n_appended"))
        n_app_svc = sum(int(r.get("n_appended") or 0) for r in recs)
        n_malformed = sum(1 for r in recs if r.get("n_unknown") or r.get("n_duplicates"))
        n_rows = sum(len(r.get("table_services") or ()) for r in recs)
        p_info = (f"；名单 = 表内全部候选的初步顺位（不淘汰，交卷取前 {a.k}），均 {n_rows / max(1, len(recs)):.1f} 人；"
                  f"带事实的 {with_reason}/{len(recs)} 案；模型漏排由代码补在末尾的 {n_app} 案 {n_app_svc} 人、"
                  f"写了表外名字或重复的 {n_malformed} 案（评测用 archive/coarse_eval.py）")
    if a.mode in FINE_MODES:
        p_info = (f"；精排产物 = 名单内的最终名次（初步顺位见 shortlist，榜的长度 = 名单人数、交卷取前 {a.k}），"
                  "评测用 archive/fine_eval.py")
    if a.mode in HYPO_FINE_MODES:
        p_info = "；因果假设精排产物 = 名单内的最终名次 + 逐候选角色假设 + 三维对比（初步顺位见 shortlist），评测用 archive/hypo_fine_eval.py"
    if a.mode in GAP_FINE_MODES or a.mode in CAUSAL_FINE_MODES:
        n_gap = sum(1 for r in recs if r.get("n_gaps"))
        n_req = sum(1 for r in recs if r.get("supplemented"))
        n_fall = sum(1 for r in recs if r.get("step2_status") in ("S3_CALL_FAILED", "S3_PARSE_FAILED"))
        n_ok = sum(int(r.get("n_ok") or 0) for r in recs)
        n_unav = sum(int(r.get("n_unavailable") or 0) for r in recs)
        tools = Counter(t for r in recs for t in r.get("tools") or ())
        p_info = (f"；写缺口 {n_gap}/{len(recs)} 案，发起补查 {n_req}/{len(recs)} 案、共 {n_ok + n_unav} 条"
                  f"（取到 {n_ok}、取不到 {n_unav}、丢弃 {sum(int(r.get('n_rejected') or 0) for r in recs)}；"
                  f"按工具 {dict(tools)}）；第 2 步失败沿用表内榜 {n_fall} 案")
    if a.mode in GAP_FINE_MODES:
        p_info += f"（总 LLM 调用 {calls_sum} 次，评测用 archive/gap_fine_eval.py）"
    if a.mode in CAUSAL_FINE_MODES:
        n_exp = sum(int(r.get("causal_expected") or 0) for r in recs)
        rels = Counter(c["relation"] for r in recs for c in r.get("causal") or ())
        rels0 = Counter(c["relation"] for r in recs for c in r.get("initial_causal") or ())
        p_info += (f"；榜后因果定位：只凭表 {sum(int(r.get('n_initial_causal') or 0) for r in recs)}/{n_exp} 条"
                   f"（按关系 {dict(rels0)}）、终榜 {sum(int(r.get('n_causal') or 0) for r in recs)}/{n_exp} 条"
                   f"（按关系 {dict(rels)}）、丢弃 {sum(int(r.get('n_dropped') or 0) for r in recs)} 条；"
                   f"第 2 步越界换位被拒、按只凭表的榜计 {sum(int(r.get('n_overreach') or 0) for r in recs)} 案"
                   f"（总 LLM 调用 {calls_sum} 次，评测用 archive/causal_fine_eval.py）")
    if a.mode == FINE_MENU_MODE:
        n_req = sum(1 for r in recs if r.get("n_requests"))
        p_info = (f"；点名补查 {n_req}/{len(recs)} 案，共 {sum(int(r.get('n_requests') or 0) for r in recs)} 条"
                  f"；粗选名单 → 精排终榜（总 LLM 调用 {calls_sum} 次，评测用 archive/fine_menu_eval.py）")
    elif a.mode == MENU_MODE:
        n_req = sum(1 for r in recs if r.get("n_requests"))
        p_info = (f"；点名补查 {n_req}/{len(recs)} 案，共 {sum(int(r.get('n_requests') or 0) for r in recs)} 条"
                  f"（总 LLM 调用 {calls_sum} 次；终榜全部由 LLM 给出）")
    if a.mode in PROBE_MODES:
        np_ = sum(1 for r in recs if r.get("probed"))
        nd_ = len(recs) - np_
        p_info = (f"；模型直判 {nd_}/{len(recs)}，自主补查 {np_}/{len(recs)}"
                  f"（总 LLM 调用 {calls_sum} 次；终榜全部由 LLM 给出）")
    print(f"\n[stage3] 完成：{len(recs)} 案，用时 {time.time()-t0:.1f}s；状态 {st_cnt}{p_info}；"
          f"总 token in={in_sum} out={out_sum}（prompt_chars={pchars_sum}）；产物在 {out_dir}")
    if a.mode in GAP_FINE_MODES or a.mode in CAUSAL_FINE_MODES:
        n_unav = sum(int(r.get("n_unavailable") or 0) for r in recs)
        require_environment(n_unav, n_unav + sum(int(r.get("n_ok") or 0) for r in recs))


if __name__ == "__main__":
    main()
