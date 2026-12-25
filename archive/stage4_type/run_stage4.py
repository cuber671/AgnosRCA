"""第四层驱动（delta_rca；GT 盲、零系统硬编码；独立一步，不改第三层的提示词与产物）。

做什么：读第二层「只摆事实」表和某一次第三层终榜，对终榜上的每个服务让模型用自己的话说出故障（每案 1 次调用），
另存第四层产物；并合成两种最终输出里的「定位 + 诊断结果」——带故障说法的根因排序（前 5 名服务，逐名配说法）。
只要「定位结果」时不跑本层，直接用第三层产物。

不给故障类型名单：名单等于把答案空间漏给模型。把说法归到标准类型名由评价侧的裁判完成
（delta_rca/eval/stage4_judge.py，另调 LLM，另须授权）。本层调用 LLM，跑批须授权。

用法：
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    no_proxy='*' NO_PROXY='*' .venv/bin/python delta_rca/stage4_type/run_stage4.py \
    --stage2-dir delta_rca/outputs/<第二层目录> --stage3-dir delta_rca/outputs/<第三层终榜目录> \
    --out delta_rca/outputs/<输出目录> --model MiniMax-M3 --effort none --workers 3
跑前体检（零 LLM、不取密钥、不写产物）：加 --dry-run（只报字符数；token 估算与实测汇总在评价侧）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.stage1_nomination.statistical import _guard_out                         # noqa: E402
from delta_rca.stage2_distill.table import TABLE_VIEW                                    # noqa: E402
from delta_rca.stage3_rerank.prompt import DEFAULT_TABLE_ORDER, TABLE_ORDERS            # noqa: E402
from delta_rca.stage3_rerank.run_stage3 import _parse_session_filter                     # noqa: E402
from delta_rca.archive.stage4_type.contract import (                                             # noqa: E402
    MODE, S4_NO_TOP1, S4_OK, SCHEMA, validate_fault,
)
from delta_rca.archive.stage4_type.describe import build_type_call, describe_faults             # noqa: E402
from delta_rca.archive.stage4_type.prompt import UNDETERMINED                                    # noqa: E402


def ranked_services(stage3_rec: dict) -> list[str]:
    """第三层终榜上的服务（按名次）；终榜失败或为空时为空表。"""
    ranking = stage3_rec.get("ranking") or []
    return list(ranking) if stage3_rec.get("status") == "OK" else []


def run_stage4_case(
    stage2_doc: dict,
    stage3_rec: dict,
    *,
    llm_fn,
    model: str = "",
    table_order: str = DEFAULT_TABLE_ORDER,
) -> dict:
    """单案：对终榜上的每个服务让模型说故障（1 次调用）+ 契约校验。GT 盲。
    终榜没有可问的服务时如实记 S4_NO_TOP1、不调用模型；所问服务都必须在第二层候选池内（否则报错、不调用）。"""
    base = {"schema": SCHEMA, "session_id": stage2_doc["session_id"], "mode": MODE, "model": model,
            "table_order": table_order, "table_view": TABLE_VIEW}
    services = ranked_services(stage3_rec)
    if not services:
        doc = {**base, "services": [], "items": [], "status": S4_NO_TOP1, "usage": {},
               "prompt_chars": 0, "table_chars": 0}
    else:
        res = describe_faults(stage2_doc, services, llm_fn, table_order=table_order)
        doc = {**base, "services": services, "items": res["items"], "status": res["status"],
               "usage": res["usage"], "prompt_chars": res["prompt_chars"], "table_chars": res["table_chars"]}
        for opt in ("error", "raw_head"):
            if opt in res:
                doc[opt] = res[opt]
    validate_fault(doc, list(stage2_doc["pool_services"]))
    return doc


def compose_final(stage3_recs: list[dict], stage4_docs: list[dict], *, with_type: bool) -> list[dict]:
    """合成最终输出（确定性代码，不调模型）：
      with_type=False  定位结果：{session_id, ranking, top1}
      with_type=True   定位 + 诊断结果：再加 ranking_with_fault = 排序逐名配说法（第四层没给出时该名的说法为 None）
                       与 fault_status
    带类型时每个案都必须有第四层产物，且第四层所问的服务序列必须等于这份终榜，否则报错。"""
    typed = {d["session_id"]: d for d in stage4_docs}
    out = []
    for rec in stage3_recs:
        ranking = list(rec.get("ranking") or [])
        item = {"session_id": rec["session_id"], "ranking": ranking, "top1": ranking[0] if ranking else None}
        if with_type:
            doc = typed.get(rec["session_id"])
            if doc is None:
                raise ValueError(f"带类型的最终输出缺第四层产物：{rec['session_id']}")
            if doc["services"] != ranking:
                raise ValueError(f"第四层所问的服务序列不是这份终榜：{rec['session_id']}"
                                 f"（所问 {doc['services']!r}，终榜 {ranking!r}）")
            faults = {it["service"]: it["fault"] for it in doc["items"]} if doc["status"] == S4_OK else {}
            item["ranking_with_fault"] = [{"service": s, "fault": faults.get(s)} for s in ranking]
            item["fault_status"] = doc["status"]
        out.append(item)
    return out


def _record(doc: dict) -> dict:
    rec = {
        "session_id": doc["session_id"], "services": doc["services"], "status": doc["status"],
        "items": [{"service": it["service"], "fault": it["fault"], **({"basis": it["basis"]} if "basis" in it else {})}
                  for it in doc["items"]],
        "usage": doc.get("usage") or {}, "prompt_chars": doc.get("prompt_chars", 0),
        "llm_calls": int(doc["status"] != S4_NO_TOP1), "error": doc.get("error"),
    }
    return rec


def _load_stage3(path: Path) -> dict[str, dict]:
    """读第三层终榜的 run_records.jsonl → 案号 → 记录（缺 session_id / status / ranking 的记录直接报错）。"""
    recs_path = path / "run_records.jsonl"
    if not recs_path.exists():
        raise FileNotFoundError(f"第三层目录下没有 run_records.jsonl：{recs_path}")
    out: dict[str, dict] = {}
    for line in recs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        miss = [k for k in ("session_id", "status", "ranking") if k not in rec]
        if miss:
            raise ValueError(f"第三层记录缺字段 {miss}：{rec}")
        out[rec["session_id"]] = rec
    return out


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage2-dir", required=True, help="第二层蒸馏目录（相对仓库根或绝对路径）")
    ap.add_argument("--stage3-dir", required=True, help="第三层终榜目录（读其 run_records.jsonl，逐名发问）")
    ap.add_argument("--out", required=True, help="输出目录（须在 delta_rca/outputs/ 下）")
    ap.add_argument("--model", default="MiniMax-M3")
    ap.add_argument("--effort", default="", help="传给 call_llm；空=端点默认")
    ap.add_argument("--table-order", default=DEFAULT_TABLE_ORDER, choices=TABLE_ORDERS)
    ap.add_argument("--sessions", default="", help="仅跑指定案号（逗号分隔或每行一案号的文件路径）")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="跑前体检：只拼提示词报字符数，不取密钥、不调模型、不写产物")
    a = ap.parse_args(argv)

    s2_dir = _resolve(a.stage2_dir)
    s3_dir = _resolve(a.stage3_dir)
    if not s2_dir.exists():
        raise FileNotFoundError(f"第二层目录不存在：{s2_dir}")
    s3_by_id = _load_stage3(s3_dir)
    out_dir = _guard_out(_resolve(a.out))
    if out_dir.resolve() in (s2_dir.resolve(), s3_dir.resolve()):
        raise ValueError(f"输出目录不能与输入目录相同（会覆盖输入产物）：{out_dir}")

    in_files = sorted(s2_dir.glob("session-*.json"))
    sess_filter = _parse_session_filter(a.sessions)
    if sess_filter is not None:
        in_files = [p for p in in_files if p.stem in sess_filter]
    n_no_s3 = sum(1 for p in in_files if p.stem not in s3_by_id)
    in_files = [p for p in in_files if p.stem in s3_by_id]
    if a.limit:
        in_files = in_files[:a.limit]
    if not in_files:
        raise ValueError(f"{s2_dir} 下没有带第三层终榜记录的 session-*.json（过滤后为空）")

    if a.dry_run:
        prompt_chars = table_chars = n_asked = n_no_rank = n_services = 0
        for p in in_files:
            services = ranked_services(s3_by_id[p.stem])
            if not services:
                n_no_rank += 1
                continue
            call = build_type_call(json.loads(p.read_text(encoding="utf-8")), services, table_order=a.table_order)
            prompt_chars += call["prompt_chars"]
            table_chars += call["table_chars"]
            n_asked += 1
            n_services += len(services)
        print(f"[stage4 体检] {len(in_files)} 案（另有 {n_no_s3} 案没有第三层终榜记录，不跑）：可发问 {n_asked} 案 "
              f"共 {n_services} 个服务位、终榜为空 {n_no_rank}；prompt_chars={prompt_chars}（表 {table_chars}）；"
              f"未取密钥、未调模型、未写产物")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "baselines/zeroshot"))
    import run_zeroshot                                          # 只读复用传输层
    key = run_zeroshot._load_api_key()
    effort = a.effort or None
    llm_fn = lambda p: run_zeroshot.call_llm(p, key, a.model, effort)  # noqa: E731
    model_tag = a.model + ("/" + a.effort if a.effort else "")

    def run_one(p: Path) -> dict:
        return run_stage4_case(json.loads(p.read_text(encoding="utf-8")), s3_by_id[p.stem],
                               llm_fn=llm_fn, model=model_tag, table_order=a.table_order)

    todo = [p for p in in_files if not (a.resume and (out_dir / p.name).exists())]
    t0 = time.time()
    docs = []
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = [ex.submit(run_one, p) for p in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            doc = fut.result()
            docs.append(doc)
            (out_dir / (doc["session_id"] + ".json")).write_text(
                json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
            # 进度行只带状态与条数，不带说法：看日志的人不会因此逐案读到模型输出
            print(f"[stage4] {i}/{len(todo)} {doc['session_id']} st={doc['status']} items={len(doc['items'])} "
                  f"in={(doc.get('usage') or {}).get('in', 0)}", flush=True)

    if a.resume:
        allowed = {p.stem for p in in_files}
        docs = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(out_dir.glob("session-*.json")) if p.stem in allowed]
    else:
        docs.sort(key=lambda d: d["session_id"])

    recs = [_record(d) for d in docs]
    (out_dir / "run_records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    final = compose_final([s3_by_id[d["session_id"]] for d in docs], docs, with_type=True)
    (out_dir / "final_records.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in final), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({
        "stage2_dir": a.stage2_dir, "stage3_dir": a.stage3_dir, "model": model_tag,
        "table_order": a.table_order, "table_view": TABLE_VIEW, "n": len(recs),
        "n_without_stage3": n_no_s3, "elapsed_s": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    st_cnt = Counter(r["status"] for r in recs)
    used = [r["usage"] for r in recs if r.get("usage")]
    in_sum = sum(u.get("in", 0) for u in used)
    out_sum = sum(u.get("out", 0) for u in used)
    n_items = sum(len(r["items"]) for r in recs)
    n_und = sum(1 for r in recs for it in r["items"] if it["fault"] == UNDETERMINED)
    print(f"\n[stage4] 完成：{len(recs)} 案，用时 {time.time()-t0:.1f}s；状态 {dict(st_cnt)}；"
          f"说法 {n_items} 条（其中 undetermined {n_und}）；总 token in={in_sum} out={out_sum}；产物在 {out_dir}")


if __name__ == "__main__":
    main()
