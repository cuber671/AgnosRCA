"""第四层说法的裁判（delta_rca/eval；盲判；类型目录 = 标签信息，只在评价侧；调用 LLM，跑批须授权）。

裁判只做一件事：把模型自己写的故障说法归到标准类型名之一，或答 NONE。
- 盲判：提示词里只有编号的说法和类型目录，没有服务名、没有事实表、没有真因。拿着标准答案问「像不像」
  会系统性偏松（同一句模糊说法换一个真因也能判对），所以裁判不知道答案，归完由判分脚本去比（stage4_eval.py）。
- 只认说法里写了的：不替它补充原因和机制；类型通俗写法里的数字只是例子；太笼统或都对不上答 NONE。
- 每案每遍一次调用：一份终榜上的说法合在一条提示词里、逐条独立判（按编号归位）；已知边界 = 同案多条说法
  同屏可能互相影响，提示词里明写「别的说法不是它的证据」，冒烟预注册了「第 1 名单独判是否同标」的核对。
- 默认判两遍、逐遍入档（验稳定性）；不可用的说法（undetermined）不进提示词；整案没有可用说法
  （第四层调用失败 / 解析失败 / 载体违规）时不调用模型，直接记 NONE 并标明原因。
怎么读两遍、「都对才算对」怎么合，都在判分脚本里，本模块不判对错。

LLM 客户端注入（llm_fn(prompt) -> (text, usage)），本模块不绑端点。裁判模型须与被评的第四层模型不同一家
（同一家会偏袒自己的说法、犯同一种错）。提示词冻结后才跑批。

用法（裁判用 DS，第四层用 M3；端点经环境变量指定）：
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    no_proxy='*' NO_PROXY='*' ACTIVE_RCA_LLM_ENDPOINT=https://api.deepseek.com/anthropic \
    ACTIVE_RCA_LLM_KEY_ENV=DEEPSEEK_API_KEY .venv/bin/python delta_rca/eval/stage4_judge.py \
    --stage4-dir delta_rca/outputs/<第四层目录> --out delta_rca/outputs/<裁判目录> \
    --model deepseek-flash --effort none --runs 2 --workers 2
跑前体检（零 LLM、不取密钥、不写产物）：加 --dry-run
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

from delta_rca.eval.fault_types import load_catalog                                        # noqa: E402
from delta_rca.stage1_nomination.statistical import _guard_out                             # noqa: E402
from delta_rca.stage3_rerank.rerank import extract_json_objects_reverse                   # noqa: E402
from delta_rca.stage3_rerank.run_stage3 import _parse_session_filter                      # noqa: E402
from delta_rca.archive.stage4_type.contract import S4_OK                                           # noqa: E402
from delta_rca.archive.stage4_type.describe import normalize_fault                                 # noqa: E402
from delta_rca.archive.stage4_type.prompt import UNDETERMINED                                      # noqa: E402

JUDGE_SCHEMA = "delta_rca.stage4.judge@v1"
NONE_LABEL = "NONE"                   # 都对不上 / 太笼统 / 说法不可用时的标签（判分时一律算错）
JUDGE_OK = "OK"
JUDGE_PARSE_FAILED = "JUDGE_PARSE_FAILED"
JUDGE_CALL_FAILED = "JUDGE_CALL_FAILED"
DEFAULT_RUNS = 2                      # 每案默认判几遍（验稳定性）
CHARS_PER_TOKEN = 3.3                 # 只用于跑前体检估体量（与 stage3_eval 的估法一致；实测以 API 上报为准）
RAW_HEAD_CHARS = 300

JUDGE_HEAD = (
    "You are labeling fault statements produced by a root-cause analysis system. Read each numbered "
    "statement and decide which fault type below it states. You do not see the incident data and must not "
    "guess beyond the statements. Label every statement on its own words alone; the other statements are "
    "not evidence for it."
)
JUDGE_RULES = (
    "Rules:\n"
    "1. Judge only what the statement says. Do not add causes or mechanisms it does not mention.\n"
    "2. Numbers in the type descriptions are examples; ignore magnitudes.\n"
    "3. If a statement is too vague to single out one type, or matches none of them, answer NONE.\n"
)


def _type_line(name: str, meta: dict) -> str:
    desc = meta.get("display") or ""
    fault_name = meta.get("fault_name")
    if fault_name and fault_name != desc:
        desc = f"{desc} ({fault_name})" if desc else fault_name
    return f"- {name}: {desc}".rstrip(": ")


def build_judge_prompt(statements: list[str], catalog: dict) -> str:
    """盲判提示词 = 任务说明 + 编号的说法 + 类型目录（名字：通俗写法）+ 规则 + 回复格式。
    没有真因、没有服务名、没有表。"""
    if not statements:
        raise ValueError("说法列表为空，无法出裁判提示词")
    if not catalog.get("types"):
        raise ValueError("类型目录为空，无法出裁判提示词")
    lines = [_type_line(name, catalog["types"][name]) for name in sorted(catalog["types"])]
    listed = "\n".join(f"{i}. {s}" for i, s in enumerate(statements, 1))
    seats = ", ".join(f'{{"n": {i}, "type": "<fault type name or NONE>"}}' for i in range(1, len(statements) + 1))
    return (
        JUDGE_HEAD + "\n\n"
        "Fault statements:\n" + listed + "\n\n"
        "Fault types (name: meaning):\n" + "\n".join(lines) + "\n\n"
        + JUDGE_RULES
        + f'Reply with strict JSON only, one entry per statement: {{"labels": [{seats}]}}'
    )


def _is_index(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def parse_judge(text: str, names: frozenset[str] | set[str], n: int) -> list[str]:
    """只认目录内的类型名或 NONE：取回复里最后一个带合法 labels 的 JSON，按编号归位、须覆盖每条说法；
    只有一条说法时也认裸标签。返回长度 n 的标签表。"""
    if n < 1:
        raise ValueError(f"说法条数须 ≥ 1：{n}")
    last_err = "回复里没有合法 JSON 对象"
    for obj in extract_json_objects_reverse(text):
        raw = obj.get("labels")
        if not isinstance(raw, list):
            last_err = "缺 labels 列表"
            continue
        got: dict[int, str] = {}
        bad = None
        for x in raw:
            if not isinstance(x, dict) or not _is_index(x.get("n")) or not 1 <= x["n"] <= n \
                    or not isinstance(x.get("type"), str):
                bad = f"labels 条目非法：{x!r}"
                break
            i, label = x["n"], x["type"].strip()
            if i in got:
                bad = f"第 {i} 条重复"
                break
            if label in names:
                got[i] = label
            elif label.upper() == NONE_LABEL:
                got[i] = NONE_LABEL
            else:
                bad = f"第 {i} 条 type 不在目录内：{label!r}"
                break
        if bad:
            last_err = bad
            continue
        if len(got) != n:
            last_err = f"labels 没有覆盖每条说法：缺 {sorted(set(range(1, n + 1)) - set(got))}"
            continue
        return [got[i] for i in range(1, n + 1)]
    if n == 1:
        bare = text.strip().replace("`", "").replace("*", "").replace('"', "").strip().rstrip(".").strip()
        if bare in names:
            return [bare]
        if bare.upper() == NONE_LABEL:
            return [NONE_LABEL]
    raise ValueError(f"裁判回复不合规（{last_err}）：{text[:120]!r}")


def judge_statements(statements: list[str], llm_fn, catalog: dict) -> dict:
    """把一组说法各归到标准类型名之一（或 NONE）；1 次调用。失败如实报，整组标签记 NONE。"""
    if not statements:
        raise ValueError("说法列表为空")
    names = frozenset(catalog["types"])
    prompt = build_judge_prompt(statements, catalog)
    base = {"prompt_chars": len(prompt)}
    try:
        raw, usage = llm_fn(prompt)
    except Exception as ex:
        return {**base, "status": JUDGE_CALL_FAILED, "labels": [NONE_LABEL] * len(statements),
                "usage": {}, "error": repr(ex)[:200]}
    u = usage or {}
    out = {**base, "status": JUDGE_OK,
           "usage": {"in": int(u.get("input_tokens") or 0), "out": int(u.get("output_tokens") or 0)}}
    try:
        return {**out, "labels": parse_judge(raw, names, len(statements))}
    except ValueError as ex:
        return {**out, "status": JUDGE_PARSE_FAILED, "labels": [NONE_LABEL] * len(statements),
                "error": repr(ex)[:200], "raw_head": str(raw)[:RAW_HEAD_CHARS]}


def judge_case(
    stage4_doc: dict, llm_fn, catalog: dict, *, runs: int = DEFAULT_RUNS, model: str = "", top1_alone: bool = False,
) -> dict:
    """单案裁判：对第四层逐名的说法判 runs 遍，逐名逐遍入档标签与状态。
    不可用的说法不调模型、标签记 NONE：整案失败（第四层调用 / 解析 / 载体违规）→ skipped=no_fault；
    单名的说法是 undetermined → 该名 skipped=undetermined。
    top1_alone=True 时每遍另把第 1 名的说法单独再判一次（labels_alone），用来核对「合在一条提示词里判」有没有
    被同案其他说法带偏；第 1 名的说法不可用时不做。"""
    if runs < 1:
        raise ValueError(f"runs 须 ≥ 1：{runs}")
    by_svc = {it["service"]: it for it in (stage4_doc.get("items") or [])}
    items = [{"service": svc, "fault": str((by_svc.get(svc) or {}).get("fault") or ""),
              "labels": [], "statuses": [], "skipped": None}
             for svc in (stage4_doc.get("services") or [])]
    skipped = None
    usages: list[dict] = []
    prompt_chars: list[int] = []
    if stage4_doc.get("status") != S4_OK:
        skipped = "no_fault"
        for it in items:
            it["labels"], it["skipped"] = [NONE_LABEL] * runs, "no_fault"
    else:
        usable = []
        for it in items:
            if normalize_fault(it["fault"]) == UNDETERMINED:
                it["labels"], it["skipped"] = [NONE_LABEL] * runs, "undetermined"
            else:
                usable.append(it)
        alone_src = items[0] if (top1_alone and usable and usable[0] is items[0]) else None
        for _ in range(runs):
            if not usable:
                break
            res = judge_statements([it["fault"] for it in usable], llm_fn, catalog)
            for it, label in zip(usable, res["labels"]):
                it["labels"].append(label)
                it["statuses"].append(res["status"])
            usages.append(res["usage"])
            prompt_chars.append(res["prompt_chars"])
            if alone_src is not None:
                alone = judge_statements([alone_src["fault"]], llm_fn, catalog)
                alone_src["labels_alone"] = alone_src.get("labels_alone", []) + alone["labels"]
                usages.append(alone["usage"])
                prompt_chars.append(alone["prompt_chars"])
    return {"schema": JUDGE_SCHEMA, "session_id": stage4_doc["session_id"], "items": items,
            "skipped": skipped, "runs": runs, "model": model, "usage": usages, "prompt_chars": prompt_chars}


def _record(doc: dict) -> dict:
    usages = doc.get("usage") or []
    return {
        "session_id": doc["session_id"], "skipped": doc.get("skipped"),
        "items": [{"service": it["service"], "fault": it["fault"], "labels": list(it["labels"]),
                   "skipped": it["skipped"],
                   **({"labels_alone": list(it["labels_alone"])} if it.get("labels_alone") else {})}
                  for it in doc["items"]],
        "n_calls": len(usages),
        "usage": {"in": sum(u.get("in", 0) for u in usages), "out": sum(u.get("out", 0) for u in usages)},
    }


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage4-dir", required=True, help="第四层产物目录（相对仓库根或绝对路径）")
    ap.add_argument("--out", required=True, help="输出目录（须在 delta_rca/outputs/ 下）")
    ap.add_argument("--model", default="deepseek-flash", help="裁判模型（须与第四层模型不同一家）")
    ap.add_argument("--effort", default="none", help="传给 call_llm；空=端点默认")
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="每案判几遍（验稳定性）")
    ap.add_argument("--sessions", default="", help="仅判指定案号（逗号分隔或每行一案号的文件路径）")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="跑前体检：只拼提示词报体量，不取密钥、不调模型、不写产物")
    ap.add_argument("--top1-alone", action="store_true",
                    help="每遍另把第 1 名的说法单独判一次（冒烟核对合判有没有被同案说法带偏；每遍多 1 次调用）")
    a = ap.parse_args(argv)
    if a.runs < 1:
        raise ValueError(f"--runs 须 ≥ 1：{a.runs}")

    s4_dir = _resolve(a.stage4_dir)
    if not s4_dir.exists():
        raise FileNotFoundError(f"第四层目录不存在：{s4_dir}")
    out_dir = _guard_out(_resolve(a.out))
    if out_dir.resolve() == s4_dir.resolve():
        raise ValueError(f"输出目录不能与输入目录相同（会覆盖输入产物）：{out_dir}")
    catalog = load_catalog()                                            # 目录 = 标签信息，只在评价侧读

    in_files = sorted(s4_dir.glob("session-*.json"))
    sess_filter = _parse_session_filter(a.sessions)
    if sess_filter is not None:
        in_files = [p for p in in_files if p.stem in sess_filter]
    if a.limit:
        in_files = in_files[:a.limit]
    if not in_files:
        raise ValueError(f"{s4_dir} 下无匹配的 session-*.json")

    if a.dry_run:
        docs_in = [json.loads(p.read_text(encoding="utf-8")) for p in in_files]
        n_stmt = n_unusable = 0
        chars = 0
        for d in docs_in:
            if d.get("status") != S4_OK:
                n_unusable += len(d.get("services") or [])
                continue
            usable = [it["fault"] for it in d.get("items") or []
                      if normalize_fault(it["fault"]) != UNDETERMINED]
            n_unusable += len(d.get("items") or []) - len(usable)
            if usable:
                n_stmt += len(usable)
                chars += len(build_judge_prompt(usable, catalog))
                if a.top1_alone and usable[0] == (d.get("items") or [])[0]["fault"]:
                    chars += len(build_judge_prompt([usable[0]], catalog))
        print(f"[裁判体检] {len(docs_in)} 案：可判说法 {n_stmt} 条（说法不可用 {n_unusable} 条不进提示词）；"
              f"每遍 prompt_chars={chars}（含第 1 名单独判={bool(a.top1_alone)}），"
              f"{a.runs} 遍估输入 ~{chars * a.runs / CHARS_PER_TOKEN / 1e6:.3f}M token；"
              f"目录 {len(catalog['types'])} 个类型；未取密钥、未调模型、未写产物")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "baselines/zeroshot"))
    import run_zeroshot                                          # 只读复用传输层
    key = run_zeroshot._load_api_key()
    effort = a.effort or None
    llm_fn = lambda p: run_zeroshot.call_llm(p, key, a.model, effort)  # noqa: E731
    model_tag = a.model + ("/" + a.effort if a.effort else "")

    def work(p: Path) -> dict:
        return judge_case(json.loads(p.read_text(encoding="utf-8")), llm_fn, catalog, runs=a.runs, model=model_tag,
                          top1_alone=a.top1_alone)

    todo = [p for p in in_files if not (a.resume and (out_dir / p.name).exists())]
    t0 = time.time()
    docs = []
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = [ex.submit(work, p) for p in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            doc = fut.result()
            docs.append(doc)
            (out_dir / (doc["session_id"] + ".json")).write_text(
                json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
            # 进度行只带条数与原因，不带标签：看日志的人不会因此逐案读到裁判结果
            print(f"[judge] {i}/{len(todo)} {doc['session_id']} items={len(doc['items'])} skipped={doc['skipped']}",
                  flush=True)

    if a.resume:
        allowed = {p.stem for p in in_files}
        docs = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(out_dir.glob("session-*.json")) if p.stem in allowed]
    else:
        docs.sort(key=lambda d: d["session_id"])
    recs = [_record(d) for d in docs]
    (out_dir / "run_records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({
        "stage4_dir": a.stage4_dir, "model": model_tag, "runs": a.runs, "top1_alone": a.top1_alone,
        "n": len(recs), "n_types": len(catalog["types"]), "elapsed_s": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    calls = sum(r["n_calls"] for r in recs)
    in_sum = sum(r["usage"]["in"] for r in recs)
    out_sum = sum(r["usage"]["out"] for r in recs)
    sk = Counter(it["skipped"] for r in recs for it in r["items"] if it["skipped"])
    print(f"\n[judge] 完成：{len(recs)} 案，裁判调用 {calls} 次，用时 {time.time()-t0:.1f}s；"
          f"未判的说法 {dict(sk)}；总 token in={in_sum} out={out_sum}；产物在 {out_dir}")


if __name__ == "__main__":
    main()
