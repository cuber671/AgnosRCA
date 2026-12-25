"""消融批跑驱动（delta_rca/ablations；GT 盲；跑模型须授权）。

逐案读固定输入（frozen_inputs.FrozenInputs），构成本臂的提示词发给模型，解析、契约校验、落盘全部走正式驱动的同一个
函数（stage3_rerank.run_stage3_case）：调用、解析、状态口径、逐案产物与 run_records 的形状都不另写一份。
臂与臂之间只差「实际发给模型的提示词」。

臂（--arm）：
  full           开关全关的对照，与正式方法逐字节相同（事实表 + 判决段 + 判读原则 + 回复格式）。只用来零 LLM 对账；
  reread         w/ Re-Read（reread.py）：第一遍答案用清单里现成的正式归档运行（--first-pass 给出，机械读取），
                 第二遍把同一份正式提示词前面加一段序言「你 provisional 的答案是 …，请逐行重读后给终榜」再发一次——
                 检验带着自己的第一遍答案重读材料，是修正错误还是锚定错误；
  always_append  w/ Always-Append（always_append.py）：不分流，每案追加全部四栏（规则名 | 盲扫 | 日志 | 调用错误；
                 --supplement 给补采文件）——检验「按状态事件分流」这个分支判断本身是不是必要设计；
  raw_feed       w/ Raw-Feed（raw_feed.py）：去第二层代码测量，同一份遥测快照、同一第 1 步候选池，把「事实表 +
                 判决段」换成逐点原始序列（--cache 给快照目录），均值 / 差值 / 比率 / 显著性 / 状态跃变全部由
                 模型自己算——检验「双窗对比与显著性汇总交给确定性代码」值多少；
  bare_table     w/ Bare-Table（bare_table.py）：拆光判读脚手架（判决段 + 四条判读原则），提示词只剩事实表 +
                 一句极简排名指令 + 回复 JSON——检验「判读脚手架总共值多少」（与去判决段参照算术互补出
                 四条规则的单独价值）；

取表来源（模型自选清单下，reread 与 bare_table 两臂必给）：现役正式方法的表里装哪些附加栏，是模型逐案点名的结果。
这两臂不自己再点一次名，而是跟着清单里某一次正式运行的归档点名走（reread 固定取第一遍答案所在的运行；
bare_table 用 --seed-run 给），这样「拆掉的」只是本臂的那个部件，表与同一次正式运行逐字相同。零 LLM 对账逐案核对：
按归档点名重建的正式提示词，与该运行落盘的字符数相同，对不上即报错。full 臂只用来对账，截获应答里假定点了全部四栏。


对账口径：full 臂的字符数与正式运行落盘逐案相同；reread 臂的提示词必须以正式提示词结尾（序言在前），
序言里必须回放第一遍答案；raw_feed 臂的快照窗口逐案与第二层文档一致、块里零第二层产物记号（渲染内 fail-fast）。

用法（相对仓库根）：
  # 零 LLM 对账：只构提示词，不发送、不落盘
  .venv/bin/python delta_rca/ablations/run_ablation.py --inputs delta_rca/ablations/inputs_v8verdict.json --arm full --dry-run
  .venv/bin/python delta_rca/ablations/run_ablation.py --inputs delta_rca/ablations/inputs_v8verdict.json \
      --arm reread --first-pass delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdict_llm_r2 --dry-run
  .venv/bin/python delta_rca/ablations/run_ablation.py --inputs delta_rca/ablations/inputs_v8verdict.json \
      --arm raw_feed --cache delta_rca/outputs/stage2_telemetry_cache --dry-run
  # 跑模型（先清本地代理；冒烟只抽已读过的案，案号清单用 --sessions 给，驱动自己不读台账）
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    no_proxy='*' NO_PROXY='*' .venv/bin/python delta_rca/ablations/run_ablation.py \
    --inputs delta_rca/ablations/inputs_v8verdict.json --arm reread \
    --first-pass delta_rca/outputs/stage3_m3_synth_v8_multimodal_v9_verdict_llm_r2 \
    --out delta_rca/outputs/ablation_reread_v8verdict_m3 --workers 3

批次记录：尚未写进 README。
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

from delta_rca.ablations.frozen_inputs import FrozenInputs, load_frozen_inputs                 # noqa: E402
from delta_rca.ablations.reread import reread_prompt                                           # noqa: E402
from delta_rca.ablations import raw_feed                                                         # noqa: E402
from delta_rca.ablations import bare_table as BT                                                 # noqa: E402
from delta_rca.ablations.always_append import always_append_table, load_supplement, merged_cells  # noqa: E402
from delta_rca.ablations.always_append import COLUMNS as APPEND_COLUMNS                          # noqa: E402
from delta_rca.stage2_distill.table import TABLE_VIEW                                            # noqa: E402
from delta_rca.stage3_rerank.prompt import (                                                    # noqa: E402
    MODEL_MENU_FAMILIES, append_model_families_table, append_verdict_block,
    build_rerank_prompt, build_rerank_table,
)
from delta_rca.stage3_rerank.rerank import S3_OK                                                 # noqa: E402
from delta_rca.stage3_rerank.run_stage3 import _parse_session_filter, _record, run_stage3_case   # noqa: E402

ARMS = ("full", "reread", "always_append", "raw_feed", "bare_table")
OUT_PREFIX = "ablation_"


def arm_params(arm: str, first_pass: str, supplement: str, cache: str = "") -> dict:
    """本臂的实验参数；各臂要的外部数据没有默认值，不给就报错。"""
    if arm not in ARMS:
        raise ValueError(f"未知消融臂：{arm!r}（可选 {ARMS}）")
    if arm == "reread" and not first_pass:
        raise ValueError("--arm reread 必须给 --first-pass（第一遍答案的归档运行目录）")
    if arm == "always_append" and not supplement:
        raise ValueError("--arm always_append 必须给 --supplement（不分流补采栏文件）")
    if arm == "raw_feed" and not cache:
        raise ValueError("--arm raw_feed 必须给 --cache（遥测快照目录，如 delta_rca/outputs/stage2_telemetry_cache）")
    params = {}
    if arm == "reread":
        params["first_pass"] = first_pass
    if arm == "always_append":
        params["supplement"] = supplement
    if arm == "raw_feed":
        params["cache"] = cache
        params["cache_fingerprint"] = raw_feed.cache_fingerprint(cache)
    return params


def load_first_pass(inputs: FrozenInputs, path: str, *, base: Path = ROOT) -> dict[str, list[str]]:
    """机械读取第一遍答案（逐案 ranking；GT 盲；报错只出计数不出案号）。目录必须是清单里的正式运行之一。"""
    run_dir = Path(path)
    if not run_dir.is_absolute():
        run_dir = base / run_dir
    try:
        name = run_dir.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        name = run_dir.as_posix()
    if name not in inputs.manifest["runs"]:
        raise ValueError(f"--first-pass 必须是清单里的正式运行之一 {inputs.manifest['runs']}，收到：{name}")
    out: dict[str, list[str]] = {}
    empty = 0
    for sid in inputs.session_ids:
        doc = json.loads((run_dir / f"{sid}.json").read_text(encoding="utf-8"))
        rk = doc.get("ranking") or []
        if not rk:
            empty += 1
            continue
        out[sid] = list(rk)
    if empty:
        raise ValueError(f"第一遍归档里有 {empty} 案没有可用答案：不能当第一遍")
    if len(out) != len(inputs.session_ids):
        raise ValueError(f"第一遍归档与固定输入的案数对不上：缺 {len(inputs.session_ids) - len(out)} 案")
    return out


def _manifest_run(inputs: FrozenInputs, path: str, base: Path, flag: str):
    """把运行目录解析成清单里的那次正式运行（按归档名对上即返回其归档；对不上报错，只出计数）。"""
    run_dir = Path(path)
    if not run_dir.is_absolute():
        run_dir = base / run_dir
    try:
        name = run_dir.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        name = run_dir.as_posix()
    for arch in inputs.archived:
        if arch.name == name:
            return arch
    raise ValueError(f"{flag} 必须是清单里的正式运行之一 {inputs.manifest['runs']}，收到：{name}")


def load_seed_wanted(inputs: FrozenInputs, path: str, *, base: Path = ROOT) -> dict[str, list[str]]:
    """取某次正式运行逐案归档的点名（决定表里装哪些附加栏；空点名 = 裸核表）。逐案缺点名的归档不能当取表来源。"""
    arch = _manifest_run(inputs, path, base, "取表来源")
    out: dict[str, list[str]] = {}
    missing = 0
    for sid in inputs.session_ids:
        d = arch.docs[sid]
        if "wanted" not in d:
            missing += 1
            continue
        out[sid] = [w for w in str(d["wanted"]).split(",") if w]
    if missing:
        raise ValueError(f"取表来源的归档里有 {missing} 案没有点名（失败的案）：不能当取表来源")
    return out


def arm_table(inputs: FrozenInputs, sid: str, *, order: str, arm: str,
              seed_wanted: dict[str, list[str]] | None = None) -> dict:
    """本臂第二段看到的那张表（不含判决段）。代码定向清单：原样用归档栏；模型自选清单：full 臂假定点名为全四栏
    （只用于对账，与 dry_run 截获应答一致），reread / bare_table 两臂按取表来源的归档点名装栏。"""
    doc, cells = inputs.stage2_doc(sid), inputs.branch_cells(sid)
    if cells.get("enrichment") != "model_select":
        return build_rerank_table(doc, order=order, branch_cells=cells)
    if arm == "full":
        wanted = list(MODEL_MENU_FAMILIES)
    else:
        if not seed_wanted:
            raise ValueError(f"模型自选清单下 {arm} 臂必须给取表来源：表的附加栏要跟着某次正式运行的归档点名走")
        wanted = seed_wanted[sid]
    return append_model_families_table(
        build_rerank_table(doc, order=order), doc, wanted=wanted,
        rule_cells=cells.get("rule_cells"), sweep_cells=cells.get("sweep_cells"),
        log_cells=cells.get("log_cells"), call_cells=cells.get("call_cells"),
    )


def formal_prompt_for(inputs: FrozenInputs, sid: str, *, k: int, variant: str, order: str, arm: str = "full",
                      seed_wanted: dict[str, list[str]] | None = None) -> tuple[str, dict]:
    """正式提示词（事实表 + 判决段 + 判读原则 + 回复格式）与它的表（字符数入账用）。"""
    doc = inputs.stage2_doc(sid)
    tbl = append_verdict_block(arm_table(inputs, sid, order=order, arm=arm, seed_wanted=seed_wanted), doc, order=order)
    return build_rerank_prompt(tbl["text"], k=k, variant=variant), tbl


def arm_prompt(inputs: FrozenInputs, sid: str, *, arm: str, params: dict, first_pass: dict[str, list[str]],
               supplement_cases: dict[str, dict], k: int, variant: str, order: str,
               seed_wanted: dict[str, list[str]] | None = None) -> tuple[str, dict]:
    """本案本臂要发给模型的整份提示词（只构造，不发送）与体检计数。"""
    if arm == "full":
        prompt, _ = formal_prompt_for(inputs, sid, k=k, variant=variant, order=order)
        return prompt, {}
    if arm == "reread":
        formal, tbl = formal_prompt_for(inputs, sid, k=k, variant=variant, order=order, arm="reread", seed_wanted=seed_wanted)
        prompt = reread_prompt(formal, first_pass[sid], pool=inputs.stage2_doc(sid)["pool_services"])
        return prompt, {"table_chars": tbl["chars"], "formal_chars": len(formal)}
    if arm == "always_append":
        doc = inputs.stage2_doc(sid)
        merged = merged_cells(inputs, sid, supplement_cases)
        tbl = always_append_table(doc, **{key: merged[key] for key in APPEND_COLUMNS})
        return build_rerank_prompt(tbl["text"], k=k, variant=variant), {
            "table_chars": tbl["chars"], **{key: tbl[key] for key in
                                            ("rows_with_rules", "rows_with_sweep", "rows_with_logs", "rows_with_calls")}}
    if arm == "raw_feed":
        built = raw_feed.case_block(inputs, sid, params["cache"], k=k)
        return built["prompt"], {"table_chars": built["table_chars"], "series": built["series"],
                                 "points": built["points"], "empty": built["empty"],
                                 "nonfinite": built["nonfinite"]}
    if arm == "bare_table":
        tbl = arm_table(inputs, sid, order=order, arm="bare_table", seed_wanted=seed_wanted)
        prompt = BT.bare_prompt(tbl["text"], k=k)
        return prompt, {"table_chars": tbl["chars"]}
    raise ValueError(f"未知消融臂：{arm!r}")


def run_ablation_case(
    inputs: FrozenInputs, sid: str, *, arm: str, params: dict, first_pass: dict[str, list[str]],
    supplement_cases: dict[str, dict], llm_fn, model: str, k: int, variant: str, order: str,
    seed_wanted: dict[str, list[str]] | None = None,
) -> dict:
    """单案：构本臂提示词 → 发给模型 → 正式驱动的解析、契约校验与产物。GT 盲；终榜一律由模型给出。"""
    doc, cells, route_info = inputs.stage2_doc(sid), inputs.branch_cells(sid), inputs.route_info(sid)
    send, prompt, tbl_chars = llm_fn, None, None
    if arm == "reread":
        formal, tbl = formal_prompt_for(inputs, sid, k=k, variant=variant, order=order, arm="reread", seed_wanted=seed_wanted)
        prompt = reread_prompt(formal, first_pass[sid], pool=doc["pool_services"])
        tbl_chars = tbl["chars"]

        def send(_built: str):                     # 正式函数照常构它那份；这里换成序言版发出去
            return llm_fn(prompt)
    elif arm == "always_append":
        merged = merged_cells(inputs, sid, supplement_cases)
        tbl = always_append_table(doc, **{key: merged[key] for key in APPEND_COLUMNS})
        prompt = build_rerank_prompt(tbl["text"], k=k, variant=variant)
        tbl_chars = tbl["chars"]

        def send(_built: str):                     # 正式函数照常构它那份；这里换成四栏版发出去
            return llm_fn(prompt)
    elif arm == "raw_feed":
        built = raw_feed.case_block(inputs, sid, params["cache"], k=k)
        prompt, tbl_chars = built["prompt"], built["table_chars"]

        def send(_built: str):                     # 正式函数照常构它那份；这里换成原始序列版发出去
            return llm_fn(prompt)
    elif arm == "bare_table":
        tbl = arm_table(inputs, sid, order=order, arm="bare_table", seed_wanted=seed_wanted)
        prompt, tbl_chars = BT.bare_prompt(tbl["text"], k=k), tbl["chars"]

        def send(_built: str):                     # 正式函数照常构它那份；这里换成裸表版发出去
            return llm_fn(prompt)
    bc_for_case = cells if arm == "full" else None   # 非 full 臂自带提示词，走单次调用路径（不被两段式拦截）
    out = run_stage3_case(doc, mode="llm", llm_fn=send, model=model, k=k, variant=variant, table_order=order,
                          branch_cells=bc_for_case, route_info=route_info)
    if prompt is not None:                         # 发出去的不是正式那份：字符数按实际发送的记
        out["prompt_chars"], out["table_chars"] = len(prompt), tbl_chars
    out["ablation"] = {"arm": arm, **params}
    return out


def dry_run(inputs: FrozenInputs, *, arm: str, params: dict, first_pass: dict[str, list[str]],
            supplement_cases: dict[str, dict], sids: list[str],
            seed_wanted: dict[str, list[str]] | None = None, seed_run: str = "") -> dict:
    """零 LLM 对账：逐案走完驱动的整条路径（构提示词 → 调用处 → 解析 → 契约校验 → 产物），只把发送换成截获——
    模型那一端回一个按池序的前 k 名。数三样：解析成功的案、实际发出的提示词与只构造时得到的逐字相同的案、
    与对账口径相符的案。只出集合级计数。"""
    rc = inputs.manifest["run_config"]
    k, variant, order = int(rc["k"]), rc["variant"], rc["table_order"]
    two_call = rc.get("route_policy") == "model_select"       # 两段式主方法：截获器要会应答菜单段
    out: Counter = Counter()
    for sid in sids:
        pool = inputs.stage2_doc(sid)["pool_services"]
        seen: list[str] = []

        def capture(prompt: str):
            seen.append(prompt)
            if two_call and '"wanted"' in prompt:             # 菜单段：回一个合法点名（全四栏）
                return json.dumps({"wanted": ["alert_rules", "sweep", "logs", "calls"]}), {}
            return json.dumps({"ranking": pool[:k]}), {}

        doc = run_ablation_case(inputs, sid, arm=arm, params=params, first_pass=first_pass,
                                supplement_cases=supplement_cases, llm_fn=capture,
                                model="", k=k, variant=variant, order=order, seed_wanted=seed_wanted)
        prompt, stats = arm_prompt(inputs, sid, arm=arm, params=params, first_pass=first_pass,
                                   supplement_cases=supplement_cases, k=k, variant=variant, order=order,
                                   seed_wanted=seed_wanted)
        full, _ = arm_prompt(inputs, sid, arm="full", params={}, first_pass=first_pass,
                             supplement_cases=supplement_cases, k=k, variant=variant, order=order)
        # 本臂第二段所依据的那份正式提示词：跟取表来源走的两臂用带归档点名的版本，其余臂就是 full 那份
        seeded = bool(arm in ("reread", "bare_table") and seed_wanted)
        base, base_tbl = ((formal_prompt_for(inputs, sid, k=k, variant=variant, order=order, arm=arm, seed_wanted=seed_wanted))
                          if seeded else (full, None))
        archived = inputs.archived_chars(sid)
        out["cases"] += 1
        out["cases_ok"] += int(doc["status"] == S3_OK)
        if two_call:                                                      # 两段：菜单在前、终榜提示词在后
            out["cases_path_consistent"] += int(seen[-1:] == [prompt])
            out["cases_menu_first"] += int(bool(seen) and '"wanted"' in seen[0])
        else:
            out["cases_path_consistent"] += int(seen == [prompt])         # 整条路径发出去的 = 只构造时得到的那一份
        out["cases_same_as_formal"] += int(prompt == full)
        if not two_call:                                              # 两段式清单：逐案字符核对由冻结器按归档点名负责
            out["cases_matching_archived_chars"] += int((doc["prompt_chars"], doc["table_chars"]) == archived)
        out["prompt_chars"] += doc["prompt_chars"]
        if seeded and seed_run:                # 按取表来源的归档点名重建的正式提示词，与该运行落盘的字符数逐案相同
            a = next(x for x in inputs.archived if x.name == seed_run).docs[sid]
            out["cases_matching_seed_chars"] += int(
                (len(base), base_tbl["chars"]) == (int(a["prompt_chars"]), int(a["table_chars"])))
        if arm == "reread":                    # 序言在前、正式提示词逐字节在后，序言里回放了第一遍答案
            head = prompt[:len(prompt) - len(base)]
            out["cases_prompt_is_preamble_plus_formal"] += int(
                prompt.endswith(base) and first_pass[sid][0] in head)
        out.update(stats)
    return dict(out)


def guard_out_dir(path: Path, base: Path = ROOT) -> Path:
    """输出只许写在 delta_rca/outputs/ 下、目录名以 ablation_ 开头（不与正式运行的 stage3_* 混在一起）。"""
    parts = path.resolve().relative_to(base.resolve()).parts
    if len(parts) < 3 or parts[:2] != ("delta_rca", "outputs") or not path.name.startswith(OUT_PREFIX):
        raise ValueError(f"输出目录须在 delta_rca/outputs/ 下、以 {OUT_PREFIX} 开头：{path}")
    return path


def run_batch(
    inputs: FrozenInputs, *, arm: str, params: dict, first_pass: dict[str, list[str]],
    supplement_cases: dict[str, dict], llm_fn, out_dir: Path,
    model: str, workers: int, sids: list[str], resume: bool = False, base: Path = ROOT,
    seed_wanted: dict[str, list[str]] | None = None,
) -> dict:
    """全批：逐案并发调用 run_ablation_case，按正式驱动的形状落盘（逐案 JSON、run_records.jsonl、config.json）。"""
    out_dir = guard_out_dir(out_dir, base)
    man = inputs.manifest
    rc = man["run_config"]
    k, variant, order = int(rc["k"]), rc["variant"], rc["table_order"]
    wanted = set(sids)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [sid for sid in sids if not (resume and (out_dir / f"{sid}.json").exists())]
    t0 = time.time()
    docs: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(run_ablation_case, inputs, sid, arm=arm, params=params, first_pass=first_pass,
                          supplement_cases=supplement_cases, llm_fn=llm_fn, model=model, k=k, variant=variant,
                          order=order, seed_wanted=seed_wanted) for sid in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            doc = fut.result()
            (out_dir / f"{doc['session_id']}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
            docs.append(doc)
            print(f"[ablation] {i}/{len(todo)} st={doc['status']}", flush=True)
    if resume:
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("session-*.json")) if p.stem in wanted]
    else:
        docs.sort(key=lambda d: d["session_id"])
    recs = [{**_record(d), "ablation": d["ablation"]} for d in docs]
    (out_dir / "run_records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    elapsed = round(time.time() - t0, 1)
    (out_dir / "config.json").write_text(json.dumps({
        "stage2_dir": man["stage2_dir"], "mode": "llm", "model": model, "variant": variant, "table_order": order,
        "table_view": TABLE_VIEW, "route_policy": rc["route_policy"], "sweep_dedup": rc["sweep_dedup"],
        "k": k, "n": len(recs), "elapsed_s": elapsed,
        "ablation": {"arm": arm, **params},
        "inputs": {"stage2_docs": man["digests"]["stage2_docs"][:12], "branch_cells": man["digests"]["branch_cells"][:12],
                   "adapter_fingerprint": man["adapter_fingerprint"]},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    used = [r["usage"] for r in recs if r.get("usage")]
    summary = {
        "n": len(recs), "status": dict(Counter(r["status"] for r in recs)),
        "tokens_in": sum(u.get("in", 0) for u in used), "tokens_out": sum(u.get("out", 0) for u in used),
        "prompt_chars": sum(int(r.get("prompt_chars") or 0) for r in recs), "elapsed_s": elapsed,
    }
    print(f"\n[ablation] 完成：{summary['n']} 案，用时 {elapsed}s；状态 {summary['status']}；"
          f"总 token in={summary['tokens_in']} out={summary['tokens_out']}（prompt_chars={summary['prompt_chars']}）；"
          f"产物在 {out_dir}")
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", required=True, help="固定输入清单（ablations/frozen_inputs.py freeze 所出）")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--first-pass", default="", help="reread 臂的第一遍答案（归档运行目录，须是清单里的正式运行）")
    ap.add_argument("--supplement", default="", help="always_append 臂的不分流补采栏文件（collect-supplement 所出）")
    ap.add_argument("--seed-run", default="", help="bare_table 臂在模型自选清单下的取表来源（清单里的正式运行；"
                                                   "其归档点名决定表里装哪些附加栏）。reread 臂固定取第一遍答案所在的运行")
    ap.add_argument("--cache", default="", help="raw_feed 臂的遥测快照目录（相对仓库根，如 delta_rca/outputs/stage2_telemetry_cache）")
    ap.add_argument("--dry-run", action="store_true", help="零 LLM：只构提示词并对账，不发送、不落盘")
    ap.add_argument("--out", default="", help="输出目录（跑模型时必填；相对仓库根，须在 delta_rca/outputs/ 下、以 ablation_ 开头）")
    ap.add_argument("--model", default="", help="空=正式运行的底座（记在清单里）")
    ap.add_argument("--effort", default="", help="空=正式运行的思考档")
    ap.add_argument("--sessions", default="", help="仅跑指定案号（逗号分隔或每行一案号的文件路径；冒烟用，只抽已读过的案）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    params = arm_params(a.arm, a.first_pass, a.supplement, a.cache)
    inputs = load_frozen_inputs(ROOT / a.inputs)
    first_pass = load_first_pass(inputs, params["first_pass"]) if a.arm == "reread" else {}
    supplement_cases = load_supplement(inputs, params["supplement"]) if a.arm == "always_append" else {}
    seed_run, seed_wanted = "", {}
    if inputs.manifest["run_config"].get("route_policy") == "model_select" and a.arm in ("reread", "bare_table"):
        if a.arm == "reread":                # 重读的表必须与第一遍答案是同一次运行看到的
            if a.seed_run and a.seed_run != params["first_pass"]:
                raise ValueError("reread 臂的取表来源固定为 --first-pass 那次运行，不要另给 --seed-run")
            seed_run = params["first_pass"]
        else:
            seed_run = a.seed_run
        if not seed_run:
            raise ValueError("模型自选清单下 --arm bare_table 必须给取表来源 --seed-run（某次正式运行，其归档点名决定表里装哪些附加栏）")
        seed_wanted = load_seed_wanted(inputs, seed_run)
        params["seed_run"] = seed_run
    rc = inputs.manifest["run_config"]
    formal_model, _, formal_effort = str(rc["model"]).partition("/")
    model = a.model or formal_model
    effort = (a.effort or formal_effort) or None
    model_tag = model + (f"/{effort}" if effort else "")
    sids = inputs.session_ids
    if a.sessions:
        wanted = _parse_session_filter(a.sessions)
        missing = sorted(wanted - set(sids))
        if missing:
            raise ValueError(f"--sessions 里有不在固定输入中的案号：{len(missing)} 个")
        sids = [sid for sid in sids if sid in wanted]
    if a.limit:
        sids = sids[:a.limit]
    if not sids:
        raise ValueError("没有可跑的案")
    label = a.arm + ("（first_pass=" + params["first_pass"] + "）" if a.arm == "reread"
                     else "（supplement=" + params["supplement"] + "）" if a.arm == "always_append"
                     else "（cache=" + params["cache"] + "）" if a.arm == "raw_feed" else "")
    if model_tag != str(rc["model"]):
        print(f"[ablation] 注意：底座 {model_tag} 与正式运行 {rc['model']} 不同，分数不能直接并排")
    if a.dry_run:
        two_call = inputs.manifest["run_config"].get("route_policy") == "model_select"
        rep = dry_run(inputs, arm=a.arm, params=params, first_pass=first_pass, supplement_cases=supplement_cases,
                      sids=sids, seed_wanted=seed_wanted, seed_run=seed_run)
        if seed_run:
            print(f"取表来源 {seed_run}：按其归档点名重建的正式提示词与该运行落盘字符数相同的案 "
                  f"{rep['cases_matching_seed_chars']}/{rep['cases']}")
            if rep["cases_matching_seed_chars"] != rep["cases"]:
                raise ValueError("取表对不上：重建的正式提示词与取表来源落盘的字符数不一致，驱动有问题，不能拿去跑消融")
        print(f"===== 消融臂 {label} 零 LLM 对账：{rep['cases']} 案 =====")
        chars = (f"产物字符数与正式运行落盘相同的案 {rep['cases_matching_archived_chars']}/{rep['cases']}"
                 if "cases_matching_archived_chars" in rep else "两段式清单：产物字符数由冻结器按归档点名逐案核对")
        print(f"整条路径解析成功 {rep['cases_ok']}/{rep['cases']}；发出的提示词与只构造的一致 {rep['cases_path_consistent']}/{rep['cases']}；"
              f"与正式提示词逐字相同的案 {rep['cases_same_as_formal']}/{rep['cases']}；{chars}")
        if a.arm == "reread":
            print(f"序言在前、正式提示词在后且回放第一遍答案的案 {rep['cases_prompt_is_preamble_plus_formal']}/{rep['cases']}；"
                  f"提示词 {rep['prompt_chars']:,} 字符（正式 {int(inputs.manifest['prompt_chars_total']):,}）；底座 {model_tag}")
            if rep["cases_prompt_is_preamble_plus_formal"] != rep["cases"]:
                raise ValueError("序言构造对不上：驱动有问题，不能拿去跑消融")
        elif a.arm == "always_append":
            print(f"四栏表 {rep['table_chars']:,} 字符（正式分支表合计见清单表字符 {int(inputs.manifest['prompt_chars_total']):,} 为提示词口径）；"
                  f"有内容格数 {rep['rows_with_rules'] + rep['rows_with_sweep'] + rep['rows_with_logs'] + rep['rows_with_calls']}；底座 {model_tag}")
        elif a.arm == "raw_feed":
            print(f"原始序列块 {rep['table_chars']:,} 字符；有数据序列 {rep['series']} 条 / {rep['points']} 点"
                  f"（空序列 {rep['empty']} 条）；快照指纹 {params['cache_fingerprint'][:12]}；底座 {model_tag}")
        else:
            print(f"提示词 {rep['prompt_chars']:,} 字符（正式运行 {int(inputs.manifest['prompt_chars_total']):,}）；底座 {model_tag}")
        if a.arm == "full":
            if rep.get("cases_menu_first", rep["cases"]) != rep["cases"]:
                raise ValueError("菜单构造对不上：驱动有问题，不能拿去跑消融")
            if (rep["cases_ok"] != rep["cases"]
                    or rep["cases_same_as_formal"] != rep["cases"]
                    or (not two_call and rep["cases_matching_archived_chars"] != rep["cases"])):
                raise ValueError("开关全关却与正式运行对不上：驱动有问题，不能拿去跑消融")
        if a.arm != "full" and (rep["cases_ok"] != rep["cases"] or rep["cases_path_consistent"] != rep["cases"]):
            raise ValueError("本臂有案子在整条路径上没走通：不能拿去跑消融")
        return
    if not a.out:
        raise ValueError("跑模型必须给 --out")
    out = guard_out_dir(ROOT / a.out)
    sys.path.insert(0, str(ROOT / "baselines/zeroshot"))
    import run_zeroshot                                           # 只读复用传输层（与正式驱动同一份）
    key = run_zeroshot._load_api_key()
    llm_fn = lambda p: run_zeroshot.call_llm(p, key, model, effort)  # noqa: E731
    run_batch(inputs, arm=a.arm, params=params, first_pass=first_pass, supplement_cases=supplement_cases,
              llm_fn=llm_fn, out_dir=out, model=model_tag, workers=a.workers, sids=sids, resume=a.resume,
              seed_wanted=seed_wanted)


if __name__ == "__main__":
    main()
