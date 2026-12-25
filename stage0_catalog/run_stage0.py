"""第 0 步「目录自动合成」的驱动（delta_rca/stage0_catalog）。

读接入事实文件：系统接入事实（连接、字段映射、清单）加 synthesis 段（对比窗口长度 comparison_window，与若干来源族——每族一组
PromQL 选择器、允许的归属方式）。逐族：采集系统声明（零 LLM）→ 生成提示词 → 调模型 → 输出合约核对 → 表达式对一段系统在线的
时间执行验证；把通过验证的信号拼成适配器 YAML，并用现行加载器加载一次。
不读手写目录、不读任何案、不读真因。产物只允许落在 delta_rca/outputs/ 下。

系统相关的数字都不写死：参考时段与验证窗自动取「全部抓取目标都在线」的最近一段（也可用 --at 显式给）；窗口上限由对比窗口长度
推出；窗口下限由采集时量到的采样间隔推出；哪些清单成员有自己的抓取目标也是查出来的。

用法（一切 python 都用 venv；Prometheus 只读；本地代理须清掉）：
  # 零 LLM 试跑：采集 + 生成提示词 + 报体量（不调模型，不花钱）
  .venv/bin/python delta_rca/stage0_catalog/run_stage0.py --out delta_rca/outputs/stage0_catalog --dry-run
  # 合成（付费，须授权）：MiniMax-M3 端点默认不思考
  .venv/bin/python delta_rca/stage0_catalog/run_stage0.py --out delta_rca/outputs/stage0_catalog \\
      --model MiniMax-M3 --effort none --resume --verify-repair
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import SystemAdapter, load_adapter                                      # noqa: E402
from delta_rca.stage0_catalog.assemble import assemble_catalog, write_catalog                   # noqa: E402
from delta_rca.stage0_catalog.contract import CatalogContractError, parse_catalog               # noqa: E402
from delta_rca.stage0_catalog.harvest import PromMeta, find_reference_window, harvest_family    # noqa: E402
from delta_rca.stage0_catalog.prompt import (REPAIR_FINGERPRINT, build_prompt, build_repair_prompt,   # noqa: E402
                                     build_verify_repair_prompt, rules_meta, verify_repair_fingerprint)
from delta_rca.stage0_catalog.verify import (SANITY_RULES, STATE_EVENT_PROFILES, rate_window_max,             # noqa: E402
                                           scraped_members, state_event_coverage, verify_signals)
from delta_rca.stage2_distill.fetch import PromClient                                          # noqa: E402

DEFAULT_PLUMBING = "delta_rca/configs/gen3_plumbing.yaml"
ALLOWED_OUT_PARTS = ("delta_rca", "outputs")
VERIFY_MINUTES = 15               # 表达式实测验证看参考时段里的最后几分钟（工程护栏）
LOOKBACK_DAYS = 90                # 自动找参考时段时最多往回看多少天（工程护栏）
MANIFEST = "stage0_manifest.json"
SYNTHESIS_KEYS = ("comparison_window", "families")                 # synthesis 段只接受这两项
FAMILY_KEYS = ("name", "matches", "allowed_owner_modes")           # 每个来源族只接受这三项


def _guard_out(path: Path) -> Path:
    """隔离守卫：产物只允许写进 delta_rca/outputs/ 下。"""
    parts = path.resolve().relative_to(ROOT).parts
    if parts[:2] != ALLOWED_OUT_PARTS:
        raise ValueError(f"输出路径越界（只允许 delta_rca/outputs/ 下）：{path}")
    return path


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_synthesis(plumbing: dict, plumbing_path) -> tuple[str, list[dict]]:
    """synthesis 段：对比窗口长度（PromQL 时长）与来源族清单；写了别的字段直接报错。"""
    synthesis = plumbing.get("synthesis")
    if not isinstance(synthesis, dict):
        raise ValueError(f"接入事实文件缺 synthesis 段：{plumbing_path}")
    unknown = sorted(set(synthesis) - set(SYNTHESIS_KEYS))
    if unknown:
        raise ValueError(f"synthesis 段有未知字段：{unknown}（只接受 {list(SYNTHESIS_KEYS)}）")
    if not synthesis.get("comparison_window"):
        raise ValueError("synthesis 段需要声明 comparison_window（第二层基线窗与故障窗各有多长，如 5m）")
    specs = synthesis.get("families") or []
    if not isinstance(specs, list) or not specs:
        raise ValueError(f"接入事实文件缺 synthesis.families：{plumbing_path}")
    names: set = set()
    for spec in specs:
        if not isinstance(spec, dict):
            raise ValueError(f"来源族必须是映射：{spec!r}")
        unknown = sorted(set(spec) - set(FAMILY_KEYS))
        if unknown:
            raise ValueError(f"来源族 {spec.get('name')!r} 有未知字段：{unknown}（只接受 {list(FAMILY_KEYS)}）")
        lack = [k for k in FAMILY_KEYS if not spec.get(k)]
        if lack:
            raise ValueError(f"来源族 {spec.get('name')!r} 缺字段：{lack}")
        if spec["name"] in names:
            raise ValueError(f"来源族重名：{spec['name']!r}")
        names.add(spec["name"])
    rate_window_max(str(synthesis["comparison_window"]))             # 写法不对或太短都在这里报错
    return str(synthesis["comparison_window"]), specs


def _reference_window(meta, specs: list[dict], at: str | None, now: datetime) -> dict:
    """参考时刻与验证窗：显式给了参考时刻就用它（验证窗 = 它之前 VERIFY_MINUTES 分钟）；否则自动取「全部抓取目标都在线」的
    最近一段的最后 VERIFY_MINUTES 分钟，参考时刻取验证窗里居中的整分钟。"""
    if at:
        ref = datetime.fromisoformat(at.replace("Z", "+00:00"))
        if ref.tzinfo is None:
            raise ValueError(f"参考时刻必须带时区（RFC3339，如 <日期>T<时刻>Z）：{at}")
        return {"reference_time": _iso_z(ref), "start": _iso_z(ref - timedelta(minutes=VERIFY_MINUTES)), "end": _iso_z(ref),
                "source": "given"}
    found = find_reference_window(meta, [m for s in specs for m in s["matches"]], now=now,
                                  verify_minutes=VERIFY_MINUTES, lookback_days=LOOKBACK_DAYS)
    return {**found, "source": "derived"}


def _summary(fam: dict) -> dict:
    """清单里的一族：只放计数与状态（明细各有各的文件）。"""
    out = {k: fam[k] for k in ("name", "status", "metrics", "prompt_chars", "est_tokens", "error") if k in fam}
    out["orphan_groups"] = fam.get("orphan_groups", [])
    out["renamed"] = fam.get("renamed", [])
    out["kept"] = len(fam.get("kept") or [])
    out["dropped"] = len(fam.get("dropped") or [])
    out["verify_repair"] = fam.get("verify_repair") or {}
    out["contract_rejected"] = fam.get("contract_rejected") or []
    return out


def _manifest(fam_out, prompts, plumbing_path, model, effort, reference, rate_window, *, verify_repair: bool = False) -> dict:
    """合成清单：提示词版本与指纹、反馈修正文本的指纹、实测体检口径的标识、参考时段与窗口上限、各族计数与用量。"""
    pver, _, rfp = rules_meta()
    return {
        "schema": "delta_rca.stage0@v2", "plumbing": str(plumbing_path), "model": model, "effort": effort,
        "prompt_version": pver, "rules_fingerprint": rfp,
        "repair_fingerprint": REPAIR_FINGERPRINT, "verify_repair": verify_repair,
        "verify_repair_fingerprint": verify_repair_fingerprint() if verify_repair else None,
        "sanity_rules": SANITY_RULES,
        "reference_time": reference["reference_time"],
        "verify_window": {"start": reference["start"], "end": reference["end"]},
        "reference_window_source": reference["source"],
        "rate_window": rate_window,
        "families": [{**_summary(f), "usage": f.get("usage") or {}, "repaired": f["repaired"], "reused": f["reused"],
                      "repair_calls": f["repair_calls"], "prompt_fingerprint": _fingerprint(prompts[f["name"]])}
                     for f in fam_out],
        "tokens": {"input": sum(int((f.get("usage") or {}).get("input_tokens") or 0) for f in fam_out),
                   "output": sum(int((f.get("usage") or {}).get("output_tokens") or 0) for f in fam_out)},
    }


def _feed_back_verification(
    fam: dict,
    *,
    raw_text: str,
    prompt_text: str,
    prev: dict,
    out_dir: Path,
    base_groups: dict,
    llm_fn,
    prom,
    members,
    start: str,
    end: str,
    job_aliases: dict[str, str],
    max_rate_window: str,
    metric_intervals: dict,
    owner_labels: dict[str, str],
    parse_fix,
) -> None:
    """实测验证有信号被丢弃时，把「哪条、为什么」反馈给模型让它重写一次（至多一次；--verify-repair 开启时才调用）。
    合并规则（确定性，代码不评判好坏）：首轮已通过的信号冻结在原位；修正稿里与它们同名的条目忽略，其余条目逐条
    重新走同一套验证，通过的追加在后面、仍不通过的原样记录。类别取首轮与修正稿的并集里仍被保留信号引用的那些。
    修正稿调用失败或不合约：如实记录，首轮已通过的信号一条不丢，也不再调用。"""
    rec: dict = {"called": False, "status": "not_needed", "added": [], "failed_again": [], "ignored": 0, "usage": {}}
    fam["verify_repair"] = rec
    vfix_path = out_dir / f"raw_{fam['name']}_vfix.txt"
    prev_rec = prev.get("verify_repair") or {}
    if prev_rec.get("called") and vfix_path.is_file():      # --resume：上次已做过反馈修正的族复用修正稿，不再花钱
        fixed = vfix_path.read_text(encoding="utf-8")
        rec.update(called=True, status="reused", usage=dict(prev_rec.get("usage") or {}))
    else:
        rec["called"] = True
        try:
            fixed, usage = llm_fn(build_verify_repair_prompt(prompt_text, fam["dropped"], raw_text))
        except Exception as ex:                             # 端点 / 网络失败：如实记录，不中断整批
            rec.update(status="call_failed", error=repr(ex)[:300])
            return
        vfix_path.write_text(fixed, encoding="utf-8")
        rec["usage"] = {k: (usage or {}).get(k) for k in ("input_tokens", "output_tokens")}
        for k in ("input_tokens", "output_tokens"):        # 反馈调用的用量累加
            fam["usage"][k] = (fam["usage"].get(k) or 0) + int(rec["usage"].get(k) or 0)
        rec["status"] = "done"
    try:
        fix = parse_fix(fixed)
    except CatalogContractError as ex:
        rec.update(status="contract_failed", error=str(ex)[:300])
        return
    frozen = {s["signal"] for s in fam["kept"]}
    rec["ignored"] = sum(1 for s in fix["signals"] if s["signal"] in frozen)
    res = verify_signals(prom, [s for s in fix["signals"] if s["signal"] not in frozen], members,
                         start=start, end=end, job_aliases=job_aliases, check_sanity=True, max_rate_window=max_rate_window,
                         metric_intervals=metric_intervals, owner_labels=owner_labels)
    rec["added"] = [s["signal"] for s in res["kept"]]
    rec["failed_again"] = [{"signal": s["signal"], "reason": s["reason"]} for s in res["dropped"]]
    rec["failed_again"] += [{"signal": r["signal"], "reason": "output contract: " + r["reason"]} for r in fix["rejected"]]
    fam["kept"] = [*fam["kept"], *res["kept"]]
    used = {s["group"] for s in fam["kept"]}
    fam["groups"] = {g: q for g, q in {**base_groups, **fix["groups"]}.items() if g in used}


def synthesize(plumbing_path, out_dir, *, llm_fn=None, meta=None, prom=None, dry_run: bool = False,
               families=None, resume: bool = False, model: str = "", effort: str = "", at: str | None = None,
               verify_repair: bool = False, now: datetime | None = None) -> dict:
    """跑完第 0 步。llm_fn(提示词) → 模型原文；meta / prom 可注入（测试用假采集）。返回各族结果与产物路径。
    verify_repair=True：实测验证有信号被丢弃时，把原因反馈给模型让它重写一次（每族至多一次，会产生额外调用）。"""
    plumbing_path, out_dir = Path(plumbing_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plumbing = yaml.safe_load(plumbing_path.read_text(encoding="utf-8"))
    adp: SystemAdapter = load_adapter(plumbing_path)           # 接入事实先得能被现行加载器加载（清单、别名、索引）
    comparison_window, specs = _load_synthesis(plumbing, plumbing_path)
    rate_window = rate_window_max(comparison_window)           # 窗口上限：由对比窗口长度推出，不写死
    if families:
        wanted = set(families)
        unknown = sorted(wanted - {s["name"] for s in specs})
        if unknown:
            raise ValueError(f"没有这些来源族：{unknown}（可选 {[s['name'] for s in specs]}）")
        specs = [s for s in specs if s["name"] in wanted]
    members, roles, _, _ = adp.load_inventory()
    meta = meta or PromMeta(adp.prom_endpoint)
    now = (now or datetime.now(timezone.utc)).replace(second=0, microsecond=0)   # 对齐到整分钟：选出的时段不随启动时刻变

    # 1. 参考时段（系统在线的一段）与指标事实采集（零 LLM）。都对着参考时刻做：系统现在没在跑时，「看现在」会是空壳。
    reference = _reference_window(meta, specs, at, now)
    harvest_path = out_dir / "harvest.json"
    if resume and harvest_path.is_file():
        harvest = json.loads(harvest_path.read_text(encoding="utf-8"))
        missing = [s["name"] for s in specs if s["name"] not in harvest]
        if missing:
            raise ValueError(f"--resume 的 harvest.json 里没有这些来源族：{missing}；换一个 --out 或不带 --resume")
        stale = [n for n in harvest if any("interval" not in f for f in (harvest[n].get("metrics") or {}).values())]
        if stale:
            raise ValueError(f"--resume 的 harvest.json 不是现行格式（缺采样间隔）：{stale}；换一个 --out 或不带 --resume")
    else:
        harvest = {s["name"]: harvest_family(meta, s, reference["reference_time"], adp.owner_labels) for s in specs}
        harvest_path.write_text(json.dumps(harvest, ensure_ascii=True, indent=1), encoding="utf-8")

    empty = [s["name"] for s in specs if not harvest[s["name"]]["metrics"]]
    if empty:                                                  # 护栏：参考时段里系统的每一部分都得是可观测的
        raise ValueError(f"这些来源族在参考时刻 {reference['reference_time']} 没有任何指标：{empty}"
                         f"（参考时段不对，或系统当时只有一部分在运行；可用 --at 显式给参考时刻）")

    # 2. 逐族提示词（确定性；指纹入清单）
    members_roles = sorted(zip(members, (roles[m] for m in members)))
    fam_out, prompts = [], {}
    for spec in specs:
        text = build_prompt(spec, harvest[spec["name"]]["metrics"], members_roles, rate_window=rate_window,
                            owner_labels=adp.owner_labels)
        prompts[spec["name"]] = text
        (out_dir / f"prompt_{spec['name']}.txt").write_text(text, encoding="utf-8")
        fam_out.append({"name": spec["name"], "metrics": len(harvest[spec["name"]]["metrics"]),
                        "prompt_chars": len(text), "est_tokens": max(1, round(len(text) / 4)),
                        "usage": {}, "repaired": False, "reused": False, "repair_calls": 0})
    if dry_run:
        return {"dry_run": True, "families": fam_out, "out_dir": out_dir, "reference_window": reference, "rate_window": rate_window}

    # 3. 逐族：调模型 → 合约核对（不通过时至多一次修正调用）→ 表达式实测验证。每族跑完即写清单，中途失败也留下记录。
    prom = prom or PromClient(adp.prom_endpoint, step="60s")
    start, end = reference["start"], reference["end"]
    manifest_path = out_dir / MANIFEST
    prev = json.loads(manifest_path.read_text(encoding="utf-8")) if (resume and manifest_path.is_file()) else {}
    prev_ok = {f["name"]: f for f in prev.get("families", []) if f.get("status") == "ok"}
    for fam in fam_out:
        name = fam["name"]
        spec = next(s for s in specs if s["name"] == name)
        parse = lambda text: parse_catalog(text, known_metrics=set(harvest[name]["metrics"]),  # noqa: E731
                                           allowed_owner_modes=spec["allowed_owner_modes"], members=members)
        raw_path = out_dir / f"raw_{name}.txt"
        text = None
        if name in prev_ok and raw_path.is_file():              # --resume：上次已通过合约的族不再花钱，复用原文
            text = raw_path.read_text(encoding="utf-8")
            fam.update(usage=prev_ok[name].get("usage") or {}, reused=True)
        else:
            try:
                text, usage = llm_fn(prompts[name])             # 传输层返回（正文, 用量）
            except Exception as ex:                             # 端点 / 网络失败：记为失败并继续，不中断整批
                fam.update(status="call_failed", error=repr(ex)[:300], kept=[], dropped=[])
                text = None
            if text is not None:
                raw_path.write_text(text, encoding="utf-8")
                fam["usage"] = {"input_tokens": (usage or {}).get("input_tokens"),
                                "output_tokens": (usage or {}).get("output_tokens")}
        if text is not None:
            try:
                parsed = parse(text)
            except CatalogContractError as ex:
                first = str(ex)
                if fam["reused"]:                                # 复用的族不再修正
                    fam.update(status="failed", error=first, kept=[], dropped=[])
                    text = None
                else:
                    fam["repair_calls"] = 1
                    raw_path.with_name(f"raw_{name}_rejected.txt").write_text(text, encoding="utf-8")
                    try:
                        fixed, usage2 = llm_fn(build_repair_prompt(prompts[name], first, text))
                    except Exception as ex2:
                        fam.update(status="failed", error=f"{first} | repair call failed: {repr(ex2)[:200]}",
                                   kept=[], dropped=[])
                        text = None
                    else:
                        raw_path.write_text(fixed, encoding="utf-8")   # 采纳的是修正稿：--resume 复用的是这一份
                        for k in ("input_tokens", "output_tokens"):   # 修正调用的用量累加
                            fam["usage"][k] = (fam["usage"].get(k) or 0) + ((usage2 or {}).get(k) or 0)
                        try:
                            parsed = parse(fixed)
                        except CatalogContractError as ex2:
                            fam.update(status="failed", error=f"{first} | repair: {ex2}", kept=[], dropped=[])
                            text = None
                        else:
                            fam["repaired"] = True
            if text is not None:
                intervals = {n: f.get("interval") for n, f in harvest[name]["metrics"].items()}
                res = verify_signals(prom, parsed["signals"], members, start=start, end=end, job_aliases=adp.job_aliases,
                                     check_sanity=True, max_rate_window=rate_window, metric_intervals=intervals,
                                     owner_labels=adp.owner_labels)
                # 合约按信号级拒收的条目与实测验证丢弃的一起记录、一起反馈修正
                contract_rejected = [{**{k: r[k] for k in ("signal", "expr", "profile", "owner_mode")},
                                      "reason": "output contract: " + r["reason"]} for r in parsed["rejected"]]
                fam.update(status="ok", error="", groups=parsed["groups"], orphan_groups=parsed["orphan_groups"],
                           contract_rejected=[r["signal"] for r in parsed["rejected"]], **res)
                fam["dropped"] = [*fam["dropped"], *contract_rejected]
                if verify_repair and fam["dropped"]:                   # 有信号被验证丢弃：把原因反馈给模型重写一次
                    _feed_back_verification(
                        fam, raw_text=text, prompt_text=prompts[name], prev=prev_ok.get(name) or {}, out_dir=out_dir,
                        base_groups=parsed["groups"], llm_fn=llm_fn, prom=prom, members=members,
                        start=start, end=end, job_aliases=adp.job_aliases, max_rate_window=rate_window,
                        metric_intervals=intervals, owner_labels=adp.owner_labels,
                        parse_fix=lambda t: parse_catalog(
                            t, known_metrics=set(harvest[name]["metrics"]),
                            allowed_owner_modes=spec["allowed_owner_modes"], members=members,
                            extra_groups=parsed["groups"]),
                    )
                (out_dir / f"parsed_{name}.json").write_text(
                    json.dumps({"groups": fam["groups"], "orphan_groups": fam["orphan_groups"], "kept": fam["kept"],
                                "dropped": fam["dropped"], "verify_repair": fam.get("verify_repair") or {},
                                "contract_rejected": fam.get("contract_rejected") or []}, ensure_ascii=True, indent=1),
                    encoding="utf-8")
        manifest_path.write_text(json.dumps(_manifest(fam_out, prompts, plumbing_path, model, effort, reference, rate_window,
                                                      verify_repair=verify_repair), ensure_ascii=True, indent=1), encoding="utf-8")

    # 4. 拼目录：只收成功的族；没有任何信号通过验证即报错（清单已入档）
    ok_fams = [f for f in fam_out if f["status"] == "ok"]
    if not any(f["kept"] for f in ok_fams):
        raise ValueError("no signal kept: 没有任何信号通过合约与实测验证（见各 raw_*.txt 与清单里的 error）")
    catalog_path = write_catalog(assemble_catalog(plumbing, ok_fams), out_dir / "catalog_synth.yaml")
    synth = load_adapter(catalog_path)                        # 必须能被现行加载器加载
    manifest = {
        **_manifest(fam_out, prompts, plumbing_path, model, effort, reference, rate_window, verify_repair=verify_repair),
        "catalog": str(catalog_path), "catalog_fingerprint": synth.telemetry_fingerprint,
        "signals": len(synth.metrics), "groups": len(synth.metric_groups),
        "renamed": [{**r, "family": f["name"]} for f in fam_out for r in f.get("renamed", [])],
        # 状态事件覆盖（不看任何案）：清单里每个成员是否至少被一条状态事件类信号解析到。没有自己抓取目标的成员
        # （其状态只能经由别的成员导出的指标来量）不作要求；两类都如实列出。
        "state_event_coverage": state_event_coverage(
            prom, [{k: s[k] for k in ("signal", "expr", "owner_mode", "profile")} for f in ok_fams for s in f["kept"]
                   if s.get("profile") in STATE_EVENT_PROFILES and not s["owner_mode"].startswith("edge:")],
            members, start=start, end=end, job_aliases=adp.job_aliases, owner_labels=adp.owner_labels),
    }
    with_target = scraped_members(prom, [m for s in specs for m in s["matches"]], members, start=start, end=end,
                                  job_aliases=adp.job_aliases, owner_labels=adp.owner_labels)
    manifest["state_event_coverage"].update(
        without_scrape_target=sorted(set(members) - with_target),
        required_uncovered=sorted(set(manifest["state_event_coverage"]["uncovered"]) & with_target))
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=True, indent=1), encoding="utf-8")
    return {"dry_run": False, "families": fam_out, "catalog_path": catalog_path, "adapter": synth,
            "manifest_path": manifest_path, "reference_window": reference, "rate_window": rate_window}


def _source_zh(reference: dict) -> str:
    return "显式给定" if reference["source"] == "given" else "自动选取"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plumbing", default=DEFAULT_PLUMBING, help="接入事实文件（相对仓库根）")
    ap.add_argument("--out", default="delta_rca/outputs/stage0_catalog", help="产物目录，相对仓库根，须在 delta_rca/outputs/ 下")
    ap.add_argument("--model", default="MiniMax-M3")
    ap.add_argument("--effort", default="", help="传给 call_llm；空=M3 端点默认（不思考）")
    ap.add_argument("--families", default="", help="只跑这些来源族（逗号分隔；空=全部）")
    ap.add_argument("--dry-run", action="store_true", help="只采集与生成提示词、报体量，不调模型")
    ap.add_argument("--resume", action="store_true", help="复用已有的 harvest.json 与已通过合约的族的原文")
    ap.add_argument("--verify-repair", action="store_true",
                    help="实测验证有信号被丢弃时，把「哪条、为什么」反馈给模型让它重写一次（每族至多一次；会产生额外调用）")
    ap.add_argument("--at", default="", help="参考时刻（RFC3339 带时区）：系统在线的一个时间点，验证窗取它之前 15 分钟；"
                                                "空=自动取「全部抓取目标都在线」的最近一段")
    a = ap.parse_args(argv)
    out_dir = _guard_out(ROOT / a.out)
    families = [x.strip() for x in a.families.split(",") if x.strip()]
    if a.dry_run:
        res = synthesize(ROOT / a.plumbing, out_dir, dry_run=True, families=families, resume=a.resume, at=a.at or None)
        for f in res["families"]:
            print(f"  {f['name']}: 指标 {f['metrics']} 个，提示词 {f['prompt_chars']} 字符（约 {f['est_tokens']} token）")
        ref = res["reference_window"]
        print(f"零 LLM 试跑完成：规则版本 {rules_meta()[0]}；参考时刻 {ref['reference_time']}（{_source_zh(ref)}），验证窗 "
              f"{ref['start']} ~ {ref['end']}；窗口上限 {res['rate_window']}；{len(res['families'])} 个来源族，合计约 "
              f"{sum(f['est_tokens'] for f in res['families'])} token 输入；产物在 {out_dir}")
        return
    sys.path.insert(0, str(ROOT / "baselines/zeroshot"))
    import run_zeroshot                                      # 只读复用传输层
    key = run_zeroshot._load_api_key()
    effort = a.effort or None
    llm_fn = lambda p: run_zeroshot.call_llm(p, key, a.model, effort)   # noqa: E731
    res = synthesize(ROOT / a.plumbing, out_dir, llm_fn=llm_fn, families=families, resume=a.resume,
                     model=a.model + ("/" + a.effort if a.effort else ""), effort=a.effort, at=a.at or None,
                     verify_repair=a.verify_repair)
    for f in res["families"]:
        u = f.get("usage") or {}
        vr = f.get("verify_repair") or {}
        vr_txt = ""
        if a.verify_repair:
            vr_txt = (f"；反馈修正 {vr.get('status')}，补入 {vr.get('added')}，仍不过 {[x['signal'] for x in vr.get('failed_again') or []]}"
                      if vr else "；反馈修正 无需（没有信号被丢弃）")
        print(f"  {f['name']}: {f['status']}，指标 {f['metrics']} 个，通过验证 {len(f['kept'])} 条、"
              f"丢弃 {len(f['dropped'])} 条，token in {u.get('input_tokens')} / out {u.get('output_tokens')}"
              + (f"（{f['error'][:160]}）" if f.get("error") else "") + vr_txt)
    adp = res["adapter"]
    ref = res["reference_window"]
    print(f"合成目录：{adp.system_name}，{len(adp.metrics)} 条信号 / {len(adp.metric_groups)} 类，目录指纹 "
          f"{adp.telemetry_fingerprint}；参考时刻 {ref['reference_time']}（{_source_zh(ref)}），窗口上限 {res['rate_window']}；"
          f"产物 {res['catalog_path']}")


if __name__ == "__main__":
    main()
