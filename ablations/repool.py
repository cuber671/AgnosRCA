"""第 1 步变体重放（去 A / 去 B）：从归档精确重建变体第一层目录（delta_rca/ablations；零 LLM、GT 盲）。

消融什么：正式方法第 1 步 = A（语义提名，每案 1 次 LLM，天然 top-5）+ B（BARO 统计全序）融合出 8 人池。
本模块按用户裁定生成两支变体的第一层产物，供 run_stage2.py --stage1-dir 重出第二层、正式第三层驱动全量判读：
  no_a  去 A（仅 BARO 圈人）：a=[]，b=stat_baro_full 全序（归档精确重放）→ 8 人池；
  no_b  去 B（仅语义提名）：a=原运行 a_ranking（归档，每案恰 5 条=A 路全部提名），b=[] → 5 人池
        （语义路天然 top-5，不凑 8；融合 A_CAP=5 整段收编，故归档即完整 A 输出，不重调模型避免重掷）。

确定性对账（逐案 fail-fast，只出集合级计数）：
  - ctx 用与 run_stage1_case 同一 build_context（同一告警包 + 同一适配器）重建，重建 topo 必须与原运行
    归档的 topo 逐字节一致；
  - 变体池里与原池共享的服务，其画像字段（bearing / first_onset / alert_count / topo_tag）必须与原归档
    逐一相同（这些是服务级告警事实，与池组成无关）；
  - 池身份复核：no_a 的池 == baro 全序前 8；no_b 的池 == a_ranking 全部成员。
池条目由同一 fuse_pool 组装（paths / rank / b_score / 画像字段与正式同源）；A、B 之外的第三路照旧只贴标签。

用法（相对仓库根）：
  .venv/bin/python delta_rca/ablations/repool.py --orig-stage1 delta_rca/outputs/stage1_m3_tl_onset \
      --arm no_a --baro delta_rca/outputs/stat_baro_full \
      --out delta_rca/outputs/ablation_stage1_repoolA
  # 之后：run_stage2.py --stage1-dir <本目录> --telemetry-cache delta_rca/outputs/stage2_telemetry_cache_synth_v8 \
  #   --out delta_rca/outputs/ablation_stage2_repoolA；再 run_stage3.py --stage2-dir <...> --route-policy <第三层策略>
  #   （提名层两支实测时用的是代码定向策略 structured_multimodal；该策略已于 2026-12-12 移出策略表，留档于归档目录）
批次记录：见 ablations/CATALOG.md「提名层」。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                        # noqa: E402
from delta_rca.stage1_nomination.contract import validate_pool                    # noqa: E402
from delta_rca.stage1_nomination.fuse import fuse_pool                            # noqa: E402
from delta_rca.stage1_nomination.semantic import A_OFF                            # noqa: E402
from delta_rca.stage1_nomination.statistical import _guard_out                    # noqa: E402
from delta_rca.stage1_nomination.topological import build_context                 # noqa: E402

ARMS = ("no_a", "no_b")
B_OFF = "B_OFF"                       # 与 run_stage1 的 b_res 状态字面量一致
POOL_FIELDS = ("bearing", "first_onset", "alert_count", "topo_tag")


def load_a_rankings(orig_dir: Path) -> dict[str, list[str]]:
    """原运行 run_records.jsonl 里的 A 路完整提名（a_ranking；融合 A_CAP=5 整段收编，故即全部）。"""
    recs = {}
    for line in (orig_dir / "run_records.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["status"].get("A") != "OK" or not r.get("a_ranking"):
            raise ValueError(f"A 路归档不完整（{r['session_id']} 状态 {r['status'].get('A')}）：不能当重放来源")
        recs[r["session_id"]] = list(r["a_ranking"])
    return recs


def load_baro(dump_dir: Path) -> dict[str, dict]:
    """statistical.py 转储里的 B 路全量序与分（只收 status=OK 的案）。"""
    recs = {}
    for line in (dump_dir / "run_records.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") == "OK" and r.get("ranking"):
            recs[r["session_id"]] = {"ranking": list(r["ranking"]), "scores": dict(r.get("scores") or {})}
    return recs


def build_doc(orig: dict, alerts: list, *, arm: str, members, edges, schema,
              baro: dict | None, a_ranking: list[str]) -> dict:
    """单案变体第一层文档：同一 build_context 重建 ctx → 同一 fuse_pool 抽掉一条输入 → 契约校验。
    逐案对账：重建 topo == 原归档 topo；共享服务的画像字段 == 原归档。告警列表由调用方从告警包读出。"""
    ctx = build_context(alerts, members, edges, schema)
    norm = lambda x: json.loads(json.dumps(x))           # JSON 规范化对齐（元组/列表不致误报）
    if norm(ctx["topo"]) != norm(orig.get("topo")):
        raise ValueError(f"{orig['session_id']} 重建 topo 与原归档不一致：告警包或拓扑面变了，先对齐再重放")
    orig_by_svc = {r["service"]: r for r in orig["pool"]}
    if arm == "no_a":
        if baro is None:
            raise ValueError("arm=no_a 必须给 baro 全量转储")
        fused = fuse_pool([], baro["ranking"], ctx, baro["scores"])
        status = {**orig["status"], "A": A_OFF}
    else:
        fused = fuse_pool(list(a_ranking), [], ctx, None)
        status = {**orig["status"], "B": B_OFF}
    shared = [r for r in fused["pool"] if r["service"] in orig_by_svc]
    for r in shared:
        o = orig_by_svc[r["service"]]
        bad = [f for f in POOL_FIELDS if r[f] != o[f]]
        if bad:
            raise ValueError(f"{orig['session_id']}/{r['service']} 重建画像字段与原归档不符：{bad}")
    want = (baro["ranking"][:8] if arm == "no_a" else list(a_ranking))
    got = [r["service"] for r in fused["pool"]]
    if got != want:
        raise ValueError(f"{orig['session_id']} 变体池与归档重放不一致：本臂池身份复核失败")
    doc = {**orig, "k": fused["k"], "pool": fused["pool"], "prior_order": fused["prior_order"],
           "gates": fused["gates"], "status": status, "usage": {}, "compressed": None, "prompt_chars": 0}
    doc.pop("a_error", None)
    doc.pop("a_raw_head", None)
    validate_pool(doc, members)
    return doc


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--orig-stage1", required=True, help="原运行第一层目录（相对仓库根；topo 与画像字段的对账来源）")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--baro", default="", help="statistical.py 转储目录（arm=no_a 必给；no_b 忽略）")
    ap.add_argument("--adapter", default="", help="外部系统适配器 YAML（空=默认，与正式运行同一份）")
    ap.add_argument("--sessions-dir", default="data/sessions")
    ap.add_argument("--out", required=True, help="变体第一层目录（相对仓库根，须在 delta_rca/outputs/ 下）")
    a = ap.parse_args(argv)
    if a.arm == "no_a" and not a.baro:
        raise ValueError("--arm no_a 必须给 --baro（statistical.py 转储目录）")

    orig_dir = ROOT / a.orig_stage1
    out_dir = _guard_out(ROOT / a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    adp = load_adapter(a.adapter or None)
    members, roles, _, edges = adp.load_inventory()
    schema = adp.alerts
    a_ranks = load_a_rankings(orig_dir)
    baro = load_baro(ROOT / a.baro) if a.baro else None

    sessions = [d for d in sorted((ROOT / a.sessions_dir).iterdir())
                if (d / f"{d.name}{schema.bundle_suffix}").exists()]
    missing = [d.name for d in sessions if d.name not in a_ranks
               or (a.arm == "no_a" and d.name not in baro)]
    if missing:
        raise ValueError(f"归档与数据集案号对不上：缺 {len(missing)} 案")
    n = 0
    for sd in sessions:
        orig = json.loads((orig_dir / f"{sd.name}.json").read_text(encoding="utf-8"))
        bundle = json.loads((sd / f"{sd.name}{schema.bundle_suffix}").read_text(encoding="utf-8"))
        doc = build_doc(orig, bundle[schema.alerts_field], arm=a.arm, members=members, edges=edges,
                        schema=schema, baro=(baro or {}).get(sd.name), a_ranking=a_ranks[sd.name])
        (out_dir / f"{sd.name}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        n += 1
        if n % 20 == 0:
            print(f"[repool:{a.arm}] {n}/{len(sessions)}", flush=True)
    (out_dir / "config.json").write_text(json.dumps({
        "arm": a.arm, "n": n, "orig_stage1": a.orig_stage1,
        "baro_dump": a.baro or None, "system_name": adp.system_name,
        "a_source": "orig_run_replay" if a.arm == "no_b" else None,
        "pool_note": "A 路天然 top-5，不凑 8" if a.arm == "no_b" else "BARO 全序 top-8",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[repool:{a.arm}] 完成：{n} 案，逐案 topo/画像/池身份对账全过；产物在 {out_dir}")


if __name__ == "__main__":
    main()
