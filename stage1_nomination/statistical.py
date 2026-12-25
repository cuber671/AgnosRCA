"""B 统计通路（delta_rca 第一层）：BARO 鲁棒 z 分 → 全成员分榜。GT 盲、确定性。

只读复用 baselines/baro/run_baro 的数据面（build_frame：Prometheus 只读查询，
cpu/mem 按 Pod 求和归服务列）与 baro 包的 bocpd / robust_scorer / preprocess；
**不改 baselines 代码**。与归档 run_baro 的差别只有一处：归档只落盘 top-5
名次，本模块落盘全部服务的名次与分数（分数 = robust_scorer 内部算完即弃的
「故障期鲁棒 z 分最大值」，按同一代码路径复原，见 robust_scores）。

用法（转储全部案的全量分；输出只允许落在 delta_rca/outputs/ 下）：
  .venv/bin/python delta_rca/stage1_nomination/statistical.py \
      --out <统计路转储目录> [--resume] \
      [--check <归档 BARO run_records.jsonl：非 GT 的一致性核对，top-5 须逐案一致>]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[2]
for p in ("baselines/baro", "src"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))

from baro.anomaly_detection import bocpd                          # noqa: E402
from baro.root_cause_analysis import preprocess, robust_scorer    # noqa: E402
import run_baro                                                    # noqa: E402  只读复用数据面

from delta_rca.adapter import load_adapter                         # noqa: E402  告警包文件名后缀

ALLOWED_OUT_PARTS = ("delta_rca", "outputs")
NO_CHANGEPOINT = "NO_IN_WINDOW_CHANGEPOINT"


def robust_scores(df: pd.DataFrame, split: int) -> dict[str, float]:
    """复原 robust_scorer 内部分数：前 split 行为正常段拟合 RobustScaler，
    其余为故障段，逐列取 z 分最大值。列集合与 robust_scorer(...).ranks 一致。"""
    normal = preprocess(data=df.head(split), dataset=None, dk_select_useful=False)
    anomal = preprocess(data=df.tail(len(df) - split), dataset=None, dk_select_useful=False)
    keep = [c for c in normal.columns if c in anomal.columns]
    out = {}
    for col in keep:
        scaler = RobustScaler().fit(normal[col].to_numpy().reshape(-1, 1))
        out[col] = float(scaler.transform(anomal[col].to_numpy().reshape(-1, 1))[:, 0].max())
    return out


def reduce_to_services(ranks: list[str], col_scores: dict[str, float]) -> tuple[list[str], dict[str, float]]:
    """列名次/列分 → 服务名次/服务分：服务取其各列的最优名次（与归档 run_baro
    同一归约），分数取各列最高分。列集不一致 fail-fast。"""
    if set(ranks) != set(col_scores):
        raise ValueError(f"分数列集与名次列集不一致：差集={set(ranks) ^ set(col_scores)}")
    best_rank: dict[str, int] = {}
    best_score: dict[str, float] = {}
    for i, col in enumerate(ranks):
        svc = col.rsplit("_", 1)[0]
        best_rank.setdefault(svc, i + 1)
        best_score[svc] = max(best_score.get(svc, float("-inf")), col_scores[col])
    ranking = sorted(best_rank, key=lambda s: (best_rank[s], s))
    return ranking, {s: best_score[s] for s in ranking}


def statistical_nominate(sess_dir: Path, cand_names: list[str]) -> dict:
    """B 通路提名。返回 {status, ranking, scores, column_ranks, column_scores,
    anomaly_timestep, n_columns, wall_seconds}。签名不含 GT；窗内无变化点时
    如实返回空榜（与归档同语义，不伪造排序）。"""
    t0 = time.time()
    df = run_baro.build_frame(Path(sess_dir), cand_names)
    anomalies = bocpd(df)
    base = {"n_columns": int(df.shape[1] - 1),
            "anomaly_timestep": int(anomalies[0]) if anomalies else None}
    if not anomalies or anomalies[0] >= len(df):
        return {**base, "status": NO_CHANGEPOINT, "ranking": [], "scores": {},
                "column_ranks": [], "column_scores": {},
                "wall_seconds": round(time.time() - t0, 1)}
    ranks = robust_scorer(df, anomalies=anomalies)["ranks"]
    col_scores = robust_scores(df, int(anomalies[0]))
    ranking, scores = reduce_to_services(ranks, col_scores)
    return {**base, "status": "OK", "ranking": ranking, "scores": scores,
            "column_ranks": ranks, "column_scores": col_scores,
            "wall_seconds": round(time.time() - t0, 1)}


def _guard_out(path: Path) -> Path:
    """隔离守卫：产物只允许写进 delta_rca/outputs/，绝不碰现役 outputs/。"""
    parts = path.resolve().relative_to(ROOT).parts
    if parts[:2] != ALLOWED_OUT_PARTS:
        raise ValueError(f"输出路径越界（只允许 delta_rca/outputs/ 下）：{path}")
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="相对仓库根，须在 delta_rca/outputs/ 下")
    ap.add_argument("--resume", action="store_true", help="已有逐案 JSON 则跳过")
    ap.add_argument("--check", default="outputs/paper_final_142/statistical/baro/run_records.jsonl",
                    help="归档 BARO run_records（非 GT 核对：top-5 须逐案一致）")
    a = ap.parse_args(argv)
    out_dir = _guard_out(ROOT / a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_names = list(run_baro._entity_maps()[0])

    # 逐案目录以告警包存在为准：文件名后缀取自适配器告警映射（与第一层驱动同一来源）
    bundle_suffix = load_adapter().alerts.bundle_suffix
    recs = []
    for sd in sorted((ROOT / "data/sessions").iterdir()):
        if not (sd / f"{sd.name}{bundle_suffix}").exists():
            continue
        path = out_dir / f"{sd.name}.json"
        if a.resume and path.exists():
            recs.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        try:
            rec = {"session_id": sd.name, "method": "baro-full",
                   **statistical_nominate(sd, cand_names)}
        except Exception as ex:                    # 单案失败全保留，不中断整批
            rec = {"session_id": sd.name, "method": "baro-full", "status": "ERROR",
                   "error": repr(ex)[:200]}
        path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        recs.append(rec)
        print(f"[baro-full] {sd.name} {rec['status']} n_svc={len(rec.get('ranking', []))}",
              flush=True)

    (out_dir / "run_records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    n_ok = sum(r["status"] == "OK" for r in recs)
    n_ncp = sum(r["status"] == NO_CHANGEPOINT for r in recs)
    print(f"\n[baro-full] 完成：{len(recs)} 案，OK {n_ok}，无窗内变化点 {n_ncp}，"
          f"ERROR {len(recs) - n_ok - n_ncp}；逐案 JSON + run_records.jsonl 在 {out_dir}")

    check_path = ROOT / a.check
    if check_path.exists():
        archived = {r["session_id"]: r for r in
                    (json.loads(l) for l in check_path.read_text(encoding="utf-8").splitlines() if l.strip())}
        mism = []
        for r in recs:
            old = archived.get(r["session_id"], {}).get("ranking")
            new = r["ranking"][:5] if r["status"] == "OK" else None
            if old != new:
                mism.append({"session_id": r["session_id"], "archived": old, "now": new})
        (out_dir / "check_vs_archive.json").write_text(
            json.dumps({"n": len(recs), "n_mismatch": len(mism), "mismatches": mism},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[baro-full] 与归档 top-5 核对：{len(recs) - len(mism)}/{len(recs)} 一致"
              f"（不一致 {len(mism)} 案，明细在 check_vs_archive.json）")
    else:
        print(f"[baro-full] 未找到归档 {a.check}，跳过一致性核对")


if __name__ == "__main__":
    main()
