"""Offline paired sensitivity analysis for the SCF-142 paper. Aggregate outputs only."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from delta_rca.paper_results import ablation_table, collect, compute, fault_family, main_table

RESULT = Path(__file__).with_name("review_statistics.json")
SEED = 20261220
DRAWS = 20000
GATEWAY = "blockchain-gateway"


def rank_band(ranking, target):
    """1, 2–3, 4–5, absent from top five. Empty output is in the last band."""
    if target not in ranking[:5]:
        return 3
    i = ranking.index(target)
    return 0 if i == 0 else 1 if i < 3 else 2


def transitions(full, variant):
    """Per-pair mean counts. Rows are full-method bands, columns are variant bands."""
    tables = [np.bincount(4*a+b, minlength=16).reshape(4, 4)
              for a, b in product(full, variant)]
    return np.mean(tables, axis=0)


def macro(scores, labels):
    return float(np.mean([scores[labels == k].mean() for k in sorted(set(labels))]) * 100)


def build():
    gt = compute.load_gt()
    ids = sorted(gt)
    configs = defaultdict(list)
    confirmed = []
    families = fault_family.load_families()
    family, kind = map(np.array, zip(*(families[s] for s in ids)))
    for i, sid in enumerate(ids):
        path, = fault_family.GT_DIR.glob(f"{sid}__*/ground_truth.json")
        doc = json.loads(path.read_text())
        # Raw target retains the separate row-lock tables before service-level scoring.
        configs[doc["fault"]["type"], doc["fault"]["target"]].append(i)
        confirmed.append(doc["verification"]["effect_status"] == "confirmed")
    pairs = np.array(list(configs.values()))
    if pairs.shape != (71, 2) or sum(confirmed) != 140:
        raise ValueError("SCF-142 configuration or verification counts changed")
    draws = np.random.default_rng(SEED).integers(len(pairs), size=(DRAWS, len(pairs)))
    target = np.array([gt[s] == GATEWAY for s in ids])

    def read(ref):
        cases = collect.load_snapshot(ref)["cases"]
        by_id = {c["session_id"]: c for c in cases}
        if len(cases) != len(ids) or set(by_id) != set(ids):
            raise ValueError(f"Incomplete or duplicated cases in {ref}")
        return [by_id[s] for s in ids]

    def bands(runs):
        return np.array([[rank_band(c["ranking"], gt[s]) for s, c in zip(ids, run)] for run in runs])

    reference_routes = None

    def evaluate(cell):
        nonlocal reference_routes
        runs = [read(ref) for ref in cell.runs]
        ranks = bands(runs)
        hits = (ranks == 0).mean(axis=0)
        if not np.isclose(hits.sum(), cell.mean[0]):
            raise ValueError(f"AC@1 mismatch for {cell.key}")
        pred = np.array([[c["ranking"][:1] == [GATEWAY] for c in run] for run in runs])
        tp = int(pred[:, target].sum())
        denom = int(pred.sum())
        metrics = dict(ac1=100*hits.mean(), confirmed_ac1=100*hits[confirmed].mean(),
                       macro_type=macro(hits, kind), macro_family=macro(hits, family),
                       gateway_fpr=100*pred[:, ~target].mean(),
                       gateway_precision=100*tp/denom if denom else None,
                       gateway_recall=100*pred[:, target].mean())
        if cell.method == main_table.OURS:
            pools = [[c["pool_services"] for c in run] for run in runs]
            if any(p != pools[0] for p in pools) or any(len(p) != 10 or len(set(p)) != 10 for p in pools[0]):
                raise ValueError("Inconsistent pool membership or order")
            in_pool = [gt[s] in pool for s, pool in zip(ids, pools[0])]
            if hits[~np.array(in_pool)].any():
                raise ValueError("Correct first choice outside the pool")
            # Refill appends to at most eight nominees. A shorter original list
            # can include refills in the prefix, so this is an upper bound.
            prefix = np.array([gt[s] in p[:8] for s, p in zip(ids, pools[0])])
            metrics.update(pool_hits=sum(in_pool), conditional_ac1=100*hits[in_pool].mean(),
                           first_eight_hits=int(prefix.sum()),
                           late_pool_top1_hits=float(hits[~prefix].sum()),
                           sd_hits=float(np.std((ranks == 0).sum(axis=1), ddof=1)) if len(runs) > 1 else None)
            for run in runs:
                routes = [c["route"] for c in run]
                if set(routes) != {"state_event", "no_state_event"}:
                    raise ValueError("Unexpected state-event label")
                if reference_routes is None:
                    reference_routes = routes
                if routes != reference_routes:
                    raise ValueError("State-event groups differ across runs or backbones")
        return hits, ranks, metrics

    main = main_table.build()
    # Establish a common partition before evaluating any comparator.
    our_scores = {b: evaluate(cells[-1]) for b, cells in main["groups"]}
    stats = {c.method: evaluate(c) for c in main["stat"]}
    variants = {b["backbone"]: b["arms"] for b in ablation_table.build()["blocks"]}
    results = {}
    for backbone, cells in main["groups"]:
        model_scores = {c.method: evaluate(c) for c in cells[:-1]}
        model_scores[main_table.OURS] = our_scores[backbone]
        methods = {**stats, **model_scores}
        ours, full, metrics = methods.pop(main_table.OURS)
        for route in ("state_event", "no_state_event"):
            mask = np.array(reference_routes) == route
            scores = {key: float(100 * values[0][mask].mean()) for key, values in methods.items()}
            if len(scores) != 16:
                raise ValueError("Expected all 16 comparators in each event group")
            best_score = max(scores.values())
            metrics[route] = dict(n=int(mask.sum()), ac1=float(100 * ours[mask].mean()),
                                  baseline_ac1=best_score,
                                  strongest=[k for k, v in scores.items() if v == best_score])
        best = max(v[0].sum() for v in methods.values())
        intervals = {}
        for name, (scores, _, _) in methods.items():
            if scores.sum() == best:
                diff = (ours-scores)[pairs].mean(axis=1)*100
                ci = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
                intervals[name] = dict(gap_pp=float(diff.mean()), ci95_pp=ci.tolist())
        maps = {}
        for arm in variants[backbone]:
            if arm.label in ("raw_feed", "nofacts", "bare_table"):
                matrix = transitions(full, bands([read(r.ref) for r in arm.runs]))
                if not np.isclose(matrix[0].sum()-matrix[:, 0].sum(), ours.sum()-arm.mean[0]):
                    raise ValueError("Transition counts disagree with Table 9")
                maps[arm.label] = matrix.tolist()
        results[backbone] = dict(comparisons=intervals, transitions=maps,
                                 methods={m: data[2] for m, data in model_scores.items()})
    return dict(seed=SEED, draws=DRAWS, clusters=len(pairs), rank_bands=["1","2-3","4-5",">5 or absent"],
                statistical={m:v[2] for m,v in stats.items()}, backbones=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the aggregate file")
    args = parser.parse_args()
    rendered = json.dumps(build(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.write:
        RESULT.write_text(rendered)
    elif RESULT.read_text() != rendered:
        raise SystemExit("review_statistics.json differs from the frozen rankings")
    print(f"Verified {RESULT.name}")
