"""Offline checks for the supplementary SCF-142 analyses."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from delta_rca.paper_results import review_statistics as review


def test_rank_bands_and_transitions_preserve_gross_flows():
    assert [review.rank_band(list(range(n)) + ["x"], "x") for n in range(6)] == [0, 1, 1, 2, 2, 3]
    assert review.rank_band([], "x") == 3
    full = np.array([[0, 1, 3], [0, 3, 1]])
    variant = np.array([[3, 0, 3]])
    matrix = review.transitions(full, variant)
    assert matrix[0, 3] == 1 and matrix[1, 0] == matrix[3, 0] == 0.5
    assert matrix.sum() == 3 and matrix[0].sum() == matrix[:, 0].sum()


def test_macro_gives_groups_equal_weight():
    assert review.macro(np.array([0, 0, 1]), np.array(["a", "a", "b"])) == 50


def test_review_results_and_manuscript():
    if not review.compute.BARO_RECORDS.exists():
        pytest.skip("requires the SCF-142 scoring targets")
    data = review.build()
    assert data == json.loads(review.RESULT.read_text())
    text = " ".join((review.ROOT / "delta_rca/paper/main.tex").read_text().replace(r"\%", "%").split())
    blocks = data["backbones"]
    assert (data["clusters"], data["draws"], data["seed"]) == (71, 20000, 20261220)
    assert len(blocks) == 6
    ours = [v["methods"][review.main_table.OURS] for v in blocks.values()]
    for field, expected in (("pool_hits", (136, 139)), ("conditional_ac1", (77.2, 85.6)),
                            ("macro_type", (68.7, 74.8)), ("macro_family", (68.9, 75.6)),
                            ("confirmed_ac1", (75.4, 83.0)), ("gateway_fpr", (6.2, 10.6))):
        values = [round(m[field], 1) for m in ours]
        assert (min(values), max(values)) == expected
    comps = [v for b in blocks.values() for v in b["comparisons"].values()]
    assert len(comps) == 7 and min(c["ci95_pp"][0] for c in comps) > 0
    weakest = min(comps, key=lambda c: c["gap_pp"])
    assert [round(x, 1) for x in weakest["ci95_pp"]] == [11.8, 30.8]
    assert max(abs(x["confirmed_ac1"]-x["ac1"]) for x in ours) < 1.11
    matrix = np.array(blocks["Qwen3.5-Flash"]["transitions"]["raw_feed"])
    assert matrix[0].tolist() == [68, 10, 14, 18] and matrix[1:, 0].sum() == 9
    for phrase in ("11.8 to 30.8 percentage points", "136 to 139", r"77.2% to 85.6%",
                   r"68.7% to 74.8%", r"68.9% to 75.6%", r"75.4% to 83.0%",
                   r"6.2% to 10.6%", "32 fell outside the top 3"):
        assert phrase in text


def test_review_tables_and_forest_match_frozen_results():
    from delta_rca.paper_results import review_figures as figures

    data = json.loads(review.RESULT.read_text())
    table = figures.ROBUSTNESS.read_text()
    matrix = figures.TRANSITIONS.read_text()
    assert table == figures.robustness(data)
    assert matrix == figures.transitions(data)
    assert r"GPT-5.6-Terra & 78.2 & 74.5 & 72.2 & $\leq 127/142$ & 137/142 & 81.0" in table
    assert "1 & 68 & 10 & 14 & 18 & 110" in matrix
    assert "Total & 77 & 13 & 21 & 31 & 142" in matrix
    assert figures.FOREST.read_bytes().startswith(b"%PDF-")
    assert all(r"\toprule" in t and r"\bottomrule" in t for t in (table, matrix))
    source = (figures.PAPER / "main.tex").read_text()
    rq1 = source.split(r"\label{sec:rq1}")[1].split(r"\label{sec:rq2}")[0]
    assert "figures/fig-rq1-intervals.pdf" in rq1
    assert r"\input{tables/rq1-robustness}" in rq1
    assert figures.EVENTS.read_text() == figures.events(data)
    rq2 = source.split(r"\label{sec:rq2}")[1].split(r"\label{sec:rq3}")[0]
    assert r"\input{tables/rq2-events}" in rq2
    assert r"\ref{tab:rank-transitions}" in source.split(r"\label{sec:ablation}")[1].split(r"\section{Discussion}")[0]
    assert r"\input{tables/rank-transitions}" in source.split(r"\appendix")[1]


def test_paper_numeric_claims_and_scope():
    from delta_rca.policy import DEFAULT_GUARDRAILS as limits
    from delta_rca.stage2_distill.delta import count_delta
    from delta_rca.eval.inspected_cases import inspected_as_of
    import ast
    import yaml

    root = review.ROOT
    paper = root / "delta_rca/paper"
    text = " ".join((paper / "main.tex").read_text().split())
    catalog = yaml.safe_load((root / "delta_rca/configs/gen3_adapter_synth_v8.yaml").read_text())
    assert (len(catalog["metrics"]), len(catalog["metric_groups"])) == (90, 24)
    assert "90 retained metrics in 24 groups" in text
    assert "state events for 17 of 18 inventory entries" in text
    assert "eight initial calls and one revision" in text
    # 2026-12-22 §4 去工程细节批（用户「其他的正常修改」）：每格字符预算的数值不再写进论文（只留「有固定预算、省略会标出」），
    #   原先逐字锁那两句的两条断言随之去掉；代码侧的数值锁（= policy.Guardrails）保留。
    assert (limits.own_chars, limits.event_chars, limits.from_zero_chars,
            limits.edge_chars, limits.note_chars) == (400, 240, 140, 320, 240)
    assert "Each cell holds a fixed character budget" in text
    assert count_delta(4, 2)["magnitude"] == .5 and count_delta(4, 2)["delta"] == -2
    assert r"$|F-B|/\max(B,\sqrt{B+1})$" in text
    assert "order comparable edges by decreasing magnitude" in text
    svg = (paper / "figures/src/fig-framework.svg").read_text()
    assert 'id="metrics-to-baro"' in svg and "CPU &amp;" in svg and ">memory<" in svg
    mod = ast.parse((root / "baselines/decoprca/decoprca_adapter.py").read_text())
    signals, = [ast.literal_eval(n.value) for n in mod.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", "") == "SIGNALS" for t in n.targets)]
    assert signals == ("cpu_usage", "cpu_throttling", "memory_usage", "pod_restart_count",
                       "up_status", "http_server_latency_p95")
    if review.compute.BARO_RECORDS.exists():
        gt = set(review.compute.load_gt())
        seen = inspected_as_of(review.compute.load_registry()["ledger_as_of"])
        assert (len(gt & seen), len(gt - seen)) == (72, 70)
    results = json.loads(review.RESULT.read_text())
    models = [b["methods"] for b in results["backbones"].values()]
    baselines = list(results["statistical"].values()) + [
        m for block in models for name, m in block.items() if name != review.main_table.OURS]
    assert [round(max(m[k] for m in baselines), 1) for k in ("macro_type", "macro_family")] == [50.2, 44.8]
    assert r"50.2\% and 44.8\%" in text
    for key in ("gateway_precision", "gateway_recall"):
        values = [block[review.main_table.OURS][key] for block in models]
        assert f"{min(values):.1f}\\% to {max(values):.1f}\\%" in text


def test_floatcheck_distinguishes_appendix_tables():
    from delta_rca.paper.notes.floatcheck import check
    assert check(["Table 1 lists results. Table A.1 shows transitions.\nTable 1: Results",
                  "Table A.1: Transitions"])[("Table", "A.1")] == (1, 2)
    with pytest.raises(ValueError, match="precedes"):
        check(["Figure 1: Diagram", "See Fig. 1."])


def test_group_comparators_and_refill_bounds():
    results = json.loads(review.RESULT.read_text())
    rows = [block["methods"]["delta_rca"] for block in results["backbones"].values()]
    assert [r["first_eight_hits"] for r in rows] == [128, 126, 126, 129, 126, 127]
    assert [r["pool_hits"]-r["first_eight_hits"] for r in rows] == [9, 11, 13, 9, 10, 10]
    assert [r["late_pool_top1_hits"] for r in rows] == [3.75, 7, 4, 5, 8, 6]
    for key, n, baselines in (
        ("state_event", 77, [70.1, 63.6, 76.6, 62.3, 55.8, 72.7]),
        ("no_state_event", 65, [43.1, 36.9, 41.5, 46.2, 46.2, 33.8]),
    ):
        assert [round(r[key]["baseline_ac1"], 1) for r in rows] == baselines
        assert all(r[key]["n"] == n and r[key]["ac1"] > r[key]["baseline_ac1"] for r in rows)
    text = " ".join((review.ROOT / "delta_rca/paper/main.tex").read_text().split())
    for claim in ("126 to 129 cases", "9 to 13 cases", "3.75 to 8 top-1 hits",
                  r"59.2\% to 70.8\% AC@1", r"33.8\% to 46.2\%", "bound initial recall from above"):
        assert claim in text
