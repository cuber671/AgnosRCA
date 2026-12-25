"""Offline checks for the six chain-side cases. No individual case output."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from delta_rca.paper_results import chain_faults as chain


def test_first_choice_and_coverage_are_separate():
    pool = ["chain", "blockchain-gateway", "api-gateway"] + list("abcdefg")
    rows = [
        (pool, ["chain", "a", "b", "c", "d"]),
        (pool, ["blockchain-gateway", "chain", "b", "c", "d"]),
        (pool, ["api-gateway", "a", "b", "c", "d"]),
        (pool[1:] + ["h"], list("abcde")),
    ]
    assert chain.count(rows, "chain") == (3, 2, 1, 1, 1, 1)
    with pytest.raises(ValueError, match="ranking"):
        chain.count([(pool, list("aaaab"))], "chain")
    with pytest.raises(ValueError, match="ranking"):
        chain.count([(pool, list("abcdz"))], "chain")
    with pytest.raises(ValueError, match="pool"):
        chain.count([(pool[:-1], list("abcde"))], "chain")


def test_frozen_table_matches_families():
    rows = chain.build()
    assert len(rows) == 6
    pools, top_five, hits, gateways, api_hits, _ = zip(*rows.values())
    assert [(min(v), max(v)) for v in (pools, top_five, hits, gateways)] == [
        (4, 5), (3.75, 5), (0, 3), (1, 5)]
    assert not any(api_hits)
    assert rows["DeepSeek-V4.1-Flash"] == (5, 4, 0, 5, 0, 1)
    assert rows["Qwen3.5-Plus"][:3] == (5, 4, 3)
    for pool, top5, first, gateway, api, other in rows.values():
        assert 0 <= first <= top5 <= pool <= 6
        assert first + gateway + api + other == 6
    assert chain.TABLE.read_text() == chain.render(rows)


def test_disruption_counts_weight_backbones_equally():
    by_backbone, by_type = chain.build_tables()
    # Twelve injection/backbone pairs per type, with repetitions averaged first.
    assert by_type == {
        "P2P delay": (4, 2, 0, 6.75, 0, 5.25),
        "Node partition": (11, 11, 7, 5, 0, 0),
        "RPC partition": (12, 11.75, 4.25, 7.75, 0, 0),
    }
    assert list(map(sum, zip(*by_type.values()))) == list(map(sum, zip(*by_backbone.values())))
    assert chain.TYPE_TABLE.read_text() == chain.render_types(by_type)


def test_chain_results_in_manuscript():
    text = " ".join(line for line in (chain.TABLE.parents[1] / "main.tex").read_text().splitlines()
                    if not line.lstrip().startswith("%"))
    text = " ".join(text.split())
    rq2 = text.split(r"\label{sec:rq2}")[1].split(r"\subsection{RQ3")[0]
    assert rq2.count(r"\input{tables/chain-faults}") == 1
    assert rq2.count(r"\input{tables/chain-types}") == 1
    assert r"50.0\% to 100.0\%" in rq2
    assert "The API gateway never ranked first" in rq2
    assert "highest top-1 miss rate" in text.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    assert "highest top-1 miss rate" in text.split(r"\label{sec:conclusion}")[1]


def test_family_comparisons_use_the_best_llm_within_each_family():
    data = chain.fault_family.build()
    groups = {r["block"] for r in data["rows"] if r["method"] == chain.main_table.OURS}
    sizes = {name: n for name, _, n in data["families"]}
    for name, own_range, baseline_range in [
        ("Resource--runtime", (5.25, 11), (20, 27)),
        ("Dependency", (6.25, 17.5), (20, 28)),
        ("Context--configuration", (4.75, 7), (7, 11)),
    ]:
        ours, best = [], []
        for group in groups:
            misses = {r["method"]: sizes[name] - r["h1"][name] for r in data["rows"]
                      if r["block"] == group}
            ours.append(misses.pop(chain.main_table.OURS))
            best.append(min(misses.values()))
        assert (min(ours), max(ours)) == own_range
        assert (min(best), max(best)) == baseline_range
    gpt = {r["method"]: r["h5"][chain.FAMILY] for r in data["rows"]
           if r["block"] == "GPT-5.6-Terra"}
    assert gpt["CoT prompting"] == 6 and gpt[chain.main_table.OURS] == 5
