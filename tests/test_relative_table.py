"""批 relative-table，合成双窗到归档选栏、判决提示词。"""
from copy import deepcopy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from delta_rca.adapter import default_adapter
from delta_rca.ablations.relative_change.table import render_relative_table
from delta_rca.stage2_distill.distill import _metric_facts, _scan_metric_series
from delta_rca.stage2_distill import table as T
from delta_rca.stage3_rerank.prompt import append_model_families_table, build_rerank_table


def sample(base, fault):
    adapter = default_adapter()
    sig = next(s.signal for s in adapter.metrics if not s.rule)
    items = [{"base": [10, 10], "fault": [11, 11]}, {"base": base, "fault": fault}]
    fact = dict(_metric_facts(_scan_metric_series(items, {}, 2)), signal=sig, modality="metric")
    c = dict(service="svc", role="business", stage1=dict(in_stage1=False, bearing=False),
             stage2_added=True, added_reason="signal", n_observed=1, own_deltas=[fact],
             magnitudes={sig: fact["magnitude"]}, edges_in_new=[], edges_out_new=[])
    win = dict(start="2026-01-01T00:00:00Z", end="2026-01-01T00:01:00Z")
    doc = dict(window=win, baseline_window=dict(start="2025-12-31T23:59:00Z", end=win["start"]),
               pool_services=["svc"], candidates=[c], k=1, stage1_k=0, added_services=["svc"],
               config={"guardrails": {"min_points": 2}}, edge_magnitudes={}, flat_total=0)
    cache = dict(window=win, baseline_window=doc["baseline_window"], metrics={"svc": {sig: items}},
                 catalog_fingerprint=adapter.telemetry_fingerprint)
    tbl = append_model_families_table(build_rerank_table(doc), doc, wanted=["logs"],
                                      log_cells={"svc": T._fmt_fact(fact)})
    return doc, cache, adapter, tbl


def test_fixed_evidence():
    args = sample([0, 0, 10, 0], [5, 5])
    before = deepcopy(args)
    out = render_relative_table(*args)
    assert args == before
    assert out["text"].splitlines()[3] == args[-1]["text"].splitlines()[3].replace("0.5x scale", "1x scale", 1)
    assert out["changed"] == 1 and out["chars"] == len(out["text"])
    assert out["text"].isascii()


def test_zero_mean_keeps_z_and_position():
    out = render_relative_table(*sample([-1, 1], [2, 2]))
    cell = out["text"].splitlines()[3].split(" | ")[5]
    assert "scale unavailable" in cell and "z" in cell and "[from 0]" not in cell


def test_truncated_fact_stays_hidden(monkeypatch):
    monkeypatch.setattr(T, "OWN_CHARS", 1)
    args = sample([0, 0, 10, 0], [5, 5])
    out = render_relative_table(*args)
    assert out["changed"] == 0
    assert out["text"].splitlines()[3:] == args[-1]["text"].splitlines()[3:]


def test_reject_mismatched_cache():
    args = sample([0, 0, 10, 0], [5, 5])
    args[1]["window"] = {}
    with pytest.raises(ValueError, match="窗口"):
        render_relative_table(*args)
    args = sample([0, 0, 10, 0], [5, 5])
    next(iter(args[1]["metrics"]["svc"].values()))[-1]["fault"] = [6, 6]
    with pytest.raises(ValueError, match="不一致"):
        render_relative_table(*args)


def test_frozen_pair(tmp_path, monkeypatch, capsys):
    import json
    from delta_rca.ablations.frozen_inputs import FrozenInputs, Archived
    from delta_rca.ablations.relative_change import prepare
    from delta_rca.stage3_rerank.prompt import append_verdict_block, build_rerank_prompt

    doc, cache, adapter, table = sample([0, 0, 10, 0], [5, 5])
    sid, run = "session-synthetic", "delta_rca/outputs/seed"
    doc["session_id"] = sid
    full = append_verdict_block(table, doc)
    prompt = build_rerank_prompt(full["text"], k=1, variant="listwise")
    archive = dict(branch_cells=dict(enrichment="model_select",
                   log_cells={"svc": T._fmt_fact(doc["candidates"][0]["own_deltas"][0])}),
                   wanted="logs", table_chars=full["chars"], prompt_chars=len(prompt))
    inputs = FrozenInputs(manifest=dict(run_config=dict(k=1, variant="listwise", table_order="pool",
                          route_policy="model_select"), adapter_path="x", runs=[run]),
                          archived=[Archived(name=run, config={}, stage2={}, docs={sid: archive})],
                          docs={sid: doc}, supplement=None)
    monkeypatch.setattr(prepare, "load_frozen_inputs", lambda _: inputs)
    monkeypatch.setattr(prepare, "load_adapter", lambda _: adapter)
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    (tmp_path / (sid + ".json")).write_text(json.dumps(cache))
    out = tmp_path / "delta_rca/outputs/ablation_test"
    args = ["--inputs", "manifest", "--seed-run", run, "--telemetry-cache", str(tmp_path), "--out", str(out)]
    prepare.main(args)
    result = json.loads((out / (sid + ".json")).read_text())
    assert result["formal_prompt"] == prompt
    assert result["relative_prompt"] == prompt.replace(T.TABLE_LEGEND,
        render_relative_table(doc, cache, adapter, build_rerank_table(doc))["text"].splitlines()[2]
        ).replace("0.5x scale", "1x scale", 1)
    assert sid not in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        prepare.main(args)
    archive["prompt_chars"] += 1
    with pytest.raises(ValueError, match="字符"):
        prepare.main(args[:-2])
