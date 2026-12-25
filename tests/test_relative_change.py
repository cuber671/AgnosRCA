"""批 relative-change，纯合成序列，零 GT、零网络。"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from delta_rca.ablations.relative_change import relative_change, audit_snapshot
from delta_rca.adapter import default_adapter
from delta_rca.stage2_distill.delta import series_delta


@pytest.mark.parametrize("base,fault,expected", [
    ([0, 0, 10, 0], [5, 5], 1),
    ([-10, 0], [-10, -10], -1),
    ([0, 0, 1e-6], [1e-6, 1e-6], 2),
])
def test_only_denominator_changes(base, fault, expected):
    original = series_delta(base, fault)
    assert original["change"] != expected
    assert relative_change(base, fault) == dict(original, change=expected, magnitude=abs(expected))


@pytest.mark.parametrize("base,fault,rule", [
    ([100, 100], [150, 150], {}),
    ([0, 0], [1, 2], {}),
    ([1], [2, 3], {}),
    ([1, 1], [], {}),
    ([1, 1], [1, 1], {}),
    ([0, 10], [20, 20], {"restart_rise": True}),
    ([1, 10], [0, 1], {"zero_dip": True}),
    ([1, 10], [3, 12], {"uptime_reset": True}),
])
def test_preserve_special_cases(base, fault, rule):
    assert relative_change(base, fault, **rule) == series_delta(base, fault, **rule)


def test_zero_mean_with_variance():
    result = relative_change([-1, 1], [2, 2])
    assert result["from_zero"] and result["change"] is result["magnitude"] is None
    assert result["base_std"] > 0


def test_audit_snapshot():
    adapter = default_adapter()
    sig = next(s.signal for s in adapter.metrics if not s.rule)
    item = {"base": [0, 10], "fault": [10, 10]}
    snap = {"catalog_fingerprint": adapter.telemetry_fingerprint,
            "metrics": {"a": {sig: [item]}}, "edge_metrics": {}, "errors": []}
    assert audit_snapshot(snap, adapter)["changed_series"] == 1
    snap["catalog_fingerprint"] = "stale"
    with pytest.raises(ValueError, match="指纹"):
        audit_snapshot(snap, adapter)


def test_cli_totals(tmp_path, monkeypatch, capsys):
    import json
    from delta_rca.adapter import load_adapter
    from delta_rca.ablations.relative_change.__main__ import main

    config = Path(__file__).resolve().parents[1] / "configs/gen3_adapter_synth_v8.yaml"
    adapter = load_adapter(config)
    sig = next(s.signal for s in adapter.metrics if not s.rule)
    snap = {"catalog_fingerprint": adapter.telemetry_fingerprint, "metrics": {"a": {sig: [{"base": [-1, 1], "fault": [2, 2]}]}},
            "edge_metrics": {},
            "errors": []}
    monkeypatch.setattr(sys, "argv", ["audit", "--adapter", str(config), "--telemetry-cache", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    (tmp_path / "session-synthetic.json").write_text(json.dumps(snap))
    main()
    assert json.loads(capsys.readouterr().out) == {
        "snapshots": 1, "series": 1, "changed_series": 1, "newly_unscaled": 1, "telemetry_errors": 0}
