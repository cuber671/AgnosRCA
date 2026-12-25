"""正式的合成目录（delta_rca/configs/gen3_adapter_synth_v8.yaml；用户 2026-12-10 拍板「把 v8 定为正式目录（替换 v5）」）。

锁住的东西：
  1. 这份文件就是第 0 步 v8 的合成产物：产物目录还在时与之逐字节相同（不是另抄一份再手改的）；
  2. 能被现行加载器加载；条数、类数与指纹是两次跑分所用的那一份：90 条 / 24 类，指纹 7199e0f69acc；
  3. 手写目录不受影响：默认适配器仍是手写目录，指纹 ea6ac0f11d42（换的是「正式的合成目录」，参照用的手写目录没换）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import default_adapter, load_adapter                  # noqa: E402

FORMAL = ROOT / "delta_rca/configs/gen3_adapter_synth_v8.yaml"
ARTIFACT = ROOT / "delta_rca/outputs/stage0_catalog_v8/catalog_synth.yaml"


def test_formal_catalog_is_the_v8_synthesis_artifact():
    assert FORMAL.is_file()
    if ARTIFACT.is_file():                      # 产物目录不在时（例如新克隆）只锁下面两条
        assert FORMAL.read_bytes() == ARTIFACT.read_bytes()


def test_formal_catalog_loads_as_the_one_that_was_scored():
    adp = load_adapter(FORMAL)
    assert (len(adp.metrics), len(adp.metric_groups), adp.telemetry_fingerprint) == (90, 24, "7199e0f69acc")


def test_hand_catalog_stays_the_default_and_the_reference():
    assert default_adapter().telemetry_fingerprint == "ea6ac0f11d42"
