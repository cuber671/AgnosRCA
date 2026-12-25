"""消融目录的隔离锁（delta_rca；零 LLM / 零网络 / 零 GT）。

锁语义：
  1. `delta_rca/ablations/` 只放消融专用模块；正式主线路径（stage0_catalog / stage1_nomination /
     stage2_distill / stage3_rerank 的运行时算法代码，加 policy.py / adapter.py）不得出现对
     `delta_rca.ablations` 或 `ablations` 的任何引用——消融只能从 eval/ 侧或驱动参数显式进入。
  2. eval/ 与 tests/ 允许引用消融模块（评价与驱动是消融的合法入口）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

RUNTIME_DIRS = ("stage0_catalog", "stage1_nomination", "stage2_distill", "stage3_rerank")
RUNTIME_FILES = ("policy.py", "adapter.py")


def test_ablations_dir_exists_with_contract():
    init = ROOT / "delta_rca/ablations/__init__.py"
    assert init.is_file() and init.read_text(encoding="utf-8").strip(), "消融目录必须有带契约说明的 __init__.py"


def test_mainline_never_imports_ablations():
    offenders = []
    for d in RUNTIME_DIRS:
        for py in (ROOT / "delta_rca" / d).glob("*.py"):
            if "ablations" in py.read_text(encoding="utf-8"):
                offenders.append(str(py.relative_to(ROOT)))
    for name in RUNTIME_FILES:
        if "ablations" in (ROOT / "delta_rca" / name).read_text(encoding="utf-8"):
            offenders.append(f"delta_rca/{name}")
    assert not offenders, f"正式主线路径不得引用消融目录：{offenders}"
