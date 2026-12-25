"""历史实验线的判读原则原文（仅归档消融模块引用；现役原则见 delta_rca/stage3_rerank/prompt.py）。"""
from __future__ import annotations

RULE_CHANGE_VS_BACKGROUND = (
    "1. Direct change vs downstream symptom: rank candidates by how directly their own service changed, "
    "not by whose numbers look largest. First comes a candidate whose own health gauge reached 0 in the "
    "fault window ([reached 0]: its process or endpoint was down); then candidates with large changes on "
    "their own signals, read relative to each signal's own baseline scale (Nx scale, the ratio x for counts, "
    "per-call error rate for dependency calls; items under [from 0] appeared only in the fault window). "
    "Error or latency surges on services that call it are usually downstream consequences of such a direct "
    "fault and by themselves do not outrank it. Flat lines (zero change) are not listed, only counted.\n"
)

RULE_PROPAGATION_DIRECTION = (
    "2. Propagation direction: when calls from A to B start failing or slowing (calls out of A / "
    "calls into B), caller A is usually a downstream victim and callee B is closer to the root cause, "
    "especially when B's own signals also moved. Earlier alert onset alone does NOT override a direct "
    "change on another candidate.\n"
)
