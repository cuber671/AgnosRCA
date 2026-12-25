"""第二层取数用的归属解析与默认适配器符号（delta_rca；算法零系统硬编码，全部从外部适配器加载）。

目标系统的 PromQL 目录、job 别名、归属标签名等环境事实全部保存在外部 YAML 适配器；归属解析与 pod 名映射的单源在
delta_rca.adapter，这里只做重导出，供既有调用方使用。
"""
from __future__ import annotations

from delta_rca.adapter import MetricSpec, default_adapter, pod_to_member

__all__ = ["MetricSpec", "pod_to_member", "JOB_ALIASES", "METRIC_SPECS", "SPEC_BY_NAME"]

# 默认适配器符号重导出（兼容既有调用方；换系统时显式传 SystemAdapter）
_DEFAULT = default_adapter()
JOB_ALIASES = _DEFAULT.job_aliases
METRIC_SPECS = _DEFAULT.metrics
SPEC_BY_NAME = _DEFAULT.spec_by_name
