"""把通过实测验证的信号拼成适配器 YAML（第 0 步的最后一段；确定性）。

接入事实（schema、系统名、清单路径、Prometheus / Elasticsearch 连接与字段映射、告警字段映射）原样取自接入事实文件；
只有 metric_groups 与 metrics 来自合成结果。丢了全部信号的类别不进目录；没有任何信号通过验证直接报错；
跨族重名的信号给后一族加「族名_」前缀（各族独立合成，彼此看不见）。
产物必须能被现行加载器加载（调用方负责 load_adapter 一次）。
"""
from __future__ import annotations

from pathlib import Path

import yaml

from delta_rca.stage0_catalog.contract import MAX_NAME_CHARS, SIGNAL_KEYS

PLUMBING_KEYS = ("schema", "system_name", "inventory_path", "prometheus", "elasticsearch", "alerts")
HEADER = (
    "# Synthesized evidence catalog (delta_rca stage 0). metric_groups and metrics were written by a model from the "
    "system's own declarations and verified against the live system; connection and schema facts are copied from the "
    "plumbing file. Do not hand-edit: re-run run_stage0.py instead."
)


def assemble_catalog(plumbing: dict, families: list[dict]) -> dict:
    """接入事实 + 各族通过验证的信号 → 适配器字典（保持族内先后顺序）。
    跨族重名的信号给后一族加「族名_」前缀（确定性改写，不涉及判断；调用方把改名记进清单）；加前缀后仍重名才报错。"""
    for key in PLUMBING_KEYS:
        if key != "alerts" and key not in plumbing:
            raise ValueError(f"接入事实文件缺 {key}")
    groups: dict[str, str] = {}
    metrics: list[dict] = []
    seen: set[str] = set()
    for fam in families:
        for sig in fam["kept"]:
            name = sig["signal"]
            if name in seen:
                name = f"{fam['name']}_{sig['signal']}"
                if name in seen or len(name) > MAX_NAME_CHARS:
                    raise ValueError(f"合成目录里信号名重复且无法加族名前缀：{sig['signal']}")
                fam.setdefault("renamed", []).append({"from": sig["signal"], "to": name})
            seen.add(name)
            groups.setdefault(sig["group"], fam["groups"][sig["group"]])
            metrics.append({**{k: sig[k] for k in SIGNAL_KEYS}, "signal": name})
    if not metrics:
        raise ValueError("no signal kept: 合成目录里没有任何信号通过实测验证")
    doc = {k: plumbing[k] for k in PLUMBING_KEYS if k in plumbing and plumbing[k] is not None}
    doc["metric_groups"] = groups
    doc["metrics"] = metrics
    return doc


def write_catalog(doc: dict, path) -> Path:
    """写成加载器认得的 YAML：首行注明是合成产物；字符串一律转义，不出现非 ASCII。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=False, width=1000000)
    path.write_text(HEADER + "\n" + text, encoding="utf-8")
    return path
