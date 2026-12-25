"""消融臂 w/ Always-Append：不分流，人人全套栏（delta_rca/ablations；GT 盲、零系统硬编码）。

消融什么：正式方法按「案里有没有系统声明的状态事件」分流——有事件案追加告警规则名栏，无事件案追加盲扫指标 /
高密度日志 / 调用边错误分组三栏。本臂把分流整个拿掉：每案追加全部四栏（规则名 | 盲扫 | 日志 | 调用错误），
其余（原 9 列、判决段、判读原则、回复格式）逐字节不动。检验的是「按状态事件分流」这个分支判断本身是不是必要
设计：统一处理不掉分 → 方法可简化成人人全套；掉分 → 分流承重（错配的栏会带偏或挤占）；涨分 → 统一更好。

栏数据从哪来（零现采，全部重放）：
  - 每案正式路的那部分栏：固定输入清单里归档的 branch_cells（有事件案带规则名、无事件案带三模态）；
  - 每案补采的另一半（正式路从没采过的）：collect-supplement 只读落盘的补采文件（有事件案的三模态、
    无事件案的规则名）。装载时核对补采文件的来源指纹（第二层产物 + 归档追加栏两项摘要）与清单一致，
    不一致即 fail-fast，不静默用旧数据。2026-12-11 已核对：现存补采文件与新清单指纹一致。

与正式提示词的差别（单变量 = 栏的组合方式）：原 9 列逐字节不动；四栏按固定顺序（规则名 | 盲扫 | 日志 | 调用
错误）追加，栏头 / 图例 / 渲染件与正式分支同一套（单源 _append_columns）；各案在正式路里本来的那几栏内容
逐字节不变（合并时以归档为准，补采只填另一半，两半不许重叠）。

用法（零 LLM 对账，只出集合级计数）：
  .venv/bin/python delta_rca/ablations/always_append.py --inputs delta_rca/ablations/inputs_v8verdict.json \
      --supplement delta_rca/outputs/ablation_inputs_v8_supplement.json
跑模型：run_ablation.py --arm always_append --supplement <同一文件>。

批次记录：见 ablations/CATALOG.md「分流 / 补栏」。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.ablations.frozen_inputs import SUPPLEMENT_SCHEMA, SUPPLEMENT_SOURCE_KEYS        # noqa: E402
from delta_rca.ablations.frozen_inputs import FrozenInputs                                      # noqa: E402
from delta_rca.stage3_rerank import routing as R                                                 # noqa: E402

COLUMNS = ("rule_cells", "sweep_cells", "log_cells", "call_cells")
SEP = " | "


def load_supplement(inputs: FrozenInputs, path: str, *, base: Path = ROOT) -> dict[str, dict]:
    """装载不分流补采栏；来源指纹（第二层产物 + 归档追加栏）必须与清单一致，案号必须对齐，否则 fail-fast。"""
    sup_path = Path(path)
    if not sup_path.is_absolute():
        sup_path = base / sup_path
    sup = json.loads(sup_path.read_text(encoding="utf-8"))
    want = {k: inputs.manifest["digests"][k] for k in SUPPLEMENT_SOURCE_KEYS}
    if sup.get("schema") != SUPPLEMENT_SCHEMA or sup.get("source") != want:
        raise ValueError("补采栏来源指纹与清单不一致：数据面变了，先跑 collect-supplement 重采，不静默用旧数据")
    missing = [sid for sid in inputs.session_ids if sid not in sup.get("cases", {})]
    if missing:
        raise ValueError(f"补采栏与清单案号对不上：缺 {len(missing)} 案")
    return sup["cases"]


def merged_cells(inputs: FrozenInputs, sid: str, supplement_cases: dict[str, dict]) -> dict:
    """每案的四栏：正式路归档的那部分 + 补采的另一半。两半不许重叠（重叠 = 数据错位），四栏都必须
    覆盖候选池全集（缺服务 = 数据面与清单不一致），否则 fail-fast。"""
    archived = inputs.branch_cells(sid)
    cross = {k: v for k, v in supplement_cases[sid].items() if k in COLUMNS}
    overlap = sorted(set(archived) & set(cross))
    if overlap:
        raise ValueError(f"补采栏与归档栏重叠（{len(overlap)} 项）：数据错位，先修 collect-supplement")
    merged = {**archived, **cross}
    pool = set(inputs.stage2_doc(sid)["pool_services"])
    bad = [key for key in COLUMNS if not isinstance(merged.get(key), dict) or set(merged[key]) != pool]
    if bad:
        raise ValueError(f"栏 {bad} 没有覆盖候选池全集：数据面与清单不一致")
    return merged


def always_append_table(stage2_doc: dict, *, rule_cells: dict[str, str], sweep_cells: dict[str, str],
                        log_cells: dict[str, str], call_cells: dict[str, str]) -> dict:
    """原 9 列 + 四栏（规则名 | 盲扫 | 日志 | 调用错误），渲染件与正式分支同一套（原 9 列逐字节不动）。
    filled 计数与正式分支同口径：内容为 none / unavailable 的格不算填过。"""
    cells_by_svc = {c["service"]: [rule_cells[c["service"]], sweep_cells[c["service"]],
                                   log_cells[c["service"]], call_cells[c["service"]]]
                    for c in stage2_doc["candidates"]}
    legend = R._RULE_LEGEND + R.multimodal_legend(R.smoothing_span())
    out = R._append_columns(stage2_doc, [R.RULE_HEAD, R.SWEEP_HEAD, R.LOG_SUMMARY_HEAD, R.CALL_HEAD],
                            legend, cells_by_svc)
    return {**out, "rows_with_rules": out["filled"][0], "rows_with_sweep": out["filled"][1],
            "rows_with_logs": out["filled"][2], "rows_with_calls": out["filled"][3]}


def _row_cells(table_text: str, n_cands: int) -> list[list[str]]:
    lines = table_text.splitlines()
    return [line.split(SEP) for line in lines[3:3 + n_cands]]


def precheck(inputs: FrozenInputs, supplement_cases: dict[str, dict]) -> dict:
    """零 LLM 对账：逐案构本臂四栏表与正式分支表，逐行核对「正式路本来的那几栏逐字节不变」，
    核对补采指纹与案号对齐（load_supplement），只累加集合级计数。"""
    rc = inputs.manifest["run_config"]
    agg: Counter = Counter()
    for sid in inputs.session_ids:
        doc = inputs.stage2_doc(sid)
        merged = merged_cells(inputs, sid, supplement_cases)
        tbl = always_append_table(doc, **{key: merged[key] for key in COLUMNS})
        archived = inputs.branch_cells(sid)
        formal = R.render_routed_table(doc, archived["enrichment"],
                                       rule_cells=archived.get("rule_cells"),
                                       sweep_cells=archived.get("sweep_cells"),
                                       log_cells=archived.get("log_cells"),
                                       call_cells=archived.get("call_cells"))
        n = len(doc["candidates"])
        arm_rows, formal_rows = _row_cells(tbl["text"], n), _row_cells(formal["text"], n)
        formal_cols = {"alert_rules": (9,), "multimodal": (9, 10, 11)}[archived["enrichment"]]
        shift = {"alert_rules": {9: 9}, "multimodal": {9: 10, 10: 11, 11: 12}}[archived["enrichment"]]
        for f_row, a_row in zip(formal_rows, arm_rows):
            for f_idx, a_idx in shift.items():
                if f_row[f_idx] != a_row[a_idx]:
                    raise ValueError("本臂表中正式路本来的栏与正式分支表不同：渲染漂了，先修再跑")
        agg["cases"] += 1
        agg["formal_chars"] += formal["chars"]
        agg["table_chars"] += tbl["chars"]
        agg["rows"] += n
        for key in ("rows_with_rules", "rows_with_sweep", "rows_with_logs", "rows_with_calls"):
            agg[key] += tbl[key]
    return dict(agg)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", required=True, help="固定输入清单（ablations/frozen_inputs.py freeze 所出）")
    ap.add_argument("--supplement", required=True, help="不分流补采栏文件（collect-supplement 所出）")
    a = ap.parse_args(argv)
    from delta_rca.ablations.frozen_inputs import load_frozen_inputs

    inputs = load_frozen_inputs(ROOT / a.inputs)
    cases = load_supplement(inputs, a.supplement)
    s = precheck(inputs, cases)
    n = s["cases"]
    print(f"===== w/ Always-Append 零 LLM 对账（{n} 案）=====")
    print(f"正式路本来的栏逐字节不变：{n}/{n}")
    print(f"字符：正式分支表 {s['formal_chars']:,} → 本臂四栏表 {s['table_chars']:,}")
    print(f"有内容格数（{s['rows']} 行）：规则名 {s['rows_with_rules']} | 盲扫 {s['rows_with_sweep']} | "
          f"日志 {s['rows_with_logs']} | 调用错误 {s['rows_with_calls']}")


if __name__ == "__main__":
    main()
