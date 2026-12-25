"""小格表读数核对（delta_rca/eval；零 LLM；读第三层产物与第二层产物，不读 GT）。

问的问题：listwise_check 变体里模型给每个候选填的三格，是不是照着表里那一行如实读的（而不是无脑填 false）？
三格的「表内事实」按模型实际看到的渲染结果取（表 = 第二层「只摆事实」表，同一套渲染函数）：
  state_event  该行自身事实栏里列出了 [reached 0] / [restarted] / [from 0]
  own_change   该行自身事实栏不是 none
  calls        入向 / 出向调用边两栏是不是 none → none / in / out / both
只出计数与一致率，不打印案号与服务名。

用法：.venv/bin/python delta_rca/eval/stage3_checklist_audit.py --run delta_rca/outputs/<第三层目录> --stage2 delta_rca/outputs/<第二层目录>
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

from delta_rca.eval.common import _jsonl                                              # noqa: E402
from delta_rca.stage2_distill.table import _calls_cell, _own_cell                     # noqa: E402

STATE_MARKS = ("[reached 0]", "[restarted]", "[from 0]")
FIELDS = ("state_event", "own_change", "calls")


def _is_set(v) -> bool:
    """一格是否「有」：布尔格看真假，calls 看是不是 none。"""
    return v is True if isinstance(v, bool) else v != "none"


def table_truth(cand: dict, doc: dict) -> dict:
    """该候选行的表内事实（按渲染结果取）。"""
    pool_set = set(doc["pool_services"])
    own = _own_cell(cand)
    # 调用边两栏的渲染形如 "in: ..."；没有任何变化调用边时是 "in: none"
    has_in = not _calls_cell(cand, doc, pool_set, "in").endswith(" none")
    has_out = not _calls_cell(cand, doc, pool_set, "out").endswith(" none")
    calls = "both" if has_in and has_out else "in" if has_in else "out" if has_out else "none"
    return {"state_event": any(m in own for m in STATE_MARKS), "own_change": own != "none", "calls": calls}


def audit(recs: list[dict], stage2_dir: Path) -> dict:
    """逐格对账（只数、不判）。"""
    n = agree = all_rows = rows_all_agree = 0
    by_field = {f: Counter() for f in FIELDS}            # 每格：对 / 错、表内为真的条数、模型填真的条数
    calls_conf: Counter = Counter()
    cases = 0
    for r in recs:
        checks = r.get("checks") or []
        if not checks:
            continue
        cases += 1
        doc = json.loads((stage2_dir / f"{r['session_id']}.json").read_text(encoding="utf-8"))
        by_svc = {c["service"]: c for c in doc["candidates"]}
        row_ok = True
        for ch in checks:
            truth = table_truth(by_svc[ch["service"]], doc)
            for f in FIELDS:
                ok = ch[f] == truth[f]
                by_field[f]["ok"] += int(ok)
                by_field[f]["table_true"] += int(_is_set(truth[f]))
                by_field[f]["model_true"] += int(_is_set(ch[f]))
                n += 1
                agree += int(ok)
                row_ok &= ok
            calls_conf[f"table={truth['calls']} model={ch['calls']}"] += 1
            all_rows += 1
            rows_all_agree += int(row_ok)
            row_ok = True
    return {"cases": cases, "rows": all_rows, "cells": n, "cells_agree": agree,
            "rows_all_three_agree": rows_all_agree,
            "by_field": {f: dict(c) for f, c in by_field.items()},
            "calls_confusion": dict(sorted(calls_conf.items()))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="第三层运行目录（listwise_check 产物；相对仓库根）")
    ap.add_argument("--stage2", required=True, help="该次运行所用的第二层产物目录")
    a = ap.parse_args(argv)
    run_dir = ROOT / a.run
    res = audit(_jsonl(run_dir / "run_records.jsonl"), ROOT / a.stage2)
    if not res["cases"]:
        raise ValueError(f"{a.run} 的记录里没有格表（不是 listwise_check 产物，或全部解析失败）")
    (run_dir / "checklist_audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    pct = lambda x, y: f"{100 * x / y:.1f}%" if y else "-"                       # noqa: E731
    print(f"===== 小格表读数核对：{a.run}（{res['cases']} 案 / {res['rows']} 行）=====")
    print(f"逐格一致 {res['cells_agree']} / {res['cells']}（{pct(res['cells_agree'], res['cells'])}）；"
          f"三格全对的行 {res['rows_all_three_agree']} / {res['rows']}（{pct(res['rows_all_three_agree'], res['rows'])}）")
    for f in FIELDS:
        c = res["by_field"][f]
        print(f"  {f:<12} 一致 {c['ok']} / {res['rows']}；表内为真 {c['table_true']} 行、模型填真 {c['model_true']} 行")
    print(f"  calls 对账（表内 -> 模型）：{res['calls_confusion']}")


if __name__ == "__main__":
    main()
