"""探针回放台（delta_rca/eval；零 LLM；只读 Prometheus / ES；不读 GT）。

把指定第三层运行里模型真实点过的探针调用原样重放，按现行探针实现（纯压缩小抄）重新生成切片，
与当时存档的切片并排对比：改探针实现前后，先量化「改变了多少、切片有多大」。旧归档运行多为
带私设门槛的旧探针所出，回放结果与存档不同是预期的；同一份代码两次回放则应逐字节一致。

用法：
  .venv/bin/python delta_rca/eval/probe_digest_replay.py \
      --stage3 delta_rca/outputs/stage3_m3_gen_cont_sel_probed \
      --stage2 delta_rca/outputs/stage2_m3_gen [--verbose] [--limit 6]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delta_rca.adapter import load_adapter                                        # noqa: E402
from delta_rca.stage2_distill.fetch import PromClient, build_es_client            # noqa: E402
from delta_rca.stage3_rerank.probes import MAX_SLICE_CHARS, PROBE_TOOLS, ProbeContext, execute_probe  # noqa: E402


def _cjk(s: str) -> int:
    return sum(1 for ch in s if ord(ch) > 0x2E7F)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage3", required=True, help="第三层运行目录（含 probe_calls 的逐案 JSON）")
    ap.add_argument("--stage2", required=True, help="该次运行所用的第二层产物目录")
    ap.add_argument("--verbose", action="store_true", help="逐条并排打印存档切片与现行切片")
    ap.add_argument("--limit", type=int, default=0, help="最多回放多少次调用（0=全部）")
    a = ap.parse_args(argv)

    adp = load_adapter()
    members, roles, _, deps = adp.load_inventory()
    prom, es = PromClient(adp.prom_endpoint), build_es_client()
    stats: dict[str, list] = {}
    skipped: dict[str, int] = {}
    n_calls = n_changed = 0
    try:
        for p in sorted((ROOT / a.stage3).glob("session-*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            calls = rec.get("probe_calls") or []
            if not calls:
                continue
            s2_path = ROOT / a.stage2 / p.name
            if not s2_path.exists():
                raise FileNotFoundError(f"第二层产物缺失：{s2_path}")
            doc = json.loads(s2_path.read_text(encoding="utf-8"))
            ctx = ProbeContext(
                session_id=p.stem, window=doc["window"], baseline_window=doc["baseline_window"],
                pool_services=doc["pool_services"], members=members, roles=roles, dependencies=deps,
                prom=prom, es=es, stage2_doc=doc, adapter=adp,
            )
            for c in calls:
                if a.limit and n_calls >= a.limit:
                    break
                if c["tool"] not in PROBE_TOOLS:             # 旧归档里的已删探针（指标探针）：现行实现没有，跳过并计数
                    skipped[c["tool"]] = skipped.get(c["tool"], 0) + 1
                    continue
                new = execute_probe(ctx, c["tool"], c["args"])["summary"]
                old = c.get("summary", "")
                n_calls += 1
                n_changed += new != old
                stats.setdefault(c["tool"], []).append((len(old), len(new), _cjk(new), new != old))
                if a.verbose:
                    print("=" * 100)
                    print(f"{p.stem} {c['tool']} {c['args']}  存档 {len(old)} 字符 -> 现行 {len(new)} 字符")
                    print(f"--- 存档切片\n{old}")
                    print(f"--- 现行切片\n{new}")
    finally:
        es.close()

    print(f"\n===== 现行探针实现回放 {n_calls} 次探针调用（来自 {a.stage3}）=====")
    print(f"{'探针':<20}{'次数':>5}{'存档字符(均/最大)':>20}{'现行字符(均/最大)':>20}{'超预算':>8}{'与存档不同':>11}{'含中日韩字符':>14}")
    for tool, rows in sorted(stats.items()):
        olds = [r[0] for r in rows]
        news = [r[1] for r in rows]
        print(f"{tool:<20}{len(rows):>5}{sum(olds) / len(olds):>12.0f}/{max(olds):<7}"
              f"{sum(news) / len(news):>12.0f}/{max(news):<7}{sum(1 for n in news if n > MAX_SLICE_CHARS):>8}"
              f"{sum(1 for r in rows if r[3]):>7}{sum(r[2] for r in rows):>9}")
    print(f"与存档不同的调用数 = {n_changed}（存档多为旧探针所出，不同属预期；同一代码两次回放应为 0 差异）")
    if skipped:
        print("跳过已删除的探针（现行工具里没有）：" + "，".join(f"{t} {n} 次" for t, n in sorted(skipped.items())))


if __name__ == "__main__":
    main()
