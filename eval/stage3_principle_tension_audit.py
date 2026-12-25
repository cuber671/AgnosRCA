"""现役原则张力审计（评价侧离线分析，读 GT；零 LLM / ES / Prom）。

背景（属性化判读原则的两条措辞微调猜想，跑归档数据验证，不花 token；对比基准 = 具体防御句原则的归档运行）：
- 猜想 A（原则 1 张力）：模型把「状态事件先读」误执行成「状态事件直接进前几名」——
  量法：现役原则相对具体防御句原则提升到第 1 名的候选里，「无印证」（无调用方向、无跨族多信号）的提升，
  提对了几个、提错了几个。
- 猜想 B（原则 3 同源印证）：「几个信号一起动」被当成独立印证，但同族（同组目录 / 同模态）
  信号一起抖可能是同源伪印证——量法：现役原则下第 1 名的证据形态（direction / cross_family /
  single_family / state_only / none）与对错交叉。

判读规则（写死）：
- A：「无印证提升且提升错」≥ 3 且两次运行复现 → 原则 1 张力为真，措辞微调有据；
- B：错案里 single_family 占比明显高于对案（或错案 single_family ≥ 3）→「跨类型印证」限定有据；
- 两者任一不成立 → 措辞冻结不动，「检查过、无此失效模式」入档。

用法：.venv/bin/python delta_rca/eval/stage3_principle_tension_audit.py \
  --base delta_rca/outputs/stage3_m3_gen_v8_llm \
  --runs delta_rca/outputs/stage3_m3_gen_v9_llm delta_rca/outputs/stage3_m3_gen_v9_llm_r2 \
  --stage2 delta_rca/outputs/stage2_m3_gen_v8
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
BARO_RECORDS = ROOT / "outputs/paper_final_142/statistical/baro/run_records.jsonl"

EVENT_STATUSES = frozenset({"ZERO_DIP", "RESTARTED"})
DIRECTION = frozenset({"ZERO_DIP", "RESTARTED", "UP", "DOWN", "CHANGED"})


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_gt() -> dict[str, str]:
    return {r["session_id"]: r["gt_target"] for r in _jsonl(BARO_RECORDS)}


def load_ranks(run_dir: str) -> dict[str, list[str]]:
    d = ROOT / run_dir
    out = {}
    for r in _jsonl(d / "run_records.jsonl"):
        if r["session_id"] not in out or r.get("status") == "OK":
            out[r["session_id"]] = list(r.get("ranking") or [])
    return out


def load_docs(stage2_dir: str) -> dict[str, dict]:
    d = ROOT / stage2_dir
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(d.glob("session-*.json"))}


def family_of(rec: dict, groups: dict[str, str], skip_event: bool = False) -> str | None:
    """一条自身变化事实的证据族：指标按目录组（目录外信号自成一族、不猜），日志/追踪按模态；
    事件类（触 0 / 重启 / 从零出现）不算族内证据。"""
    if skip_event and (rec.get("status") in EVENT_STATUSES or rec.get("from_zero")):
        return None
    mod = rec.get("modality")
    sig = rec.get("signal", "")
    if mod == "metric":
        g = groups.get(sig)
        return f"metric:{g}" if g else f"metric:{sig}"
    return str(mod)


def row_profile(cand: dict, groups: dict[str, str]) -> dict:
    """一个候选行的证据面：有没有状态事件、有没有调用方向变化、动了几个信号、几族。"""
    own = cand.get("own_deltas") or []
    moved = [x for x in own if x.get("status") in DIRECTION]
    fams = {f for f in (family_of(x, groups, skip_event=True) for x in moved) if f}
    return {
        "has_state": any(x.get("status") in EVENT_STATUSES or x.get("from_zero") for x in own),
        "has_direction": bool(cand.get("edges_in_new") or cand.get("edges_out_new")),
        "n_moved": len(moved),
        "n_families": len(fams),
        "families": fams,
    }


def evidence_kind(prof: dict) -> str:
    """第 1 名的证据形态：方向印证 > 跨族多信号 > 单族多信号 > 只有状态事件 > 没有。"""
    if prof["has_direction"]:
        return "direction"
    if prof["n_families"] >= 2:
        return "cross_family"
    if prof["n_families"] == 1:
        return "single_family"
    if prof["has_state"]:
        return "state_only"
    return "none"


def _cands_by_svc(doc: dict) -> dict[str, dict]:
    return {c["service"]: c for c in doc.get("candidates", [])}


def audit_a(v8_ranks: dict[str, list[str]], v9_ranks: dict[str, list[str]],
            docs: dict[str, dict], gt: dict[str, str], groups: dict[str, str]) -> dict:
    """v9 相对 v8 的新科第 1 名：有没有印证 × 提升对错（其余名次变化不计）。"""
    cell = {"yes": Counter(), "no": Counter()}
    ids: dict[str, list[str]] = {"yes_correct": [], "yes_wrong": [], "no_correct": [], "no_wrong": []}
    n = 0
    for sid, r9 in v9_ranks.items():
        r8, g = v8_ranks.get(sid), gt.get(sid)
        if not r9 or r8 is None or not g or r9[0] == r8[0]:
            continue
        cand = _cands_by_svc(docs[sid]).get(r9[0])
        if cand is None:
            continue
        prof = row_profile(cand, groups)
        corr = "yes" if (prof["has_direction"] or prof["n_families"] >= 2) else "no"
        right = r9[0] == g
        cell[corr]["correct" if right else "wrong"] += 1
        ids[f"{corr}_{'correct' if right else 'wrong'}"].append(sid)
        n += 1
    return {"promoted_n": n, "cell": cell, "ids": ids,
            "no_corr_wrong_ids": ids["no_wrong"], "no_corr_correct_ids": ids["no_correct"]}


def audit_b(v9_ranks: dict[str, list[str]], docs: dict[str, dict],
            gt: dict[str, str], groups: dict[str, str]) -> dict:
    """v9 第 1 名的证据形态 × 对错（全案，不看配对）。"""
    kind: dict[str, Counter] = {}
    for sid, r9 in v9_ranks.items():
        g = gt.get(sid)
        if not r9 or not g:
            continue
        cand = _cands_by_svc(docs[sid]).get(r9[0])
        if cand is None:
            continue
        k = evidence_kind(row_profile(cand, groups))
        c = kind.setdefault(k, Counter())
        c["n"] += 1
        c["correct"] += int(r9[0] == g)
    return {"kind": kind}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="v8 提示词基线运行目录（配对基准）")
    ap.add_argument("--runs", nargs="+", required=True, help="v9 运行目录（可多个，逐个出数）")
    ap.add_argument("--stage2", required=True, help="第二层蒸馏目录（表格事实来源）")
    a = ap.parse_args(argv)

    from delta_rca.adapter import load_adapter
    adp = load_adapter(None)
    groups = {s.signal: s.group for s in adp.spec_by_name.values()}
    gt = load_gt()
    docs = load_docs(a.stage2)
    v8 = load_ranks(a.base)

    for run in a.runs:
        v9 = load_ranks(run)
        ra = audit_a(v8_ranks=v8, v9_ranks=v9, docs=docs, gt=gt, groups=groups)
        rb = audit_b(v9_ranks=v9, docs=docs, gt=gt, groups=groups)
        print(f"===== {run} =====")
        print(f"[A] v9 新科第 1 名（相对 v8）：共 {ra['promoted_n']} 次")
        for corr, tag in (("yes", "有印证"), ("no", "无印证")):
            c = ra["cell"][corr]
            print(f"    {tag}：提对 {c['correct']} / 提错 {c['wrong']}")
        print(f"    无印证且提错：{len(ra['no_corr_wrong_ids'])} 案 {ra['no_corr_wrong_ids']}")
        print(f"    无印证但提对：{len(ra['no_corr_correct_ids'])} 案 {ra['no_corr_correct_ids']}")
        print("[B] v9 第 1 名证据形态 × 对错：")
        for k in ("direction", "cross_family", "single_family", "state_only", "none"):
            c = rb["kind"].get(k)
            if not c:
                continue
            print(f"    {k:13s}: n={c['n']:3d}  对 {c['correct']:3d}（{c['correct'] / c['n']:.0%}）")


if __name__ == "__main__":
    main()
