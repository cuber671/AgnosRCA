"""第 1 步变体重放（ablations/repool.py）单元测试（delta_rca；纯合成数据，零 LLM / 零网络 / 零 GT）。

锁语义：
1. 去池重放走同一 fuse_pool：no_a 池 == baro 全序前 8（b_score/paths/rank 来自归档），no_b 池 == a_ranking
   全部成员（5 人，b_score 为空）；状态字段如实（no_a→A_OFF，no_b→B_OFF）；
2. 对账 fail-fast：重建 topo 与原归档不一致、共享服务画像字段不一致、变体池身份与归档重放不一致，都抛错；
3. 归档装载：A 路必须全部 OK 且非空，baro 只收 OK 案；arm=no_a 缺 --baro、案号对不上都报错；
4. 静态锁：零浮点字面量、零案号、不导入评价侧（读 GT）模块。
"""
from __future__ import annotations

import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from delta_rca.ablations import repool as RP                                            # noqa: E402
from delta_rca.stage1_nomination.contract import SCHEMA                                  # noqa: E402

K = 8
POOL = ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e", "svc-f", "svc-g", "svc-h"]
A5 = ["svc-a", "svc-c", "svc-e", "svc-g", "svc-i"]
BARO = ["svc-b", "svc-d", "svc-f", "svc-h", "svc-j", "svc-k", "svc-l", "svc-m", "svc-n"]
SID = "session-999990"


def _ctx(profile_off=None):
    prof = {s: {"first": "2026-11-10T16:17:00Z", "count": 2} for s in POOL if s != profile_off}
    return {"profile": prof,
            "topo": {"silent": [("svc-z", "isolated")], "bearing_order": POOL[:3],
                     "tags": {s: "origin-like" for s in POOL[:2]}}}


def _orig(topo=None):
    prof = _ctx()["profile"]
    return {"schema": SCHEMA, "session_id": SID, "model": "MiniMax-M3", "k": 8,
            "prompt_variant": "neutral", "rich_rows": False, "sections": [], "row_order": "onset",
            "pool": [{"service": s, "paths": ["A", "B"], "rank": {"A": i + 1, "B": 8 - i, "C": None},
                      "b_score": 10.0 + i, "bearing": True, "first_onset": prof[s]["first"],
                      "alert_count": 2, "topo_tag": "origin-like" if s in POOL[:2] else None}
                     for i, s in enumerate(POOL)],
            "prior_order": list(POOL), "gates": {"agree_top1": False, "n_paths_top1": 1},
            "status": {"A": "OK", "B": "OK", "C": "TAGS"}, "usage": {}, "compressed": {},
            "prompt_chars": 123, "topo": topo if topo is not None else _ctx()["topo"]}


@pytest.fixture()
def ctx_patch(monkeypatch):
    hold = {"profile_off": None}

    def fake_build(alerts, members, edges, schema):
        return _ctx(hold["profile_off"])

    monkeypatch.setattr(RP, "build_context", fake_build)
    return hold


def _members():
    return sorted(set(POOL) | set(A5) | set(BARO) | {"svc-z"})


# ---------- 1：两支的重放形状 ----------

def test_no_a_pool_is_baro_top8_with_b_fields(ctx_patch):
    doc = RP.build_doc(_orig(), [], arm="no_a", members=_members(), edges=(), schema=None,
                       baro={"ranking": list(BARO), "scores": {s: 5.0 + i for i, s in enumerate(BARO)}},
                       a_ranking=[])
    assert [r["service"] for r in doc["pool"]] == BARO[:8]
    assert doc["pool"][0]["paths"] == ["B"] and doc["pool"][0]["rank"]["A"] is None
    assert doc["pool"][0]["rank"]["B"] == 1 and doc["pool"][0]["b_score"] == 5.0
    assert doc["status"]["A"] == "A_OFF" and doc["status"]["B"] == "OK"
    assert doc["usage"] == {} and doc["compressed"] is None and doc["prompt_chars"] == 0
    assert doc["prior_order"][0] == BARO[0]


def test_no_b_pool_is_the_full_a_list(ctx_patch):
    doc = RP.build_doc(_orig(), [], arm="no_b", members=_members(), edges=(), schema=None,
                       baro=None, a_ranking=list(A5))
    assert [r["service"] for r in doc["pool"]] == A5                     # 语义路天然 5 人，不凑 8
    assert doc["pool"][0]["paths"] == ["A"] and doc["pool"][0]["rank"]["B"] is None
    assert doc["pool"][0]["b_score"] is None
    assert doc["status"]["B"] == "B_OFF" and doc["status"]["A"] == "OK"


# ---------- 2：对账 fail-fast ----------

def test_reconciles_fail_fast_on_drift(ctx_patch):
    drift_topo = RP.build_doc(_orig(), [], arm="no_b", members=_members(), edges=(), schema=None,
                              baro=None, a_ranking=list(A5))             # 一致时先通过一次
    assert drift_topo["session_id"] == SID
    with pytest.raises(ValueError, match="topo"):
        RP.build_doc(_orig(topo={"silent": [], "bearing_order": [], "tags": {}}), [], arm="no_b",
                     members=_members(), edges=(), schema=None, baro=None, a_ranking=list(A5))
    ctx_patch["profile_off"] = "svc-c"                                   # svc-c 是两池共享服务：画像字段漂了
    with pytest.raises(ValueError, match="画像字段"):
        RP.build_doc(_orig(), [], arm="no_b", members=_members(), edges=(), schema=None,
                     baro=None, a_ranking=list(A5))
    ctx_patch["profile_off"] = None
    short = RP.build_doc(_orig(), [], arm="no_a", members=_members(), edges=(), schema=None,
                         baro={"ranking": BARO[:6], "scores": {}}, a_ranking=[])   # baro 全序不足 8
    assert len(short["pool"]) == 6                                       # 有多少装多少（上限护栏另由契约管）


# ---------- 3：归档装载与主流程 ----------

def _write_archive(tmp_path):
    s1 = tmp_path / "stage1"
    s1.mkdir()
    (s1 / "run_records.jsonl").write_text(
        json.dumps({"session_id": SID, "status": {"A": "OK", "B": "OK", "C": "TAGS"},
                    "a_ranking": list(A5)}) + "\n", encoding="utf-8")
    (s1 / f"{SID}.json").write_text(json.dumps(_orig()), encoding="utf-8")
    baro = tmp_path / "baro"
    baro.mkdir()
    (baro / "run_records.jsonl").write_text(
        json.dumps({"session_id": SID, "status": "OK", "ranking": list(BARO),
                    "scores": {s: 1.0 for s in BARO}}) + "\n"
        + json.dumps({"session_id": "session-999991", "status": "ERROR", "ranking": []}) + "\n",
        encoding="utf-8")
    return s1, baro


def test_loaders_filter_and_fail_fast(tmp_path):
    s1, baro = _write_archive(tmp_path)
    a = RP.load_a_rankings(s1)
    assert a == {SID: A5}                                                # 非 OK 案不收
    bad = tmp_path / "stage1_bad"
    bad.mkdir()
    (bad / "run_records.jsonl").write_text(
        json.dumps({"session_id": SID, "status": {"A": "ERROR"}, "a_ranking": []}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="A 路归档不完整"):
        RP.load_a_rankings(bad)
    b = RP.load_baro(baro)
    assert list(b) == [SID]


def test_main_end_to_end(tmp_path, monkeypatch, capsys, ctx_patch):
    s1, baro = _write_archive(tmp_path)
    sess = tmp_path / "data"
    sess.mkdir()
    sd = sess / SID
    sd.mkdir()
    (sd / f"{SID}.json").write_text(json.dumps({"alerts": []}), encoding="utf-8")
    fake_adp = SimpleNamespace(load_inventory=lambda: (_members(), {}, None, ()),
                               alerts=SimpleNamespace(bundle_suffix=".json", alerts_field="alerts"),
                               system_name="test")
    monkeypatch.setattr(RP, "load_adapter", lambda _=None: fake_adp)
    monkeypatch.setattr(RP, "_guard_out", lambda p: p)                   # 真护栏指向真仓库根，测试里放行 tmp
    RP.main(["--orig-stage1", str(s1), "--arm", "no_a", "--baro", str(baro),
             "--sessions-dir", str(sess), "--out", str(tmp_path / "delta_rca/outputs/ablation_stage1_x")])
    out = tmp_path / "delta_rca/outputs/ablation_stage1_x"
    doc = json.loads((out / f"{SID}.json").read_text(encoding="utf-8"))
    assert [r["service"] for r in doc["pool"]] == BARO[:8]
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["arm"] == "no_a" and cfg["n"] == 1
    log = capsys.readouterr().out
    assert SID not in log and "svc-" not in log                          # 进度与汇总不带案号、不带服务名
    with pytest.raises(ValueError, match="必须给 --baro"):
        RP.main(["--orig-stage1", str(s1), "--arm", "no_a", "--sessions-dir", str(sess),
                 "--out", str(tmp_path / "delta_rca/outputs/ablation_stage1_y")])
    sess2 = tmp_path / "data2"
    (sess2 / SID).mkdir(parents=True)
    (sess2 / SID / f"{SID}.json").write_text(json.dumps({"alerts": []}), encoding="utf-8")
    (sess2 / "session-999992").mkdir()
    (sess2 / "session-999992" / "session-999992.json").write_text(json.dumps({"alerts": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="案号对不上"):
        RP.main(["--orig-stage1", str(s1), "--arm", "no_b", "--sessions-dir", str(sess2),
                 "--out", str(tmp_path / "delta_rca/outputs/ablation_stage1_w")])


# ---------- 4：静态锁 ----------

def test_module_has_no_float_literals_case_ids_or_eval_side_imports():
    src = Path(RP.__file__).read_text(encoding="utf-8")
    floats = [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
              if t.type == tokenize.NUMBER and re.search(r"[.eE]", t.string)]
    assert not floats, floats
    assert not re.search(r"session-\d", src)
    modules = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            modules.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module)
    assert not [m for m in modules if m and re.search(r"eval|ground|truth|baselines", m)], modules
