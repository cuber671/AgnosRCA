"""论文事实表示意表（main.tex 的 tab:facts-columns）的锁。

2026-12-22 事实表示意批（用户「其他的正常修改」）。示意表里的示例条目不是 SCF-142 的测量值，而是建表代码对
delta_rca/tests/test_facts_table.py 里合成夹具（假案）的渲染摘录。这里对照渲染结果逐条锁定，防止两种走样：
手抄抄错，或建表代码改版后示意表过期。不读任何真实案。
"""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PAPER = ROOT / "delta_rca/paper/main.tex"


def _rendered_fixture_table() -> str:
    spec = importlib.util.spec_from_file_location(
        "test_facts_table", ROOT / "delta_rca/tests/test_facts_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_rerank_table(mod._run(mod._tel_rich()))["text"]


def _example_block(tex: str) -> tuple[str, str, str]:
    label = tex.index(r"\label{tab:facts-columns}")
    env = tex[tex.rindex(r"\begin{table}", 0, label):tex.index(r"\end{table}", label)]
    body = "\n".join(l for l in env.splitlines() if not l.lstrip().startswith("%"))
    caption = " ".join(env.split("\\caption{")[1].split("}\n")[0].split())
    return env, body, caption


def test_example_entries_are_verbatim_cells_of_the_rendered_synthetic_table():
    tex = PAPER.read_text(encoding="utf-8")
    block, body, _ = _example_block(tex)
    examples = re.findall(r"^% example: (.+)$", block, flags=re.M)
    assert len(examples) == 9, examples                               # 九列各一条
    rendered = _rendered_fixture_table()
    for raw in examples:
        assert raw in rendered, raw                                   # 原文确实是建表代码的输出
        shown = "\\texttt{" + raw.replace("_", r"\_") + "}"
        assert body.count(shown) == 1, shown                          # 表里印的就是这一条（下划线按 LaTeX 转义）
    assert tex.count(r"\label{tab:facts-columns}") == 1 and tex.count(r"Table~\ref{tab:facts-columns}") == 1


def test_example_table_is_labelled_as_synthetic_and_the_budget_numbers_are_gone():
    _, _, caption = _example_block(PAPER.read_text(encoding="utf-8"))
    assert caption == ("Columns of the facts table $T(c)$. Example entries are rendered by the table code "
                       "from a synthetic case, not measured on SCF-142.")      # 题注写明示例不是测量值
    prose = " ".join(l for l in PAPER.read_text(encoding="utf-8").splitlines()
                     if not l.lstrip().startswith("%")).split()   # 注释里的字不算数
    assert "400 characters" not in prose                               # 每格字符预算的数值已移出论文（见 test_review_statistics）
