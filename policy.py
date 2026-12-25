"""方法工程护栏声明（delta_rca；与目标系统事实 configs/*_adapter.yaml 物理分离）。

本模块不含任何统计门槛、显著性死线或业务阈值：代码不判定「是否过线」，只算每条信号自己前后窗的
连续变化量，按变化幅度排序，在工程预算内如实呈现，把因果判断完整交给模型。

自身变化尺度（零参数、无量纲，单源在 stage2_distill.delta）：
  连续序列      均值变化 ÷ max(|基线均值|, 基线标准差)
  计数          泊松 z = (F - B) / sqrt(B + 1)
  依赖调用错误  以调用量为暴露量的条件二项 z（调用量等比上涨时约为 0；无暴露对照时退回泊松 z）
  聚合标量      变化 ÷ |基线水平|（同连续序列在标准差为 0 时的特例）
  事件          没有幅度可言的两类事实，单独归类、不与连续变化混排：
                触 0（常态为正的健康量表在故障窗触 0；适配器布尔语义开关）行内列在最前；
                从零出现（基线均值与标准差均为 0，没有自身水平可比）列在可比信号之后

本模块声明第二、三层共用的工程护栏（上下文窗口与系统资源约束，全部为整数）：
  min_points       每个窗口最少样本点数（少于 2 点算不出均值与标准差）
  k_max            候选池总上限（第二层按变化强度排序补盲至此上限）
  own_chars        表内每候选可比信号清单的字符预算
  event_chars      表内每候选「触 0」事件清单的字符预算
  from_zero_chars  表内每候选「从零出现」清单的字符预算
  edge_chars       表内每候选入向 / 出向调用边清单的字符预算
  note_chars       表内每候选「被调方小注」清单的字符预算（复述被调方自己行里的事实，与调用边互不挤占）
    max_slice_chars  第三层每条探针小抄的字符硬上限
    max_probes       每案最多允许模型申请的探针条数（日志模板 / 调用边明细）
    max_requests     每案最多允许模型点名补查内部运行状态的候选数
    top_k            终榜输出条数
另有两组同类的整数预算各自声明在用处：第一层容量护栏在 stage1_nomination/fuse.py（池 8 / 硬上限 10 /
A 前 5 / C 前 3），探针抽样与截断预算在 stage3_rerank/digest.py（如日志每窗 4 段 × 100 行）。

取数分辨率（由对比窗长度推出，代码里不写秒数）：
  对比窗长度            系统事实，只在接入事实文件里声明一处（synthesis.comparison_window）：基线窗与故障窗各有多长
  POINTS_PER_WINDOW     每个对比窗至少取多少个采样点；取数步长 = 对比窗 ÷ 它（向下取整，采样点只多不少）
  SMOOTHING_POINTS      计数器速率跨几个采样点平滑
  SMOOTHING_WINDOW_SHARE  平滑跨度至多占对比窗的几分之一；平滑跨度 = min(点数 × 步长, 对比窗 ÷ 它)
步长按声明的对比窗取，不随各案实际的窗长变（各案窗长在声明值上下浮动；同一个指标在不同案里按同一分辨率取样）。
"""
from __future__ import annotations

from dataclasses import dataclass

# 客观观测状态词表（纯事实：变了 / 健康量表触 0 / 完全没变或样本不足 / 缺数；不是显著性门槛判决）
ZERO_DIP, CHANGED, FLAT, NO_DATA = "ZERO_DIP", "CHANGED", "FLAT", "NO_DATA"
RESTARTED = "RESTARTED"          # 声明的状态事件：进程在故障窗内重启（重启计数上升 / uptime 量表重置）


@dataclass(frozen=True)
class Guardrails:
    """第二、三层共用的工程护栏（零统计门槛、零业务阈值）。"""
    min_points: int = 2            # 每个窗口最少样本点数：估均值与离散度所需
    k_max: int = 10                # 第二层补盲后的候选池上限（工程预算：取值有池上限曲线支撑，见 README「当前口径速览」与「方法学披露」；曲线 8/9/10/11/12 → 召回 128/136/139/139/140，10 与 11 同召回，2026-12-11 定 10）
    own_chars: int = 400           # 表内每候选可比信号清单字符预算
    event_chars: int = 240         # 表内每候选「触 0」事件清单字符预算：装得下同一事件的三种写法（抓取存活 / 进程重启 / Pod 就绪）
    from_zero_chars: int = 140     # 表内每候选「从零出现」清单字符预算
    edge_chars: int = 320          # 表内每候选入向 / 出向调用边清单字符预算
    note_chars: int = 240          # 表内每候选「被调方小注」清单字符预算（独立预算，不挤占调用边）
    max_slice_chars: int = 760     # 第三层探针小抄字符硬上限
    max_probes: int = 2            # 每案最多允许的探针调用数（日志模板 / 调用边明细）
    max_requests: int = 4          # 每案最多允许模型点名补查内部运行状态的候选数（补查块沿用第 6 列的字符预算）
    top_k: int = 5                 # 终榜长度


DEFAULT_GUARDRAILS = Guardrails()

# 取数分辨率怎么由对比窗长度推出（整数；对比窗长度本身是系统事实，不在这里）
POINTS_PER_WINDOW = 20               # 每个对比窗至少取多少个采样点：估均值与离散度所需
SMOOTHING_POINTS = 4                 # 计数器速率跨几个采样点平滑
SMOOTHING_WINDOW_SHARE = 4           # 平滑跨度至多占对比窗的几分之一


def query_step_s(comparison_window_s: int) -> int:
    """取数步长（整秒）= 对比窗长度 ÷ 每窗采样点数，向下取整（采样点只多不少）。"""
    if comparison_window_s < POINTS_PER_WINDOW:
        raise ValueError(f"对比窗 {comparison_window_s} 秒太短：装不下每窗 {POINTS_PER_WINDOW} 个采样点")
    return comparison_window_s // POINTS_PER_WINDOW


def smoothing_span_s(comparison_window_s: int) -> int:
    """计数器速率的平滑跨度（整秒）= min(平滑点数 × 步长, 对比窗 ÷ 几分之一)。"""
    return min(SMOOTHING_POINTS * query_step_s(comparison_window_s),
               comparison_window_s // SMOOTHING_WINDOW_SHARE)


def smoothing_stride(comparison_window_s: int) -> int:
    """计数器速率平滑跨几个采样点 = 平滑跨度 ÷ 步长（至少 1 个）。"""
    return max(1, smoothing_span_s(comparison_window_s) // query_step_s(comparison_window_s))
