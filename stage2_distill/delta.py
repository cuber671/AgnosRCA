"""第二层双窗连续变化量计算器（delta_rca；零阈值、零 LLM、GT 盲）。

不设任何「过线才算异常」的二元门槛：每条信号只算故障窗相对自身基线窗的连续变化量，完全没变
（delta == 0 且未触及健康量表归零）或样本不足（< min_points）记 FLAT，其余全部保留事实数值
并按变化幅度供下游排序。全部信号类型共用同一把尺子：

      变化幅度 = 变化 ÷ max(自身水平, 自身离散度)

  连续序列      (fault_mean - base_mean) ÷ max(|base_mean|, base_std)
                （基线平稳时即相对变化率，基线剧烈抖动时按标准差归一；健康量表触 0 时保留真实均值 change，
                排序幅度取触 0 的满尺度 |base| / scale）
  计数          (F - B) ÷ max(B, sqrt(B + 1))；泊松 z = (F - B) / sqrt(B + 1) 作为事实一并入档
  依赖调用错误  每次调用出错概率之差 ÷ max(基线出错率, 二项 σ)；rate_z 作为事实入档
  聚合标量      （每窗一个值、无分布）(F - B) ÷ |B|
  从零出现      基线水平为 0（计数 B=0 / 基线出错率=0 / 序列均值与标准差均为 0），没有自身水平可比：
                记 from_zero=True、change=None、magnitude=None，下游单独归类，不参与排序与门槛

抽样计数另有 sampled_count_z（探针日志用：以抽样比例为暴露量的条件二项 z）。
唯一工程护栏 min_points 来自 delta_rca.policy（单源）。本模块不含任何统计门槛、倍率或绝对刻度。

存数精度：均值 / 标准差 / 极值按 4 位小数入档。取值小于 1e-4 的小量按小数位存会把两个窗口都存成 0，
而事实仍算「有变化」——这样的可比事实改按 6 位有效数字存（有变化的事实两窗的数必须不一样）；
只存成 0 的一侧、真正的 0 与从零出现都不受影响（批 delta-stage0-gap-diagnosis）。
"""
from __future__ import annotations

import math
import statistics

from delta_rca.policy import CHANGED, DEFAULT_GUARDRAILS, FLAT, NO_DATA, RESTARTED, ZERO_DIP

ZERO_DIP, CHANGED, FLAT, NO_DATA, RESTARTED = ZERO_DIP, CHANGED, FLAT, NO_DATA, RESTARTED
ALL_STATUSES = frozenset({ZERO_DIP, CHANGED, FLAT, NO_DATA, RESTARTED})
MOVED_STATUSES = frozenset({ZERO_DIP, CHANGED, RESTARTED})


def _finite(vals) -> list[float]:
    return [float(v) for v in (vals or ()) if v is not None and math.isfinite(float(v))]


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)


_SIG_DIGITS = 6       # 小量改按有效数字存时的有效位数（工程精度：足以让表里 4 位有效数字的两个窗口不一样）


def _sig(x: float) -> float:
    """按有效数字存（6 位）。只用于按小数位存会把两个窗口都存成 0 的小量。"""
    return float(f"{float(x):.{_SIG_DIGITS}g}")


def count_z(base_count, fault_count) -> float | None:
    """计数的连续变化量：泊松 z = (F - B) / sqrt(B + 1)；计数未变返回 None。"""
    b, f = int(base_count or 0), int(fault_count or 0)
    return None if f == b else (f - b) / math.sqrt(b + 1.0)


def sampled_count_z(base_count, fault_count, base_scale=1, fault_scale=1) -> float | None:
    """等长双窗抽样计数的连续变化量：未抽样（scale 均为 1）用泊松 z；任一窗抽样不足全量时，以抽样比例
    1/scale 为暴露量做条件二项检验，既反映折算后的真实变化，又不放大抽样置信度。"""
    b, f = int(base_count or 0), int(fault_count or 0)
    if base_scale == 1 and fault_scale == 1:
        return count_z(b, f)
    n = b + f
    if n == 0 or b * base_scale == f * fault_scale:
        return None
    p = base_scale / (base_scale + fault_scale)
    return (f - n * p) / math.sqrt(n * p * (1.0 - p))


def count_delta(base_count: int, fault_count: int) -> dict:
    """等长双窗离散计数变化（统一尺子）：幅度 = 计数差 ÷ max(基线计数, 泊松 σ)（零门槛，仅区分变了 / 完全没变）；
    基线计数为 0 时没有自身水平可比 → from_zero（不赋幅度）。泊松 z 作为事实一并入档。"""
    b, f = int(base_count or 0), int(fault_count or 0)
    z = count_z(b, f)
    from_zero = b == 0 and f > 0
    if z is None:
        magnitude, status = 0.0, FLAT
    elif from_zero:
        magnitude, status = None, CHANGED
    else:
        magnitude, status = _r(abs(f - b) / max(b, math.sqrt(b + 1.0)), 4), CHANGED
    return {
        "base": b, "fault": f, "ratio": _r(f / b, 2) if b > 0 else None,
        "delta": f - b, "z": 0.0 if z is None else _r(z, 2),
        "magnitude": magnitude, "from_zero": from_zero, "status": status,
    }


def rate_delta(base_err: int, fault_err: int, base_total: int, fault_total: int) -> dict:
    """等长双窗「每次调用出错概率」变化（统一尺子，以调用量为暴露量）。

    H0 = 两窗每次调用出错概率相同 ⇒ fault_err | n ~ Binomial(n, p)，
    n = base_err + fault_err，p = fault_total / (base_total + fault_total)，
    rate_z = (fault_err - n p) / sqrt(n p (1 - p))（事实入档）。错误数只因调用量上涨而等比上涨时
    rate_z == 0、每次调用出错概率不变 → FLAT。幅度 = 出错概率之差 ÷ max(基线出错率, 二项 σ)；
    基线出错率为 0（新出现调用错误）→ from_zero。任一窗无调用量（无暴露对照）时退回 count_delta 口径。"""
    b, f = int(base_err or 0), int(fault_err or 0)
    bt, ft = int(base_total or 0), int(fault_total or 0)
    res = {
        **count_delta(b, f),
        "base_rate": round(b / bt, 6) if bt > 0 else None,
        "fault_rate": round(f / ft, 6) if ft > 0 else None,
        "rate_ratio": _r((f / ft) / (b / bt), 2) if (bt > 0 and ft > 0 and b > 0) else None,
        "traffic_ratio": _r(ft / bt, 2) if bt > 0 else None,
        "rate_z": None,
    }
    n, tot = b + f, bt + ft
    if n == 0 or tot == 0:
        return res
    p = ft / tot
    if p <= 0.0 or p >= 1.0:
        return res
    z = (f - n * p) / math.sqrt(n * p * (1.0 - p))
    res["rate_z"] = _r(z, 2)
    rb, rf = b / bt, f / ft
    if abs(z) <= 1e-12:                                   # 每次调用出错概率没变（错误只是随调用量等比上涨）
        res["magnitude"], res["from_zero"], res["status"] = 0.0, False, FLAT
    elif rb <= 0.0:                                       # 基线不出错、故障窗出现调用错误：没有自身水平可比
        res["magnitude"], res["from_zero"], res["status"] = None, True, CHANGED
    else:
        sigma = math.sqrt(rb * (1.0 - rb) / bt)
        res["magnitude"], res["from_zero"], res["status"] = _r(abs(rf - rb) / max(rb, sigma), 4), False, CHANGED
    return res


def series_delta(base_vals, fault_vals, *, zero_dip: bool = False, clean_base: bool = False,
                 restart_rise: bool = False, uptime_reset: bool = False,
                 min_points: int | None = None) -> dict:
    """单序列双窗（基线 vs 故障）连续变化量：均值变化 ÷ max(|基线均值|, 基线标准差)。
    零阈值：不判「过不过线」。完全没变（均值差 0 且未触及健康量表归零）或样本不足 min_points
    记 FLAT；基线均值与标准差均为 0（从零出现）没有自身尺度可比，记 from_zero=True、
    change=None、magnitude=None（下游单独归一类，排在可比信号后面）。
    声明的状态事件（restart_rise = 重启计数故障窗均值高于基线，零门槛；uptime_reset = uptime 量表
    故障窗最小值低于基线见过的最小值，即重置）记 RESTARTED：进程在故障窗内重启是状态迁移，
    不与渐变比大小，不赋幅度（magnitude=None），下游单列 [restarted] 排在可比信号之前。
    uptime_reset 信号只声明重置这一件事：没有重置时记 FLAT（运行时间每窗都在涨，「涨了」不是事实；批 delta-stage0-v4）。"""
    min_points = DEFAULT_GUARDRAILS.min_points if min_points is None else min_points
    bv, fv = _finite(base_vals), _finite(fault_vals)
    bm = statistics.mean(bv) if bv else None
    base = {
        "base_n": len(bv), "fault_n": len(fv),
        "base_mean": _r(bm), "base_std": _r(statistics.stdev(bv)) if len(bv) >= 2 else None,
        "base_max": _r(max(bv)) if bv else None,
        "ratio": None, "delta": None, "change": None, "magnitude": None, "from_zero": False,
    }
    if not fv:
        return {**base, "status": NO_DATA, "fault_mean": None, "fault_max": None, "fault_min": None}
    fm, fmax, fmin = statistics.mean(fv), max(fv), min(fv)
    res = {**base, "fault_mean": _r(fm), "fault_max": _r(fmax), "fault_min": _r(fmin)}
    if bm is None or len(bv) < min_points or len(fv) < min_points:
        return {**res, "status": FLAT}
    res["ratio"] = _r(fm / bm, 2) if bm > 1e-12 else None
    delta = fm - bm
    res["delta"] = _r(delta)

    bsd = statistics.stdev(bv)
    scale = max(abs(bm), bsd)

    # 0. 声明的状态事件（重启）：事件不在渐变尺度上，不赋幅度
    if (restart_rise and fm > bm) or (uptime_reset and fmin < min(bv)):
        return {**res, "change": _r(delta / scale, 4) if scale > 1e-12 else None,
                "magnitude": None, "status": RESTARTED}

    # 1. 常态非零健康量表触 0（通用语义开关）：保留真实均值 change，排序幅度取触 0 满尺度 |bm| / scale
    if zero_dip and len(fv) >= max(min_points, 2):
        base_ok = all(v > 0 for v in bv) if clean_base else bm > 0
        if base_ok and fmin <= 0.0 and scale > 1e-12:
            chg = delta / scale
            mag = max(abs(chg), abs(bm) / scale)
            return {**res, "change": _r(chg, 4), "magnitude": _r(mag, 4), "status": ZERO_DIP}

    # 1 之二. 声明为 uptime_reset 的信号只声明「重置」这一件事：没有重置（也没有触 0）就是平线——运行时间在每个窗口
    #          都在涨，「涨了」不是关于故障的事实；把它列为可比变化，会让每个候选行都被算作有变化（批 delta-stage0-v4）。数值照存。
    if uptime_reset:
        return {**res, "change": 0.0, "magnitude": 0.0, "status": FLAT}

    # 2. 完全没变的平线
    if delta == 0.0:
        return {**res, "change": 0.0, "magnitude": 0.0, "status": FLAT}

    # 3. 基线水平与离散度均为 0：从零出现，没有自身尺度可比，单独归一类
    if scale <= 1e-12:
        return {**res, "change": None, "magnitude": None, "from_zero": True, "status": CHANGED}

    chg = delta / scale
    out = {**res, "change": _r(chg, 4), "magnitude": _r(abs(chg), 4), "status": CHANGED}
    if res["base_mean"] == 0.0 and res["fault_mean"] == 0.0:
        # 两窗均值按小数位存都成了 0（取值小于 1e-4 的小量）：改按有效数字存——有变化的事实，两窗的数必须不一样
        # （批 delta-stage0-gap-diagnosis：此前表里写「0->0s (2.7x; 0x scale)」却算有变化）
        out = {**out, "base_mean": _sig(bm), "base_std": _sig(bsd), "base_max": _sig(max(bv)),
               "fault_mean": _sig(fm), "fault_max": _sig(fmax), "fault_min": _sig(fmin),
               "delta": _sig(delta), "change": _sig(chg), "magnitude": _sig(abs(chg))}
    return out


def agg_delta(base_v, fault_v) -> dict:
    """双窗聚合标量连续变化（每窗只有一个值、无分布）：change = (F - B) / |B|。
    缺基线或未变化记 FLAT；键名保留 _ms 后缀以兼容存档结构。"""
    if fault_v is None or not math.isfinite(fault_v):
        return {"status": NO_DATA, "base_ms": _r(base_v, 1), "fault_ms": None,
                "ratio": None, "delta_ms": None, "change": None, "magnitude": None}
    f = float(fault_v)
    if base_v is None or not math.isfinite(base_v) or base_v <= 0.0:
        return {"status": FLAT, "base_ms": _r(base_v, 1), "fault_ms": _r(f, 1),
                "ratio": None, "delta_ms": None, "change": None, "magnitude": None}
    b = float(base_v)
    diff = f - b
    if diff == 0.0:
        return {"status": FLAT, "base_ms": _r(b, 1), "fault_ms": _r(f, 1),
                "ratio": 1.0, "delta_ms": 0.0, "change": 0.0, "magnitude": 0.0}
    chg = diff / abs(b)
    out = {"status": CHANGED, "base_ms": _r(b, 1), "fault_ms": _r(f, 1),
           "ratio": _r(f / b, 2), "delta_ms": _r(diff, 1),
           "change": _r(chg, 4), "magnitude": _r(abs(chg), 4)}
    if out["base_ms"] == 0.0 and out["fault_ms"] == 0.0:      # 同 series_delta：有变化的事实不许被存成 0->0
        out.update(base_ms=_sig(b), fault_ms=_sig(f), delta_ms=_sig(diff))
    return out
