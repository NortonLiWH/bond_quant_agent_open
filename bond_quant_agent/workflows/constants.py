# -*- coding: utf-8 -*-
"""
工作流共享常量与工具函数

从旧版常量定义迁入，供 workflows/ 各节点使用。

频率词汇说明（2026-07-28 解耦重构）：
- 工作层（StateGraph 标准流程单元）、大脑层、记忆层统一使用「通用频率」词汇：1min/5min/15min/30min/60min/daily/weekly/monthly
- DM_API 专用的 kline_type 数字代码（"1"-"8"）仅存在于 dm_api.py 工具内部，
  由 FREQ_TO_KLINE_TYPE 在调用边界做转换。
- KLINE_LABEL_MAP / KLINE_DISPLAY_MAP（旧版 DM_API 代码映射）已废弃删除。
"""

from typing import Optional
import re


# ── 标的代码类型识别 ──────────────────────────────────────────
# 期货合约代码：1-2 位大写字母品种前缀 + 4 位数字合约月份
# （TS/TF/T/TL 国债期货、IF/IH/IC/IM 股指期货等）；债券代码为纯数字（如 2600002），天然不冲突
_FUTURES_CODE_PATTERN = re.compile(r"^[A-Z]{1,2}\d{4}$")


def is_futures_code(code: str) -> bool:
    """判断证券代码是否为期货合约（字母品种前缀+4位数字，如 TL2612/T2609/IF2406）"""
    return bool(_FUTURES_CODE_PATTERN.match((code or "").strip().upper()))


# ── 通用频率词汇 ──────────────────────────────────────────────
# 通用频率 → 中文显示名（供报告、日志、工具描述等面向用户的输出）
FREQ_DISPLAY_MAP = {
    "1min": "1分钟", "5min": "5分钟", "15min": "15分钟", "30min": "30分钟",
    "60min": "60分钟", "daily": "日线", "weekly": "周线", "monthly": "月线",
}

# ── DM_API 专用映射（仅 dm_api 工具内部及调用边界使用）─────────
# 通用频率 → DM_API kline_type 数字代码
FREQ_TO_KLINE_TYPE = {
    "1min": "1", "5min": "2", "15min": "3", "30min": "4",
    "60min": "5", "daily": "6", "weekly": "7", "monthly": "8",
}


# ── 各工作流默认数据范围 ──────────────────────────────────────
# 单位：自然日（与 DM_API max_span 语义一致，含首尾）。
# 值为 "intraday" 表示当日开盘到最新；未列出的频率由调用方处理。
# ML/调参工作流无默认（需用户指定时间范围加载数据）。
FACTOR_ANALYSIS_RANGES = {       # 因子分析工作流
    # 5min 为分钟级数据，"最近1天"语义取当日开盘到最新（与 INTRADAY_RANGES 一致），
    # 避免整数 spec=1 经 timedelta(days=spec-1) 退化成 start==end 的 0 范围。
    "5min": "intraday", "30min": 30, "60min": 30, "daily": 90,
}
BOND_TECHNICAL_RANGES = {        # 债券技术分析工作流（日度）
    "30min": 30, "daily": 90,
}
FUTURES_TECHNICAL_RANGES = {     # 期货技术分析工作流（2026-09-16 起与债券技术分析同构：30min+daily，移除60min）
    "30min": 30, "daily": 90,
}
INTRADAY_RANGES = {              # 日内分析工作流（5min=当日开盘到最新；30min=28自然日宽窗口拉取）
    "5min": "intraday",
    # 30min 采用「宽窗口拉取 + 交易日裁剪」两步策略（2026-09-09 扩容；2026-10-26 再扩至 13 个交易日）：
    # 拉取 28 个自然日（含 7 天长假也能覆盖 13 个交易日，且低于 DM API 对 30min K线
    # 的 30 天跨度上限），随后 fetch_kline 按数据实际出现的交易日
    # 裁剪为最近 INTRADAY_30MIN_TRADING_DAYS=13 个交易日。
    # 为何是 13：期货 30min 每天 9 根，13 个交易日约 117 根（≥ ROC60 所需的 61 行），
    # 使 60 根窗口类因子（如 combo_20260920_013 的 alpha158_ROC60）在日内也能算出值。
    # 旧值 20/5（近 20 自然日拉取、裁剪 5 个交易日）遇周末实际仅约 3 个交易日，已扩容。
    "30min": 28,
}

# 日内分析 30min K线的目标覆盖范围：最近 13 个交易日（含当日），由 fetch_kline 裁剪保证
INTRADAY_30MIN_TRADING_DAYS = 13

# analysis_type → 默认范围表 映射
ANALYSIS_TYPE_RANGE_MAP = {
    "factor_analysis": FACTOR_ANALYSIS_RANGES,
    "daily_technical": BOND_TECHNICAL_RANGES,
    "futures_technical": FUTURES_TECHNICAL_RANGES,
    "intraday": INTRADAY_RANGES,
}


def describe_range_table(ranges: dict) -> str:
    """把默认范围表格式化为展示文本（供侧边栏/参数暂存列出各频率默认范围明细）

    例：{"5min": "intraday", "30min": 30, "daily": 90}
        → 「5min=当日开盘至最新｜30min=近30天｜daily=近90天」
    """
    parts = []
    for freq, spec in ranges.items():
        parts.append(f"{freq}={'当日开盘至最新' if spec == 'intraday' else f'近{spec}天'}")
    return "｜".join(parts)


def build_tag(bond_code: str, frequency: str, data_type: str = "bond_kline",
              date_range: Optional[tuple] = None) -> str:
    """构建 SessionStore tag

    格式：{bond_code}:{frequency}:{data_type}[:{startYmd}_{endYmd}]
    示例：
        2600002:daily:bond_kline                       （不传 date_range，向后兼容）
        2600002:daily:bond_kline:20260608_20260806     （传 date_range，不同范围不命中同一缓存）

    Args:
        bond_code:   证券代码
        frequency:   通用频率词汇（如 "30min"、"daily"），不再接受 DM_API 数字代码
        data_type:   数据类型
        date_range:  (start, end) 元组，传入时追加日期范围后缀，确保不同范围不命中同一缓存
    """
    base = f"{bond_code}:{frequency}:{data_type}"
    if date_range:
        start, end = date_range
        start_ymd = (start or "")[:10].replace("-", "") if start else ""
        end_ymd = (end or "")[:10].replace("-", "") if end else ""
        if start_ymd or end_ymd:
            return f"{base}:{start_ymd}_{end_ymd}"
    return base
