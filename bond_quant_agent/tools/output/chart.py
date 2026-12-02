# -*- coding: utf-8 -*-
"""
K线图绘制工具

提供基于 matplotlib 的 K 线图（蜡烛图）绘制功能，供 LLM Agent 调用，
用于在分析报告中生成可视化图表。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime

from bond_quant_agent.core.config import global_config
from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult

# matplotlib 配置（必须在导入 pyplot 前设置后端）
import matplotlib
matplotlib.use('Agg')

# 配置中文字体（与 visualization.py 保持一致）
import platform
_system = platform.system()
if _system == 'Windows':
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
elif _system == 'Darwin':
    matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'Microsoft YaHei']
else:
    matplotlib.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


def _plot_candlestick(ax, quotes, width=0.6, color_up='#26a69a', color_down='#ef5350'):
    """在指定 Axes 上绘制蜡烛图

    Args:
        ax: matplotlib Axes 对象
        quotes: DataFrame，需包含 date, open, high, low, close 列
        width: 蜡烛柱体宽度（占 x 轴单位比例）
        color_up: 阳线颜色（默认绿色）
        color_down: 阴线颜色（默认红色）
    """
    for idx, row in quotes.iterrows():
        t = row['date_num']
        o, h, l, c = row['open'], row['high'], row['low'], row['close']

        # 判断涨跌
        is_up = c >= o
        color = color_up if is_up else color_down

        # 绘制影线（最高价到最低价的竖线）
        ax.plot([t, t], [l, h], color=color, linewidth=1, solid_capstyle='round')

        # 绘制实体（开盘价到收盘价的矩形）
        body_height = abs(c - o)
        if body_height < 1e-10:  # 开盘=收盘，画一条横线
            ax.plot([t - width / 2, t + width / 2], [c, c], color=color, linewidth=1.5)
        else:
            rect = Rectangle(
                (t - width / 2, min(o, c)),
                width,
                body_height,
                facecolor=color,
                edgecolor=color,
                linewidth=0.5,
            )
            ax.add_patch(rect)


def _calculate_ma(data: pd.Series, window: int) -> np.ndarray:
    """计算移动平均线"""
    return data.rolling(window=window).mean().values


def _draw_kline_chart(
    data: List[Dict[str, Any]],
    title: str = "K线图",
    show_ma: bool = True,
    show_volume: bool = True,
    is_yield: bool = False,
    vol_col_name: Optional[str] = None,
) -> plt.Figure:
    """绘制 K 线图

    Args:
        data: K线数据，字典列表，每项含 date, open, high, low, close，可选 volume
        title: 图表标题
        show_ma: 是否显示均线（MA5/MA10/MA20）
        show_volume: 是否显示成交量
        is_yield: 是否为收益率数据（影响 Y 轴标签）
        vol_col_name: 成交量列名（影响副图 Y 轴标签）
    """
    # 转换为 DataFrame
    df = pd.DataFrame(data)

    # 解析日期
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)

    # 检测日期是否缺少时间分量（所有时间均为午夜00:00但K线数量多于日期数）
    unique_dates = df['date'].dt.date.nunique()
    unique_times = df['date'].dt.time.nunique()
    missing_time_info = (
        unique_times == 1
        and list(df['date'].dt.time.unique())[0] == pd.Timestamp('00:00:00').time()
        and len(df) > unique_dates
    )
    if missing_time_info:
        import warnings
        warnings.warn(
            "检测到日期缺少时间分量，所有K线均落在午夜零点。"
            "对于日内K线（30分钟/60分钟），date应包含时间（如 '2026-06-15 10:00:00'）。"
            "请使用 issue_date + issue_time 拼接后传入，或使用 file_path 参数自动解析。"
            "当前已按每个交易日6.5小时窗口（09:00-15:30）自动均分时间。"
        )
        # 自动降级：在每个交易日内均匀分布时间（债券交易时段 09:00-15:30 = 6.5小时）
        for date_val in df['date'].dt.date.unique():
            mask = df['date'].dt.date == date_val
            idxs = df[mask].index
            count = len(idxs)
            if count > 1:
                for i, idx in enumerate(idxs):
                    offset_seconds = int(3600 * 9 + (i / (count - 1)) * 3600 * 6.5)
                    df.loc[idx, 'date'] = pd.Timestamp(date_val) + pd.Timedelta(seconds=offset_seconds)
        # 重新排序（因手动加了时间偏移）
        df = df.sort_values('date').reset_index(drop=True)

    # 将日期转换为 matplotlib 数值格式
    df['date_num'] = mdates.date2num(df['date'])

    # 是否有成交量数据
    has_volume_col = len(data) > 0 and 'volume' in data[0]

    # 确定子图数量（仅在有成交量数据时才创建副图）
    n_rows = 2 if (show_volume and has_volume_col) else 1
    height_ratios = [3, 1] if (show_volume and has_volume_col) else [1]

    fig, axes = plt.subplots(
        n_rows, 1,
        figsize=(14, 8),
        sharex=True,
        gridspec_kw={'height_ratios': height_ratios},
    )

    if n_rows == 1:
        ax_main = axes
        ax_volume = None
    else:
        ax_main = axes[0]
        ax_volume = axes[1]

    # ----- 主图：K线 -----
    _plot_candlestick(ax_main, df)

    # 均线
    if show_ma and len(df) >= 20:
        closes = df['close']
        ma_windows = [5, 10, 20]
        ma_colors = ['#FFB74D', '#4FC3F7', '#CE93D8']
        ma_labels = ['MA5', 'MA10', 'MA20']
        for w, color, label in zip(ma_windows, ma_colors, ma_labels):
            if len(df) >= w:
                ma_values = _calculate_ma(closes, w)
                ax_main.plot(df['date_num'], ma_values, color=color,
                             linewidth=1.2, label=label, alpha=0.85)
        ax_main.legend(loc='best', fontsize=10)

    ax_main.set_title(title, fontsize=14, fontweight='bold')
    ax_main.set_ylabel('收益率(%)' if is_yield else '价格', fontsize=11)
    ax_main.grid(True, alpha=0.3)
    ax_main.autoscale_view()

    # ----- 副图：成交量 -----
    if show_volume and 'volume' in df.columns:
        colors = []
        for _, row in df.iterrows():
            colors.append('#26a69a' if row['close'] >= row['open'] else '#ef5350')

        ax_volume.bar(df['date_num'], df['volume'], width=0.6,
                      color=colors, alpha=0.7, edgecolor='none')
        # 根据列名选择合适的 Y 轴标签
        if vol_col_name == 'trade_num':
            ax_volume.set_ylabel('成交笔数', fontsize=11)
        else:
            ax_volume.set_ylabel('成交量', fontsize=11)
        ax_volume.grid(True, alpha=0.3)

        # 格式化成交量（K/M/B）
        ax_volume.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, p: f'{x / 1e4:.0f}万' if x >= 1e4 else f'{x:.0f}')
        )

    # ----- X 轴日期格式化（根据数据频率自适应） -----
    if len(df) > 0:
        ax = ax_volume if ax_volume is not None else ax_main

        # 自动检测数据频率：计算相邻K线中间时间差（秒）
        time_diffs = df['date'].diff().dt.total_seconds().dropna()
        if len(time_diffs) > 0:
            median_seconds = time_diffs.median()
        else:
            median_seconds = 86400  # 默认日线

        # 判断是否为日内数据
        is_intraday = df['date'].dt.time.nunique() > 1

        if is_intraday:
            # === 日内数据（30分钟/60分钟等）：始终显示时间标签 ===
            total_hours = (df['date'].max() - df['date'].min()).total_seconds() / 3600

            # 根据频率和总跨度自动选择刻度间隔
            if median_seconds < 2700:
                # ≈30分钟频率（容差±15分钟）
                if total_hours <= 12:
                    interval = 2      # ≤半天：每2小时
                elif total_hours <= 48:
                    interval = 4      # ≤2天：每4小时
                else:
                    interval = 6      # >2天：每6小时
            elif median_seconds < 5400:
                # ≈60分钟频率
                if total_hours <= 48:
                    interval = 4      # ≤2天：每4小时
                else:
                    interval = 8      # >2天：每8小时
            else:
                # 其他日内频率
                if total_hours <= 12:
                    interval = 2
                elif total_hours <= 48:
                    interval = 6
                else:
                    interval = 12

            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d\n%H:%M'))
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=interval))
        else:
            # === 日线及以上周期 ===
            days_range = (df['date'].max() - df['date'].min()).days
            if days_range <= 10:
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
                ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
            elif days_range <= 60:
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
                ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
            else:
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
                ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))

        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right')

    plt.tight_layout()
    return fig


class ChartTool(BaseTool):
    """K线图绘制工具（供 LLM 调用）

    基于 matplotlib 绘制 K 线图（蜡烛图），支持成交量、均线叠加，
    用于在分析报告中生成可视化图表。
    """

    meta = ToolMeta(
        name="chart_tool",
        version="2.1.0",
        category="output",
        description="绘制 K 线图（蜡烛图）和金融图表。"
                    "支持日 K、30分钟K、60分钟K等各频率K线图，可叠加成交量柱状图和 MA5/MA10/MA20 均线。"
                    "推荐优先使用 file_path 参数传入数据文件路径，工具会自动识别列名并正确解析日期时间。",
        author="core",
    )

    def __init__(self):
        super().__init__()

    @property
    def parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="data",
                description=(
                    "K 线数据，字典列表格式。"
                    "每个字典必须包含：date（日期字符串）、"
                    "open（开盘价）、high（最高价）、low（最低价）、close（收盘价）。"
                    "可选字段：volume（成交量）。"
                    "⚠️ 对于30分钟/60分钟等日内K线，date必须包含时间，如 '2026-06-15 10:00:00'"
                    "（从数据的 issue_date 和 issue_time 字段拼接而成），"
                    "否则同一天的K线会全部重叠在午夜零点。"
                    "日度K线用纯日期格式即可，如 '2026-06-15'。"
                    "示例：[{'date': '2026-06-15 10:00:00', 'open': 2.218, 'high': 2.221, "
                    "'low': 2.217, 'close': 2.22, 'volume': 163}]"
                    "与 file_path 二选一使用，推荐用 file_path 以避免日期时间解析错误。"
                ),
                type="object",
                required=False,
            ),
            ToolParameter(
                name="file_path",
                description=(
                    "CSV 数据文件路径（必须位于 Database/raw 下）。"
                    "文件需包含开盘价、最高价、最低价、收盘价和日期列。"
                    "支持列名自动识别：close/open/high/low 或 close_yield/open_yield/high_yield/low_yield 格式。"
                    "日期列支持：issue_date（毫秒时间戳）、datetime、date 等列名。"
                    "与 data 参数二选一使用，推荐大数据量时使用。"
                ),
                type="string",
                required=False,
            ),
            ToolParameter(
                name="title",
                description="图表标题，例如 '230023.IB 日K线图'",
                type="string",
                required=False,
            ),
            ToolParameter(
                name="save_path",
                description=(
                    "图表保存路径（可选，必须位于 temporal_data 下）。"
                    "如果提供目录路径，自动生成文件名；如果提供完整路径，直接使用。"
                    "默认保存到 temporal_data/plots/kline_{时间戳}.png"
                ),
                type="string",
                required=False,
            ),
            ToolParameter(
                name="show_ma",
                description="是否显示均线（MA5、MA10、MA20），默认显示",
                type="boolean",
                required=False,
            ),
            ToolParameter(
                name="show_volume",
                description="是否显示成交量柱状图，默认显示",
                type="boolean",
                required=False,
            ),
        ]

    def execute(self, **kwargs) -> ToolResult:
        """执行 K 线图绘制

        Args:
            data: K 线数据列表（可选，与 file_path 二选一）
            file_path: CSV 文件路径（可选，与 data 二选一）
            title: 图表标题
            save_path: 保存路径
            show_ma: 是否显示均线
            show_volume: 是否显示成交量

        Returns:
            ToolResult: 包含图表文件路径等信息的执行结果
        """
        data = kwargs.get("data")
        file_path = kwargs.get("file_path")
        title = kwargs.get("title") or "K线图"
        save_path = kwargs.get("save_path")
        show_ma = kwargs.get("show_ma", True)
        show_volume = kwargs.get("show_volume", True)

        if file_path:
            from bond_quant_agent.core.path_guard import resolve_read_path
            try:
                file_path = str(resolve_read_path(file_path))
            except Exception as e:
                return ToolResult(success=False, message="", error=f"读取路径不允许：{e}")

        if save_path:
            from bond_quant_agent.core.path_guard import resolve_write_path
            try:
                save_path = str(resolve_write_path(save_path))
            except Exception as e:
                return ToolResult(success=False, message="", error=f"保存路径不允许：{e}")

        # 从 file_path 加载
        if file_path:
            try:
                df = pd.read_csv(file_path, encoding='utf-8-sig')
            except Exception:
                try:
                    df = pd.read_csv(file_path, encoding='utf-8')
                except Exception as e:
                    return ToolResult(success=False, message="", error=f"读取 CSV 失败：{str(e)}")

            # 列名映射：每个 OHLC 目标只取一个源列（优先级: yield > 标准名 > net_price）
            col_map = {}
            ohlc_targets = {
                'close': ['close_yield', 'close', 'close_net_price'],
                'open': ['open_yield', 'open', 'open_net_price'],
                'high': ['high_yield', 'high', 'high_net_price'],
                'low': ['low_yield', 'low', 'low_net_price'],
            }
            for target, candidates in ohlc_targets.items():
                for candidate in candidates:
                    if candidate in df.columns:
                        col_map[candidate] = target
                        break
            if 'close' not in col_map.values():
                return ToolResult(success=False, message="", error=f"CSV 中未找到收盘价列（close_yield/close_net_price/close），现有列：{list(df.columns)}")

            df_k = df.rename(columns=col_map)

            # 解析日期（注意：部分数据同时包含 issue_date 和 date 列，
            # 其中 date 列可能偏移一天，因此 issue_date 优先级高于 date）
            date_col = None
            for col in ['datetime', 'issue_datetime', 'issue_date', 'date']:
                if col in df_k.columns:
                    date_col = col
                    break

            if date_col is None:
                return ToolResult(success=False, message="", error=f"CSV 中未找到日期列，现有列：{list(df.columns)}")

            # 转换日期
            if df_k[date_col].dtype in ('int64', 'float64'):
                # 毫秒时间戳
                df_k['date'] = pd.to_datetime(df_k[date_col], unit='ms')
            else:
                df_k['date'] = pd.to_datetime(df_k[date_col])

            # 检测 data_cleaner 的日期损坏（毫秒时间戳被当纳秒处理 → 1970年）
            if date_col == 'issue_date' and df_k['date'].dt.year.min() < 2000:
                # 恢复：损坏后日期的时间部分编码了原始 ms 值 ÷ 1e9
                epoch = pd.Timestamp('1970-01-01')
                total_seconds = (df_k['date'] - epoch).dt.total_seconds()
                original_ms = (total_seconds * 1e9).astype('int64')
                df_k['date'] = pd.to_datetime(original_ms, unit='ms')

            # 统一去除时区信息（避免后续 strftime 产生偏移）
            if hasattr(df_k['date'].dtype, 'tz') and df_k['date'].dtype.tz is not None:
                df_k['date'] = df_k['date'].dt.tz_localize(None)

            # 如果有 time 列，拼接日期+时间（跳过 NaN 行）
            for tcol in ['issue_time', 'time']:
                if tcol in df_k.columns:
                    mask = df_k[tcol].notna()
                    # 构建 datetime 字符串，避免直接赋值导致的 dtype 兼容性问题
                    datetime_str = df_k['date'].dt.strftime('%Y-%m-%d ')
                    datetime_str = datetime_str.astype(str) + df_k[tcol].astype(str)
                    parsed = pd.to_datetime(datetime_str[mask])
                    if hasattr(parsed.dtype, 'tz') and parsed.dtype.tz is not None:
                        parsed = parsed.dt.tz_localize(None)
                    df_k.loc[mask, 'date'] = parsed.values

            # 检测是否使用收益率列（用于 Y 轴标签）
            is_yield_data = any('_yield' in src_col for src_col in col_map.keys())

            # 检测成交量列名（用于副图 Y 轴标签）
            vol_col_name = None
            for vcol in ['volume', 'vol', 'turnover_volume', 'trade_num']:
                if vcol in df_k.columns:
                    vol_col_name = vcol
                    break

            # 构建 olhc + volume 数据
            result_data = []
            for _, row in df_k.iterrows():
                entry = {
                    'date': row['date'].strftime('%Y-%m-%d %H:%M:%S'),
                    'open': float(row['open']),
                    'high': float(row['high']),
                    'low': float(row['low']),
                    'close': float(row['close']),
                }
                if vol_col_name:
                    entry['volume'] = float(row[vol_col_name])
                result_data.append(entry)

            data = result_data

        # 参数验证（现有逻辑）
        if not data:
            return ToolResult(
                success=False,
                message="",
                error="data 参数不能为空，请提供 K 线数据",
            )

        if not isinstance(data, list):
            return ToolResult(
                success=False,
                message="",
                error="data 参数必须是字典列表格式",
            )

        if len(data) == 0:
            return ToolResult(
                success=False,
                message="",
                error="data 参数不能为空列表，请提供至少一条 K 线数据",
            )

        try:
            # 绘制图表
            fig = _draw_kline_chart(
                data=data,
                title=title,
                show_ma=show_ma,
                show_volume=show_volume,
                is_yield=is_yield_data if file_path else False,
                vol_col_name=vol_col_name if file_path else None,
            )

            # 确定保存路径
            if save_path:
                output_path = Path(save_path)
                # 如果是目录，自动生成文件名
                if output_path.suffix == '':
                    output_path.mkdir(parents=True, exist_ok=True)
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    output_path = output_path / f'kline_{timestamp}.png'
            else:
                # 默认保存到 temporal_data/plots/（global_config.RESULTS_PLOTS_DIR，config.py 定义）
                default_dir = global_config.RESULTS_PLOTS_DIR
                default_dir.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                output_path = default_dir / f'kline_{timestamp}.png'

            # 确保父目录存在
            output_path.parent.mkdir(parents=True, exist_ok=True)
            abs_path = str(output_path.resolve())

            # 保存图表
            fig.savefig(abs_path, dpi=200, bbox_inches='tight', facecolor='white')
            plt.close(fig)

            # 获取文件大小
            file_size_kb = round(output_path.stat().st_size / 1024, 2)

            return ToolResult(
                success=True,
                message=f"K 线图已生成并保存",
                data={
                    "file_path": abs_path,
                    "file_size_kb": file_size_kb,
                    "title": title,
                    "data_points": len(data),
                    "show_ma": show_ma,
                    "show_volume": show_volume,
                },
            )

        except Exception as e:
            return ToolResult(
                success=False,
                message="",
                error=f"绘制 K 线图失败：{str(e)}",
            )


if __name__ == "__main__":
    # 测试代码
    tool = ChartTool()

    # 生成模拟 K 线数据
    import random
    random.seed(42)
    base_price = 100.0
    test_data = []
    date = pd.date_range(start='2026-01-01', periods=30, freq='D')
    for i, d in enumerate(date):
        o = base_price + random.uniform(-2, 2)
        h = o + random.uniform(0, 1.5)
        l = o - random.uniform(0, 1.5)
        c = random.uniform(l, h)
        v = random.randint(5000, 50000)
        test_data.append({
            'date': d.strftime('%Y-%m-%d'),
            'open': round(o, 2),
            'high': round(h, 2),
            'low': round(l, 2),
            'close': round(c, 2),
            'volume': v,
        })
        base_price = c  # 下一根的开盘参考上一根收盘

    result = tool.execute(
        data=test_data,
        title="模拟K线图测试",
    )
    print(result.to_llm_text())
