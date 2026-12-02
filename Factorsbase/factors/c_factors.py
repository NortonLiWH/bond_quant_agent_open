# -*- coding: utf-8 -*-
"""
C 层（算子层）单文件字典
========================

本文件是 O/C/F 三层升级后的 C 层唯一声明入口：
- 所有 C 因子（简单、确定性、无拟合）集中在此声明并注册，不再分散到多个脚本；
- 同族因子（MA/EMA/ROC/STD/MAX/...）用窗口参数循环展开，规则一处、期限一组；
- 表达式优先；RSI、极值位置、Gvn/Tkn 比值等少量多步逻辑以同文件小函数实现；
- 因子 ID、公式、窗口、library 与升级前完全一致（数值等价由回归测试保证）。

C 层输入只读 O 层字段；表达式沿用 close/open/high/low/volume 价格别名，
由 O 适配层从 o_close/o_open/... 统一映射，兼容历史调用方。
"""

import numpy as np
import pandas as pd

from Factorsbase.factors.base import FactorBase, FactorMeta
from Factorsbase.factors.expr_factory import make_expr_factor
from Factorsbase.factors.registry import register_factor

_WINDOWS = [5, 10, 20, 30, 60]
_OHLC = ('open', 'high', 'low', 'close')

_O_MAP = {
    'close': 'o_close', 'open': 'o_open', 'high': 'o_high', 'low': 'o_low',
    'volume': 'o_volume', 'trade_num': 'o_trade_num',
    'gvn_trade_num': 'o_gvn_trade_num', 'tkn_trade_num': 'o_tkn_trade_num',
}


def _inputs(cols):
    """价格别名 → O 键；依赖因子名原样保留。"""
    return [_O_MAP.get(c, c) for c in cols]


def _reg(name, category, expr, description='', required_columns=('close',),
         dependencies=None, library='native', lookback=None, family='', window=None):
    """注册一个 C 层表达式因子。"""
    cols = tuple(required_columns)
    lookback = lookback if lookback is not None else (window + 1 if window else 1)
    make_expr_factor(
        name, category, expr=expr, description=description,
        required_columns=cols, dependencies=dependencies,
        library=library, tier='C', inputs=_inputs(cols),
        lookback=lookback, family=family, window=window,
        primary_output=name,
    )


def _reg_func(name, category, func, description='', required_columns=('close',),
              library='native', lookback=1, family='', window=None):
    """注册一个 C 层函数因子（少量多步逻辑，函数与声明同文件）。"""
    cols = tuple(required_columns)
    meta = FactorMeta(
        name=name, category=category, description=description,
        library=library, required_columns=list(cols), output_columns=[name],
        dependencies=[], tier='C', inputs=_inputs(cols),
        lookback=lookback, family=family, window=window, primary_output=name,
    )

    def _calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        if not self.validate_input(data):
            return pd.DataFrame(index=data.index)
        result = func(data)
        if isinstance(result, pd.Series):
            return pd.DataFrame({name: result}, index=data.index)
        return result

    cls = type(f'C_{name}', (FactorBase,), {'META': meta, 'calculate': _calculate})
    register_factor(cls)
    return cls


# =============================================================================
# native 库：12 个声明式因子
# =============================================================================
_reg('sma_20', 'trend', 'close.rolling(20).mean()', '20周期简单移动平均', lookback=20, family='SMA', window=20)
_reg('sma_60', 'trend', 'close.rolling(60).mean()', '60周期简单移动平均', lookback=60, family='SMA', window=60)
_reg('ema_12', 'trend', 'close.ewm(span=12, adjust=False).mean()', '12周期指数移动平均', lookback=36, family='EMA', window=12)
_reg('ema_26', 'trend', 'close.ewm(span=26, adjust=False).mean()', '26周期指数移动平均', lookback=78, family='EMA', window=26)
_reg('bb_middle', 'trend', 'close.rolling(20).mean()', '布林带中轨（20周期简单移动平均）', lookback=20, family='BB', window=20)
_reg('bb_lower', 'trend', 'close.rolling(20).mean() - 2 * close.rolling(20).std()', '布林带下轨', lookback=20, family='BB', window=20)
_reg('bb_upper', 'trend', 'close.rolling(20).mean() + 2 * close.rolling(20).std()', '布林带上轨', lookback=20, family='BB', window=20)
_reg('momentum_20', 'momentum', 'close.pct_change(20)', '20周期动量', lookback=21, family='MOM', window=20)
_reg('momentum_60', 'momentum', 'close.pct_change(60)', '60周期动量', lookback=61, family='MOM', window=60)
_reg('volatility_20', 'volatility', 'close.pct_change().rolling(20).std()', '20周期波动率', lookback=21, family='VOL', window=20)
_reg('volatility_60', 'volatility', 'close.pct_change().rolling(60).std()', '60周期波动率', lookback=61, family='VOL', window=60)

# MACD 族（同族链式）
_reg('macd', 'oscillator',
     '100 * (close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean())',
     'MACD 原始值（快线-慢线）', lookback=35, family='MACD')
_reg('macd_signal', 'oscillator', 'macd.ewm(span=9, adjust=False).mean()',
     'MACD 信号线（MACD 线的 9 周期 EMA）', required_columns=('macd',),
     dependencies=['macd'], lookback=44, family='MACD')
_reg('macd_hist', 'oscillator', '(macd - macd_signal) / 3',
     'MACD 柱（MACD 与信号线差值/3）', required_columns=('macd', 'macd_signal'),
     dependencies=['macd', 'macd_signal'], lookback=44, family='MACD')

# 布林带位置（同族链式）
_reg('bb_position', 'trend', '(close - bb_lower) / (bb_upper - bb_lower) - 0.5',
     '布林带位置（>0 上带、<0 下带）', required_columns=('close', 'bb_upper', 'bb_lower'),
     dependencies=['bb_upper', 'bb_lower'], lookback=20, family='BB')

# 价格与均线比率（同族链式）
_reg('price_sma_ratio', 'trend', 'close / sma_20 - 1',
     '价格与20周期均线比率（close/SMA20 - 1）', required_columns=('close', 'sma_20'),
     dependencies=['sma_20'], lookback=20, family='SMA', window=20)


# =============================================================================
# native 库：多步逻辑（同文件小函数）
# =============================================================================
def _rsi_14(data: pd.DataFrame) -> pd.Series:
    delta = data['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rsi = gain / loss - 1
    rsi = rsi.mask((gain == 0) & (loss == 0), 0.0)
    rsi = rsi.mask((gain > 0) & (loss == 0), 1.0)
    return rsi


_reg_func('rsi_14', 'oscillator', _rsi_14,
          '14周期相对强弱指标（RSI）', lookback=15, family='RSI')


def _gvn_tkn_ratio(data: pd.DataFrame) -> pd.Series:
    gvn = data['gvn_trade_num']
    tkn = data['tkn_trade_num']
    return tkn.div(gvn.replace(0, np.nan))


_reg_func('gvn_tkn_ratio', 'orderflow', _gvn_tkn_ratio,
          'Gvn/Tkn 报价方向成交笔数比（>1 买方占优，<1 卖方占优；Gvn=0 时 NaN）',
          required_columns=('gvn_trade_num', 'tkn_trade_num'), lookback=1, family='GVN')


# =============================================================================
# alpha158 库：无窗口因子（kbar 9 + price_position 3）
# =============================================================================
for _name, _expr in [
    ('alpha158_KMID', '(close - open) / open'),
    ('alpha158_KLEN', '(high - low) / open'),
    ('alpha158_KMID2', '(close - open) / (high - low)'),
    ('alpha158_KUP', '(high - maximum(open, close)) / open'),
    ('alpha158_KUP2', '(high - maximum(open, close)) / (high - low)'),
    ('alpha158_KLOW', '(minimum(open, close) - low) / open'),
    ('alpha158_KLOW2', '(minimum(open, close) - low) / (high - low)'),
    ('alpha158_KSFT', '(2 * close - high - low) / open'),
    ('alpha158_KSFT2', '(2 * close - high - low) / (high - low)'),
]:
    _reg(_name, 'kbar', _expr, f'Alpha158 {_name}', required_columns=_OHLC, library='alpha158', lookback=1)

for _name, _expr in [
    ('alpha158_OPEN0', 'open / close'),
    ('alpha158_HIGH0', 'high / close'),
    ('alpha158_LOW0', 'low / close'),
]:
    _reg(_name, 'price_position', _expr, f'Alpha158 {_name}', required_columns=_OHLC, library='alpha158', lookback=1)


# =============================================================================
# alpha158 库：窗口族（24 族 × 5 窗口 = 120 个声明式因子）
# =============================================================================
for _w in _WINDOWS:
    # rolling_trend: ROC / MA
    _reg(f'alpha158_ROC{_w}', 'rolling_trend', f'Ref(close, {_w}) / close',
         f'Alpha158 alpha158_ROC{_w}', library='alpha158', lookback=_w + 1, family='ROC', window=_w)
    _reg(f'alpha158_MA{_w}', 'rolling_trend', f'Mean(close, {_w}) / close',
         f'Alpha158 alpha158_MA{_w}', library='alpha158', lookback=_w, family='MA', window=_w)

    # rolling_volatility: STD
    _reg(f'alpha158_STD{_w}', 'rolling_volatility', f'Std(close, {_w}) / close',
         f'Alpha158 alpha158_STD{_w}', library='alpha158', lookback=_w, family='STD', window=_w)

    # rolling_range: MAX / MIN / RSV
    _reg(f'alpha158_MAX{_w}', 'rolling_range', f'Max(high, {_w}) / close',
         f'Alpha158 alpha158_MAX{_w}', required_columns=('high', 'low', 'close'),
         library='alpha158', lookback=_w, family='MAX', window=_w)
    _reg(f'alpha158_MIN{_w}', 'rolling_range', f'Min(low, {_w}) / close',
         f'Alpha158 alpha158_MIN{_w}', required_columns=('high', 'low', 'close'),
         library='alpha158', lookback=_w, family='MIN', window=_w)
    _reg(f'alpha158_RSV{_w}', 'rolling_range',
         f'(close - Min(low, {_w})) / (Max(high, {_w}) - Min(low, {_w}))',
         f'Alpha158 alpha158_RSV{_w}', required_columns=('high', 'low', 'close'),
         library='alpha158', lookback=_w, family='RSV', window=_w)

    # rolling_quantile: QTLU / QTLD
    _reg(f'alpha158_QTLU{_w}', 'rolling_quantile', f'Quantile(close, 0.8, {_w}) / close',
         f'Alpha158 alpha158_QTLU{_w}', library='alpha158', lookback=_w, family='QTLU', window=_w)
    _reg(f'alpha158_QTLD{_w}', 'rolling_quantile', f'Quantile(close, 0.2, {_w}) / close',
         f'Alpha158 alpha158_QTLD{_w}', library='alpha158', lookback=_w, family='QTLD', window=_w)

    # rolling_rank: RANK
    _reg(f'alpha158_RANK{_w}', 'rolling_rank', f'Rank(close, {_w})',
         f'Alpha158 alpha158_RANK{_w}', library='alpha158', lookback=_w, family='RANK', window=_w)

    # rolling_extreme_time: IMXD（依赖 IMAX/IMIN）
    _reg(f'alpha158_IMXD{_w}', 'rolling_extreme_time',
         f'alpha158_IMAX{_w} - alpha158_IMIN{_w}',
         f'Alpha158 alpha158_IMXD{_w}',
         required_columns=(f'alpha158_IMAX{_w}', f'alpha158_IMIN{_w}'),
         dependencies=[f'alpha158_IMAX{_w}', f'alpha158_IMIN{_w}'],
         library='alpha158', lookback=_w, family='IMXD', window=_w)

    # price_volume: CORR / CORD / WVMA
    _reg(f'alpha158_CORR{_w}', 'price_volume', f'Corr(close, log(1 + volume), {_w})',
         f'Alpha158 alpha158_CORR{_w}', required_columns=('close', 'volume'),
         library='alpha158', lookback=_w, family='CORR', window=_w)
    _reg(f'alpha158_CORD{_w}', 'price_volume',
         f'Corr(close / Ref(close, 1), log(1 + volume / Ref(volume, 1)), {_w})',
         f'Alpha158 alpha158_CORD{_w}', required_columns=('close', 'volume'),
         library='alpha158', lookback=_w + 1, family='CORD', window=_w)
    _reg(f'alpha158_WVMA{_w}', 'price_volume',
         f'Std(abs(close.pct_change()) * volume, {_w}) / Mean(abs(close.pct_change()) * volume, {_w})',
         f'Alpha158 alpha158_WVMA{_w}', required_columns=('close', 'volume'),
         library='alpha158', lookback=_w + 1, family='WVMA', window=_w)

    # up_down_count: CNTP / CNTN / CNTD
    _reg(f'alpha158_CNTP{_w}', 'up_down_count', f'Mean(close.diff() > 0, {_w})',
         f'Alpha158 alpha158_CNTP{_w}', library='alpha158', lookback=_w + 1, family='CNTP', window=_w)
    _reg(f'alpha158_CNTN{_w}', 'up_down_count', f'Mean(close.diff() < 0, {_w})',
         f'Alpha158 alpha158_CNTN{_w}', library='alpha158', lookback=_w + 1, family='CNTN', window=_w)
    _reg(f'alpha158_CNTD{_w}', 'up_down_count', f'alpha158_CNTP{_w} - alpha158_CNTN{_w}',
         f'Alpha158 alpha158_CNTD{_w}',
         required_columns=(f'alpha158_CNTP{_w}', f'alpha158_CNTN{_w}'),
         dependencies=[f'alpha158_CNTP{_w}', f'alpha158_CNTN{_w}'],
         library='alpha158', lookback=_w + 1, family='CNTD', window=_w)

    # return_pressure: SUMP / SUMN / SUMD
    _reg(f'alpha158_SUMP{_w}', 'return_pressure',
         f'Sum((close.diff() > 0) * close.diff(), {_w}) / Sum(abs(close.diff()), {_w})',
         f'Alpha158 alpha158_SUMP{_w}', library='alpha158', lookback=_w + 1, family='SUMP', window=_w)
    _reg(f'alpha158_SUMN{_w}', 'return_pressure',
         f'Sum((close.diff() < 0) * abs(close.diff()), {_w}) / Sum(abs(close.diff()), {_w})',
         f'Alpha158 alpha158_SUMN{_w}', library='alpha158', lookback=_w + 1, family='SUMN', window=_w)
    _reg(f'alpha158_SUMD{_w}', 'return_pressure', f'alpha158_SUMP{_w} - alpha158_SUMN{_w}',
         f'Alpha158 alpha158_SUMD{_w}',
         required_columns=(f'alpha158_SUMP{_w}', f'alpha158_SUMN{_w}'),
         dependencies=[f'alpha158_SUMP{_w}', f'alpha158_SUMN{_w}'],
         library='alpha158', lookback=_w + 1, family='SUMD', window=_w)

    # volume_state: VMA / VSTD
    _reg(f'alpha158_VMA{_w}', 'volume_state', f'Mean(volume, {_w}) / volume',
         f'Alpha158 alpha158_VMA{_w}', required_columns=('volume',),
         library='alpha158', lookback=_w, family='VMA', window=_w)
    _reg(f'alpha158_VSTD{_w}', 'volume_state', f'Std(volume, {_w}) / volume',
         f'Alpha158 alpha158_VSTD{_w}', required_columns=('volume',),
         library='alpha158', lookback=_w, family='VSTD', window=_w)

    # volume_pressure: VSUMP / VSUMN / VSUMD
    _reg(f'alpha158_VSUMP{_w}', 'volume_pressure',
         f'Sum((volume.diff() > 0) * volume.diff(), {_w}) / Sum(abs(volume.diff()), {_w})',
         f'Alpha158 alpha158_VSUMP{_w}', required_columns=('volume',),
         library='alpha158', lookback=_w + 1, family='VSUMP', window=_w)
    _reg(f'alpha158_VSUMN{_w}', 'volume_pressure',
         f'Sum((volume.diff() < 0) * abs(volume.diff()), {_w}) / Sum(abs(volume.diff()), {_w})',
         f'Alpha158 alpha158_VSUMN{_w}', required_columns=('volume',),
         library='alpha158', lookback=_w + 1, family='VSUMN', window=_w)
    _reg(f'alpha158_VSUMD{_w}', 'volume_pressure', f'alpha158_VSUMP{_w} - alpha158_VSUMN{_w}',
         f'Alpha158 alpha158_VSUMD{_w}',
         required_columns=(f'alpha158_VSUMP{_w}', f'alpha158_VSUMN{_w}'),
         dependencies=[f'alpha158_VSUMP{_w}', f'alpha158_VSUMN{_w}'],
         library='alpha158', lookback=_w + 1, family='VSUMD', window=_w)


# =============================================================================
# alpha158 库：极值位置（IMAX/IMIN，2 族 × 5 窗口 = 10 个）
# =============================================================================
def _extreme_pos(window: np.ndarray, w: int, kind: str) -> float:
    if np.isnan(window).any():
        return np.nan
    pos = int(np.argmax(window) if kind == 'max' else np.argmin(window))
    return (w - 1 - pos) / w


def _make_extreme(name, w, col, kind):
    def _calc(data: pd.DataFrame) -> pd.Series:
        return data[col].rolling(w).apply(_extreme_pos, raw=True, args=(w, kind))
    _reg_func(name, 'rolling_extreme_time', _calc,
              f'Alpha158 {name}：过去 {w} 期' + ('最高' if kind == 'max' else '最低')
              + f'价距今 bar 数 / {w}（越小表示极值越近）',
              required_columns=(col,), library='alpha158', lookback=w, family='IMAX' if kind == 'max' else 'IMIN', window=w)


for _w in _WINDOWS:
    _make_extreme(f'alpha158_IMAX{_w}', _w, 'high', 'max')
    _make_extreme(f'alpha158_IMIN{_w}', _w, 'low', 'min')
