# -*- coding: utf-8 -*-
"""
Qlib Alpha158 算子函数库
======================

将 Qlib 表达式算子实现为纯 Python 函数（接收 pandas Series，返回 Series），
注入 ``make_expr_factor`` 的 eval 命名空间，使 Excel 中的 Qlib DSL 公式
（如 ``Mean(close, 5) / close``）可直接求值，无需字符串翻译。

算子命名遵循 Qlib 惯例（首字母大写），与小写 Python 内建（max/min/sum）不冲突。
小写 ``log`` / ``abs`` 按公式原文保留，但实现为支持 Series 的 numpy 版本。

注意
----
- 本文件是**纯函数库**，不承载任何行为（注册/编排/评估），符合"纯库 vs 行为层"二分契约。
- 复杂多步算子（滚动线性回归 Slope/RSQR/RESI、滚动极值位置 IMAX/IMIN）无法用单行
  表达式描述，不在本库实现，改走类封装轨道（见 ``factors/alpha158/regression.py``、
  ``extreme_time.py``）。
- 滚动窗口默认 min_periods=window（窗口不满返回 NaN），与 Qlib 行为一致。
"""

import numpy as np
import pandas as pd


def Ref(x: pd.Series, n: int) -> pd.Series:
    """Qlib ``Ref(X, d)``：取 d 期前的值（``X.shift(d)``）。"""
    return x.shift(n)


def Mean(x, n=None):
    """Qlib ``Mean(X, d)``：滚动均值；布尔输入自动转 float（用于上涨/下跌占比类因子）。"""
    if pd.api.types.is_bool_dtype(x):
        x = x.astype(float)
    if n is None:
        return x.mean()
    return x.rolling(n).mean()


def Std(x: pd.Series, n: int) -> pd.Series:
    """Qlib ``Std(X, d)``：滚动标准差（ddof=1，样本标准差）。"""
    return x.rolling(n).std()


def Sum(x, n=None):
    """Qlib ``Sum(X, d)``：滚动求和；布尔输入自动转 float。"""
    if pd.api.types.is_bool_dtype(x):
        x = x.astype(float)
    if n is None:
        return x.sum()
    return x.rolling(n).sum()


def Max(x: pd.Series, n: int) -> pd.Series:
    """Qlib ``Max(X, d)``：滚动最大值（注意首字母大写，与小写内建 max 区分）。"""
    return x.rolling(n).max()


def Min(x: pd.Series, n: int) -> pd.Series:
    """Qlib ``Min(X, d)``：滚动最小值。"""
    return x.rolling(n).min()


def Corr(x: pd.Series, y: pd.Series, n: int) -> pd.Series:
    """Qlib ``Corr(X, Y, d)``：滚动 Pearson 相关系数。"""
    return x.rolling(n).corr(y)


def Quantile(x: pd.Series, q: float, n: int) -> pd.Series:
    """Qlib ``Quantile(X, q, d)``：滚动分位数（q∈[0,1]）。"""
    return x.rolling(n).quantile(q)


def Rank(x: pd.Series, n: int) -> pd.Series:
    """Qlib ``Rank(X, d)``：当前值在过去 d 期窗口中的百分位排名（pct=True）。"""
    return x.rolling(n).rank(pct=True)


# 小写函数（公式原文使用），实现为支持 Series 的 numpy 版本
log = np.log      # log(1 + volume)
abs = np.abs      # abs(close.diff())

# 逐元素最值（用于 max(open, close) 类两 Series 运算；内建 max 对两 Series 是整体比较，非逐元素）
maximum = np.maximum
minimum = np.minimum
