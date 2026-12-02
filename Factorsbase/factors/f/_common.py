# -*- coding: utf-8 -*-
"""F 层公共数学工具（仅工具函数，不注册因子）。"""

import numpy as np


def regress_stat(window: np.ndarray, w: int, stat: str) -> float:
    """单窗口线性回归统计：时间(0..w-1) 对 close 的 OLS。

    Args:
        window: 长度 w 的 close 切片（raw，含可能 NaN）
        w: 窗口长度
        stat: 'slope' / 'rsqr' / 'resi'
    """
    if np.isnan(window).any():
        return np.nan
    x = np.arange(w, dtype=float)
    coeffs = np.polyfit(x, window, 1)
    slope, intercept = coeffs[0], coeffs[1]
    if stat == 'slope':
        return float(slope)
    fitted = slope * x + intercept
    if stat == 'rsqr':
        ss_res = float(np.sum((window - fitted) ** 2))
        ss_tot = float(np.sum((window - window.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot != 0 else np.nan
    return float(window[-1] - fitted[-1])
