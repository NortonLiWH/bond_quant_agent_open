"""
核心工具模块
============
提供通用的工具函数和辅助类
"""

import numpy as np
import pandas as pd
from datetime import datetime
from typing import Union, List, Optional, Dict, Any
import os
from pathlib import Path


def ensure_directory(path: str) -> str:
    """确保目录存在，如果不存在则创建"""
    os.makedirs(path, exist_ok=True)
    return path


def get_timestamp() -> str:
    """获取时间戳字符串"""
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def add_timestamp_to_path(file_path: Union[str, Path]) -> Path:
    """在文件路径的扩展名前插入时间戳，避免同名文件覆盖

    例如:
        'temporal_data/raw/2600002_30min_factors_full.csv'
        → 'temporal_data/raw/2600002_30min_factors_full_20260615_142112.csv'
    """
    file_path = Path(file_path)
    timestamp = get_timestamp()
    # 在 stem 后、suffix 前插入时间戳
    new_stem = f"{file_path.stem}_{timestamp}"
    return file_path.with_stem(new_stem)


def calculate_returns(prices: Union[pd.Series, np.ndarray], method: str = 'simple') -> Union[pd.Series, np.ndarray]:
    """
    计算收益率
    
    Args:
        prices: 价格序列
        method: 计算方法 ('simple' 或 'log')
    
    Returns:
        收益率序列
    """
    if method == 'simple':
        returns = (prices - prices.shift(1)) / prices.shift(1)
    elif method == 'log':
        returns = np.log(prices / prices.shift(1))
    else:
        raise ValueError(f"不支持的收益率计算方法：{method}")
    
    return returns


def calculate_volatility(returns: Union[pd.Series, np.ndarray], window: int = 20) -> Union[pd.Series, np.ndarray]:
    """
    计算波动率（滚动标准差）
    
    Args:
        returns: 收益率序列
        window: 滚动窗口大小
    
    Returns:
        波动率序列
    """
    return returns.rolling(window=window).std()


def calculate_sharpe_ratio(returns: Union[pd.Series, np.ndarray], risk_free_rate: float = 0.02) -> float:
    """
    计算夏普比率
    
    Args:
        returns: 收益率序列
        risk_free_rate: 无风险利率
    
    Returns:
        夏普比率
    """
    excess_returns = returns - risk_free_rate / 252  # 日化无风险利率
    
    if excess_returns.std() == 0:
        return 0.0
    
    sharpe = excess_returns.mean() / excess_returns.std() * np.sqrt(252)  # 年化
    return sharpe


def calculate_max_drawdown(prices: Union[pd.Series, np.ndarray]) -> float:
    """
    计算最大回撤
    
    Args:
        prices: 价格序列
    
    Returns:
        最大回撤
    """
    if isinstance(prices, pd.Series):
        prices = prices.values
    
    peak = prices[0]
    max_dd = 0.0
    
    for price in prices:
        if price > peak:
            peak = price
        drawdown = (peak - price) / peak
        if drawdown > max_dd:
            max_dd = drawdown
    
    return max_dd


def detect_outliers(data: Union[pd.Series, np.ndarray], method: str = 'zscore', threshold: float = 3.0) -> np.ndarray:
    """
    检测异常值
    
    Args:
        data: 数据序列
        method: 检测方法 ('zscore' 或 'iqr')
        threshold: 阈值
    
    Returns:
        异常值索引
    """
    if method == 'zscore':
        z_scores = np.abs((data - np.mean(data)) / np.std(data))
        return np.where(z_scores > threshold)[0]
    
    elif method == 'iqr':
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        return np.where((data < lower_bound) | (data > upper_bound))[0]
    
    else:
        raise ValueError(f"不支持的异常值检测方法：{method}")


def handle_missing_values(data: pd.DataFrame, method: str = 'ffill', **kwargs) -> pd.DataFrame:
    """
    处理缺失值
    
    Args:
        data: 数据 DataFrame
        method: 处理方法 ('ffill', 'bfill', 'interpolate', 'drop', 'fill')
        **kwargs: 其他参数
    
    Returns:
        处理后的 DataFrame
    """
    if method == 'ffill':
        return data.ffill()
    elif method == 'bfill':
        return data.bfill()
    elif method == 'interpolate':
        return data.interpolate(method=kwargs.get('method', 'linear'))
    elif method == 'drop':
        return data.dropna(axis=kwargs.get('axis', 0), how=kwargs.get('how', 'any'))
    elif method == 'fill':
        return data.fillna(kwargs.get('value', 0))
    else:
        raise ValueError(f"不支持的缺失值处理方法：{method}")


def format_number(num: float, decimals: int = 4) -> str:
    """格式化数字输出"""
    return f"{num:.{decimals}f}"


def print_dict(d: Dict[str, Any], indent: int = 0) -> None:
    """美观地打印字典"""
    for key, value in d.items():
        if isinstance(value, dict):
            print("  " * indent + f"{key}:")
            print_dict(value, indent + 1)
        else:
            print("  " * indent + f"{key}: {value}")


class DataValidator:
    """数据验证器"""
    
    @staticmethod
    def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> bool:
        """验证 DataFrame 是否包含必需的列"""
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            print(f"[ERROR] 缺少必需的列：{missing_cols}")
            return False
        return True
    
    @staticmethod
    def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
        """检查数据质量"""
        report = {
            'shape': df.shape,
            'missing_values': df.isnull().sum().to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'dtypes': df.dtypes.astype(str).to_dict(),
        }
        return report
