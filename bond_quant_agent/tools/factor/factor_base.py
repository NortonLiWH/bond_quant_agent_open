"""
因子基类
========
定义因子的标准接口和通用方法
"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from pathlib import Path

from bond_quant_agent.core.utils import calculate_returns, calculate_volatility


class FactorBase(ABC):
    """因子基类 - 所有因子的父类"""
    
    def __init__(self, name: str, description: str = ''):
        """
        初始化因子
        
        Args:
            name: 因子名称
            description: 因子描述
        """
        self.name = name
        self.description = description
        self.factor_values: Optional[pd.Series] = None
    
    @abstractmethod
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        计算因子值（抽象方法，子类必须实现）
        
        Args:
            data: 包含所需数据的 DataFrame
        
        Returns:
            因子值 Series
        """
        pass
    
    def validate_input(self, data: pd.DataFrame, required_columns: List[str]) -> bool:
        """
        验证输入数据
        
        Args:
            data: 输入 DataFrame
            required_columns: 必需的列
        
        Returns:
            是否通过验证
        """
        missing_cols = set(required_columns) - set(data.columns)
        if missing_cols:
            print(f"[ERROR] {self.name}: 缺少必需的列 {missing_cols}")
            return False
        return True
    
    def handle_missing(self, factor_values: pd.Series, method: str = 'ffill') -> pd.Series:
        """
        处理因子值的缺失
        
        Args:
            factor_values: 因子值 Series
            method: 处理方法 ('ffill', 'bfill', 'drop', 'mean')
        
        Returns:
            处理后的 Series
        """
        if method == 'ffill':
            return factor_values.ffill()
        elif method == 'bfill':
            return factor_values.bfill()
        elif method == 'drop':
            return factor_values.dropna()
        elif method == 'mean':
            return factor_values.fillna(factor_values.mean())
        else:
            return factor_values
    
    def normalize(self, factor_values: pd.Series, method: str = 'zscore') -> pd.Series:
        """
        因子标准化
        
        Args:
            factor_values: 因子值 Series
            method: 标准化方法 ('zscore', 'rank', 'minmax')
        
        Returns:
            标准化后的 Series
        """
        if method == 'zscore':
            mean = factor_values.mean()
            std = factor_values.std()
            if std == 0:
                return factor_values * 0
            return (factor_values - mean) / std
        
        elif method == 'rank':
            return factor_values.rank(pct=True)
        
        elif method == 'minmax':
            min_val = factor_values.min()
            max_val = factor_values.max()
            if max_val - min_val == 0:
                return factor_values * 0
            return (factor_values - min_val) / (max_val - min_val)
        
        else:
            return factor_values
    
    def get_factor_info(self) -> Dict[str, Any]:
        """获取因子信息"""
        return {
            'name': self.name,
            'description': self.description,
            'factor_type': self.__class__.__name__,
        }
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"


class FactorLibrary:
    """因子库 - 提供常用的因子计算方法"""
    
    @staticmethod
    def momentum(prices: pd.Series, window: int = 20) -> pd.Series:
        """动量因子"""
        return prices.pct_change(window)
    
    @staticmethod
    def volatility(returns: pd.Series, window: int = 20) -> pd.Series:
        """波动率因子"""
        return returns.rolling(window=window).std()
    
    @staticmethod
    def sma(prices: pd.Series, window: int = 20) -> pd.Series:
        """简单移动平均"""
        return prices.rolling(window=window).mean()
    
    @staticmethod
    def ema(prices: pd.Series, window: int = 20) -> pd.Series:
        """指数移动平均"""
        return prices.ewm(span=window, adjust=False).mean()
    
    @staticmethod
    def rsr(prices: pd.Series, window: int = 20) -> pd.Series:
        """相对强弱指标"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    @staticmethod
    def macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """MACD 指标"""
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        
        return pd.DataFrame({
            'MACD': macd_line,
            'Signal': signal_line,
            'Histogram': histogram
        })
    
    @staticmethod
    def bollinger_bands(prices: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
        """布林带指标"""
        middle = prices.rolling(window=window).mean()
        std = prices.rolling(window=window).std()
        upper = middle + num_std * std
        lower = middle - num_std * std
        
        return pd.DataFrame({
            'Upper': upper,
            'Middle': middle,
            'Lower': lower
        })
