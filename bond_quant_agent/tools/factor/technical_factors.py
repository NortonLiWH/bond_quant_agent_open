"""
技术指标因子
============
基于价格和成交量计算的技术指标因子

[DEPRECATED] 本模块已弃用，请使用 Factorsbase.factors 因子库模块。
新因子库支持自描述元数据、自动发现注册、按类别组织。

本模块保留作为向后兼容入口，内部已委托新因子库实现。
迁移指南：
- calculate_all_technical_factors() → FactorRegistry.get_by_library('native')
- calculate_momentum(data, 20) → FactorRegistry.get_factor('momentum_20').calculate(data)
- ANALYSIS_FACTORS → get_analysis_factors() 函数（native 库因子名清单）

注意：本兼容层固定返回 native 库因子（原激活因子口径的超集），不包含 alpha158 库——
下游（如 model/predictor）特征集需与训练时保持一致，禁止随注册表扩库而漂移。
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
from pathlib import Path
# 使用绝对导入
from .factor_base import FactorBase, FactorLibrary


def get_analysis_factors() -> list:
    """[DEPRECATED] 获取 native 库因子名列表（原'分析因子'语义已废除，统一评 IC）。

    请改用 FactorRegistry.get_by_library('native')。
    """
    from Factorsbase.factors import discover_factors, FactorRegistry
    registry = FactorRegistry()
    if not registry.list_factor_names():
        discover_factors()
    return [f.get_name() for f in registry.get_by_library('native')]


class TechnicalFactors(FactorBase):
    """技术指标因子类"""
    
    def __init__(self, factor_name: str = 'technical', window: int = 20):
        """
        初始化技术指标因子
        
        Args:
            factor_name: 因子名称
            window: 计算窗口
        """
        super().__init__(name=factor_name, description='技术指标因子')
        self.window = window
        self.factor_library = FactorLibrary()
    
    def calculate_momentum(self, data: pd.DataFrame, window: int = None) -> pd.Series:
        """
        [DEPRECATED] 请使用 FactorRegistry.get_factor('momentum_20').calculate(data)（window=60 时用 momentum_60）

        动量因子

        Args:
            data: 包含 'close' 列的 DataFrame
            window: 计算窗口
        
        Returns:
            动量因子值
        """
        window = window or self.window
        if not self.validate_input(data, ['close']):
            return pd.Series()
        
        factor_values = FactorLibrary.momentum(data['close'], window)
        return self.handle_missing(factor_values)
    
    def calculate_volatility(self, data: pd.DataFrame, window: int = None) -> pd.Series:
        """
        [DEPRECATED] 请使用 FactorRegistry.get_factor('volatility_20').calculate(data)（window=60 时用 volatility_60）

        波动率因子

        Args:
            data: 包含 'close' 列的 DataFrame
            window: 计算窗口
        
        Returns:
            波动率因子值
        """
        window = window or self.window
        if not self.validate_input(data, ['close']):
            return pd.Series()
        
        returns = data['close'].pct_change()
        factor_values = FactorLibrary.volatility(returns, window)
        return self.handle_missing(factor_values)
    
    def calculate_rsr(self, data: pd.DataFrame, window: int = None) -> pd.Series:
        """
        [DEPRECATED] 请使用 FactorRegistry.get_factor('rsi_14').calculate(data)

        RSR 相对强弱指标

        Args:
            data: 包含 'close' 列的 DataFrame
            window: 计算窗口
        
        Returns:
            RSR 因子值
        """
        window = window or self.window
        if not self.validate_input(data, ['close']):
            return pd.Series()
        
        factor_values = FactorLibrary.rsr(data['close'], window)
        return self.handle_missing(factor_values)
    
    def calculate_macd(self, data: pd.DataFrame, 
                      fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """
        [DEPRECATED] 请使用 FactorRegistry.get_factor('macd').calculate(data)（信号线用 macd_signal，柱状图用 macd_hist）

        MACD 指标

        Args:
            data: 包含 'close' 列的 DataFrame
            fast: 快速 EMA 周期
            slow: 慢速 EMA 周期
            signal: 信号线周期
        
        Returns:
            MACD 指标 DataFrame (MACD, Signal, Histogram)
        """
        if not self.validate_input(data, ['close']):
            return pd.DataFrame()
        
        macd_df = FactorLibrary.macd(data['close'], fast, slow, signal)
        
        # 处理缺失值
        for col in macd_df.columns:
            macd_df[col] = self.handle_missing(macd_df[col])
        
        return macd_df
    
    def calculate_bollinger_bands(self, data: pd.DataFrame, 
                                  window: int = None, 
                                  num_std: float = 2.0) -> pd.DataFrame:
        """
        [DEPRECATED] 请使用 FactorRegistry.get_factor('bb_position').calculate(data)（原始上下轨用 bb_upper/bb_middle/bb_lower）

        布林带指标

        Args:
            data: 包含 'close' 列的 DataFrame
            window: 计算窗口
            num_std: 标准差倍数
        
        Returns:
            布林带 DataFrame (Upper, Middle, Lower)
        """
        window = window or self.window
        if not self.validate_input(data, ['close']):
            return pd.DataFrame()
        
        bb_df = FactorLibrary.bollinger_bands(data['close'], window, num_std)
        
        # 处理缺失值
        for col in bb_df.columns:
            bb_df[col] = self.handle_missing(bb_df[col])
        
        return bb_df
    
    def calculate_sma(self, data: pd.DataFrame, window: int = None) -> pd.Series:
        """
        [DEPRECATED] 请使用 FactorRegistry.get_factor('sma_20').calculate(data)（window=60 时用 sma_60）

        简单移动平均

        Args:
            data: 包含 'close' 列的 DataFrame
            window: 计算窗口
        
        Returns:
            SMA 值
        """
        window = window or self.window
        if not self.validate_input(data, ['close']):
            return pd.Series()
        
        factor_values = FactorLibrary.sma(data['close'], window)
        return self.handle_missing(factor_values)
    
    def calculate_ema(self, data: pd.DataFrame, window: int = None) -> pd.Series:
        """
        [DEPRECATED] 请使用 FactorRegistry.get_factor('ema_12').calculate(data)（window=26 时用 ema_26）

        指数移动平均

        Args:
            data: 包含 'close' 列的 DataFrame
            window: 计算窗口
        
        Returns:
            EMA 值
        """
        window = window or self.window
        if not self.validate_input(data, ['close']):
            return pd.Series()
        
        factor_values = FactorLibrary.ema(data['close'], window)
        return self.handle_missing(factor_values)
    
    def calculate_all_technical_factors(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        [DEPRECATED] 计算 native 库全部技术指标因子

        已弃用：请直接使用 Factorsbase.factors.FactorRegistry.get_by_library('native')

        内部委托金字塔分层计算（应用层因子需消费原始层输出，必须走生长式上下文）。
        固定返回 native 库因子（不含 alpha158），保证下游特征集不随注册表扩库漂移。
        """
        import warnings
        warnings.warn(
            "TechnicalFactors.calculate_all_technical_factors() 已弃用，"
            "请使用 Factorsbase.factors.FactorRegistry.get_by_library('native')",
            DeprecationWarning,
            stacklevel=2
        )
        from Factorsbase.factors import discover_factors, FactorRegistry

        registry = FactorRegistry()
        if not registry.list_factor_names():
            discover_factors()

        # 委托金字塔分层计算（应用层因子需消费原始层输出，必须走生长式上下文）
        # 仅 native 库：predictor 等下游特征集需与训练时一致，不随 alpha158 扩库漂移
        target_factors = registry.get_by_library('native')
        context, _ = registry.compute_with_dependencies(data, target_factors)
        target_names = [f.get_name() for f in target_factors]
        valid_cols = [n for n in target_names if n in context.columns and context[n].notna().sum() > 0]
        result = context[valid_cols].copy() if valid_cols else pd.DataFrame(index=data.index)

        return result
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        计算综合技术因子（抽象方法的实现）
        
        Args:
            data: 包含所需数据的 DataFrame
        
        Returns:
            综合技术因子值
        """
        all_factors = self.calculate_all_technical_factors(data)
        
        # 简单的因子合成（等权重）
        factor_cols = ['momentum_20', 'rsi_14', 'bb_position']
        available_cols = [col for col in factor_cols if col in all_factors.columns]
        
        if available_cols:
            composite_factor = all_factors[available_cols].mean(axis=1)
            return self.normalize(composite_factor)
        else:
            return pd.Series(index=data.index)
