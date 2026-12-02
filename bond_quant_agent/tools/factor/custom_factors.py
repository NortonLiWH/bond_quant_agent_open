"""
自定义因子
==========
用户自定义的特殊因子
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Callable
from pathlib import Path
# 使用绝对导入
from .factor_base import FactorBase


class CustomFactors(FactorBase):
    """自定义因子类"""
    
    def __init__(self, name: str = 'custom', description: str = ''):
        """
        初始化自定义因子
        
        Args:
            name: 因子名称
            description: 因子描述
        """
        super().__init__(name=name, description=description)
        self.custom_calculations: Dict[str, Callable] = {}
    
    def register_factor(self, factor_name: str, calculation_func: Callable) -> None:
        """
        注册自定义因子计算方法
        
        Args:
            factor_name: 因子名称
            calculation_func: 计算函数 (接收 DataFrame, 返回 Series)
        """
        self.custom_calculations[factor_name] = calculation_func
        print(f"[OK] 已注册自定义因子：{factor_name}")
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        计算自定义因子
        
        Args:
            data: 包含所需数据的 DataFrame
        
        Returns:
            因子值 Series
        """
        if not self.custom_calculations:
            print("[WARN] 没有注册的自定义因子")
            return pd.Series()
        
        # 计算所有注册的因子
        result = pd.DataFrame(index=data.index)
        
        for factor_name, calc_func in self.custom_calculations.items():
            try:
                factor_values = calc_func(data)
                result[factor_name] = self.handle_missing(factor_values)
                print(f"[OK] 计算因子 '{factor_name}' 完成")
            except Exception as e:
                print(f"[ERROR] 计算因子 '{factor_name}' 失败：{e}")
        
        # 如果有多个因子，返回合成因子
        if len(result.columns) > 1:
            return self.normalize(result.mean(axis=1))
        elif len(result.columns) == 1:
            return self.normalize(result.iloc[:, 0])
        else:
            return pd.Series()
    
    def calculate_break_slow_factor(self, data: pd.DataFrame) -> pd.Series:
        """
        计算 Break-Slow 因子（示例）
        
        Args:
            data: 包含 'close' 列的 DataFrame
        
        Returns:
            Break-Slow 因子值
        """
        if not self.validate_input(data, ['close']):
            return pd.Series()
        
        # 计算短期和长期均线
        short_ma = data['close'].rolling(window=5).mean()
        long_ma = data['close'].rolling(window=20).mean()
        
        # Break-Slow = (短期均线 - 长期均线) / 长期均线
        factor_values = (short_ma - long_ma) / long_ma
        
        return self.handle_missing(factor_values)
    
    def calculate_bmdev_factor(self, data: pd.DataFrame) -> pd.Series:
        """
        计算 BMDEV 因子（示例）
        
        Args:
            data: 包含 'close' 列的 DataFrame
        
        Returns:
            BMDEV 因子值
        """
        if not self.validate_input(data, ['close']):
            return pd.Series()
        
        # 计算收益率
        returns = data['close'].pct_change()
        
        # 计算波动率
        volatility = returns.rolling(window=20).std()
        
        # BMDEV = 收益率 / 波动率
        factor_values = returns / volatility
        
        return self.handle_missing(factor_values)
    
    def calculate_fsdev_factor(self, data: pd.DataFrame) -> pd.Series:
        """
        计算 Fast-Slow DEV 因子（示例）
        
        Args:
            data: 包含 'close' 列的 DataFrame
        
        Returns:
            Fast-Slow DEV 因子值
        """
        if not self.validate_input(data, ['close']):
            return pd.Series()
        
        # 计算快速和慢速均线
        fast_ma = data['close'].rolling(window=5).mean()
        slow_ma = data['close'].rolling(window=20).mean()
        
        # 计算偏离度
        factor_values = (fast_ma - slow_ma) / slow_ma.rolling(window=20).std()
        
        return self.handle_missing(factor_values)
    
    def calculate_all_custom_factors(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有预定义的自定义因子
        
        Args:
            data: 包含 'close' 列的 DataFrame
        
        Returns:
            包含所有自定义因子的 DataFrame
        """
        result = pd.DataFrame(index=data.index)
        
        # 计算预定义因子
        result['Break-Slow'] = self.calculate_break_slow_factor(data)
        result['BMDEV'] = self.calculate_bmdev_factor(data)
        result['FSDEV'] = self.calculate_fsdev_factor(data)
        
        # 计算注册的自定义因子
        for factor_name, calc_func in self.custom_calculations.items():
            try:
                result[factor_name] = calc_func(data)
            except Exception as e:
                print(f"[ERROR] 计算因子 '{factor_name}' 失败：{e}")
        
        return result


def create_factor_from_formula(name: str, formula: str) -> Callable:
    """
    从公式字符串创建因子计算函数
    
    Args:
        name: 因子名称
        formula: 公式字符串 (例如："close/ma20 - 1")
    
    Returns:
        因子计算函数
    """
    def calc_func(data: pd.DataFrame) -> pd.Series:
        # 简单的公式解析（实际应用中需要更复杂的解析器）
        local_vars = {
            'close': data['close'],
            'open': data.get('open', data['close']),
            'high': data.get('high', data['close']),
            'low': data.get('low', data['close']),
            'volume': data.get('volume', pd.Series(1, index=data.index)),
        }
        
        # 添加常用的技术指标
        local_vars['ma5'] = data['close'].rolling(5).mean()
        local_vars['ma10'] = data['close'].rolling(10).mean()
        local_vars['ma20'] = data['close'].rolling(20).mean()
        local_vars['ma60'] = data['close'].rolling(60).mean()
        
        try:
            result = eval(formula, {"__builtins__": {}}, local_vars)
            return result
        except Exception as e:
            print(f"[ERROR] 计算因子 '{name}' 失败：{e}")
            return pd.Series(index=data.index)
    
    return calc_func
