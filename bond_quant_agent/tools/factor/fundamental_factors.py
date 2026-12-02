"""
基本面因子
==========
基于财务数据的基本面因子
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
from pathlib import Path
# 使用绝对导入
from .factor_base import FactorBase


class FundamentalFactors(FactorBase):
    """基本面因子类"""
    
    def __init__(self, factor_name: str = 'fundamental'):
        """
        初始化基本面因子
        
        Args:
            factor_name: 因子名称
        """
        super().__init__(name=factor_name, description='基本面因子')
    
    def calculate_pe_ratio(self, data: pd.DataFrame) -> pd.Series:
        """
        市盈率因子 (PE Ratio)
        
        Args:
            data: 包含 'price', 'eps' 列的 DataFrame
        
        Returns:
            PE 比率
        """
        if not self.validate_input(data, ['price', 'eps']):
            return pd.Series()
        
        factor_values = data['price'] / data['eps']
        return self.handle_missing(factor_values)
    
    def calculate_pb_ratio(self, data: pd.DataFrame) -> pd.Series:
        """
        市净率因子 (PB Ratio)
        
        Args:
            data: 包含 'price', 'book_value' 列的 DataFrame
        
        Returns:
            PB 比率
        """
        if not self.validate_input(data, ['price', 'book_value']):
            return pd.Series()
        
        factor_values = data['price'] / data['book_value']
        return self.handle_missing(factor_values)
    
    def calculate_ps_ratio(self, data: pd.DataFrame) -> pd.Series:
        """
        市销率因子 (PS Ratio)
        
        Args:
            data: 包含 'market_cap', 'revenue' 列的 DataFrame
        
        Returns:
            PS 比率
        """
        if not self.validate_input(data, ['market_cap', 'revenue']):
            return pd.Series()
        
        factor_values = data['market_cap'] / data['revenue']
        return self.handle_missing(factor_values)
    
    def calculate_roe(self, data: pd.DataFrame) -> pd.Series:
        """
        净资产收益率因子 (ROE)
        
        Args:
            data: 包含 'net_income', 'shareholder_equity' 列的 DataFrame
        
        Returns:
            ROE
        """
        if not self.validate_input(data, ['net_income', 'shareholder_equity']):
            return pd.Series()
        
        factor_values = data['net_income'] / data['shareholder_equity']
        return self.handle_missing(factor_values)
    
    def calculate_roa(self, data: pd.DataFrame) -> pd.Series:
        """
        总资产收益率因子 (ROA)
        
        Args:
            data: 包含 'net_income', 'total_assets' 列的 DataFrame
        
        Returns:
            ROA
        """
        if not self.validate_input(data, ['net_income', 'total_assets']):
            return pd.Series()
        
        factor_values = data['net_income'] / data['total_assets']
        return self.handle_missing(factor_values)
    
    def calculate_debt_to_equity(self, data: pd.DataFrame) -> pd.Series:
        """
        资产负债率因子 (Debt to Equity)
        
        Args:
            data: 包含 'total_debt', 'shareholder_equity' 列的 DataFrame
        
        Returns:
            资产负债率
        """
        if not self.validate_input(data, ['total_debt', 'shareholder_equity']):
            return pd.Series()
        
        factor_values = data['total_debt'] / data['shareholder_equity']
        return self.handle_missing(factor_values)
    
    def calculate_current_ratio(self, data: pd.DataFrame) -> pd.Series:
        """
        流动比率因子 (Current Ratio)
        
        Args:
            data: 包含 'current_assets', 'current_liabilities' 列的 DataFrame
        
        Returns:
            流动比率
        """
        if not self.validate_input(data, ['current_assets', 'current_liabilities']):
            return pd.Series()
        
        factor_values = data['current_assets'] / data['current_liabilities']
        return self.handle_missing(factor_values)
    
    def calculate_dividend_yield(self, data: pd.DataFrame) -> pd.Series:
        """
        股息率因子 (Dividend Yield)
        
        Args:
            data: 包含 'dividend_per_share', 'price' 列的 DataFrame
        
        Returns:
            股息率
        """
        if not self.validate_input(data, ['dividend_per_share', 'price']):
            return pd.Series()
        
        factor_values = data['dividend_per_share'] / data['price']
        return self.handle_missing(factor_values)
    
    def calculate_earnings_growth(self, data: pd.DataFrame, window: int = 4) -> pd.Series:
        """
        盈利增长率因子 (Earnings Growth)
        
        Args:
            data: 包含 'eps' 列的 DataFrame
            window: 计算窗口（季度数）
        
        Returns:
            盈利增长率
        """
        if not self.validate_input(data, ['eps']):
            return pd.Series()
        
        # 计算同比增长率
        factor_values = data['eps'].pct_change(window)
        return self.handle_missing(factor_values)
    
    def calculate_revenue_growth(self, data: pd.DataFrame, window: int = 4) -> pd.Series:
        """
        营收增长率因子 (Revenue Growth)
        
        Args:
            data: 包含 'revenue' 列的 DataFrame
            window: 计算窗口（季度数）
        
        Returns:
            营收增长率
        """
        if not self.validate_input(data, ['revenue']):
            return pd.Series()
        
        factor_values = data['revenue'].pct_change(window)
        return self.handle_missing(factor_values)
    
    def calculate_all_fundamental_factors(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有基本面因子
        
        Args:
            data: 包含所有必需列的 DataFrame
        
        Returns:
            包含所有基本面因子的 DataFrame
        """
        result = pd.DataFrame(index=data.index)
        
        # 估值因子
        if 'price' in data.columns and 'eps' in data.columns:
            result['pe_ratio'] = self.calculate_pe_ratio(data)
        
        if 'price' in data.columns and 'book_value' in data.columns:
            result['pb_ratio'] = self.calculate_pb_ratio(data)
        
        if 'market_cap' in data.columns and 'revenue' in data.columns:
            result['ps_ratio'] = self.calculate_ps_ratio(data)
        
        # 盈利能力因子
        if 'net_income' in data.columns and 'shareholder_equity' in data.columns:
            result['roe'] = self.calculate_roe(data)
        
        if 'net_income' in data.columns and 'total_assets' in data.columns:
            result['roa'] = self.calculate_roa(data)
        
        # 杠杆因子
        if 'total_debt' in data.columns and 'shareholder_equity' in data.columns:
            result['debt_to_equity'] = self.calculate_debt_to_equity(data)
        
        if 'current_assets' in data.columns and 'current_liabilities' in data.columns:
            result['current_ratio'] = self.calculate_current_ratio(data)
        
        # 股息因子
        if 'dividend_per_share' in data.columns and 'price' in data.columns:
            result['dividend_yield'] = self.calculate_dividend_yield(data)
        
        # 增长因子
        if 'eps' in data.columns:
            result['earnings_growth'] = self.calculate_earnings_growth(data)
        
        if 'revenue' in data.columns:
            result['revenue_growth'] = self.calculate_revenue_growth(data)
        
        return result
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """
        计算综合基本面因子（抽象方法的实现）
        
        Args:
            data: 包含所需数据的 DataFrame
        
        Returns:
            综合基本面因子值
        """
        all_factors = self.calculate_all_fundamental_factors(data)
        
        if all_factors.empty:
            return pd.Series(index=data.index)
        
        # 简单的因子合成（等权重）
        composite_factor = all_factors.mean(axis=1)
        return self.normalize(composite_factor)
