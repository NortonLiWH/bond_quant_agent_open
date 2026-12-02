# -*- coding: utf-8 -*-
"""
指标基类与元数据定义
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import pandas as pd


@dataclass
class MetricMeta:
    """指标元数据"""
    name: str                                    # 指标名称（如 'ic'/'ic_rank'/'long_short_return'）
    description: str = ''                        # 指标描述
    higher_is_better: bool = True                # 是否越大越好（用于排序）
    thresholds: Dict[str, float] = field(default_factory=dict)  # 评级阈值，如 {'★★★': 0.30, '★★': 0.20, '★': 0.10}
    enabled_by_default: bool = True              # 是否默认启用（FactorPool evaluate_factor 默认调用）


class MetricBase(ABC):
    """指标抽象基类 - 所有评估指标的父类"""

    # 子类必须定义的元数据类属性
    META: MetricMeta = None

    @classmethod
    def get_meta(cls) -> MetricMeta:
        """获取指标元数据"""
        if cls.META is None:
            raise NotImplementedError(f"{cls.__name__} 未定义 META 元数据")
        return cls.META

    @classmethod
    def get_name(cls) -> str:
        """获取指标名称"""
        return cls.get_meta().name

    @abstractmethod
    def evaluate(self, factor_values: pd.Series, target_returns: pd.Series) -> Dict[str, Any]:
        """
        评估因子的预测能力

        Args:
            factor_values: 因子值 Series
            target_returns: 目标收益率 Series（未来收益率）

        Returns:
            评估结果字典，键为指标相关字段名（如 {'ic': 0.4521, 'sample_size': 30}）
        """
        pass

    def get_rating(self, value: float) -> str:
        """
        根据指标值获取评级

        Args:
            value: 指标值（绝对值参与评级）

        Returns:
            评级字符串（如 '★★★'/'★★'/'★'/'△'）
        """
        thresholds = self.get_meta().thresholds
        if not thresholds:
            return ''

        abs_value = abs(value)
        # 按阈值从高到低排序
        sorted_thresholds = sorted(thresholds.items(), key=lambda x: x[1], reverse=True)
        for rating, threshold in sorted_thresholds:
            if abs_value >= threshold:
                return rating
        return '△'  # 默认最低评级

    @staticmethod
    def align_data(factor_values: pd.Series, target_returns: pd.Series) -> tuple:
        """
        对齐因子值和目标收益率，去除缺失值

        Args:
            factor_values: 因子值 Series
            target_returns: 目标收益率 Series

        Returns:
            (factor_clean, target_clean, common_index) 对齐后的数据
        """
        common_index = factor_values.index.intersection(target_returns.index)
        factor_aligned = factor_values.loc[common_index]
        target_aligned = target_returns.loc[common_index]

        mask = factor_aligned.notna() & target_aligned.notna()
        factor_clean = factor_aligned[mask]
        target_clean = target_aligned[mask]

        return factor_clean, target_clean, common_index

    @staticmethod
    def check_sample_size(factor_values: pd.Series, min_valid: int = None) -> bool:
        """
        检查样本量是否足够

        Args:
            factor_values: 因子值 Series（已对齐去缺失）
            min_valid: 最小有效值数量，None则动态计算

        Returns:
            是否通过检查
        """
        if min_valid is None:
            # 动态阈值：至少5个有效值或总行数的1/3（取较小者，上限30）
            min_valid = max(5, min(30, len(factor_values) // 3))
        return len(factor_values) >= min_valid

    @staticmethod
    def check_variance(factor_values: pd.Series, target_values: pd.Series) -> bool:
        """
        检查因子值和目标值是否具有变异性（标准差>0）
        无变异时相关性未定义（0/0），避免 numpy corrcoef 除零警告

        Args:
            factor_values: 因子值 Series（已对齐去缺失）
            target_values: 目标值 Series（已对齐去缺失）

        Returns:
            是否具有变异性（True=可计算相关性）
        """
        return factor_values.std() > 0 and target_values.std() > 0
