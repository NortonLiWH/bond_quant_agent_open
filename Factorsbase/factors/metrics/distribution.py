# -*- coding: utf-8 -*-
"""
分布统计指标
============
因子的均值、标准差、偏度、峰度
"""

import pandas as pd
from typing import Dict, Any
from Factorsbase.factors.metrics.base import MetricBase, MetricMeta
from Factorsbase.factors.metrics.registry import register_metric


@register_metric
class DistributionStats(MetricBase):
    """分布统计指标"""

    META = MetricMeta(
        name='distribution',
        description='因子分布统计（均值/标准差/偏度/峰度）',
        higher_is_better=False,  # 统计量不适用越高越好
        thresholds={},
        enabled_by_default=True,
    )

    def evaluate(self, factor_values: pd.Series, target_returns: pd.Series) -> Dict[str, Any]:
        """
        计算因子分布统计量

        Returns:
            {'mean_factor': float, 'std_factor': float, 'skewness': float, 'kurtosis': float}
        """
        factor_clean, _, _ = self.align_data(factor_values, target_returns)

        if len(factor_clean) == 0:
            return {
                'mean_factor': 0.0,
                'std_factor': 0.0,
                'skewness': 0.0,
                'kurtosis': 0.0,
            }

        return {
            'mean_factor': float(factor_clean.mean()),
            'std_factor': float(factor_clean.std()),
            'skewness': float(factor_clean.skew()),
            'kurtosis': float(factor_clean.kurt()),
        }
