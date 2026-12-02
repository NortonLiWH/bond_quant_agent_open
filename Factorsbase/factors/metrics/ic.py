# -*- coding: utf-8 -*-
"""
Pearson IC 指标
===============
因子值与目标收益率的 Pearson 相关系数
"""

import pandas as pd
from typing import Dict, Any
from Factorsbase.factors.metrics.base import MetricBase, MetricMeta
from Factorsbase.factors.metrics.registry import register_metric


@register_metric
class PearsonIC(MetricBase):
    """Pearson IC 指标"""

    META = MetricMeta(
        name='ic',
        description='Pearson 相关系数（因子值与目标收益率的线性相关性）',
        higher_is_better=True,
        thresholds={'★★★': 0.30, '★★': 0.20, '★': 0.10},
        enabled_by_default=True,
    )

    def evaluate(self, factor_values: pd.Series, target_returns: pd.Series) -> Dict[str, Any]:
        """
        计算 Pearson IC

        Returns:
            {'ic': float, 'sample_size': int, 'ic_rating': str}
        """
        factor_clean, target_clean, _ = self.align_data(factor_values, target_returns)

        if not self.check_sample_size(factor_clean):
            return {'ic': None, 'sample_size': len(factor_clean), 'ic_rating': '△'}

        # 防护：因子值或目标值无变异（std=0）时相关性未定义，避免 numpy 除零警告
        if not self.check_variance(factor_clean, target_clean):
            return {'ic': None, 'sample_size': len(factor_clean), 'ic_rating': '△'}

        ic_value = float(factor_clean.corr(target_clean))
        rating = self.get_rating(ic_value)

        return {
            'ic': ic_value,
            'sample_size': len(factor_clean),
            'ic_rating': rating,
        }
