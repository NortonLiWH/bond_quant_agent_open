# -*- coding: utf-8 -*-
"""
Spearman Rank IC 指标
=====================
因子排名与目标收益率排名的 Spearman 相关系数（抗异常值）
"""

import pandas as pd
from typing import Dict, Any
from Factorsbase.factors.metrics.base import MetricBase, MetricMeta
from Factorsbase.factors.metrics.registry import register_metric


@register_metric
class SpearmanRankIC(MetricBase):
    """Spearman Rank IC 指标"""

    META = MetricMeta(
        name='ic_rank',
        description='Spearman Rank 相关系数（因子排名与目标排名的单调相关性，抗异常值）',
        higher_is_better=True,
        thresholds={'★★★': 0.30, '★★': 0.20, '★': 0.10},
        enabled_by_default=True,
    )

    def evaluate(self, factor_values: pd.Series, target_returns: pd.Series) -> Dict[str, Any]:
        """
        计算 Spearman Rank IC

        Returns:
            {'ic_rank': float, 'ic_rank_rating': str}
        """
        factor_clean, target_clean, _ = self.align_data(factor_values, target_returns)

        if not self.check_sample_size(factor_clean):
            return {'ic_rank': None, 'ic_rank_rating': '△'}

        # 防护：因子值或目标值无变异（std=0）时排名相关性未定义，避免 numpy 除零警告
        if not self.check_variance(factor_clean, target_clean):
            return {'ic_rank': None, 'ic_rank_rating': '△'}

        ic_rank_value = float(factor_clean.rank().corr(target_clean.rank()))
        rating = self.get_rating(ic_rank_value)

        return {
            'ic_rank': ic_rank_value,
            'ic_rank_rating': rating,
        }
