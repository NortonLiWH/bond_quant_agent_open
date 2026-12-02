# -*- coding: utf-8 -*-
"""
多空收益率指标
==============
五分位分组收益率 + 多空收益率（Q5 - Q1）
"""

import pandas as pd
from typing import Dict, Any
from Factorsbase.factors.metrics.base import MetricBase, MetricMeta
from Factorsbase.factors.metrics.registry import register_metric


@register_metric
class LongShortReturn(MetricBase):
    """多空收益率指标"""

    META = MetricMeta(
        name='long_short_return',
        description='多空收益率（Q5最高组 - Q1最低组），衡量因子分组区分度',
        higher_is_better=True,
        thresholds={},  # 多空收益率无固定阈值
        enabled_by_default=True,
    )

    def evaluate(self, factor_values: pd.Series, target_returns: pd.Series) -> Dict[str, Any]:
        """
        计算五分位分组收益率和多空收益率

        失败语义（2026-08-27）：样本不足 / 切组失败 / 两端组缺失时，
        long_short_return 返回 None 并携带 lsr_error 说明——禁止回落为 0 伪值
        （0 与「真实无区分度」不可区分，曾污染报告解读）

        Returns:
            {'quintile_returns': dict, 'long_short_return': float|None, 'lsr_error': str}
        """
        factor_clean, target_clean, _ = self.align_data(factor_values, target_returns)

        if not self.check_sample_size(factor_clean):
            return {
                'quintile_returns': {},
                'long_short_return': None,
                'lsr_error': f'有效样本不足（{len(factor_clean)} 个，低于动态阈值）',
            }

        try:
            quintiles = pd.qcut(
                factor_clean, q=5,
                labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'],
                duplicates='drop'
            )
            group_returns = target_clean.groupby(quintiles).mean()
            quintile_dict = group_returns.to_dict()

            # 两端组缺失（重复值导致分组退化）时无法构造多空差，同样按失败处理
            if 'Q1' not in quintile_dict or 'Q5' not in quintile_dict:
                groups = "、".join(str(k) for k in quintile_dict.keys())
                return {
                    'quintile_returns': quintile_dict,
                    'long_short_return': None,
                    'lsr_error': f'因子取值过度集中，分组退化为 {groups}，缺失多空两端',
                }

            long_short = float(quintile_dict['Q5'] - quintile_dict['Q1'])
            return {
                'quintile_returns': quintile_dict,
                'long_short_return': long_short,
            }
        except Exception as e:
            return {
                'quintile_returns': {},
                'long_short_return': None,
                'lsr_error': f'五分位切组失败（因子取值过度集中）：{e}',
            }
