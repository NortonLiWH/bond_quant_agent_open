# -*- coding: utf-8 -*-
"""Alpha158 BETA10：过去 10 期 close 趋势斜率 / close（F 层单因子脚本）。"""

import pandas as pd

from Factorsbase.factors.base import FactorBase, FactorMeta
from Factorsbase.factors.f._common import regress_stat
from Factorsbase.factors.registry import register_factor


@register_factor
class Beta10(FactorBase):
    META = FactorMeta(
        name='alpha158_BETA10', category='rolling_trend',
        description='Alpha158 alpha158_BETA10：过去 10 期 close 趋势斜率，除以当前 close 归一',
        library='alpha158', required_columns=['close'], output_columns=['alpha158_BETA10'],
        dependencies=[], tier='F', inputs=['o_close'], lookback=10,
        family='BETA', window=10, primary_output='alpha158_BETA10',
    )

    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        if not self.validate_input(data):
            return pd.DataFrame(index=data.index)
        vals = data['close'].rolling(10).apply(regress_stat, raw=True, args=(10, 'slope'))
        return pd.DataFrame({'alpha158_BETA10': vals / data['close']}, index=data.index)
