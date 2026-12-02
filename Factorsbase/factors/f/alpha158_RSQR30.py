# -*- coding: utf-8 -*-
"""Alpha158 RSQR30：过去 30 期 close 趋势拟合优度 R²（F 层单因子脚本）。"""

import pandas as pd

from Factorsbase.factors.base import FactorBase, FactorMeta
from Factorsbase.factors.f._common import regress_stat
from Factorsbase.factors.registry import register_factor


@register_factor
class Rsqr30(FactorBase):
    META = FactorMeta(
        name='alpha158_RSQR30', category='rolling_trend',
        description='Alpha158 alpha158_RSQR30：过去 30 期 close 趋势拟合优度R²',
        library='alpha158', required_columns=['close'], output_columns=['alpha158_RSQR30'],
        dependencies=[], tier='F', inputs=['o_close'], lookback=30,
        family='RSQR', window=30, primary_output='alpha158_RSQR30',
    )

    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        if not self.validate_input(data):
            return pd.DataFrame(index=data.index)
        vals = data['close'].rolling(30).apply(regress_stat, raw=True, args=(30, 'rsqr'))
        return pd.DataFrame({'alpha158_RSQR30': vals}, index=data.index)
