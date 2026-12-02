# -*- coding: utf-8 -*-
"""Alpha158 BETA60：过去 60 期 close 趋势斜率 / close（F 层单因子脚本）。"""

import pandas as pd

from Factorsbase.factors.base import FactorBase, FactorMeta
from Factorsbase.factors.f._common import regress_stat
from Factorsbase.factors.registry import register_factor


@register_factor
class Beta60(FactorBase):
    META = FactorMeta(
        name='alpha158_BETA60', category='rolling_trend',
        description='Alpha158 alpha158_BETA60：过去 60 期 close 趋势斜率，除以当前 close 归一',
        library='alpha158', required_columns=['close'], output_columns=['alpha158_BETA60'],
        dependencies=[], tier='F', inputs=['o_close'], lookback=60,
        family='BETA', window=60, primary_output='alpha158_BETA60',
    )

    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        if not self.validate_input(data):
            return pd.DataFrame(index=data.index)
        vals = data['close'].rolling(60).apply(regress_stat, raw=True, args=(60, 'slope'))
        return pd.DataFrame({'alpha158_BETA60': vals / data['close']}, index=data.index)
