# -*- coding: utf-8 -*-
"""Alpha158 RESI20：过去 20 期 close 趋势末期残差 / close（F 层单因子脚本）。"""

import pandas as pd

from Factorsbase.factors.base import FactorBase, FactorMeta
from Factorsbase.factors.f._common import regress_stat
from Factorsbase.factors.registry import register_factor


@register_factor
class Resi20(FactorBase):
    META = FactorMeta(
        name='alpha158_RESI20', category='rolling_trend',
        description='Alpha158 alpha158_RESI20：过去 20 期 close 趋势末期残差，除以当前 close 归一',
        library='alpha158', required_columns=['close'], output_columns=['alpha158_RESI20'],
        dependencies=[], tier='F', inputs=['o_close'], lookback=20,
        family='RESI', window=20, primary_output='alpha158_RESI20',
    )

    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        if not self.validate_input(data):
            return pd.DataFrame(index=data.index)
        vals = data['close'].rolling(20).apply(regress_stat, raw=True, args=(20, 'resi'))
        return pd.DataFrame({'alpha158_RESI20': vals / data['close']}, index=data.index)
