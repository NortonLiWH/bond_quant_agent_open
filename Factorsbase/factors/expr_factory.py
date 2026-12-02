# -*- coding: utf-8 -*-
"""
表达式因子工厂
==============

将声明式表达式动态编译为 FactorBase 子类并注册到 FactorRegistry，
消除参数化简单因子（SMA/EMA/Momentum/Volatility 等"一行公式"型）的样板代码。

适用范围
--------
- ✅ 单行表达式即可描述的因子，如 ``close.rolling(20).mean()``、``close.pct_change(60)``
- ❌ 多步逻辑、需要中间变量或多个因子共享计算的复杂因子（MACD 族、RSI、bb_position）
  请继续使用 ``FactorBase`` 子类实现，并放入对应类别目录。

表达式上下文
------------
表达式中可引用的名称：
- ``close`` / ``open`` / ``high`` / ``low`` / ``volume``：价格列（pandas Series）
- 任意**原始层因子名**（如 ``sma_20`` / ``macd``）：当本因子为应用层因子时，可消费
  已在生长式上下文中算出的原始层因子列。此时该因子名须同时出现在
  ``required_columns`` 与 ``dependencies`` 中。
- ``pd``：pandas 模块（便于 ``pd.Series`` 等构造）

金字塔分层与 ``required_columns``
----------------------------------
- **原始层因子**（``dependencies=[]``）：``required_columns`` 仅含价格列（如 ``('close',)``），
  直接从价格构建，``layer`` 自动推导为 ``'raw'``。
- **应用层因子**（``dependencies`` 非空）：``required_columns`` 可含价格列**与**依赖因子名
  （如 ``('close', 'sma_20')``），表达式消费原始层输出而非重算，``layer`` 自动推导为 ``'application'``。
  ``validate_input`` 会校验所需列（含因子列）存在于传入的生长上下文中。

安全说明
--------
表达式在受限命名空间内求值（``__builtins__`` 置空），仅可访问声明过的输入列与 ``pd``。
因子定义来源于项目代码而非外部用户输入，无注入风险；沙箱仅作纵深防御。
若后续需要 ``abs``/``max``/``min`` 等内建函数，可在 ``_SAFE_BUILTINS`` 白名单中显式开放。
"""

import pandas as pd
from Factorsbase.factors.base import FactorBase, FactorMeta
from Factorsbase.factors.registry import register_factor

# 可选：按需开放的安全内建函数白名单（默认为空，保持最小权限）
_SAFE_BUILTINS = {
    'abs': abs,
    'min': min,
    'max': max,
}


def _to_classname(name: str) -> str:
    """snake_case 因子名 -> CamelCase 动态类名（如 'sma_20' -> 'Sma20'）"""
    return ''.join(part.capitalize() for part in name.split('_') if part)


def make_expr_factor(name: str,
                     category: str,
                     expr: str,
                     description: str = '',
                     required_columns=('close',),
                     dependencies=None,
                     library: str = 'native',
                     tier: str = 'C',
                     inputs=None,
                     lookback: int = 1,
                     family: str = '',
                     window=None,
                     primary_output: str = ''):
    """
    从表达式字符串动态生成并注册一个因子。

    Args:
        name: 因子名（同时作为输出列名），如 'sma_20'
        category: 类别，如 'trend'/'momentum'/'volatility'/'oscillator'
        expr: 表达式字符串，如 'close.rolling(20).mean()'
        description: 因子描述；留空时以 expr 本身作为描述
        required_columns: 表达式依赖的输入列（元组），默认 ('close',)。
            原始层因子仅含价格列；应用层因子可含价格列与依赖因子名（如 ('close','sma_20')），
            须与 dependencies 对齐。
        dependencies: 依赖的其他因子名列表
        library: 因子库归属，'native'（原生）/ 'alpha158'（Qlib Alpha158）
        tier: 层级，'C'（算子层）/'F'（高级因子层）
        inputs: 显式输入（O 键或 C/F 因子名），留空时按 required_columns 推导
        lookback: 产出首个有效值所需最少历史行数
        family: 同族标记（如 'MA'）
        window: 同族期限参数
        primary_output: 主输出列名，默认与 name 一致

    Returns:
        动态生成的 FactorBase 子类（已注册到全局 FactorRegistry）
    """
    # 预编译表达式，避免每次 calculate 时重复 compile
    code = compile(expr, f'<factor:{name}>', 'eval')
    required_columns = tuple(required_columns)
    output_name = name

    # O 键推导：价格别名 close/open/high/low/volume → o_*（用于数据血缘/门槛）
    _o_map = {
        'close': 'o_close', 'open': 'o_open', 'high': 'o_high', 'low': 'o_low',
        'volume': 'o_volume', 'trade_num': 'o_trade_num',
        'gvn_trade_num': 'o_gvn_trade_num', 'tkn_trade_num': 'o_tkn_trade_num',
    }
    resolved_inputs = list(inputs) if inputs is not None else [
        _o_map.get(c, c) for c in required_columns
    ]

    meta = FactorMeta(
        name=name,
        category=category,
        description=description or expr,
        required_columns=list(required_columns),
        output_columns=[output_name],
        dependencies=list(dependencies or []),
        library=library,
        tier=tier,
        inputs=resolved_inputs,
        lookback=int(lookback or 1),
        family=family,
        window=window,
        primary_output=primary_output or name,
    )

    def _calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        # 闭包捕获 code / required_columns / output_name，每个因子独立一份
        if not self.validate_input(data):
            return pd.DataFrame(index=data.index)
        # 惰性导入 Qlib 算子（避免顶层循环依赖），注入 eval 命名空间，
        # 使 Excel 的 Qlib DSL 公式（如 Mean(close,5)/close）可直接求值
        from Factorsbase.factors import qlib_ops
        locals_ns = {col: data[col] for col in required_columns}
        globals_ns = {
            '__builtins__': dict(_SAFE_BUILTINS),
            'pd': pd,
            # Qlib Alpha158 算子（首字母大写，与小写内建不冲突）
            'Ref': qlib_ops.Ref, 'Mean': qlib_ops.Mean, 'Std': qlib_ops.Std,
            'Sum': qlib_ops.Sum, 'Max': qlib_ops.Max, 'Min': qlib_ops.Min,
            'Corr': qlib_ops.Corr, 'Quantile': qlib_ops.Quantile, 'Rank': qlib_ops.Rank,
            # 小写（公式原文），实现为支持 Series 的 numpy 版本
            'log': qlib_ops.log, 'abs': qlib_ops.abs,
            # 逐元素最值（kbar 族 max(open,close)）
            'maximum': qlib_ops.maximum, 'minimum': qlib_ops.minimum,
        }
        result = eval(code, globals_ns, locals_ns)
        return pd.DataFrame({output_name: result}, index=data.index)

    # 动态生成类：类名可读、继承 FactorBase、注入 META 与 calculate
    cls = type(
        _to_classname(name),
        (FactorBase,),
        {'META': meta, 'calculate': _calculate},
    )
    register_factor(cls)
    return cls
