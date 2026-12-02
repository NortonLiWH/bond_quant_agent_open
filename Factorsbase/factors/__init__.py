"""
因子库模块（O/C/F 三层）
========================

O 层（基础层）：Factorsbase/o_layer.py 定义原始字段字典；数据落盘由
``bond_quant_agent/tools/data/o_layer_store.py`` 负责，C/F 只从 O 读取。
C 层（算子层）：``factors/c_factors.py`` 单文件字典，所有简单、确定性因子集中声明；
F 层（高级因子层）：``factors/f/<因子名>.py`` 一因子一脚本，自由度最高。

## 目录结构
factors/
├── __init__.py          # 模块入口
├── base.py              # FactorMeta（含 tier/inputs/lookback/family）+ FactorBase
├── registry.py          # FactorRegistry + register_factor + discover_factors（C 单文件 + F 目录）
├── expr_factory.py      # 表达式因子工厂 make_expr_factor()
├── c_factors.py         # ★ C 层单文件字典（160 个因子：native 18 + alpha158 142）
├── f/                   # ★ F 层单因子脚本（15 个回归因子，各一文件）
│   ├── __init__.py
│   ├── _common.py       # 公共数学工具（不注册因子）
│   └── alpha158_BETA5.py / ... / alpha158_RESI60.py
├── metrics/             # 评估指标库（IC/IC_Rank/多空收益/分布统计）
└── qlib_ops.py          # Qlib DSL 算子纯函数库

## 分层与注册
- C 层：`c_factors.py` 导入即注册；表达式优先，同族窗口用循环参数化展开；
  每个具体因子仍保留独立 ID / IC / lookback。C 不得依赖 F。
- F 层：`f/` 目录扫描发现；每个因子独立脚本，最小接口（名称/输入/输出/calculate）；
  F 可依赖 O/C/其他 F，不得被 C 依赖。
- 原 raw/application（``FactorMeta.layer``）保留为内部计算顺序属性；对外只讲 O/C/F。

## 新增因子
- C：在 ``c_factors.py`` 追加一条 ``_reg(...)`` 或一个窗口循环；
- F：在 ``f/`` 新建一个脚本，定义 FactorBase 子类并 ``@register_factor``。

## 示例
>>> from Factorsbase.factors import discover_factors, FactorRegistry
>>> discover_factors()
>>> registry = FactorRegistry()
>>> registry.get_by_tier('C') / registry.get_by_tier('F')
"""

from Factorsbase.factors.base import FactorBase, FactorMeta
from Factorsbase.factors.registry import FactorRegistry, register_factor, discover_factors
from Factorsbase.factors.expr_factory import make_expr_factor

__all__ = ['FactorBase', 'FactorMeta', 'FactorRegistry', 'register_factor', 'discover_factors', 'make_expr_factor']
