"""
分析指标模块
============

独立的分析指标管理模块，每个评估指标单独成类，支持自由更换验证方法。

## 目录结构
factors/metrics/（评估指标库，并入 Factors 因子库）
├── __init__.py              # 模块入口
├── base.py                  # MetricMeta + MetricBase 基类
├── registry.py              # MetricRegistry + register_metric
├── ic.py                    # Pearson IC 指标
├── ic_rank.py               # Spearman Rank IC 指标
├── long_short_return.py     # 多空收益率指标
└── distribution.py          # 分布统计指标（mean/std/skewness/kurtosis）

## 新增指标流程
1. 在 metrics/ 目录下创建指标文件（如 metrics/icir.py）
2. 实现 MetricBase 子类，使用 @register_metric 装饰器注册
3. 声明 MetricMeta 元数据（name/description/higher_is_better/thresholds）
4. 实现 evaluate(factor_values, target_returns) -> Dict 方法
5. FactorPool 调用 evaluate_factor 时自动包含新指标，无需修改核心逻辑

## 示例
>>> from Factorsbase.factors.metrics import MetricRegistry, register_metric
>>> registry = MetricRegistry()
>>> metrics = registry.get_all_metrics()
>>> for metric in metrics:
...     result = metric.evaluate(factor_values, target_returns)
"""

from Factorsbase.factors.metrics.base import MetricBase, MetricMeta
from Factorsbase.factors.metrics.registry import MetricRegistry, register_metric

# 导入所有内置指标模块，触发 @register_metric 自动注册
# 指标模块仅依赖 .base 与 .registry，无循环导入风险
from Factorsbase.factors.metrics import ic  # noqa: F401,E402
from Factorsbase.factors.metrics import ic_rank  # noqa: F401,E402
from Factorsbase.factors.metrics import long_short_return  # noqa: F401,E402
from Factorsbase.factors.metrics import distribution  # noqa: F401,E402

__all__ = ['MetricBase', 'MetricMeta', 'MetricRegistry', 'register_metric']
