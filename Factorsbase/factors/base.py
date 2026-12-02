# -*- coding: utf-8 -*-
"""
因子基类与元数据定义
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import pandas as pd


@dataclass
class FactorMeta:
    """因子元数据"""
    name: str                                    # 因子名称（如 'momentum_20'）
    category: str                                # 类别（如 'momentum'/'volatility'/'oscillator'/'trend'）
    description: str = ''                        # 因子描述
    library: str = 'native'                      # 因子库归属：'native'（原生）/ 'alpha158'（Qlib Alpha158 因子集）
    required_columns: List[str] = field(default_factory=list)   # 输入数据所需列（如 ['close']）
    output_columns: List[str] = field(default_factory=list)     # 输出列名（如 ['momentum_20']）
    dependencies: List[str] = field(default_factory=list)       # 依赖的其他因子名（如 macd_signal 依赖 macd）

    # ── O/C/F 三层元数据（2026-10-29 新增）────────────────────────────────
    tier: str = 'C'                              # 层级：'C' 算子层 / 'F' 高级因子层（O 不进本注册表）
    inputs: List[str] = field(default_factory=list)   # 显式输入：O 键（o_close 等）或 C/F 因子名
    lookback: int = 1                            # 产出首个有效值所需最少历史行数（数据门槛用）
    family: str = ''                             # 同族标记（如 'MA'/'ROC'），用于参数化与族视图
    window: Optional[int] = None                 # 同族期限参数（如 5/10/20）
    primary_output: str = ''                     # 主输出列（默认与因子名一致）

    @property
    def layer(self) -> str:
        """
        因子层级（内在属性，由 dependencies 机械推导，不可手动切换）。

        - 'raw'：原始层（地基），dependencies 为空，直接从价格构建
        - 'application'：应用层，dependencies 非空，由原始层因子组装/交叉计算获得

        层级只描述构造位置：所有被计算的因子统一参与 IC 评估（无激活/静默之分）。
        """
        return 'application' if self.dependencies else 'raw'


class FactorBase(ABC):
    """因子抽象基类 - 所有因子的父类"""

    # 子类必须定义的元数据类属性
    META: FactorMeta = None

    @classmethod
    def get_meta(cls) -> FactorMeta:
        """获取因子元数据"""
        if cls.META is None:
            raise NotImplementedError(f"{cls.__name__} 未定义 META 元数据")
        return cls.META

    @classmethod
    def get_name(cls) -> str:
        """获取因子名称"""
        return cls.get_meta().name

    @abstractmethod
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算因子值

        Args:
            data: 输入数据 DataFrame，必须包含 META.required_columns 指定的列

        Returns:
            因子值 DataFrame，列名为 META.output_columns 指定的列名
        """
        pass

    def validate_input(self, data: pd.DataFrame) -> bool:
        """
        验证输入数据是否包含所需列

        Args:
            data: 输入 DataFrame

        Returns:
            是否通过验证
        """
        required = self.get_meta().required_columns
        missing = set(required) - set(data.columns)
        if missing:
            print(f"[ERROR] {self.get_name()}: 缺少必需的列 {missing}")
            return False
        return True
