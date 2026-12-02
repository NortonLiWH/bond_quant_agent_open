# -*- coding: utf-8 -*-
"""
模型注册表
==========
集中管理所有可用模型类，供 ML_SG 的节点遍历调用。

新增模型只需：
1. 实现 ModelBase 接口（fit / predict / evaluate）
2. 在本文件的 MODEL_REGISTRY 中注册一行
"""

from typing import Dict, List, Type

from bond_quant_agent.tools.model.model_base import ModelBase
from bond_quant_agent.tools.model.gbdt_model import GBDTModel
from bond_quant_agent.tools.model.rnn_model import RNNModel


# 模型注册表：name -> model_class
MODEL_REGISTRY: Dict[str, Type[ModelBase]] = {
    "gbdt": GBDTModel,
    "rnn": RNNModel,
}


def get_model_class(name: str) -> Type[ModelBase]:
    """按名称获取模型类

    Args:
        name: 模型名称（MODEL_REGISTRY 中的 key）

    Returns:
        对应的模型类

    Raises:
        KeyError: 模型名称未注册
    """
    if name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise KeyError(
            f"未注册的模型名称: '{name}'，可用模型: {available}"
        )
    return MODEL_REGISTRY[name]


def list_models() -> List[str]:
    """列出所有已注册模型名称"""
    return list(MODEL_REGISTRY.keys())


def register_model(name: str, model_cls: Type[ModelBase]) -> None:
    """动态注册新模型

    Args:
        name: 模型名称
        model_cls: 模型类（必须继承 ModelBase）
    """
    if name in MODEL_REGISTRY:
        raise ValueError(f"模型名称冲突: '{name}' 已注册为 {MODEL_REGISTRY[name].__name__}")
    if not issubclass(model_cls, ModelBase):
        raise TypeError(f"模型类必须继承 ModelBase，{model_cls.__name__} 未继承")
    MODEL_REGISTRY[name] = model_cls
    print(f"[OK] 模型已注册: {name} -> {model_cls.__name__}")
