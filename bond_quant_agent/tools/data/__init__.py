# -*- coding: utf-8 -*-
_TOOLS_PKG = True  # loader opt-in 扫描标记

# LangChain 原生工具（@tool 装饰器）
from .cache_manager_native import cache_manager

__all__ = ["cache_manager"]

