# -*- coding: utf-8 -*-
_TOOLS_PKG = True  # loader opt-in 扫描标记

# LangChain 原生工具（@tool 装饰器）
from .current_time_native import get_current_time

__all__ = ["get_current_time"]

