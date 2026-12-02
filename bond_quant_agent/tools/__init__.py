# -*- coding: utf-8 -*-
"""
Tool 化架构 — 工具包入口 (v3.0.0)

提供 BaseTool / ToolMeta 等核心类，
SessionStore / ToolRegistry / discover_and_load 等基础设施，
CacheManager / MemoryManager / Database / DataManager 四大基础设施，
以及结构化异常体系（AgentException 层级）。
"""

from bond_quant_agent.tools.base import BaseTool, ToolMeta, ToolParameter, ToolResult
from bond_quant_agent.tools.session_store import SessionStore
from bond_quant_agent.tools.registry import ToolRegistry
from bond_quant_agent.tools.loader import discover_all_tools, discover_and_load, discover_native_tools
from bond_quant_agent.tools.exceptions import (
    AgentException,
    ToolExecutionError,
    LLMConnectionError,
    AgentRecursionLimitError,
)

# 基础设施层
from bond_quant_agent.tools.infra.cache_manager import CacheManager
from bond_quant_agent.tools.infra.memory_manager import MemoryManager
from bond_quant_agent.tools.infra.database import Database
from bond_quant_agent.tools.infra.data_manager import DataManager

__all__ = [
    # 核心基类
    "BaseTool", "ToolMeta", "ToolParameter", "ToolResult",
    # 工具运行时
    "SessionStore", "ToolRegistry", "discover_all_tools", "discover_and_load", "discover_native_tools",
    # 结构化异常
    "AgentException", "ToolExecutionError", "LLMConnectionError", "AgentRecursionLimitError",
    # 基础设施
    "CacheManager", "MemoryManager", "Database", "DataManager",
]
