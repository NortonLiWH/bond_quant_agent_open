# -*- coding: utf-8 -*-
"""
LLM 引擎模块

提供基于 LangChain / LangGraph 的 Agent 驱动工具调用框架。

v2.4.0 更新：
- 对话历史改用 MemorySaver checkpointer
- 费用追踪改用 CostCallbackHandler（实时回调，非事后提取）
- 错误处理改用结构化异常体系
- 新增 CostCallbackHandler 导出
"""

from .langchain_tools import ProjectToolWrapper, wrap_tools
from .prompts import build_system_prompt
from .agent import Agent, CostCallbackHandler
from .config import AgentConfig
from .composition_root import AgentCompositionRoot

# 向后兼容：重新导出 MemoryManager（实际定义在 tools/infra 中）
from bond_quant_agent.tools.infra.memory_manager import MemoryManager

__all__ = [
    "ProjectToolWrapper",
    "wrap_tools",
    "build_system_prompt",
    "MemoryManager",
    "Agent",
    "CostCallbackHandler",
    "AgentConfig",
    "AgentCompositionRoot",
]
