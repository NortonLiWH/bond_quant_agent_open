# -*- coding: utf-8 -*-
"""
结构化异常体系

分层异常定义，替代 agent.py 中的泛化 except Exception。
Agent 可根据异常类型决定重试、跳过或终止策略。

异常层级：
    AgentException                    — 所有 Agent 相关异常的基类
    ├── ToolExecutionError            — 工具执行失败（携带工具名、参数）
    ├── LLMConnectionError            — LLM API 连接/超时错误（支持重试）
    └── AgentRecursionLimitError      — LangGraph 递归上限触发
"""


class AgentException(Exception):
    """Agent 相关异常的基类"""
    pass


class ToolExecutionError(AgentException):
    """工具执行失败

    Attributes:
        tool_name: 失败的工具名称
        tool_args: 调用时的参数
        original_error: 原始异常（可选）
    """

    def __init__(self, tool_name: str, message: str, tool_args: dict = None, original_error: Exception = None):
        self.tool_name = tool_name
        self.tool_args = tool_args or {}
        self.original_error = original_error
        super().__init__(f"工具 '{tool_name}' 执行失败：{message}")


class LLMConnectionError(AgentException):
    """LLM API 连接或超时错误

    Attributes:
        model: 使用的模型名称
        timeout: 超时时间（秒），None 表示非超时错误
    """

    def __init__(self, message: str, model: str = "", timeout: int = None):
        self.model = model
        self.timeout = timeout
        if timeout:
            super().__init__(f"LLM API 超时（{timeout}s，model={model}）：{message}")
        else:
            super().__init__(f"LLM API 连接错误（model={model}）：{message}")


class AgentRecursionLimitError(AgentException):
    """LangGraph 递归上限触发

    Attributes:
        limit: 触发的 recursion_limit 值
    """

    def __init__(self, limit: int):
        self.limit = limit
        super().__init__(
            f"Agent 达到递归上限（recursion_limit={limit}），"
            f"任务可能需要更多步骤。请尝试简化问题或分步提问。"
        )
