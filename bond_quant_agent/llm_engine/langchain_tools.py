# -*- coding: utf-8 -*-
"""
LangChain 工具适配层

将项目 BaseTool（tools.base.BaseTool）包装为 LangChain BaseTool，
保留现有的 ToolResult.to_llm_text() 格式化逻辑，确保 LLM 能正确理解工具返回结果。

v2.1.0 更新：全面切换至 tools.base.BaseTool，移除旧版 tool_base.Tool 依赖。
"""

from typing import Any, Dict, List, Optional, Type, Union

from langchain_core.tools import BaseTool
from pydantic import ConfigDict, Field, create_model

from bond_quant_agent.tools.base import BaseTool as ProjectBaseTool, ToolParameter, ToolResult


# 参数类型映射：ToolParameter.type -> Python 类型
_TYPE_MAP: Dict[str, Type] = {
    "string": str,
    "str": str,
    "integer": int,
    "int": int,
    "number": float,
    "float": float,
    "boolean": bool,
    "bool": bool,
    "object": dict,
    "array": list,
}


def _build_args_schema(
    tool_name: str,
    parameters: List[ToolParameter],
) -> Type:
    """根据 ToolParameter 列表动态生成 Pydantic args_schema

    Args:
        tool_name: 工具名称（用于生成模型类名）
        parameters: 工具参数定义列表

    Returns:
        动态生成的 Pydantic Model 类
    """
    fields: Dict[str, Any] = {}
    for p in parameters:
        py_type = _TYPE_MAP.get(p.type, str)
        field_kwargs: Dict[str, Any] = {
            "description": p.description,
        }
        if p.enum:
            field_kwargs["description"] += f"  可选值：{p.enum}"

        if p.required:
            fields[p.name] = (py_type, Field(**field_kwargs))
        else:
            fields[p.name] = (
                Optional[py_type],
                Field(default=None, **field_kwargs),
            )

    model_name = f"{tool_name.replace('_', ' ').title().replace(' ', '')}Schema"
    return create_model(model_name, **fields)


class ProjectToolWrapper(BaseTool):
    """将项目 BaseTool 包装为 LangChain BaseTool

    通过此包装器，所有业务工具（DMApiTool、FactorPoolTool 等）
    无需修改内部实现，即可接入 LangChain Agent。

    工具执行结果通过 ToolResult.to_llm_text() 格式化后返回给 LLM。
    """

    # Pydantic v2 配置：允许任意类型
    model_config = ConfigDict(arbitrary_types_allowed=True)

    # 被包装的项目工具实例
    wrapped: Any = Field(exclude=True)

    def __init__(self, tool: ProjectBaseTool, **kwargs: Any):
        """
        Args:
            tool: 项目工具实例（继承自 tools.base.BaseTool）
        """
        # 先调用 BaseTool.__init__ 满足 Pydantic
        super().__init__(
            wrapped=tool,
            name=tool.name,
            description=tool.description,
            args_schema=_build_args_schema(tool.name, tool.parameters),
            **kwargs,
        )

    def _run(self, **kwargs: Any) -> str:
        """执行工具并返回格式化文本（供 LLM 阅读）

        异常统一捕获并转为 ToolResult(success=False) 格式，
        避免 LangChain 包装为通用错误导致上下文丢失。
        """
        try:
            result: ToolResult = self.wrapped.execute(**kwargs)
        except Exception as e:
            # 工具抛异常时，转为结构化 ToolResult 而非让 LangChain 捕获
            result = ToolResult(
                success=False,
                message="",
                error=f"{type(e).__name__}: {e}",
            )
        return result.to_llm_text()


def wrap_tools(tools: List) -> List[BaseTool]:
    """批量包装项目工具为 LangChain 工具（双轨制）

    - 项目 BaseTool 实例 → 通过 ProjectToolWrapper 包装
    - LangChain 原生 BaseTool 实例（@tool 装饰器） → 直接透传

    Args:
        tools: 工具实例列表（BaseTool 子类或 LangChain 原生工具）

    Returns:
        LangChain BaseTool 实例列表
    """
    result = []
    for t in tools:
        if isinstance(t, BaseTool):
            # 已是 LangChain 原生工具（含 @tool 装饰器产物），直接透传
            result.append(t)
        else:
            result.append(ProjectToolWrapper(tool=t))
    return result
