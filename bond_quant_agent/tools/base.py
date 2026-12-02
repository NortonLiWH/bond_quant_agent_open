# -*- coding: utf-8 -*-
"""
Tool 化架构 - 工具基类与核心数据类

[LEGACY] BaseTool 体系已逐步迁移为 LangChain 原生 @tool 装饰器。
新工具应直接使用 @tool 装饰器（参见 tools/market/current_time_native.py 等）。
BaseTool 仅保留用于 Track B 核心数据管线工具（依赖 SessionStore 的工具）。

权威定义：
- ToolParameter: 工具参数设计
- ToolResult: 工具执行结果（含 to_llm_text 格式化）
- ToolMeta: 工具元数据
- BaseTool: 增强版工具基类（[LEGACY] 新工具不再继承此类）
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from bond_quant_agent.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# 核心数据类
# ---------------------------------------------------------------------------

@dataclass
class ToolParameter:
    """工具参数定义"""
    name: str
    description: str
    type: str  # "string", "number", "boolean", "object"
    required: bool = True
    enum: Optional[List[str]] = None  # 可选值列表


@dataclass
class ToolResult:
    """工具执行结果

    Attributes:
        success: 是否执行成功
        message: 结果描述文本
        data: 结构化返回数据（可选）
        error: 错误信息（失败时）
        llm_preview: 预格式化的 LLM 展示文本（可选）。
                     若提供，to_llm_text() 将直接使用此文本替代 data 的自动格式化。
                     适用于需要特殊排版的工具（如 DataFrame 预览、大表格等）。
    """
    success: bool
    message: str
    data: Any = None
    error: Optional[str] = None
    llm_preview: Optional[str] = None

    def to_llm_text(self) -> str:
        """转换为 LLM 可读的文本格式

        格式化优先级：
        1. 失败结果 → 直接返回错误信息
        2. llm_preview 存在 → 使用预格式化文本（工具自声明格式）
        3. data 为 dict → 通用键值格式化（跳过纯元数据字段）
        4. data 为非 None → 直接 str()
        """
        if not self.success:
            return f"执行失败：{self.error or self.message}"

        result = f"执行成功：{self.message}"

        # 优先使用工具自声明的格式化文本
        if self.llm_preview:
            result += f"\n\n{self.llm_preview}"
        elif isinstance(self.data, dict):
            # 纯元数据字段：不直接面向 LLM 展示，仅用于结构化查询
            _skip_keys = {"dtypes", "memory_mb", "time_range_hint",
                          "reports_dir", "size_bytes", "size_display"}
            for key, value in self.data.items():
                if key in _skip_keys:
                    continue
                if key == "content" and isinstance(value, str):
                    result += f"\n\n【文档内容】（共 {len(value)} 字符）\n{value}"
                elif key == "reports" and isinstance(value, list):
                    result += f"\n\n📂 可用报告（共 {len(value)} 个）："
                    for r in value:
                        fname = r.get("filename", "?")
                        modified = r.get("modified", "")
                        size_disp = r.get("size_display", "")
                        result += f"\n  📄 {fname}（{modified}，{size_disp}）"
                elif key == "shape" and isinstance(value, (list, tuple)):
                    result += f"\n📐 形状：{value[0]}行 × {value[1]}列"
                elif key == "columns" and isinstance(value, list):
                    cols = [str(c) for c in value]
                    result += f"\n📊 列名（{len(cols)}列）：{', '.join(cols)}"
                elif key == "missing_values" and isinstance(value, dict):
                    missing = {k: v for k, v in value.items() if v > 0}
                    if missing:
                        result += f"\n⚠️ 缺失值：{missing}"
                elif key == "evaluations" and isinstance(value, list):
                    # 因子评估结果：完整输出，不截断
                    result += f"\n\n📊 因子评估结果（共 {len(value)} 个）："
                    for ev in value:
                        name = ev.get("name", "?")
                        ic = ev.get("ic", 0)
                        ic_rank = ev.get("ic_rank", 0)
                        result += f"\n  {name}: IC={ic}, RankIC={ic_rank}"
                else:
                    val_str = str(value)[:200]
                    result += f"\n{key}：{val_str}"
            # hint 始终最后渲染（近因效应，强化格式约束）
            hint = self.data.get("hint", "")
            if hint:
                result += f"\n💡 {hint}"
        elif self.data is not None:
            result += f"\n\n数据：{self.data}"

        return result


# ---------------------------------------------------------------------------
# 工具元数据
# ---------------------------------------------------------------------------

@dataclass
class ToolMeta:
    """工具元数据"""
    name: str
    version: str                                  # 语义化版本 "1.0.0"
    category: str                                 # data / factor / model / output / backtest / market / infra
    description: str                              # 中文描述，面向 LLM
    author: str = ""
    dependencies: List[str] = field(default_factory=list)  # 依赖的其他工具名称
    changelog: str = ""


# ---------------------------------------------------------------------------
# BaseTool — 增强版工具基类
# ---------------------------------------------------------------------------

class BaseTool(ABC):
    """增强版工具基类

    所有 LLM 可调用的工具均继承此类：
    - meta 属性提供版本和分类信息
    - name / description / parameters / execute() 为标准接口
    - session_store 属性由 Agent 注入
    """

    meta: ToolMeta  # 子类必须声明

    def __init__(self):
        self._session_store = None

    @property
    def name(self) -> str:
        return self.meta.name

    @property
    def description(self) -> str:
        return self.meta.description

    @property
    @abstractmethod
    def parameters(self) -> List[ToolParameter]:
        """工具参数列表（子类必须实现）"""
        pass

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        """执行工具（子类必须实现）"""
        pass

    @property
    def session_store(self):
        """获取会话级数据仓库（由 Agent 注入）"""
        return self._session_store

    @session_store.setter
    def session_store(self, store):
        """注入 SessionStore 实例"""
        self._session_store = store

    def health_check(self) -> tuple:
        """检查工具是否可用（子类可覆盖）

        用于启动时验证外部依赖（API 密钥、数据库连接等）是否就绪。

        Returns:
            (bool, str): (是否可用, 不可用原因/空字符串)
        """
        return True, ""

    def to_openai_function(self) -> Dict[str, Any]:
        """转换为 OpenAI Function Calling 格式"""
        properties = {}
        required = []
        for p in self.parameters:
            prop = {"type": p.type, "description": p.description}
            if p.enum:
                prop["enum"] = p.enum
            properties[p.name] = prop
            if p.required:
                required.append(p.name)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


# ---------------------------------------------------------------------------
# ToolHandle — 统一工具调用适配层
# ---------------------------------------------------------------------------

class ToolHandle:
    """统一工具句柄，隐藏 Track A (@tool) / Track B (BaseTool) 差异

    NodeFactory 和其他调用方通过 ToolHandle.invoke() 统一调用工具，
    返回类型统一为 ToolResult，无需关心工具属于哪条 Track。
    """

    def __init__(self, tool, name: str, category: str = "", tags: list = None):
        """
        Args:
            tool: 原始工具实例（BaseTool 子类或 LangChain @tool 实例）
            name: 工具名称
            category: 工具分类
            tags: 工具标签列表
        """
        self._tool = tool
        self._name = name
        self._category = category
        self._tags = tags or []
        self._is_base_tool = isinstance(tool, BaseTool)

    @property
    def name(self) -> str:
        return self._name

    @property
    def category(self) -> str:
        return self._category

    @property
    def tags(self) -> list:
        return self._tags

    @property
    def raw(self):
        """访问原始工具对象（特殊场景使用，如 SessionStore 注入）"""
        return self._tool

    @property
    def is_base_tool(self) -> bool:
        """是否为 Track B BaseTool 工具"""
        return self._is_base_tool

    @classmethod
    def from_base_tool(cls, tool: BaseTool) -> "ToolHandle":
        """从 BaseTool 子类创建 ToolHandle"""
        meta = getattr(tool, 'meta', None)
        category = getattr(meta, 'category', '') if meta else ''
        name = getattr(tool, 'name', tool.__class__.__name__)
        return cls(tool=tool, name=name, category=category)

    @classmethod
    def from_native_tool(cls, tool) -> "ToolHandle":
        """从 LangChain @tool 原生工具创建 ToolHandle"""
        name = getattr(tool, 'name', str(tool))
        # 优先读取 StructuredTool 内置 metadata 字段（pydantic 字段，新版 langchain_core 要求），
        # fallback 到旧式 tool_metadata 属性（向后兼容旧环境）
        metadata = getattr(tool, 'metadata', None)
        if metadata is None:
            metadata = getattr(tool, 'tool_metadata', {}) or {}
        category = metadata.get('category', 'native')
        tags = metadata.get('tags', [])
        return cls(tool=tool, name=name, category=category, tags=tags)

    def invoke(self, **kwargs) -> ToolResult:
        """统一调用接口，返回 ToolResult

        Track B (BaseTool): 调用 execute(**kwargs) → ToolResult
        Track A (@tool): 调用 invoke(dict) → str → 包装为 ToolResult
        """
        if self._is_base_tool:
            return self._tool.execute(**kwargs)
        else:
            # @tool 使用 LangChain invoke 接口
            try:
                result = self._tool.invoke(kwargs)
                if isinstance(result, ToolResult):
                    return result
                # 字符串/其他类型 → 包装为 ToolResult
                return ToolResult(
                    success=True,
                    message=str(result) if result else "执行成功",
                    data={"content": result} if result else None,
                )
            except Exception as e:
                return ToolResult(
                    success=False,
                    message=f"工具 {self._name} 执行失败",
                    error=str(e),
                )

    def __repr__(self) -> str:
        track = "B" if self._is_base_tool else "A"
        return f"ToolHandle(name={self._name!r}, track={track}, category={self._category!r})"

