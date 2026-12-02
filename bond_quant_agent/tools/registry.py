# -*- coding: utf-8 -*-
"""
工具注册中心

统一管理所有工具实例（BaseTool 类 + @tool 原生工具 + 工作流工具），
支持按名称查询，为 StateGraph 和 LLM 提供统一的工具获取入口。

v2.5.0 更新：
- 内部存储 ToolHandle 包装，统一 Track A / Track B 调用接口
- get() 返回 ToolHandle，get_raw() 返回原始对象
"""

from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from bond_quant_agent.tools.base import BaseTool, ToolHandle


class ToolRegistry:
    """工具注册中心
    
    统一存储所有工具（BaseTool 子类、@tool 原生工具、工作流工具），
    Agent 和 StateGraph 均通过此中心获取工具实例。
    
    内部存储 ToolHandle 包装，调用方通过 get() 获取 ToolHandle，
    通过 ToolHandle.invoke() 统一调用，无需关心工具属于哪条 Track。
    """

    def __init__(self):
        # name -> ToolHandle 实例
        self._tools: Dict[str, Any] = {}
        # name -> 原始工具对象（供特殊场景访问，如 SessionStore 注入）
        self._raw_tools: Dict[str, Any] = {}

    def register(self, tool: "BaseTool") -> None:
        """注册项目 BaseTool 实例，检查 name 冲突
        
        内部存储 ToolHandle.from_base_tool(tool) 包装。
        """
        from bond_quant_agent.tools.base import ToolHandle
        
        name = tool.name
        if name in self._tools:
            existing = self._raw_tools[name]
            raise ValueError(
                f"工具名称冲突：'{name}' 已注册为 "
                f"{type(existing).__name__}，无法再注册 {type(tool).__name__}"
            )
        handle = ToolHandle.from_base_tool(tool)
        self._tools[name] = handle
        self._raw_tools[name] = tool

    def register_native(self, tool) -> None:
        """注册 LangChain @tool 原生工具或工作流工具，检查 name 冲突
        
        内部存储 ToolHandle.from_native_tool(tool) 包装。
        """
        from bond_quant_agent.tools.base import ToolHandle
        
        name = tool.name
        if name in self._tools:
            existing = self._raw_tools[name]
            raise ValueError(
                f"工具名称冲突：'{name}' 已注册为 "
                f"{type(existing).__name__}，无法再注册 {type(tool).__name__}"
            )
        handle = ToolHandle.from_native_tool(tool)
        self._tools[name] = handle
        self._raw_tools[name] = tool

    def get(self, name: str) -> Optional["ToolHandle"]:
        """按名称获取 ToolHandle 实例
        
        Returns:
            ToolHandle 实例，或 None（未找到时）
        """
        return self._tools.get(name)

    def get_raw(self, name: str) -> Optional[Any]:
        """按名称获取原始工具对象（特殊场景使用）
        
        用于需要访问 BaseTool.session_store 等实例属性的场景。
        日常调用应使用 get() + ToolHandle.invoke()。
        """
        return self._raw_tools.get(name)

    def get_by_category(self, category: str) -> List["ToolHandle"]:
        """按分类获取工具列表（兼容 BaseTool 和 @tool）"""
        result = []
        for handle in self._tools.values():
            if handle.category == category:
                result.append(handle)
        return result

    def get_by_tags(self, tags: set) -> List["ToolHandle"]:
        """按标签查询工具（包含任一标签即返回）

        Args:
            tags: 标签集合，如 {"file", "export"}

        Returns:
            包含任一指定标签的 ToolHandle 列表
        """
        if not tags:
            return []
        result = []
        for handle in self._tools.values():
            if set(handle.tags) & tags:  # 交集非空
                result.append(handle)
        return result

    def categories(self) -> Dict[str, List[str]]:
        """返回分类摘要：{category: [tool_names]}

        Returns:
            字典，键为分类名，值为该分类下的工具名列表
        """
        result: Dict[str, List[str]] = {}
        for name, handle in self._tools.items():
            cat = handle.category or 'native'
            result.setdefault(cat, []).append(name)
        return result

    def get_all(self) -> List["ToolHandle"]:
        """获取全部 ToolHandle 列表"""
        return list(self._tools.values())

    def get_all_raw(self) -> List[Any]:
        """获取全部原始工具对象（特殊场景使用）"""
        return list(self._raw_tools.values())

    def names(self) -> List[str]:
        """获取所有已注册工具名称"""
        return list(self._tools.keys())

    def count(self) -> int:
        """已注册工具数量"""
        return len(self._tools)

    def category_counts(self) -> Dict[str, int]:
        """按分类统计工具数量（供启动时四层速览展示）

        分类名「工作流」仅指 Graph 单元（固定工作流）的入口工具（run_* 封装）；
        其余 category 为 native 的工具是 Tool 工作单元，显示为「原生」。
        两者不可混为一类。注意「工作流」本身是任务级总概念，不等于 Graph。
        """
        counts: Dict[str, int] = {}
        for handle in self._tools.values():
            cat = handle.category or 'native'
            if cat == 'native':
                cat = '工作流入口' if handle.name.startswith('run_') else '原生'
            counts[cat] = counts.get(cat, 0) + 1
        return counts
