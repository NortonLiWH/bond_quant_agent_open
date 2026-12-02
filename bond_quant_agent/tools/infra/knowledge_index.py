# -*- coding: utf-8 -*-
"""认知导图检索工具（只读，Phase 1）

按四个顶层入口检索认知导图：
- work_layer：工作单元（StateGraph / Tool / MCP）与工作流静态定义
- database：数据库存储分区
- factor_library：因子库
- knowledge_internal：知识库（内部，含分析框架/金融知识/决策规则/未归类）

只读：不写知识库、不写准则、不写规则、不写因子库、不写数据库。
"""

from langchain_core.tools import tool
from pydantic import Field

_MAX_CONTENT_CHARS = 8000


def _format_items(items) -> str:
    lines = []
    for item in items:
        tags = item.get("subcategory") or ""
        tag_part = f"［{tags}］" if tags else ""
        lines.append(f"- {item.get('id')}｜{item.get('title')}{tag_part}：{item.get('summary') or '（无摘要）'}")
    return "\n".join(lines) if lines else "（无匹配条目）"


@tool
def knowledge_index(
    category: str = Field(
        description=(
            "顶层入口：work_layer=工作层，database=数据库，"
            "factor_library=因子库，knowledge_internal=知识库（内部）"
        ),
    ),
    subcategory: str = Field(
        default="",
        description=(
            "二层子类（可选）：work_layer 可用 stategraph/atomic_tool/mcp/workflow；"
            "knowledge_internal 可用 analysis_framework/finance_knowledge/decision_rule/unclassified；"
            "factor_library 可用 native/alpha158"
        ),
    ),
    action: str = Field(
        default="get",
        description="操作：get=按 entry_id 取详情（目录已含全部条目，优先用它）；search 仅兜底",
    ),
    query: str = Field(default="", description="search 用的关键词/标签"),
    entry_id: str = Field(default="", description="get 用的条目：目录中的标题、短名或 id 均可"),
    limit: int = Field(default=20, description="search 返回的最大条数，默认 20"),
) -> str:
    """按认知目录取单条详情。

    认知目录已在上下文里完整列出所有条目的「标题｜一句话」；
    通常直接从目录选定标题/短名，调用 get 取详细说明/正文即可。
    search 仅作为兜底：因子库定位或目录异常时使用。
    """
    from bond_quant_agent.memory.knowledge_service import get_knowledge_service

    service = get_knowledge_service()
    if service is None:
        return "❌ 认知导图尚未初始化（请重启 Agent 后重试）。"

    action = (action or "get").strip().lower()

    if action == "search":
        result = service.search(category, query=query, subcategory=subcategory, limit=limit)
        if not result.get("success"):
            return f"❌ {result.get('error')}"
        header = (
            f"🔎 {result['title']}｜关键词「{result.get('query', '')}」"
            f"（命中 {result['total']} 条，返回 {result['returned']} 条）"
        )
        body = _format_items(result.get("items", []))
        return f"{header}\n{body}"

    if action == "get":
        result = service.get(entry_id)
        if not result.get("success"):
            return f"❌ {result.get('error')}"
        entry = result["entry"]
        content = entry.get("content") or entry.get("summary") or ""
        if len(content) > _MAX_CONTENT_CHARS:
            content = content[: _MAX_CONTENT_CHARS - 1] + "…"
        return (
            f"📄 {entry.get('title', '')}\n"
            f"id：{entry.get('id', '')}\n"
            f"子类：{entry.get('subcategory') or '-'}\n"
            f"来源：{entry.get('source_type', 'base')}\n\n"
            f"{content}"
        )

    return f"❌ 未知操作：{action}（可选值：get / search）"


knowledge_index.metadata = {"category": "infra", "tags": ["knowledge", "map", "readonly"]}
