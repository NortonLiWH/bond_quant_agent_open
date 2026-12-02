# -*- coding: utf-8 -*-
"""
森浦 qeubee MCP 桥接层（远端工具轨）

背景：
- 森浦 qeubee 通过 Streamable HTTP 提供 MCP 服务（服务名 sumscope-data），
  当前账号暴露 7 个通用数据网关工具（apiSearch / getApiDetail / queryData 等）；
- langchain-mcp-adapters 生成的工具只有异步接口（StructuredTool(coroutine=...)），
  而本项目 Agent 走同步 .invoke() / .stream()，因此在此统一做同步桥接；
- 未配置密钥、依赖缺失或连接失败时返回空工具列表 + 原因，由组合根降级，
  不阻断 Agent 启动。

工具命名：qeubee_<远端名>；metadata.category = "mcp"，供 CLI 分类统计。
"""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Tuple

from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool

_SERVER_NAME = "sumscope-data"
_URL = "https://data-api.qeubee.cn/sumscope/common/mcp/stream"
_ENV_KEY = "QEUBEE_MCP_ACCESS_KEY"
_NAME_PREFIX = "qeubee_"

# 连接（握手 + 工具列表）与单次调用的超时（秒）
_CONNECT_TIMEOUT = 20.0
_CALL_TIMEOUT = 45.0

# 单次返回最大字符数（防止 5000 行结果撑爆上下文）
_MAX_OUTPUT_CHARS = 8000

# 阶段 1 暂不注册的工具：qbApiCall 需管理员授权，且属于绕过接口目录的透传通道
_EXCLUDED_TOOLS = {"qbApiCall"}

# 专用单线程执行器：每个调用在独立线程里跑 asyncio.run，
# 避免与 Streamlit / LangGraph 的事件循环冲突
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qeubee-mcp")


def _sanitize(text: str) -> str:
    """脱敏：任何错误文本中如出现密钥，统一替换为 ***"""
    key = os.environ.get(_ENV_KEY, "").strip()
    return text.replace(key, "***") if key else text


def _run_async(coro, timeout: float):
    """在独立线程中执行协程并等待结果（同步桥）"""
    future = _EXECUTOR.submit(lambda: asyncio.run(asyncio.wait_for(coro, timeout)))
    return future.result(timeout=timeout + 5)


def _to_text(result: Any) -> str:
    """把 MCP 返回（content blocks / ToolMessage / 字符串）统一转为文本"""
    if isinstance(result, ToolMessage):
        result = result.content
    # 适配器 response_format="content_and_artifact" 返回 (content, artifact) 二元组
    if isinstance(result, tuple):
        return _to_text(result[0]) if result else ""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts: List[str] = []
        for block in result:
            if isinstance(block, dict):
                parts.append(block.get("text") or block.get("content") or str(block))
            else:
                parts.append(getattr(block, "text", None) or str(block))
        return "\n".join(parts)
    return str(result)


def _make_sync_tool(remote_tool: Any) -> StructuredTool:
    """把单个远端 MCP 工具包装为同步 LangChain 工具"""
    remote_name = remote_tool.name

    def _call(**kwargs: Any) -> str:
        try:
            raw = _run_async(remote_tool.coroutine(**kwargs), _CALL_TIMEOUT)
            text = _to_text(raw)
            if len(text) > _MAX_OUTPUT_CHARS:
                return text[:_MAX_OUTPUT_CHARS] + f"\n…（结果已截断，共 {len(text)} 字符）"
            return text
        except Exception as e:  # noqa: BLE001
            return _sanitize(
                f"森浦数据源暂不可用（{type(e).__name__}: {e}）。"
                "可改用 DM 数据源；若为参数错误，请先调用 qeubee_getApiDetail 查看参数名。"
            )

    description = (
        f"【数据源·森浦qeubee】{(remote_tool.description or '').strip()}\n"
        "使用边界：仅在用户点名森浦/qeubee，或 DM 数据源无法覆盖该字段时使用；"
        "取数顺序为 qeubee_apiSearch/listAvailableApis → qeubee_getApiDetail → qeubee_queryData，"
        "禁止猜测参数名；同一参数不重复调用。"
    )

    return StructuredTool(
        name=f"{_NAME_PREFIX}{remote_name}",
        description=description,
        args_schema=remote_tool.args_schema,
        func=_call,
        metadata={"category": "mcp", "tags": ["mcp", "qeubee"]},
    )


def load_qeubee_tools() -> Tuple[List[StructuredTool], str]:
    """加载森浦 qeubee MCP 工具（同步接口）

    Returns:
        (tools, status)：
        - 成功：tools 为同步 LangChain 工具列表，status 为接入摘要；
        - 失败：tools 为空列表，status 为不可用原因（调用方按降级处理）。
    """
    key = os.environ.get(_ENV_KEY, "").strip()
    if not key:
        return [], "未配置 QEUBEE_MCP_ACCESS_KEY"

    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except Exception as e:  # noqa: BLE001
        return [], _sanitize(f"未安装 langchain-mcp-adapters（{type(e).__name__}: {e}）")

    client = MultiServerMCPClient(
        {
            _SERVER_NAME: {
                "transport": "streamable_http",
                "url": _URL,
                "headers": {"X-Access-Key": key},
                "timeout": _CONNECT_TIMEOUT,
            }
        }
    )

    try:
        remote_tools = _run_async(client.get_tools(server_name=_SERVER_NAME), _CONNECT_TIMEOUT)
    except Exception as e:  # noqa: BLE001
        return [], _sanitize(f"连接失败（{type(e).__name__}: {e}）")

    usable = [t for t in remote_tools if t.name not in _EXCLUDED_TOOLS]
    tools = [_make_sync_tool(t) for t in usable]

    status = f"已接入 {len(tools)} 个工具"
    if len(usable) < len(remote_tools):
        status += f"（{', '.join(sorted(_EXCLUDED_TOOLS))} 需管理员授权，暂不注册）"
    return tools, status
