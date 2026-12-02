# -*- coding: utf-8 -*-
"""
当前时间查询工具（LangChain 原生 @tool 版本）

供 LLM 主动调用获取当前系统日期和时间，避免日期推理错误。

v3.0.0：迁移为 LangChain 原生 @tool，替代旧版 CurrentTimeTool（BaseTool 继承）。
"""

from datetime import datetime

from langchain_core.tools import tool


@tool
def get_current_time() -> str:
    """获取当前系统日期和时间。当你需要知道"今天"的准确日期时使用。
    返回当前日期（YYYY-MM-DD）、时间（HH:MM:SS）、星期几。"""
    now = datetime.now()
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return (
        f"日期：{now.strftime('%Y-%m-%d')}，"
        f"时间：{now.strftime('%H:%M:%S')}，"
        f"星期：{weekdays[now.weekday()]}"
    )


get_current_time.metadata = {"category": "market", "tags": ["time", "utility"]}
