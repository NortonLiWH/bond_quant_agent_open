# -*- coding: utf-8 -*-
"""
CSV 数据导出工具（LangChain 原生 @tool 版本，闭包工厂注入 SessionStore）

提供将数据写入 CSV 文件的功能，供 LLM Agent 调用。

v3.0.0：迁移为 LangChain 原生 @tool，替代旧版 CSVWriterTool（BaseTool 继承）。
v3.1.0：新增 data_tag 参数，支持从 SessionStore 直接读取完整 DataFrame，
        避免 LLM 在 Function Calling 中截断大数据集。
v3.2.0：改为闭包工厂模式，新增 make_csv_writer(store) 工厂函数，
        通过闭包捕获 SessionStore，消灭模块级全局可变状态。
        保留 set_csv_writer_session_store() 与模块级 csv_writer 用于向后兼容。
"""

import csv
import os
from pathlib import Path
from typing import Any, Optional

from langchain_core.tools import tool
from pydantic import Field

from bond_quant_agent.tools.session_store import SessionStore


# 模块级 SessionStore 引用（仅向后兼容，新代码应使用 make_csv_writer）
_session_store: Optional[SessionStore] = None


def set_csv_writer_session_store(store: SessionStore) -> None:
    """注入 SessionStore 实例给模块级 csv_writer（由 subsystems.py 调用）

    .. deprecated:: v3.2.0
        推荐使用 ``make_csv_writer(store)`` 创建闭包工具实例，
        避免模块级全局可变状态。此函数保留用于过渡期兼容，最终将被移除。
    """
    global _session_store
    _session_store = store


def _do_csv_writer(
    store: Optional[SessionStore],
    data: Any,
    file_path: str,
    encoding: Optional[str],
    data_tag: Optional[str],
) -> str:
    """csv_writer 的共享业务逻辑

    闭包工厂版本与模块级向后兼容版本共用此实现，
    仅 ``store`` 来源不同（闭包捕获 vs 模块级全局）。
    """
    import pandas as pd

    # 优先从 SessionStore 读取数据（避免 LLM 截断大数据集）
    if data_tag and store is not None:
        try:
            df = store.get(data_tag)
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                return f"执行失败：SessionStore 中 tag='{data_tag}' 的数据为空或不存在"
            abs_path = str(Path(file_path).resolve())
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(abs_path, index=False, encoding=encoding)
            row_count, col_count = len(df), len(df.columns)
            return (
                f"执行成功：已从 SessionStore (tag='{data_tag}') 导出完整数据到 CSV\n\n"
                f"文件路径：{abs_path}\n"
                f"行数：{row_count}\n"
                f"列数：{col_count}\n"
                f"编码：{encoding}\n"
                f"文件大小：{round(os.path.getsize(abs_path) / 1024, 2)} KB"
            )
        except Exception as e:
            return f"执行失败：从 SessionStore 读取 tag='{data_tag}' 失败：{e}"

    if not data:
        return "执行失败：data 和 data_tag 至少提供一个"
    if not file_path:
        return "执行失败：file_path 参数不能为空"

    try:
        output_path = Path(file_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path = str(output_path.resolve())

        if isinstance(data, list) and len(data) > 0:
            if isinstance(data[0], dict):
                df = pd.DataFrame(data)
                df.to_csv(abs_path, index=False, encoding=encoding)
                row_count, col_count = len(df), len(df.columns)
            elif isinstance(data[0], (list, tuple)):
                with open(abs_path, 'w', newline='', encoding=encoding) as f:
                    writer = csv.writer(f)
                    writer.writerows(data)
                row_count = len(data) - 1
                col_count = len(data[0]) if data else 0
            else:
                return f"执行失败：不支持的数据类型：{type(data[0])}。请使用字典列表或二维列表。"
        elif isinstance(data, dict):
            df = pd.DataFrame([data])
            df.to_csv(abs_path, index=False, encoding=encoding)
            row_count, col_count = 1, len(df.columns)
        else:
            return f"执行失败：不支持的数据类型：{type(data)}。请使用字典列表、二维列表或单个字典。"

        return (
            f"执行成功：数据已成功写入 CSV 文件\n\n"
            f"文件路径：{abs_path}\n"
            f"行数：{row_count}\n"
            f"列数：{col_count}\n"
            f"编码：{encoding}\n"
            f"文件大小：{round(os.path.getsize(abs_path) / 1024, 2)} KB"
        )
    except Exception as e:
        return f"执行失败：写入 CSV 文件失败：{e}"


def make_csv_writer(store: SessionStore):
    """创建 csv_writer 工具实例（闭包工厂）

    通过闭包捕获 SessionStore 实例，无全局可变状态。
    新代码应使用此函数创建工具实例并注册到 ToolRegistry。

    Args:
        store: SessionStore 实例

    Returns:
        LangChain @tool 工具实例（name 为 ``csv_writer``）
    """

    @tool
    def csv_writer(
        data: Any = Field(
            default=None,
            description="要写入的数据，格式为字典列表（每个字典是一行）或二维列表（第一行为表头）。"
                        "如果提供了 data_tag，则此参数可省略。"
        ),
        file_path: str = Field(description="输出的 CSV 文件路径（例如：temporal_data/output.csv）。如果目录不存在会自动创建。"),
        encoding: Optional[str] = Field(default="utf-8-sig", description="文件编码（默认：utf-8-sig，Excel 友好）。可选：utf-8, gbk, utf-8-sig"),
        data_tag: Optional[str] = Field(
            default=None,
            description="SessionStore 中的数据 tag。如果提供，将直接从 SessionStore 读取完整 DataFrame 写入 CSV，"
                        "无需手动传递 data 参数。优先级：data_tag > data。"
                        "常见 tag 示例：'2600002:30min:bond_kline'（债券K线）、'2600002:30min:bond_kline:cleaned'（清洗后）。"
                        "调用 session_store(action='list') 可查看所有可用 tag。",
        ),
    ) -> str:
        """将数据导出为 CSV 文件。支持直接传入 data 或通过 data_tag 从 SessionStore 读取完整数据。"""
        return _do_csv_writer(store, data, file_path, encoding, data_tag)

    csv_writer.metadata = {"category": "output", "tags": ["file", "export", "csv"]}
    return csv_writer


# 工厂函数标识：discover_all_tools 据此识别并调用 make_csv_writer(store)
make_csv_writer._IS_TOOL_FACTORY = True


# 向后兼容：模块级 csv_writer 实例（使用全局 _session_store）
# 新代码应使用 make_csv_writer(store) 创建独立实例
@tool
def csv_writer(
    data: Any = Field(
        default=None,
        description="要写入的数据，格式为字典列表（每个字典是一行）或二维列表（第一行为表头）。"
                    "如果提供了 data_tag，则此参数可省略。"
    ),
    file_path: str = Field(description="输出的 CSV 文件路径（例如：temporal_data/output.csv）。如果目录不存在会自动创建。"),
    encoding: Optional[str] = Field(default="utf-8-sig", description="文件编码（默认：utf-8-sig，Excel 友好）。可选：utf-8, gbk, utf-8-sig"),
    data_tag: Optional[str] = Field(
        default=None,
        description="SessionStore 中的数据 tag。如果提供，将直接从 SessionStore 读取完整 DataFrame 写入 CSV，"
                    "无需手动传递 data 参数。优先级：data_tag > data。"
                    "常见 tag 示例：'2600002:30min:bond_kline'（债券K线）、'2600002:30min:bond_kline:cleaned'（清洗后）。"
                    "调用 session_store(action='list') 可查看所有可用 tag。",
    ),
) -> str:
    """将数据导出为 CSV 文件（向后兼容版本，使用模块级 SessionStore）。

    推荐使用 ``make_csv_writer(store)`` 创建独立实例以避免全局可变状态。
    支持直接传入 data 或通过 data_tag 从 SessionStore 读取完整数据。
    """
    return _do_csv_writer(_session_store, data, file_path, encoding, data_tag)


csv_writer.metadata = {"category": "output", "tags": ["file", "export", "csv"]}
