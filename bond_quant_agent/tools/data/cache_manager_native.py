# -*- coding: utf-8 -*-
"""
数据目录管理工具（LangChain 原生 @tool 版本）

管理 temporal_data/raw/ 目录下的 CSV 文件，
提供统计和清理功能，供 LLM Agent 调用。

v3.0.0：迁移为 LangChain 原生 @tool，替代旧版 CacheManagerTool（BaseTool 继承）。
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool
from pydantic import Field

from bond_quant_agent.core.config import global_config


def _get_data_dirs():
    """获取受管理的数据目录"""
    return {
        "raw": global_config.DATA_RAW_DIR,
    }


def _get_cache_stats() -> dict:
    """获取各数据目录统计信息"""
    result = {}
    total_files = 0
    total_size = 0
    all_mtimes = []

    for label, dir_path in _get_data_dirs().items():
        if not dir_path.exists():
            result[label] = {"file_count": 0, "total_size_kb": 0}
            continue
        csv_files = list(dir_path.glob("*.csv"))
        size = sum(f.stat().st_size for f in csv_files)
        mtimes = [datetime.fromtimestamp(f.stat().st_mtime) for f in csv_files]
        result[label] = {
            "file_count": len(csv_files),
            "total_size_kb": round(size / 1024, 2),
            "oldest_file": min(mtimes).strftime("%Y-%m-%d %H:%M") if mtimes else "N/A",
            "newest_file": max(mtimes).strftime("%Y-%m-%d %H:%M") if mtimes else "N/A",
        }
        total_files += len(csv_files)
        total_size += size
        all_mtimes.extend(mtimes)

    result["total"] = {
        "file_count": total_files,
        "total_size_kb": round(total_size / 1024, 2),
        "oldest_file": min(all_mtimes).strftime("%Y-%m-%d %H:%M") if all_mtimes else "N/A",
        "newest_file": max(all_mtimes).strftime("%Y-%m-%d %H:%M") if all_mtimes else "N/A",
    }
    return result


@tool
def cache_manager(
    action: str = Field(description='操作类型："stats" 查看统计，"clean" 清理过期文件'),
    max_age_days: Optional[int] = Field(default=7, description="清理时使用：清理超过此天数的文件，默认 7 天"),
) -> str:
    """管理 temporal_data/raw/ 目录中的 CSV 文件。支持两种操作：
    1) stats - 查看各目录统计信息（文件数量、总大小、最旧和最新文件日期）；
    2) clean - 清理超过指定天数的过期文件。"""

    if action not in ("stats", "clean"):
        return '执行失败：action 参数必须是 "stats" 或 "clean"'

    try:
        if action == "stats":
            stats = _get_cache_stats()
            total = stats.get("total", {})
            if total.get("file_count", 0) == 0:
                return "执行成功：数据目录为空，暂无 CSV 文件"
            lines = [
                f"执行成功：数据目录共 {total['file_count']} 个 CSV 文件，"
                f"总大小 {total['total_size_kb']} KB，"
                f"最旧 {total['oldest_file']}，最新 {total['newest_file']}"
            ]
            for label, info in stats.items():
                if label == "total":
                    continue
                lines.append(f"\n  [{label}] {info['file_count']} 个文件，{info['total_size_kb']} KB")
            return "\n".join(lines)

        else:  # clean
            cleaned = 0
            now = datetime.now()
            for dir_path in _get_data_dirs().values():
                if not dir_path.exists():
                    continue
                for f in dir_path.glob("*.csv"):
                    file_age = (now - datetime.fromtimestamp(f.stat().st_mtime)).days
                    if file_age > max_age_days:
                        f.unlink()
                        cleaned += 1

            remaining = sum(
                len(list(d.glob("*.csv")))
                for d in _get_data_dirs().values()
                if d.exists()
            )

            if cleaned == 0:
                return f"执行成功：没有超过 {max_age_days} 天的过期文件需要清理（当前剩余 {remaining} 个文件）"
            return f"执行成功：已清理 {cleaned} 个超过 {max_age_days} 天的过期文件，剩余 {remaining} 个文件"

    except Exception as e:
        return f"执行失败：数据目录管理操作失败：{e}"


cache_manager.metadata = {"category": "data", "tags": ["cache", "session"]}
