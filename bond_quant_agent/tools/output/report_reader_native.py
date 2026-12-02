# -*- coding: utf-8 -*-
"""
报告读取工具（LangChain 原生 @tool 版本）

允许 LLM 读取之前生成的报告文件（按「报告类型/债券代码」两级子目录组织），
支持列出所有可用报告和读取指定报告的内容。

v3.0.0：迁移为 LangChain 原生 @tool，替代旧版 ReportReaderTool（BaseTool 继承）。
2026-09-11：适配报告库「类型/代码」两级子目录结构（rglob 全库扫描），
filename 支持相对路径（因子分析/260205/因子分析_260205_30min_20260826.md）
或纯文件名（因子分析_260205_30min_20260826.md，全库唯一自动定位）。
2026-09-28：报告库按工作流产出分区为多根目录——分析类报告在 Database/reports/，
模型类报告在 Database/models/reports/（相对路径带 models/ 前缀），本工具双库扫描。
"""

import re as _re
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool
from pydantic import Field

# 报告库根目录（按工作流产出分区）
#   分析类报告 → Database/reports/（相对路径无前缀）
#   模型类报告 → Database/models/reports/（相对路径带 models/ 前缀）
_ROOT = Path(__file__).parent.parent.parent.parent
_REPORTS_ROOTS = [
    ("", _ROOT / "Database" / "reports"),
    ("models/", _ROOT / "Database" / "models" / "reports"),
]


def _all_reports() -> list:
    """全库扫描报告文件（多根目录 + 类型/代码两级子目录），按相对路径排序"""
    files = []
    for _label, root in _REPORTS_ROOTS:
        if not root.exists():
            continue
        files.extend(p for p in root.rglob("*.md") if p.parent != root)
    return sorted(files, key=_rel)


def _rel(p: Path) -> str:
    """相对报告库根目录的 POSIX 路径（模型报告带 models/ 前缀）"""
    for label, root in _REPORTS_ROOTS:
        try:
            return label + p.relative_to(root).as_posix()
        except ValueError:
            continue
    return p.as_posix()


def _line(p: Path) -> str:
    mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return f"  📄 {_rel(p)}（{mtime}，{p.stat().st_size} 字节）"


def _by_rel(name: str) -> Optional[Path]:
    """按相对路径定位报告（模型报告支持 models/ 前缀）"""
    if name.startswith("models/"):
        return _REPORTS_ROOTS[1][1] / name[len("models/"):]
    return _REPORTS_ROOTS[0][1] / name


@tool
def report_reader(
    filename: Optional[str] = Field(
        default=None,
        description=(
            "要读取的报告，支持两种写法：①相对路径（如 '因子分析/260205/因子分析_260205_30min_20260826.md'，"
            "模型报告带 models/ 前缀，从列表中原样复制）；②纯文件名（如 '因子分析_260205_30min_20260826.md'，"
            "全库自动定位）。不传此参数则列出所有可用报告。"
        ),
    ),
) -> str:
    """读取之前生成的报告文件（Markdown 格式）。当你需要回顾之前的技术分析报告、操作建议等历史报告内容时使用此工具。
    报告库按「报告类型/债券代码」两级子目录组织（分析类报告在 Database/reports/，模型类报告在 Database/models/reports/）。
    **重要：不要猜测文件名！** 使用步骤：
    1. 先不传 filename 参数，列出所有可用报告（带相对路径）；
    2. 从返回的文件列表中**原样复制**确切的相对路径或文件名；
    3. 将其作为 filename 参数传入读取完整内容。"""

    if not any(root.exists() for _label, root in _REPORTS_ROOTS):
        return f"执行失败：报告目录不存在：{[str(r) for _l, r in _REPORTS_ROOTS]}"

    # ---------- 模式1：列出所有报告 ----------
    if not filename:
        reports = _all_reports()
        if not reports:
            return "执行成功：报告目录为空，没有找到任何报告文件。"

        lines = [f"执行成功：找到 {len(reports)} 个报告文件\n\n📂 可用报告（类型/代码/文件名）："]
        lines.extend(_line(r) for r in reports)
        lines.append("\n💡 如需读取某个报告，请从列表中复制其路径或文件名，作为 filename 参数重新调用此工具。")
        return "\n".join(lines)

    # ---------- 模式2：读取指定报告 ----------
    name = filename.strip().replace("\\", "/").lstrip("/")
    note = ""
    # ① 按相对路径直接定位（模型报告支持 models/ 前缀）
    report_path = _by_rel(name)
    if not report_path.exists():
        report_path = None
    # ② 纯文件名 → 全库按名定位（文件名全库唯一）
    if report_path is None and "/" not in name:
        hits = [p for p in _all_reports() if p.name == name]
        if hits:
            report_path = hits[0]
    # ③ 模糊匹配（子串，全库）
    if report_path is None:
        candidates = [p for p in _all_reports() if name in _rel(p)]
        # ④ 日期兜底（取 8 位日期在全库匹配，按时间倒序取最新）
        if not candidates:
            date_match = _re.search(r"(\d{8})", name)
            if date_match:
                candidates = sorted(
                    (p for p in _all_reports() if date_match.group(1) in p.name),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
        if candidates:
            report_path = candidates[0]
            note = f"\n（精确名未命中，已按模糊匹配定位：{_rel(report_path)}）"
        else:
            available = _all_reports()
            available_list = "\n".join(_line(r) for r in available[:40])
            more = f"\n  …（其余 {len(available) - 40} 份略）" if len(available) > 40 else ""
            return (
                f"执行失败：报告 '{filename}' 未找到。\n"
                f"当前可用的报告如下（请从列表中复制确切的路径或文件名重新调用）：\n"
                f"{available_list}{more}"
            )

    try:
        content = report_path.read_text(encoding="utf-8")
        return (
            f"执行成功：成功读取报告：{_rel(report_path)}{note}\n\n"
            f"【文档内容】（共 {len(content)} 字符）\n{content}"
        )
    except Exception as e:
        return f"执行失败：读取报告文件失败：{e}"


report_reader.metadata = {"category": "output", "tags": ["file", "report", "read"]}