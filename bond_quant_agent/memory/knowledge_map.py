# -*- coding: utf-8 -*-
"""认知导图生成（Phase 1，只读）

只读扫描四类来源，生成四个顶层入口的索引：

- 工作层：ToolRegistry（工作单元：StateGraph 入口 + Tool + MCP）
- 数据库：Database/ 下的存储分区目录
- 因子库：FactorRegistry（因子名称 + 说明）
- 知识库（内部）：knowledge.py + guidelines.py（只读解析）

约束（2026-11-21）：
- 不修改任何来源文件；导图是运行时生成物。
- 知识库内部保留「分析框架 / 金融知识 / 决策规则 / 未归类」四个子类；
  与现有「知识 + 准则」两部分不一致的情况保留，不强行改造。
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from bond_quant_agent.core.config import global_config

# 认知目录预算（字符）。2026-11-23 两层模型：目录 = L1 全量简单描述，
# 不再只放计数；按用户定标控制在约 4,000 字符（实测后校准）。
MAP_BUDGET_CHARS = 4000

CATEGORY_WORK_LAYER = "work_layer"
CATEGORY_DATABASE = "database"
CATEGORY_FACTOR_LIBRARY = "factor_library"
CATEGORY_KNOWLEDGE_INTERNAL = "knowledge_internal"

_REQUIRED_CATEGORIES = (
    CATEGORY_WORK_LAYER,
    CATEGORY_DATABASE,
    CATEGORY_FACTOR_LIBRARY,
    CATEGORY_KNOWLEDGE_INTERNAL,
)

_KNOWLEDGE_SUBCATEGORIES = (
    "analysis_framework",
    "finance_knowledge",
    "decision_rule",
    "unclassified",
)

# 数据库分区：目录名 -> (中文标题, 一句话说明)
_DATABASE_SECTIONS = {
    "factor_memory": ("因子记忆", "因子 IC 评估结论、名录与因子层"),
    "factor_analysis": ("分析快照", "因子分析明细快照与元数据"),
    "reports": ("分析报告", "分析类报告归档"),
    "models": ("模型与模型报告", "训练模型、配置与模型报告"),
    "o_layer": ("O 层原始数据", "原始行情落盘数据与覆盖索引"),
    "templates": ("报告模板", "分析报告模板"),
    "raw": ("本地数据输入", "用户准备的 CSV/Excel 数据文件"),
    "loop": ("循环模块", "循环配置、运行日志与待呈消息"),
}

_WORK_SUBCATEGORY_TITLES = {
    "workflow": "工作流静态定义（任务编排维度）",
    "stategraph": "StateGraph 工作单元",
    "atomic_tool": "Tool 工作单元",
    "mcp": "MCP 远端工具",
}


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S%z")


def _first_line(text: str) -> str:
    for line in (text or "").splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line
    return ""


def _truncate(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _slug(text: str) -> str:
    text = re.sub(r"[^\w\u4e00-\u9fff]+", "_", (text or "").strip())
    return text.strip("_")[:48] or "entry"


def _tags(domain: List[str], type_: List[str], unit: List[str], source: List[str]) -> Dict[str, List[str]]:
    return {"domain": domain, "type": type_, "unit": unit, "source": source}


def _entry(
    entry_id: str,
    category: str,
    subcategory: str,
    title: str,
    summary: str,
    content: str,
    tags: Dict[str, List[str]],
    source_type: str = "base",
) -> Dict[str, Any]:
    return {
        "id": entry_id,
        "category": category,
        "subcategory": subcategory,
        "title": title,
        "summary": _truncate(summary or _first_line(content), 100),
        "content": content,
        "tags": tags,
        "source_type": source_type,
    }


def _empty_category(title: str, error: str = "") -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "title": title,
        "count": 0,
        "subcategories": {},
        "entries": [],
        "hint": "",
    }
    if error:
        data["error"] = error
    return data


def _tool_description(handle: Any) -> str:
    """从 ToolHandle 的原始对象读取描述（Track A/B 双轨兼容）"""
    raw = getattr(handle, "raw", None)
    if raw is None:
        return ""
    desc = getattr(raw, "description", "") or ""
    if desc:
        return desc
    meta = getattr(raw, "meta", None)
    return getattr(meta, "description", "") or ""


def _build_work_layer(registry: Any) -> Dict[str, Any]:
    """工作层：工作单元（StateGraph 入口 / Tool / MCP）与工作流静态定义"""
    entries: List[Dict[str, Any]] = []
    sub_counts = {key: 0 for key in _WORK_SUBCATEGORY_TITLES}

    for handle in registry.get_all() if registry is not None else []:
        name = getattr(handle, "name", "") or ""
        if not name:
            continue
        # review_report 不再暴露给主 LLM/规划分区：审阅由 ReAct 之外的 ReviewLayer 统一执行
        if name == "review_report":
            continue
        category = getattr(handle, "category", "") or ""
        desc = _tool_description(handle)

        if name.startswith("run_"):
            sub = "stategraph"
            entry_id = f"work.stategraph.{name}"
            domain = ["tool", "workflow"]
        elif category == "mcp" or name.startswith("qeubee_"):
            sub = "mcp"
            entry_id = f"work.mcp.{name}"
            domain = ["tool", "mcp"]
        else:
            sub = "atomic_tool"
            entry_id = f"work.tool.{name}"
            domain = ["tool"]

        entries.append(
            _entry(
                entry_id=entry_id,
                category=CATEGORY_WORK_LAYER,
                subcategory=sub,
                title=name,
                summary=desc,
                content=desc or f"工作单元：{name}",
                tags=_tags(domain, ["capability"], ["general"], ["base"]),
            )
        )
        sub_counts[sub] += 1

    # 工作流静态定义（工作层·任务编排维度；不是工作单元）
    try:
        from bond_quant_agent.workflows.definitions.registry import (
            list_workflow_definitions,
        )

        for wf in list_workflow_definitions():
            entries.append(
                _entry(
                    entry_id=f"work.workflow.{_slug(wf.name)}",
                    category=CATEGORY_WORK_LAYER,
                    subcategory="workflow",
                    title=wf.name,
                    summary=wf.description,
                    content=(
                        f"{wf.title}；Graph 工具：{wf.graph_tool}；"
                        "由 load_workflow 返回工作流静态文本。"
                    ),
                    tags=_tags(["workflow"], ["orchestration"], ["general"], ["base"]),
                )
            )
            sub_counts["workflow"] += 1
    except Exception:  # noqa: BLE001 - 工作流定义缺失不阻断认知目录
        pass

    return {
        "title": "工作层",
        "count": len(entries),
        "subcategories": {
            key: {"title": _WORK_SUBCATEGORY_TITLES[key], "count": sub_counts[key]}
            for key in _WORK_SUBCATEGORY_TITLES
        },
        "entries": entries,
        "hint": "先按 StateGraph / Tool / MCP / 工作流静态定义分类，再按名称取说明；工作流由工作单元组合而成",
    }


def _build_database(database_dir: Optional[Path] = None) -> Dict[str, Any]:
    """数据库：按 Database/ 下的存储分区目录生成索引"""
    root = Path(database_dir) if database_dir is not None else (global_config.PROJECT_ROOT / "Database")
    entries: List[Dict[str, Any]] = []
    ignored = {"chat_history"}  # 旧会话目录，已迁移至 Sessionbase/，不再作为数据库分区展示

    candidates: List[Path] = []
    if root.exists():
        # 已知分区按业务顺序优先，未知分区按名称追加
        for name in _DATABASE_SECTIONS:
            path = root / name
            if path.is_dir():
                candidates.append(path)
        known = {path.name for path in candidates}
        for child in sorted(root.iterdir(), key=lambda p: p.name):
            if child.name in known or child.name in ignored:
                continue
            if child.name.startswith("_") or child.name == "__pycache__":
                continue
            if child.is_dir():
                candidates.append(child)

        for child in candidates:
            title, desc = _DATABASE_SECTIONS.get(child.name, (child.name, f"数据库分区：{child.name}"))
            try:
                children = [p for p in child.iterdir() if p.name != "__pycache__"]
                count = len(children)
            except OSError:
                count = 0
            entries.append(
                _entry(
                    entry_id=f"database.{child.name}",
                    category=CATEGORY_DATABASE,
                    subcategory="",
                    title=title,
                    summary=desc,
                    content=(
                        f"分区：{title}\n"
                        f"路径：Database/{child.name}\n"
                        f"顶层条目：{count}\n"
                        f"说明：{desc}"
                    ),
                    tags=_tags(["data"], ["storage"], ["general"], ["base"]),
                )
            )

    return {
        "title": "数据库",
        "count": len(entries),
        "subcategories": {},
        "entries": entries,
        "hint": "按分区查看目录用途；具体数据查询仍走 database 工具",
    }


def _build_factor_library(factor_registry: Any = None) -> Dict[str, Any]:
    """因子库：从 FactorRegistry 读取因子名称与说明"""
    if factor_registry is None:
        from Factorsbase.factors import discover_factors, FactorRegistry

        factor_registry = FactorRegistry()
        if not factor_registry.list_factor_names():
            discover_factors()

    names = factor_registry.list_factor_names()
    entries: List[Dict[str, Any]] = []
    sub_counts: Dict[str, int] = {}

    for name in names:
        factor = factor_registry.get_factor(name)
        meta = factor.get_meta() if factor is not None else None
        library = getattr(meta, "library", "") or "native"
        tier = getattr(meta, "tier", "") or ""
        layer = getattr(meta, "layer", "") or ""
        desc = getattr(meta, "description", "") or ""
        content = (
            f"因子：{name}\n"
            f"库：{library}\n"
            f"层级：{tier or '-'}\n"
            f"层：{layer or '-'}\n"
            f"说明：{desc or '暂无说明'}"
        )
        factor_entry = _entry(
            entry_id=f"factor.{name}",
            category=CATEGORY_FACTOR_LIBRARY,
            subcategory=library,
            title=name,
            summary=desc,
            content=content,
            tags=_tags(["factor"], ["capability"], ["general"], ["base"]),
        )
        short_name = name
        prefix = f"{library}_"
        if library and name.startswith(prefix):
            short_name = name[len(prefix):]
        factor_entry.update(
            {"library": library, "tier": tier, "layer": layer, "short_name": short_name}
        )
        entries.append(factor_entry)
        sub_counts[library] = sub_counts.get(library, 0) + 1

    return {
        "title": "因子库",
        "count": len(entries),
        "subcategories": {
            lib: {"title": lib, "count": count} for lib, count in sorted(sub_counts.items())
        },
        "entries": entries,
        "hint": "先按库列清单，再按因子名取说明；详细元数据仍由 factor_pool 返回",
    }


def _split_decision_logic(text: str) -> List[tuple]:
    """按 ## / ### 标题切分 DECISION_LOGIC（只读，不修改原文）"""
    sections: List[tuple] = []
    current_title = ""
    current_lines: List[str] = []

    def _flush() -> None:
        content = "\n".join(current_lines).strip()
        if current_title and content:
            sections.append((current_title, content))

    for line in (text or "").splitlines():
        if line.startswith("### "):
            _flush()
            current_title = line[4:].strip()
            current_lines = []
        elif line.startswith("## "):
            _flush()
            current_title = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    _flush()
    return sections


def _guideline_meta(title: str, index: int) -> tuple:
    """返回 (子类, 稳定 id, 领域标签)"""
    if "诊疗心智模型" in title:
        return "analysis_framework", "guideline.framework.overview", ["analysis"]
    mapping = {
        "1.": ("analysis_framework", "guideline.framework.01_inquiry", ["analysis"]),
        "2.": ("analysis_framework", "guideline.framework.02_kline", ["analysis", "kline"]),
        "3.": ("analysis_framework", "guideline.framework.03_factor", ["analysis", "factor"]),
        "4.": ("decision_rule", "guideline.rule.04_diagnosis", ["analysis", "trading"]),
        "5.": ("decision_rule", "guideline.rule.05_prescription", ["trading"]),
    }
    for prefix, value in mapping.items():
        if title.startswith(prefix):
            return value
    return "unclassified", f"guideline.section.{index:02d}", ["analysis"]


def _build_knowledge_internal() -> Dict[str, Any]:
    """知识库（内部）：金融知识 + 准则只读解析"""
    from bond_quant_agent.memory.knowledge.guidelines import DECISION_LOGIC
    from bond_quant_agent.memory.knowledge.knowledge import (
        BOND_KNOWLEDGE,
        FUTURES_KNOWLEDGE,
        KLINE_KNOWLEDGE,
    )

    entries: List[Dict[str, Any]] = []

    for entry_id, title, summary, content, domain in (
        ("knowledge.finance.bond", "债券基础知识", "YTM定价/净价反向/持仓方向/交易时间/活跃券", BOND_KNOWLEDGE, ["bond"]),
        ("knowledge.finance.futures", "国债期货基础知识", "TF/T/TL/定价/持仓方向/交易时间", FUTURES_KNOWLEDGE, ["futures"]),
        ("knowledge.finance.kline", "K线形态与技术分析知识", "单K形态/组合信号/均线/量能口径", KLINE_KNOWLEDGE, ["kline"]),
    ):
        entries.append(
            _entry(
                entry_id=entry_id,
                category=CATEGORY_KNOWLEDGE_INTERNAL,
                subcategory="finance_knowledge",
                title=title,
                summary=summary,
                content=content,
                tags=_tags(domain, ["concept"], ["general"], ["base"]),
            )
        )

    sections = _split_decision_logic(DECISION_LOGIC)
    if not sections:
        entries.append(
            _entry(
                entry_id="guideline.unclassified",
                category=CATEGORY_KNOWLEDGE_INTERNAL,
                subcategory="unclassified",
                title="决策逻辑（未归类）",
                summary=_first_line(DECISION_LOGIC),
                content=DECISION_LOGIC,
                tags=_tags(["analysis", "trading"], ["rule"], ["general"], ["base"]),
            )
        )
    else:
        for index, (title, content) in enumerate(sections, start=1):
            subcategory, entry_id, domain = _guideline_meta(title, index)
            entries.append(
                _entry(
                    entry_id=entry_id,
                    category=CATEGORY_KNOWLEDGE_INTERNAL,
                    subcategory=subcategory,
                    title=title,
                    summary=_first_line(content),
                    content=content,
                    tags=_tags(domain, ["process"] if subcategory == "analysis_framework" else ["rule"], ["general"], ["base"]),
                )
            )

    sub_counts = {key: 0 for key in _KNOWLEDGE_SUBCATEGORIES}
    for entry in entries:
        sub = entry.get("subcategory") or "unclassified"
        sub_counts[sub] = sub_counts.get(sub, 0) + 1

    return {
        "title": "知识库（内部）",
        "count": len(entries),
        "subcategories": {
            key: {
                "title": {
                    "analysis_framework": "分析框架",
                    "finance_knowledge": "金融知识",
                    "decision_rule": "决策规则",
                    "unclassified": "未归类",
                }[key],
                "count": sub_counts.get(key, 0),
            }
            for key in _KNOWLEDGE_SUBCATEGORIES
        },
        "entries": entries,
        "hint": "保留三分区与现有知识+准则的差异；无法归类的条目进「未归类」",
    }


def build_knowledge_map(
    registry: Any = None,
    database_dir: Optional[Path] = None,
    factor_registry: Any = None,
) -> Dict[str, Any]:
    """生成认知导图（只读）

    Args:
        registry: ToolRegistry；None 时工作层为空
        database_dir: Database 目录；None 时使用全局配置
        factor_registry: FactorRegistry；None 时自动初始化并发现

    Returns:
        导图数据（四个顶层入口）
    """
    categories: Dict[str, Any] = {}
    for key, builder in (
        (CATEGORY_WORK_LAYER, lambda: _build_work_layer(registry)),
        (CATEGORY_DATABASE, lambda: _build_database(database_dir)),
        (CATEGORY_FACTOR_LIBRARY, lambda: _build_factor_library(factor_registry)),
        (CATEGORY_KNOWLEDGE_INTERNAL, _build_knowledge_internal),
    ):
        try:
            categories[key] = builder()
        except Exception as e:  # noqa: BLE001 - 单个来源失败不影响其他入口
            titles = {
                CATEGORY_WORK_LAYER: "工作层",
                CATEGORY_DATABASE: "数据库",
                CATEGORY_FACTOR_LIBRARY: "因子库",
                CATEGORY_KNOWLEDGE_INTERNAL: "知识库（内部）",
            }
            categories[key] = _empty_category(titles[key], str(e))

    fingerprint = json.dumps(
        {key: sorted(entry["id"] for entry in cat.get("entries", [])) for key, cat in categories.items()},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")

    return {
        "generated_at": _now_iso(),
        "source_mode": "read_only",
        "source_hash": f"sha256:{hashlib.sha256(fingerprint).hexdigest()}",
        "categories": categories,
    }


def _format_entry_line(entry: Dict[str, Any]) -> str:
    """目录行：标题｜一句话（截断到 20 字），不搬运正文"""
    title = entry.get("title", "")
    summary = entry.get("summary") or _first_line(entry.get("content", ""))
    short = _truncate(summary, 20)
    if short and short != title:
        return f"- {title}｜{short}"
    return f"- {title}"


def _format_factor_groups(entries: List[Dict[str, Any]]) -> List[str]:
    """因子库只列“名称 + 库/层级”：按 library/tier 分组，名称逗号分隔"""
    groups: Dict[tuple, List[str]] = {}
    for entry in entries:
        library = entry.get("library") or entry.get("subcategory") or "native"
        tier = entry.get("tier") or "-"
        short = entry.get("short_name") or entry.get("title", "")
        groups.setdefault((library, tier), []).append(short)
    lines = []
    for (library, tier), names in groups.items():
        lines.append(f"[{library}/{tier}（{len(names)}）] " + "、".join(names))
    return lines


def render_cognitive_directory(map_data: Dict[str, Any]) -> str:
    """渲染认知目录（两层模型的目录层）

    2026-11-23 起取消“只放计数”的 L0：
    - 工作层 / 数据库 / 知识库：目录直接完整列出「标题｜一句话」；
    - 因子库：只列「名称 + 库/层级」，不写一句话，详情按需 get。
    """
    categories = (map_data or {}).get("categories", {})
    lines = ["【认知目录】"]

    for key in (
        CATEGORY_WORK_LAYER,
        CATEGORY_DATABASE,
        CATEGORY_FACTOR_LIBRARY,
        CATEGORY_KNOWLEDGE_INTERNAL,
    ):
        cat = categories.get(key)
        if not cat:
            continue
        lines.append(f"== {cat.get('title', key)}（{cat.get('count', 0)}）==")

        if key == CATEGORY_FACTOR_LIBRARY:
            lines.append("（组内名称已省略库名前缀，如 alpha158_KMID 显示为 KMID）")
            lines.extend(_format_factor_groups(cat.get("entries", [])))
            continue

        subcategories = cat.get("subcategories") or {}
        if subcategories:
            for sub_key, sub_info in subcategories.items():
                count = sub_info.get("count", 0)
                if not count:
                    continue
                lines.append(f"-- {sub_info.get('title', sub_key)}（{count}）")
                for entry in cat.get("entries", []):
                    if entry.get("subcategory") == sub_key:
                        lines.append(_format_entry_line(entry))
        else:
            for entry in cat.get("entries", []):
                lines.append(_format_entry_line(entry))

    return "\n".join(lines)


def validate_knowledge_map(map_data: Dict[str, Any]) -> List[str]:
    """校验导图完整性（返回错误列表；不写任何文件）"""
    errors: List[str] = []
    categories = (map_data or {}).get("categories", {})

    for key in _REQUIRED_CATEGORIES:
        cat = categories.get(key)
        if not cat:
            errors.append(f"缺少顶层入口：{key}")
            continue
        entries = cat.get("entries", [])
        if cat.get("count") != len(entries):
            errors.append(f"{key} 计数不一致：count={cat.get('count')} entries={len(entries)}")
        if not entries and key != CATEGORY_DATABASE:
            errors.append(f"{key} 无条目")
        for entry in entries:
            if not entry.get("id") or not entry.get("title"):
                errors.append(f"{key} 存在空 id/标题")
            if key == CATEGORY_KNOWLEDGE_INTERNAL and entry.get("subcategory") not in _KNOWLEDGE_SUBCATEGORIES:
                errors.append(f"知识条目子类非法：{entry.get('id')}")

    seen: Dict[str, str] = {}
    for key, cat in categories.items():
        for entry in cat.get("entries", []):
            entry_id = entry.get("id", "")
            if entry_id in seen:
                errors.append(f"重复 id：{entry_id}（{seen[entry_id]} / {key}）")
            seen[entry_id] = key

    knowledge_subs = (categories.get(CATEGORY_KNOWLEDGE_INTERNAL) or {}).get("subcategories", {})
    for key in _KNOWLEDGE_SUBCATEGORIES:
        if key not in knowledge_subs:
            errors.append(f"知识库缺少子类：{key}")

    directory = render_cognitive_directory(map_data)
    if len(directory) > MAP_BUDGET_CHARS:
        errors.append(f"认知目录超预算：{len(directory)} > {MAP_BUDGET_CHARS}")
    for cat in categories.values():
        for entry in cat.get("entries", []):
            key = entry.get("short_name") or entry.get("title", "")
            if key and key not in directory:
                errors.append(f"目录缺少条目：{key}")

    return errors
