# -*- coding: utf-8 -*-
"""
第 2/3 层（准则/知识）访问工具

提供按需访问决策逻辑准则、领域知识和分析历史的 Tool 接口：
- query_decision_logic:   查询分析结论与交易建议推导逻辑（从 guidelines.py 加载，第 2 层）
- query_domain_knowledge:  查询债券/国债期货领域知识（从 knowledge.py 加载，第 3 层）
- query_analysis_history:  查询历史分析记录（从 FactMemory 加载，外部知识库，不挂层号）

v2.6.0：领域知识和分析历史从系统提示词（时刻在线）迁移为 Tool 按需访问，
降低初始上下文 token 开销，LLM 在需要时主动调用获取。

v3.0.1：新增 query_decision_logic 工具，DECISION_LOGIC（第 2 层准则）在原
load_knowledge 节点懒加载之外，增加工具按需访问入口，支持工作流外独立场景。
"""

from typing import Optional

from langchain_core.tools import tool
from pydantic import Field


@tool
def query_domain_knowledge(
    topic: str = Field(
        description="知识主题：all=全部知识（默认），bonds=债券基础知识，futures=国债期货基础知识，kline=K线形态与技术分析知识",
        default="all",
    ),
) -> str:
    """查询债券、国债期货和K线形态的专业领域知识。

    当你需要回忆以下知识时调用：
    - 债券种类、定价规律（YTM/净价关系）、持仓方向、交易时间、活跃券判定
    - 国债期货种类、定价规律、持仓方向、交易时间、代码判定
    - K线形态与技术分析：单K形态词典（12种）、顶底组合信号（乌云盖顶/黄昏之星/早晨之星等）、
      吞没与持续形态、三维透视（幅度×时间×角度）、均线系统、本地化方向映射（topic=kline）

    Args:
        topic: 知识主题（all/bonds/futures/kline），默认 all 返回全部
    """
    from bond_quant_agent.memory.knowledge.knowledge import get_domain_knowledge

    try:
        return get_domain_knowledge(topic)
    except ValueError as e:
        return f"❌ {e}"


@tool
def query_analysis_history(
    bond_code: Optional[str] = Field(
        description="按债券代码过滤（如 '260205'），留空返回全部",
        default=None,
    ),
    analysis_type: Optional[str] = Field(
        description="按分析类型过滤（如 '技术分析'、'因子分析'），留空返回全部",
        default=None,
    ),
    limit: int = Field(
        description="返回的最大记录数（按时间倒序），默认 10",
        default=10,
    ),
) -> str:
    """查询历史分析记录（跨会话持久化）。

    当用户要求「回顾上次分析」「对比历史结论」「查看之前的结果」时调用。
    返回最近的分析摘要列表（债券代码、分析类型、结论、时间）。

    Args:
        bond_code:     按债券代码过滤（可选）
        analysis_type: 按分析类型过滤（可选）
        limit:         最大返回条数，默认 10
    """
    from bond_quant_agent.tools.infra.memory_manager import FactMemory

    fm = FactMemory()
    records = fm.query(bond_code=bond_code, analysis_type=analysis_type, limit=limit)

    if not records:
        return "📋 暂无历史分析记录。"

    lines = [f"📋 共 {len(records)} 条历史分析记录：\n"]
    for i, r in enumerate(records, 1):
        code = r.get("bond_code", "?")
        atype = r.get("analysis_type", "?")
        conclusion = r.get("conclusion", "")
        timestamp = r.get("timestamp", "")
        lines.append(f"{i}. {code} {atype} ({timestamp})")
        lines.append(f"   结论：{conclusion}")
        lines.append("")

    return "\n".join(lines)


@tool
def query_decision_logic() -> str:
    """查询分析结论与交易建议的推导逻辑准则。

    当你需要回忆以下推导规则时调用：
    - 因子信号值计算（IC值 * 因子当前值）、方向映射（收益率/净价 → 多/空）
    - 多周期方向原则、交易建议风格（长/中/短线）、极端信号规则
    - 波动规则、盈亏比规则

    无参数，返回完整推导逻辑文本。
    """
    from bond_quant_agent.memory.knowledge.guidelines import get_decision_logic

    return get_decision_logic()


# 工具元数据（供 ToolRegistry 分类/标签查询）
query_domain_knowledge.metadata = {"category": "infra", "tags": ["knowledge", "domain"]}
query_analysis_history.metadata = {"category": "infra", "tags": ["knowledge", "history"]}
query_decision_logic.metadata = {"category": "infra", "tags": ["knowledge", "guidelines"]}
