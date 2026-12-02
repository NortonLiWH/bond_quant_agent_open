# -*- coding: utf-8 -*-
"""
规划策略实现 — ReAct / CoT / ToT

三策略统一接口 generate_plan(user_input, context) -> Plan：
- ReActStrategy: 无显式规划，LLM 临场推理（向后兼容，简单任务）
- CoTStrategy:   显式思维链，LLM 先输出推理步骤再执行（中等任务）
- ToTStrategy:   树状思维，遇歧路先列候选路径再选最优（复杂任务）

策略选择规则（select_strategy）：
- 简单查询（拉取/查看/查询）→ ReAct
- 中等分析（分析/评估/生成报告）→ CoT
- 复杂编排（对比/综合/策略/展望）→ ToT
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from bond_quant_agent.planning.state import Plan, PlanStep, PlanStrategy


# ---------------------------------------------------------------------------
# 复杂度判定关键词（用于策略选择）
# ---------------------------------------------------------------------------
# 【语义优先原则，2026-08-31】关键词机制定位为纯性能优化：只能"跳过规划"
# （漏判无害，ReAct 持完整认知兜底），禁止"改道判断"（语义判断归同脑 LLM）。
# 曾试加运维词（绑定/切换组合/绑槽/解绑）做最高优先改道，因"绑定"字样可能
# 出现在分析类请求中造成误跳过，已按语义优先原则删除。
_SIMPLE_KEYWORDS = [
    "拉取", "拉一下", "获取", "加载", "查看", "查询", "读", "看",
    "今天", "当前", "最新", "现在",
]

_COMPLEX_KEYWORDS = [
    "对比", "综合", "策略", "建议", "展望", "后市", "配置",
    "多维度", "多角度", "权衡", "取舍",
]

_MEDIUM_KEYWORDS = [
    "分析", "评估", "生成报告", "回测", "训练", "调优", "技术分析",
    "因子分析", "日内", "走势",
]


def select_strategy(user_input: str) -> PlanStrategy:
    """基于用户输入的复杂度选择规划策略

    判定优先级：复杂 > 中等 > 简单（避免"分析"被"看"误判为简单）。
    注意：关键词仅决定"是否需要显式规划"（性能优化），不判断语义意图——
    操作/查询/分析的真实意图由同脑注入后的规划 LLM 与 ReAct 语义判定
    （系统提示词第 20/21 条 + CoT 提示词意图判定）。

    Args:
        user_input: 用户原始输入

    Returns:
        推荐的 PlanStrategy
    """
    # 复杂任务：多候选路径、需探索
    if any(kw in user_input for kw in _COMPLEX_KEYWORDS):
        return PlanStrategy.TOT

    # 中等任务：多步骤但路径确定
    if any(kw in user_input for kw in _MEDIUM_KEYWORDS):
        return PlanStrategy.COT

    # 简单任务：单一工具调用、单步推理
    if any(kw in user_input for kw in _SIMPLE_KEYWORDS):
        return PlanStrategy.REACT

    # 默认：中等复杂度，走 CoT
    return PlanStrategy.COT


def should_plan(user_input: str) -> bool:
    """判断是否需要显式规划

    简单任务（ReAct 策略）跳过规划，直接走 ReAct 循环。
    中等/复杂任务启用规划。

    Args:
        user_input: 用户原始输入

    Returns:
        True 表示需要显式规划，False 表示跳过规划
    """
    return select_strategy(user_input) != PlanStrategy.REACT


# ---------------------------------------------------------------------------
# 策略基类
# ---------------------------------------------------------------------------
class BaseStrategy(ABC):
    """规划策略抽象基类"""

    @property
    @abstractmethod
    def strategy(self) -> PlanStrategy:
        """返回策略枚举值"""
        pass

    @abstractmethod
    def generate_plan_prompt(self, user_input: str, context: Dict[str, Any]) -> str:
        """生成规划提示词（喂给 LLM 生成 Plan）

        Args:
            user_input: 用户原始输入
            context:    上下文（如认知目录摘要、可用工具列表等）

        Returns:
            规划提示词文本
        """
        pass


# ---------------------------------------------------------------------------
# ReAct 策略（向后兼容，无显式规划）
# ---------------------------------------------------------------------------
class ReActStrategy(BaseStrategy):
    """ReAct 策略 — 无显式规划，LLM 临场推理

    这是当前项目的默认模式，简单任务直接走 ReAct 循环。
    generate_plan_prompt 返回空字符串，表示不注入规划提示。
    """

    @property
    def strategy(self) -> PlanStrategy:
        return PlanStrategy.REACT

    def generate_plan_prompt(self, user_input: str, context: Dict[str, Any]) -> str:
        return ""  # 无显式规划


# ---------------------------------------------------------------------------
# CoT 策略（显式思维链）
# ---------------------------------------------------------------------------
class CoTStrategy(BaseStrategy):
    """CoT 策略 — 显式思维链

    引导 LLM 先输出推理步骤，再逐步执行。
    适用于多步骤但路径确定的场景（如"对 260205 做技术分析并生成报告"）。
    """

    @property
    def strategy(self) -> PlanStrategy:
        return PlanStrategy.COT

    def generate_plan_prompt(self, user_input: str, context: Dict[str, Any]) -> str:
        return f"""你是任务规划器，专注规划，不调用任何工具。请基于用户需求与认知目录，输出 <plan> 块列出任务分解与步骤排序。

⚠️【硬约束·违反即废稿】你的系统提示词与认知目录中已列出全部工作单元、数据库、因子库与知识条目；计划里出现的工具/工作流名称、知识条目标题必须来自认知目录，严禁编造或杜撰。你只规划、不执行——本条消息之后不会有任何工具执行环节。

工作流激活规则：
- 认知目录「工作流静态定义」中的条目（如 intraday_analysis、futures_intraday_analysis）覆盖用户请求时，输出 <workflow_request>（JSON：name + params），**不要写“步骤”**；详细步骤由 load_workflow 返回的静态文本给出；
- 一个 <plan> 最多一个 <workflow_request>；多工作流组合走普通步骤，逐个调用对应工作单元；
- 工作流激活时不要写知识步骤：知识由工作流静态文本引导，在执行阶段按需获取。

非工作流任务的知识步骤规则：
- 未命中工作流时，需要目录中的知识条目可写“查阅《标题》[知识: 标题]”，标题必须与认知目录一致；
- 知识步骤只写进计划，由执行阶段的大模型检索，你不要调用任何工具。

要求：
1. 分析用户真实意图，先做意图判定：
   - 操作/绑定/查询类请求（绑定、切换组合、查结论、看排名等）→ 走对应管理或查询工具（如 factor_lifecycle、factor_memory、query_analysis_data、query_domain_knowledge），不触发 run_* 分析工作流；
   - 分析类请求（明确的分析动作词）→ 先看认知目录「工作流静态定义」是否覆盖；覆盖则输出 <workflow_request>（不写步骤）；覆盖不到再写 2-5 个普通步骤，语义组合 StateGraph / Tool 工作单元，不设固定优先级
2. 标注步骤间依赖（仅普通步骤需要）
3. 只输出 <plan> 块，不要执行任何工具，不要输出执行结果

工作流激活示例：
<plan>
推理：用户要求 TL2612 日内走势分析，认知目录中 futures_intraday_analysis 覆盖该场景，激活工作流；详细步骤由工作流静态文本给出。
<workflow_request>
{{"name": "futures_intraday_analysis", "params": {{"futures_code": "TL2612", "frequencies": "5min,30min"}}}}
</workflow_request>
</plan>

操作类请求示例：
<plan>
推理：用户要求把组合绑定到某工作流槽位，属管理操作而非分析，用 factor_lifecycle 的 switch_combo 即可，无需 run_* 工作流。
步骤：
1. 调用 factor_lifecycle 切换槽位组合 [工具: factor_lifecycle]
2. 向用户反馈绑定结果
</plan>

查询类请求示例：
<plan>
推理：用户要求查询特定日期的成交明细，无对应分析工作流，需用数据工具组合。
步骤：
1. 调用 dm_api 拉取指定日期数据 [工具: dm_api]
2. 调用 data_cleaner 清洗数据 [工具: data_cleaner]
3. 基于结果回答用户
</plan>

非工作流知识检索示例：
<plan>
推理：用户询问债券久期概念，无分析动作，未命中工作流，走知识工具。
步骤：
1. 调用 query_domain_knowledge(topic="bonds") [工具: query_domain_knowledge]
2. 基于知识回答
</plan>

只输出 <plan> 块，不要执行。"""


# ---------------------------------------------------------------------------
# ToT 策略（树状思维）
# ---------------------------------------------------------------------------
class ToTStrategy(BaseStrategy):
    """ToT 策略 — 树状思维

    遇歧路先列候选路径，评估后选最优执行。
    适用于多候选路径、需探索的场景（如"对比期货与现券给出配置建议"）。
    """

    @property
    def strategy(self) -> PlanStrategy:
        return PlanStrategy.TOT

    def generate_plan_prompt(self, user_input: str, context: Dict[str, Any]) -> str:
        return f"""你是任务规划器，专注规划，不调用任何工具。请基于用户需求与认知目录，先列出候选分析路径并评估，选最优路径后输出 <plan> 块。

⚠️【硬约束·违反即废稿】你的系统提示词与认知目录中已列出全部工作单元、数据库、因子库与知识条目；计划里出现的工具/工作流名称、知识条目标题必须来自认知目录，严禁编造或杜撰。你只规划、不执行——本条消息之后不会有任何工具执行环节。

工作流激活规则：
- 认知目录「工作流静态定义」中的条目覆盖请求时，选定最优路径后输出 <workflow_request>，**不要写“步骤”**；
- 一个 <plan> 最多一个 <workflow_request>；多工作流组合走普通步骤，逐个调用对应工作单元；
- 工作流激活时不要写知识步骤：知识由工作流静态文本引导，在执行阶段按需获取。

非工作流任务的知识步骤规则：
- 未命中工作流时，需要目录中的知识条目可写“查阅《标题》[知识: 标题]”，标题必须与认知目录一致；
- 知识步骤只写进计划，由执行阶段的大模型检索，你不要调用任何工具。

要求：
1. 识别任务中的歧路点（如"对比"涉及两个分析对象、"建议"涉及多维度权衡）
2. 列出 2-3 个候选路径，每条路径说明：分析对象、所需工作单元、预期产出。工作单元选择规则：操作/查询类请求走对应管理或查询工具，不触发 run_* 分析工作流；分析类请求**优先用已固定工作流（run_*，preference 更高）**，只有当固定工作流覆盖不到时才语义组合 StateGraph / Tool 工作单元，**不设固定优先级**
3. 评估各路径的优劣（数据可得性、分析深度、费用成本）
4. 选定最优路径：
   - 若最优路径是单个工作流静态定义 → 输出 <workflow_request>，不写步骤；
   - 否则输出完整步骤排序
5. 只输出 <plan> 块（含路径评估 + 最优路径结论），不要执行任何工具

格式示例（工作流激活）：
<plan>
推理：用户要求 TL2612 日内走势分析。候选路径 A：直接调 Graph（缺少知识）；路径 B：先激活工作流，按静态文本取知识再调 Graph。选 B。
<workflow_request>
{{"name": "futures_intraday_analysis", "params": {{"futures_code": "TL2612"}}}}
</workflow_request>
</plan>

格式示例（多工作流/普通步骤）：
<plan>
推理：用户要求对比期货与现券，两者都有对应工作单元。
候选路径：
- 路径A：分别调用期货工作单元+现券工作单元，最后综合对比 [工具: run_futures_technical_analysis + run_technical_analysis]
- 路径B：先调用其中一个工作单元，基于结果决定是否需要另一个 [工具: run_technical_analysis（条件触发 run_futures_technical_analysis）]
评估：路径A更全面（两个都分析），路径B更省费用（条件触发）
最优路径：A
步骤：
1. 期货技术分析 [工具: run_futures_technical_analysis]
2. 现券技术分析 [工具: run_technical_analysis]
3. 基于两者结果综合对比，生成配置建议
</plan>

只输出 <plan> 块，不要执行。"""


# ---------------------------------------------------------------------------
# 策略工厂
# ---------------------------------------------------------------------------
_STRATEGY_REGISTRY = {
    PlanStrategy.REACT: ReActStrategy(),
    PlanStrategy.COT: CoTStrategy(),
    PlanStrategy.TOT: ToTStrategy(),
}


def get_strategy(strategy: PlanStrategy) -> BaseStrategy:
    """根据策略枚举获取策略实例

    Args:
        strategy: PlanStrategy 枚举值

    Returns:
        对应的 BaseStrategy 实例
    """
    return _STRATEGY_REGISTRY.get(strategy, ReActStrategy())
