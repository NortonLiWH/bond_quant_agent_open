# -*- coding: utf-8 -*-
"""日内类工作流的静态定义（现券 / 国债期货）。

工作流是工作层·任务编排维度的静态定义：模块清单（知识模块 / Graph 模块）
在定义加载时生成 context_text 静态文本；`load_workflow` 原样返回，
不创建实例、不做运行时装配、不注入大脑层初始上下文。
"""

from bond_quant_agent.workflows.definitions.base import (
    WorkflowDefinition,
    WorkflowModule,
    compose_context_text,
)


_BOND_MODULES = (
    WorkflowModule(
        kind="knowledge",
        name="bond_domain_knowledge",
        description=(
            "债券领域知识、决策准则、跨会话历史分析；"
            "需要判读 K 线形态时，再调取「K线形态与技术分析知识」"
        ),
    ),
    WorkflowModule(
        kind="graph",
        name="run_intraday_analysis",
        description="数据摘要 + intraday.md 报告模板",
    ),
)

_BOND_CONSTRAINTS = (
    "只调用一次 run_intraday_analysis，禁止重复调用分析类工具。",
    "不要重复输出 <plan> 或改写步骤；直接按本工作流步骤执行。",
    "GraphResult 只包含数据摘要与报告模板；领域知识、准则、历史分析由第 1 步获取，Graph 不负责注入。",
    "审阅由系统统一执行，不要调用 review_report。",
    "报告必须覆盖 intraday.md 模板中的所有章节，基于数据摘要中的实际数值进行分析。",
    "输出初稿后询问用户是否保存报告文字到文件。",
    "禁止在报告前后添加「以下是报告」「核心结论」等概括性内容。",
    "本工作流为消费方（S1），只读数据库·因子记忆：禁止调用 save_analysis_snapshot / save_factor_performance，也禁止询问「是否保存本次分析（比赛记录+报告归档）」。",
    "本工作流仅用于现券日内分析；国债期货请使用期货日内工作流。",
)

BOND_INTRADAY = WorkflowDefinition(
    name="intraday_analysis",
    title="现券日内走势分析",
    description="现券日内（5min+30min）走势分析：取知识 → 调 Graph → 出初稿。",
    graph_tool="run_intraday_analysis",
    context_text=compose_context_text(
        title="现券日内走势分析",
        modules=_BOND_MODULES,
        constraints=_BOND_CONSTRAINTS,
    ),
    params={"bond_code": "现券代码", "frequencies": "默认 5min,30min"},
    modules=_BOND_MODULES,
    constraints=_BOND_CONSTRAINTS,
)


_FUTURES_MODULES = (
    WorkflowModule(
        kind="knowledge",
        name="futures_domain_knowledge",
        description=(
            "期货领域知识、决策准则、跨会话历史分析；"
            "需要判读 K 线形态时，再调取「K线形态与技术分析知识」"
        ),
    ),
    WorkflowModule(
        kind="graph",
        name="run_futures_intraday_analysis",
        description="数据摘要 + futures_intraday.md 报告模板",
    ),
)

_FUTURES_CONSTRAINTS = (
    "只调用一次 run_futures_intraday_analysis，禁止重复调用分析类工具。",
    "不要重复输出 <plan> 或改写步骤；直接按本工作流步骤执行。",
    "GraphResult 只包含数据摘要与报告模板；领域知识、准则、历史分析由第 1 步获取，Graph 不负责注入。",
    "审阅由系统统一执行，不要调用 review_report。",
    "期货方向口径：价格上行=偏多、下行=偏空；因子信号值>0→价格上行→多，信号值<0→价格下行→空（与现券收益率口径相反）。",
    "报告必须覆盖 futures_intraday.md 模板中的所有章节，基于数据摘要中的实际数值进行分析。",
    "输出初稿后询问用户是否保存报告文字到文件。",
    "禁止在报告前后添加「以下是报告」「核心结论」等概括性内容。",
    "本工作流为消费方，只读数据库·因子记忆：禁止调用 save_analysis_snapshot / save_factor_performance，也禁止询问「是否保存本次分析（比赛记录+报告归档）」。",
    "本工作流仅用于国债期货日内分析；现券请使用现券日内工作流。",
)

FUTURES_INTRADAY = WorkflowDefinition(
    name="futures_intraday_analysis",
    title="国债期货日内走势分析",
    description="国债期货日内（5min+30min）走势分析：取知识 → 调 Graph → 出初稿。",
    graph_tool="run_futures_intraday_analysis",
    context_text=compose_context_text(
        title="国债期货日内走势分析",
        modules=_FUTURES_MODULES,
        constraints=_FUTURES_CONSTRAINTS,
    ),
    params={"futures_code": "期货合约代码", "frequencies": "默认 5min,30min"},
    modules=_FUTURES_MODULES,
    constraints=_FUTURES_CONSTRAINTS,
)
