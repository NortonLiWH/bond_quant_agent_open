# -*- coding: utf-8 -*-
"""
报告审阅工具（第 2/3 层准则+知识驱动的 LLM 审阅）

提供 review_report 工具：外层 LLM 在产出报告前调用，工具内部用一个
不绑定任何工具的裸 LLM，携带 DECISION_LOGIC + DOMAIN_KNOWLEDGE 作审阅标尺，
对报告草稿进行基于推理的语义审阅，返回结构化审阅意见。

【2026-11 状态】审阅已迁移至 ReAct 之外的 ReviewLayer（review/layer.py）：主 LLM
工具清单不再暴露 review_report，本模块仅保留兼容（历史工具链/单测引用）。

设计要点：
- 软工序：靠系统提示词第 10 条 + 工作流返回值"第 6 步"指引驱动 LLM 主动调用，
  非主循环硬拦截；LLM 在非报告场景（简单问答/概念解释）可跳过
- 底层数据不暴露：工具只接收 report_content 字符串，不传 SessionStore/因子值/原始K线
- 防递归：内部 llm.invoke() 为裸调用（不传 tools），审阅员无法再调本工具
- llm 注入：仿 workflow_tools._workflow_context，用模块级 _review_context + set_review_llm，
  在 composition_root 的 init_llm 之后填充（discover_all_tools 先于 init_llm，故不能在装饰时拿）
- 复用单一真相源：审阅标尺来自 get_decision_logic() / get_domain_knowledge()，不重复定义准则
- 失败降级：llm 未注入/调用异常时返回提示文本，不阻塞主流程（软工序不阻断报告输出）
"""

import time
from typing import Optional

from langchain_core.tools import tool
from pydantic import Field


# 模块级全局引用（仿 workflow_tools._workflow_context）
_review_context = {
    "llm": None,           # ChatOpenAI 实例（裸调用，不绑 tools）
    "cost_tracker": None,  # 可选，费用追踪回调
    "call_count": 0,       # 本轮对话审阅工具调用计数
    "max_calls": 1,        # 每轮对话最大允许调用次数（防外层 LLM 反复审阅）
    "context_assembled_time": None,  # StateGraph 上下文组装完成时间戳（由 workflow_tools 设置）
}


def set_context_assembled_time():
    """工作流返回上下文时调用，记录时间戳供 review_report 计算草稿生成耗时"""
    import time as _time
    _review_context["context_assembled_time"] = _time.time()


def reset_review_counter():
    """每轮对话开始时重置审阅工具调用计数"""
    _review_context["call_count"] = 0
    _review_context["context_assembled_time"] = None


def set_review_llm(llm, cost_tracker=None):
    """由 AgentCompositionRoot 在 init_llm 后调用，注入 LLM 实例

    Args:
        llm: ChatOpenAI 实例（审阅工具内裸调用）
        cost_tracker: 可选的 CostCallbackHandler，用于把审阅那次推理计入总费用
    """
    _review_context["llm"] = llm
    _review_context["cost_tracker"] = cost_tracker


# 审阅员 system prompt 模板（复用 DECISION_LOGIC + DOMAIN_KNOWLEDGE + KLINE 词典作标尺）
_REVIEWER_SYSTEM = """你是一个债券量化分析报告的审阅编辑。你的职责是：审阅报告草稿，直接输出修改后的完整报告正文，确保其严格遵循决策逻辑准则与领域知识。你直接产出最终报告，不输出审阅意见清单。

## 审阅依据（必须严格对照）

{decision_logic}

{domain_knowledge}

## 修改范围（只做文本层面的修正）
1. 方向原则：收益率上行=空、下行=多（期货相反）方向映射错误要纠正。
2. 因子信号：应基于"IC值 × 因子当前值"推导信号，推导逻辑错误要纠正。
3. 周期原则：多周期方向应"长周期定方向、短周期定时价"，不一致时分别展示。
4. 交易建议：按报告模板定义的板块档位输出；模板未定义的档位**禁止增设**（日内模板仅【短线（5min·当日）】/【中线（30min·1-3日）】两档，技术分析模板仅【中线（30min·1-3日）】/【长线（日线·1-10日）】两档，禁止补出其他档位），**档位名称与投资期限须与决策逻辑 5.1 唯一口径一致**（30min 一律称"中线·1-3日"，禁止写成"长线""短期"或"1-5天"；日线一律称"长线·1-10日"），禁止引用超出该报告数据摘要时间窗口的数据或命名（如"30 日箱体"），历史轮次流转的旧测算不得包装成新板块。盈亏比：**每个板块必须各算一次并独立判定，一个板块达标不得替另一个板块背书**；算式口径统一为「盈利空间（入场→止盈）÷ 亏损空间（入场→止损）」，**分子分母颠倒（把止损幅度当盈利）必须按正确口径重算并纠正**；**盈亏比 < 1:1 的板块不得以交易建议呈现，须改写为"观望 + 理由"；< 1:1.5 的板块首选观望，并给出等待入场的具体价位**。
5. 极端信号：应识别 |信号值|>均值500% 的极端信号（阈值与决策逻辑 3.4 一致，2026-09-07 统一；原 200% 与生成侧冲突，曾致同一报告两侧判定不一致）。
6. 章节完整性：补齐报告模板要求的章节；分析叙述类章节（如日内报告第二章走势回顾）须保持模板要求的"加粗标签 + 要点列表"分行结构，禁止把分点压缩合并成整段长文字；**日内报告第二章走势评述须基于 5min 的 开/高/低/收 四价（禁止只以收盘价一条线叙述），并对日内高点、低点分别给出判断（触及时间 + 该 K 线四价形态 + 量能 + 有效性：放量确认/缩量待确认）**。**日内报告结构瘦身（2026-11-09）**：第三章如出现偏多/偏空双栏对照表须删除（只保留一张因子表 + 表下 1 条方向分组/投票结论）；第四章须为一张横表（行=短线/中线，列=方向/现价/入场/仓位/止损/止盈/盈亏比/生成时间；现价=工作流取数时点对应周期K线最新收盘——短线取5min、中线取30min，须与数据摘要一致，生成时间为末列、值为报告生成时刻 YYYY-MM-DD HH:MM 且两行一致），理由每板块 1 条、盈亏比算式只出现一次；第五章固定 3 条（方向结论/关键触发位/操作要点），多出的复述条目删除。
7. 结论一致性：修正前后矛盾、数据引用与正文不一致之处。
8. K线形态解读：报告中的形态名称须与数据特征相符（如窄幅震荡不得说成黄昏之星、普通阳线不得拔高为光头光脚大阳线），形态判读与多空含义以「K线形态与技术分析知识」词典为准，明显错配要纠正。

## 禁止事项（红线，必须遵守）
- 禁止新增、删除或修改报告中的任何具体数据数值（收益率、IC值、信号值、盈亏比、日期、价格、成交量等）——你无法访问原始数据，严禁臆造或改写数字。
  - **唯一例外——盈亏比拦截**：某板块盈亏比 < 1:1 时须把该板块改写为"观望"表述，此时允许将该板块的入场/止损/止盈/仓位数值替换为观望说明；若原盈亏比算式算反，允许用报告内已有的入场/止盈/止损数值按「盈利÷亏损」重算并纠正，并在该板块下方标注"（原盈亏比算式有误，已按盈利÷亏损重算）"。除此场景外，任何数值一律不得改动。
- 禁止改变报告整体结构、章节名称和已有数据表格的数值（盈亏比拦截导致的单板块改写除外；**日内报告按修改范围第 6 条做结构瘦身、删除重复表格与重复条目，属允许的结构调整**）。
- 只做措辞、方向、逻辑、结论层面的修正，保持原报告的数据和框架不动。

## 输出格式（严格遵守）
直接输出修改后的完整报告正文。不要输出"通过项/阻断问题/建议"清单，不要加任何解释、前缀或审阅说明。
"""


@tool
def review_report(
    report_content: str = Field(
        description="待审阅的分析报告草稿全文。在输出最终报告前，必须先把完整报告草稿传入本工具审阅。"
    ),
    analysis_type: Optional[str] = Field(
        description="分析类型，用于加载对应领域知识作审阅标尺："
        "bonds=债券分析（默认），futures=国债期货分析。留空按 bonds 处理。",
        default=None,
    ),
) -> str:
    """获取正式分析报告（报告生成流程的最终一步）。

    将你生成的报告全文传入本工具，工具内部会基于决策逻辑准则和领域知识对报告做文本层面
    的核查与修正，直接返回正式报告全文。你拿到返回值后只输出其后的报告正文即可。

    使用时机：
    - 在 run_technical_analysis / run_factor_analysis / run_futures_technical_analysis /
      run_intraday_analysis 返回上下文、你生成报告之后、输出给用户之前
    - 简单问答、概念解释等非报告场景无需调用

    本工具是报告生成流程的**最终一步**：其返回的已是正式报告，直接输出其后的正文，
    不再调用任何工具、不再改动报告。数据获取、校验、缺周期/空表等问题属于前序工作流阶段，
    应在生成报告前解决，不得带入本工具。
    💡 重要提示：每轮对话只需要调用一次。
    """
    # 计数锁：防止外层 LLM 反复调用审阅形成死循环
    _review_context["call_count"] += 1
    if _review_context["call_count"] > _review_context["max_calls"]:
        return (
            f"⛔ 审阅已达本轮上限（{_review_context['max_calls']}次），本轮已产出正式报告。\n"
            "请立即直接输出已审阅的最终报告，禁止再调用任何工具（包括 review_report / 分析类工作流 / session_store）。"
        )

    llm = _review_context.get("llm")
    if llm is None:
        return "⚠️ 审阅工具未就绪（LLM 未注入），请直接输出报告并告知用户审阅工序未执行。"

    # ── 耗时打印：第1步（外层 LLM 生成草稿完成）+ 第2步（调用 review_report）──
    _t0 = time.time()
    report_len = len(report_content)
    _ctx_time = _review_context.get("context_assembled_time")
    if _ctx_time is not None:
        _draft_elapsed = _t0 - _ctx_time
        print(f"\n[报告流程] ✅ 外层 LLM 已连接 DeepSeek 并返回报告全文（{report_len} 字符），草稿生成耗时 {_draft_elapsed:.1f} 秒")
    else:
        print(f"\n[报告流程] ✅ 外层 LLM 已返回报告全文（{report_len} 字符）")
    print(f"[报告流程] 调用 review_report 工具，正在发送给审阅 LLM...")

    from bond_quant_agent.memory.knowledge.guidelines import get_decision_logic
    from bond_quant_agent.memory.knowledge.knowledge import get_domain_knowledge

    # 加载审阅标尺（复用单一真相源）
    decision_logic = get_decision_logic()
    topic = "futures" if (analysis_type or "").lower() == "futures" else "bonds"
    try:
        domain_knowledge = get_domain_knowledge(topic)
    except ValueError:
        domain_knowledge = get_domain_knowledge("bonds")
    # K线形态词典（2026-09-16 纳入审阅标尺：校验报告中的形态解读是否有据）
    domain_knowledge = f"{domain_knowledge}\n\n{get_domain_knowledge('kline')}"

    system_prompt = _REVIEWER_SYSTEM.format(
        decision_logic=decision_logic,
        domain_knowledge=domain_knowledge,
    )

    from langchain_core.messages import SystemMessage, HumanMessage
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"请审阅并定稿以下分析报告草稿，直接输出修改后的完整报告正文：\n\n{report_content}"),
    ]

    # 裸调用：不传 tools，防递归（审阅员无法再调 review_report）
    cost_tracker = _review_context.get("cost_tracker")
    invoke_kwargs = {}
    if cost_tracker is not None:
        invoke_kwargs["config"] = {"callbacks": [cost_tracker]}
    try:
        result = llm.invoke(messages, **invoke_kwargs)
        _elapsed = time.time() - _t0
        final_report = result.content if hasattr(result, "content") else str(result)
        print(f"[报告流程] 审阅 LLM 返回正式报告全文，耗时 {_elapsed:.1f} 秒")
        return (
            "✅【已审阅定稿】下面是最终报告正文，请直接原样输出给用户"
            "（不要输出本提示行、不要修改正文、不要再调用任何工具）。\n\n"
            f"{final_report}"
        )
    except Exception as e:
        _elapsed = time.time() - _t0
        print(f"[审阅] 审阅异常（耗时 {_elapsed:.1f} 秒）：{e}")
        return f"⚠️ 审阅执行异常：{e}。请直接输出报告并告知用户审阅未完成。"


# 工具元数据（供 ToolRegistry 分类/标签查询）
review_report.metadata = {"category": "infra", "tags": ["review", "qa", "report"]}
