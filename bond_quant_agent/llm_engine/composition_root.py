# -*- coding: utf-8 -*-
"""
Agent 组合根

一次性组装 Agent 的所有依赖，各步骤显式传递，无隐式全局状态。
替代原 Agent.__init__ 中的 10 项内联初始化逻辑。
"""

import sqlite3
from dataclasses import replace
from datetime import datetime

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent

from bond_quant_agent.core.config import global_config
from bond_quant_agent.core.storage_migration import migrate_storage_layout
from bond_quant_agent.llm_engine.config import AgentConfig
from bond_quant_agent.llm_engine.subsystems import (
    INIT_INFO, init_tool_system, init_llm, init_memory, init_workflows, init_planning,
)
from bond_quant_agent.llm_engine.langchain_tools import wrap_tools
from bond_quant_agent.llm_engine.prompts import build_system_prompt
from bond_quant_agent.llm_engine.agent import Agent, CostCallbackHandler, _trim_context_window
from bond_quant_agent.llm_engine.cognitive_directory import make_agent_prompt
from bond_quant_agent.memory.knowledge_map import (
    build_knowledge_map,
    render_cognitive_directory,
    validate_knowledge_map,
)
from bond_quant_agent.memory.knowledge_service import KnowledgeMapService, set_knowledge_service
from bond_quant_agent.session.manager import SessionManager
from bond_quant_agent.tools.session_store import SessionStore


class AgentCompositionRoot:
    """Agent 组合根 — 一次性组装所有子系统

    Usage:
        config = AgentConfig(api_key="...")
        agent = AgentCompositionRoot.build(config)
        agent.chat("你好")
    """

    @staticmethod
    def build(config: AgentConfig, registry=None) -> Agent:
        """按序组装 Agent 的所有子系统

        Args:
            config: Agent 配置
            registry: 可选的 ToolRegistry（如不传入则内部创建）

        Returns:
            组装完成的 Agent 实例
        """
        # 0. 存储布局迁移（幂等）：会话要素 → Sessionbase/；因子记忆 → Database/factor_memory/
        migrate_storage_layout()

        # 1. 工具系统（SessionStore 由会话空间持有，组合根创建后注入）
        if registry is None:
            from bond_quant_agent.tools.registry import ToolRegistry
            registry = ToolRegistry()
        session_store = SessionStore()
        tools_raw, session_store = init_tool_system(registry, session_store=session_store)

        # 2. 费用追踪（先于 LLM 创建，供审阅工具复用）
        cost_tracker = CostCallbackHandler(config.model)

        # 3. LLM
        llm = init_llm(config)

        # 3.1 审阅专用 LLM：关闭思考（thinking=False），独立于主 Agent 的思考实例
        # 报告审阅只需按规则核对已生成的正文，不需要深度推理；开启思考会让审阅阶段
        # 先静默思考数十秒再输出，等于把报告成本与耗时整体翻倍（2026-09-21 实测：
        # 思考开 首字 7.5s，思考关 首字 0.4s）。故为审阅单独构建一个非思考实例，
        # 主 llm 保持 thinking=True 不变。除 thinking 外其余参数与主实例完全一致。
        review_llm = init_llm(replace(config, thinking=False))

        # 3.2 注入审阅 LLM 给报告审阅工具（仿 _workflow_context 模式，init_llm 后才可用；
        # discover_all_tools 在第 1 步已扫描 @tool，但此时 llm 才创建，故用全局引用 + setter 注入）
        from bond_quant_agent.tools.infra.review_tools import set_review_llm
        set_review_llm(review_llm, cost_tracker)

        # 4. 长期记忆
        memory_manager, store = init_memory()

        # 4.5 森浦 qeubee MCP（远端工具轨，2026-11-13）
        # 远端工具经同步桥接入（适配器工具只有异步接口，本项目 Agent 走同步链路）；
        # 未配置密钥 / 依赖缺失 / 网络不可用时仅告警，不阻断启动，Agent 回到 35 个 Tool 工作单元状态。
        from bond_quant_agent.tools.mcp.qeubee_bridge import load_qeubee_tools
        mcp_tools, mcp_status = load_qeubee_tools()
        for mcp_tool in mcp_tools:
            registry.register_native(mcp_tool)
        INIT_INFO["mcp_tools"] = len(mcp_tools)
        INIT_INFO["mcp_status"] = mcp_status
        print(f"[MCP] 森浦 qeubee：{mcp_status}")

        # 5. LangChain 工具包装（注意：wrap_tools 需要原始工具对象，非 ToolHandle）
        # review_report 不再暴露给主 LLM：审阅由 ReAct 之外的 ReviewLayer 统一执行
        lc_tools = [
            tool for tool in wrap_tools(registry.get_all_raw())
            if getattr(tool, "name", "") != "review_report"
        ]

        # 6. 系统提示词
        today = datetime.now().strftime("%Y-%m-%d")
        system_prompt = build_system_prompt(
            current_date=today,
            long_term_section=memory_manager.to_prompt_section(),
        )

        # 7. LangGraph 基础设施（会话要素库：历史上下文）
        recursion_limit = config.recursion_limit
        # 持久化 checkpointer（方案B，2026-10-20）：会话历史落 sqlite 文件，支持
        # 「进入历史会话继续」与服务重启后恢复（进程内单例连接；重建 Agent 时重建）。
        # 2026-11-18：迁入会话要素库 Sessionbase/（运行缓存域，不属数据库）。
        _ckpt_path = global_config.SESSION_BASE_DIR / "checkpoints.sqlite"
        _ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        checkpointer = SqliteSaver(sqlite3.connect(str(_ckpt_path), check_same_thread=False))
        try:
            checkpointer.setup()          # 首次建表（幂等）；失败不阻断启动
        except Exception as e:  # noqa: BLE001
            print(f"[WARN] checkpointer 建表失败：{e}")

        # 7.1 会话管理模块：新建首个会话空间（sid + thread_id + 空缓存）
        session_manager = SessionManager(session_store=session_store, checkpointer=checkpointer)
        session_space = session_manager.create()
        thread_id = session_space.thread_id

        # 8. StateGraph 标准流程单元（注意：init_workflows 内部会把 run_* 入口工具注册到 registry）
        (ta_graph, fa_graph, fta_graph, ia_graph, fia_graph, combo_graph, ml_graph,
         workflow_tools, node_factory) = init_workflows(registry, session_store, config)
        lc_tools.extend(workflow_tools)

        # 9. 认知导图（Phase 1，只读）：
        # 从工作层注册表 / Database 分区 / 因子库 / 知识库（内部）生成四类索引；
        # 不修改任何来源文件。认知目录作为独立 SystemMessage 预加载，prompts.py 零改动。
        cognitive_directory = ""
        try:
            knowledge_map = build_knowledge_map(registry=registry)
            _map_errors = validate_knowledge_map(knowledge_map)
            if _map_errors:
                print("[ERROR] 认知导图校验失败：" + "；".join(_map_errors))
            set_knowledge_service(KnowledgeMapService(knowledge_map))
            cognitive_directory = render_cognitive_directory(knowledge_map)
            _cats = knowledge_map.get("categories", {})
            print(
                "[OK] 认知导图："
                f"工作层 {_cats.get('work_layer', {}).get('count', 0)} / "
                f"数据库 {_cats.get('database', {}).get('count', 0)} / "
                f"因子库 {_cats.get('factor_library', {}).get('count', 0)} / "
                f"知识库（内部）{_cats.get('knowledge_internal', {}).get('count', 0)}"
            )
        except Exception as e:  # noqa: BLE001 - 导图失败不阻断启动
            set_knowledge_service(None)
            print(f"[WARN] 认知导图生成失败：{e}")

        # 9.1 大脑层·规划分区（原独立规划层，功能不变；同脑注入：系统提示词+认知目录；
        # 规划分区只规划、不绑定工具；知识检索由大脑层在主循环中完成）
        planner = init_planning(
            llm,
            system_prompt=system_prompt,
            cognitive_directory=cognitive_directory,
        )

        # 9.2 审阅层（ReAct 之外）：每次最终回复统一审阅，全量证据、不裁剪
        from bond_quant_agent.review.layer import ReviewLayer
        review_layer = ReviewLayer(review_llm, cost_tracker)

        # 10. LangGraph Agent 配置
        agent_config = {
            "recursion_limit": recursion_limit,
            "configurable": {"thread_id": thread_id},
            "callbacks": [cost_tracker],
        }

        # 11. 创建 ReAct Agent
        react_agent = create_react_agent(
            llm,
            tools=lc_tools,
            # 主提示词原样保留；认知目录作为独立 SystemMessage 紧随其后预加载
            prompt=make_agent_prompt(system_prompt, cognitive_directory),
            # 短期记忆·上下文滑窗（方案①，2026-10-20）：每次调用模型前把消息裁成
            # 「最近 N 轮 + 近似 token 预算」，只影响送进 LLM 的输入、不改 checkpointer 状态
            pre_model_hook=_trim_context_window,
            checkpointer=checkpointer,
            store=store,
        )

        # 12. 组装瘦 Agent
        return Agent(
            llm=llm,
            tools_raw=tools_raw,
            lc_tools=lc_tools,
            session_store=session_store,
            memory_manager=memory_manager,
            store=store,
            cost_tracker=cost_tracker,
            system_prompt=system_prompt,
            react_agent=react_agent,
            checkpointer=checkpointer,
            thread_id=thread_id,
            recursion_limit=recursion_limit,
            planner=planner,
            model=config.model,
            show_thought_process=config.show_thought_process,
            agent_config=agent_config,
            session_manager=session_manager,
            review_layer=review_layer,
            cognitive_directory=cognitive_directory,
        )
