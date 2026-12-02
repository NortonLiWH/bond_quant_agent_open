"""
bond_quant_agent - 债券量化智能代理平台主包

架构口径（2026-11-28）：
    4 层 = 感知层 / 大脑层 / 工作层 / 记忆层
    大脑层分区 = 规划分区 / 决策与行动分区 / 审阅分区
    2 库 = 因子库（Factorsbase）/ 数据库（Database，因子记忆属数据库）
    运行架构 = Agent 实例 / 会话空间 / 对话单元（会话要素存 Sessionbase）
    五阶段 = 输入—规划—行动—审阅—输出

子模块：
    interaction      - 感知层：CLI / Web
    llm_engine       - 大脑层：Agent 引擎 + 组合根
    planning         - 大脑层·规划分区：Planner + ReAct/CoT/ToT
    review           - 大脑层·审阅分区：ReviewLayer（ReAct 之外统一审阅）
    tools            - 工作层：Tool 工作单元
    workflows        - 工作层：StateGraph 工作单元（承载 7 个固定工作流）
    memory           - 记忆层：准则 / 知识 / 规则 / 偏好
    session          - 运行架构：会话管理模块（会话空间 + 会话要素）
    core             - 核心配置 + 存储迁移
"""

__version__ = "3.2.0"
