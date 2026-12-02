# -*- coding: utf-8 -*-
"""独立审阅层：ReAct 之外，对每次最终回复统一审阅。"""

import time
from dataclasses import dataclass
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from bond_quant_agent.review.bundle import ReviewBundle


_GENERIC_REVIEWER_SYSTEM = """你是一个独立审阅者。你的唯一职责是：审阅初稿并直接输出修订后的终稿。

## 审阅标准
- 回答与用户指令一致，不答非所问；
- 事实、数值、结论与提供的全量证据一致，不编造；
- 格式完整，逻辑自洽，无前后矛盾。

## 硬约束（红线）
- 只能审阅初稿、修订初稿、输出终稿。
- 禁止逆向推导、逆向重算，禁止生成新的分析或新章节。
- 禁止修改证据，禁止调用任何工具，禁止询问用户。
- 禁止输出审阅过程、说明、解释、前缀或任何其他内容。

## 输出格式
直接输出修订后的终稿正文，不要输出任何说明或标记。
"""


def _section(title: str, content: str) -> str:
    return f"## {title}\n{content.strip() if content and content.strip() else '（无）'}"


@dataclass
class ReviewResult:
    """审阅结果：content 是终稿，status 仅供系统记录。"""

    content: str
    status: str = "ok"


class ReviewLayer:
    """独立审阅层。

    不属于 ReAct，不注册为工具，不修改主 LLM 上下文；
    每次 Agent 最终回复都经过本层，全量证据、不裁剪。
    """

    def __init__(self, llm: Any = None, cost_tracker: Any = None):
        self._llm = llm
        self._cost_tracker = cost_tracker

    def review(self, bundle: ReviewBundle) -> ReviewResult:
        """审阅并修订初稿，返回终稿。"""
        draft = bundle.draft or ""
        if self._llm is None:
            print("[审阅][WARN] 审阅 LLM 未注入，跳过审阅")
            return ReviewResult(content=draft, status="failed")
        if not draft:
            return ReviewResult(content=draft, status="failed")

        started = time.time()
        print("[审阅] 正在基于全量证据审阅初稿（不裁剪）...")
        try:
            response = self._llm.invoke(
                [
                    SystemMessage(content=self._build_system_prompt(bundle)),
                    HumanMessage(content=self._build_review_input(bundle)),
                ],
                config={"callbacks": [self._cost_tracker]} if self._cost_tracker else {},
            )
            content = response.content if hasattr(response, "content") else str(response)
            content = (content or "").strip()
            if not content:
                print("[审阅][WARN] 审阅 LLM 返回空内容，保留初稿")
                return ReviewResult(content=draft, status="failed")
            print(f"[审阅] 完成，耗时 {time.time() - started:.1f} 秒（{len(content)} 字符）")
            return ReviewResult(content=content, status="ok")
        except Exception as exc:  # noqa: BLE001 - 审阅失败不阻断主流程
            print(f"[审阅][WARN] 审阅异常，保留初稿：{exc}")
            return ReviewResult(content=draft, status="failed")

    def _build_system_prompt(self, bundle: ReviewBundle) -> str:
        """构建审阅系统提示词：报告类使用现有审阅标尺，其他使用通用审阅标准。"""
        if bundle.analysis_type in {"bonds", "futures"} and bundle.graph_result:
            from bond_quant_agent.memory.knowledge.guidelines import get_decision_logic
            from bond_quant_agent.memory.knowledge.knowledge import get_domain_knowledge
            from bond_quant_agent.tools.infra.review_tools import _REVIEWER_SYSTEM

            topic = "futures" if bundle.analysis_type == "futures" else "bonds"
            domain_knowledge = get_domain_knowledge(topic)
            domain_knowledge = f"{domain_knowledge}\n\n{get_domain_knowledge('kline')}"
            base = _REVIEWER_SYSTEM.format(
                decision_logic=get_decision_logic(),
                domain_knowledge=domain_knowledge,
            )
            return (
                f"{base}\n\n"
                "## 全量审阅硬约束\n"
                "- 你只能审阅初稿、修订初稿、输出终稿；\n"
                "- 禁止逆向推导或重算原始数据、重跑分析；仅允许基于初稿内已有数值做文本层面的修订；\n"
                "- 禁止生成新的分析、章节或结论；\n"
                "- 禁止修改证据、调用工具、询问用户；\n"
                "- 禁止输出审阅过程、说明、解释、前缀或其他内容；\n"
                "- 只输出终稿正文。"
            )
        return _GENERIC_REVIEWER_SYSTEM

    def _build_review_input(self, bundle: ReviewBundle) -> str:
        """构建全量审阅输入：所有证据 + 初稿，不裁剪。"""
        parts = [
            _section("主提示词（第 1 层·即时层）", bundle.system_prompt),
            _section("认知目录", bundle.cognitive_directory),
            _section("历史上下文", bundle.history),
            _section("用户指令", bundle.user_input),
            _section("任务方案", bundle.plan),
            _section("工作流静态文本", bundle.workflow_context),
            _section("详细知识", bundle.knowledge),
            _section("GraphResult", bundle.graph_result),
            _section("工具调用与结果记录（全量）", bundle.trace),
            _section("待审阅初稿", bundle.draft),
        ]
        return (
            "\n\n".join(parts)
            + "\n\n请基于以上全量证据审阅并修订初稿，直接输出终稿。"
            "禁止输出任何说明、前缀或其他内容。"
        )
