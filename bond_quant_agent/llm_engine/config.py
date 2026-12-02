# -*- coding: utf-8 -*-
"""
Agent 配置数据类

将 Agent.__init__ 的全部初始化参数集中定义为数据类，
供 AgentCompositionRoot 使用，支持配置文件加载和命令行覆盖。
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AgentConfig:
    """Agent 初始化配置

    所有参数均有默认值，可从 YAML 配置文件加载或命令行覆盖。
    """
    # --- LLM 参数 ---
    api_key: str = ""
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    # 单次输出上限（2026-09-21 由 16384 提升至 65536）：
    # 提升前实测报告生成请求输出 14943 tokens 已吃掉旧上限的 91%，思考与正文共享
    # 这份预算，思考耗尽预算后正文为空、触发"未能生成回复"兜底。模型单次输出能力
    # 为 384K、上下文 1M，64K 仍留有充足余量。
    max_tokens: int = 65536
    # 思考模式开关（2026-09-21 起由本项目显式接管，此前完全依赖服务端默认 enabled）
    # - thinking=False：关闭思考，temperature 等采样参数才生效
    # - thinking=True：思考内容经 reasoning_content 返回，思考 token 计入输出计费
    thinking: bool = True
    # 思考强度：high（官方默认）/ max（复杂 Agent 类请求服务端会自动提升为 max）
    # 仅在 thinking=True 时下发，关闭思考时传该参数无意义
    reasoning_effort: str = "high"
    # 注意：DeepSeek V4 思考模式下以下三个采样参数会被服务端忽略
    # （设置不报错但不生效），仅在 thinking=False 时生效
    temperature: float = 0.3
    frequency_penalty: float = 0.3
    presence_penalty: float = 0.1
    timeout: int = 300

    # --- Agent 行为参数 ---
    max_tool_calls_per_turn: int = 30
    show_thought_process: bool = True

    # --- 可选覆盖 ---
    # 从 YAML 配置文件加载的额外参数（预留）
    extra: dict = field(default_factory=dict)

    def to_llm_kwargs(self) -> dict:
        """转换为 ChatOpenAI 构造参数"""
        return {
            "model": self.model,
            "api_key": self.api_key,
            "base_url": self.base_url,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "timeout": self.timeout,
            # 流式模式下返回 token 用量（DeepSeek stream_options include_usage），
            # 供 CostCallbackHandler.on_llm_end 在 .stream() 路径下统计费用；
            # 非流式 invoke 不受影响（2026-09-11 真流式输出升级）
            "stream_usage": True,
            # 思考模式显式下发（2026-09-21）：DeepSeek 要求 thinking 走 extra_body
            "extra_body": {"thinking": {"type": "enabled" if self.thinking else "disabled"}},
            # 思考强度仅在开启思考时下发；关闭时传 None，由 ChatOpenAI 的
            # exclude_if_none 机制剔除，避免向服务端传无意义参数
            "reasoning_effort": self.reasoning_effort if self.thinking else None,
        }

    @property
    def recursion_limit(self) -> int:
        """LangGraph 递归深度上限（统一计算，供 agent_config 与 workflow_config 共用）"""
        return self.max_tool_calls_per_turn * 2 + 5

    @classmethod
    def from_dict(cls, d: dict) -> "AgentConfig":
        """从字典创建配置（忽略未知键）"""
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)
