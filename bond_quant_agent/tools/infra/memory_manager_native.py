# -*- coding: utf-8 -*-
"""
长期记忆管理工具（LangChain 原生 @tool）

供 LLM 在对话中管理规则记忆和偏好记忆：
- 规则记忆（rules.json）：跨会话永久生效的行为规则，注入系统提示词
- 偏好记忆（user_preferences.json）：跨会话持久化的用户习惯

触发方式：用户显式指令（如「记住这个规则」「以后默认用XX」）。
"""

from langchain_core.tools import tool


@tool
def manage_memory(action: str, content: str = "", source: str = "",
                  index: int = -1, key: str = "", value: str = "") -> str:
    """管理长期记忆（规则记忆 + 偏好记忆）。

    当用户明确要求「记住某条规则」「添加长期记忆」「设置偏好」时调用。

    Args:
        action: 操作类型，可选值：
            - "add_rule": 添加规则记忆（需传 content 和 source）
            - "list_rules": 列出所有规则记忆
            - "update_rule": 修改规则记忆（需传 index 和 content，可选 source）
            - "remove_rule": 删除规则记忆（需传 index，从 list_rules 获取）
            - "set_preference": 设置偏好项（需传 key 和 value）
            - "list_preferences": 列出所有偏好项
        content: 规则内容（add_rule / update_rule 时必填）
        source: 规则来源说明（add_rule 时填写，update_rule 时可选，如 "user_instruction: XXX"）
        index: 规则索引（remove_rule / update_rule 时必填，0-based，从 list_rules 结果获取）
        key: 偏好键名（仅 set_preference 时必填，如 "默认债券"）
        value: 偏好值（仅 set_preference 时必填）
    """
    from bond_quant_agent.tools.infra.memory_manager import MemoryManager

    mm = MemoryManager()

    if action == "add_rule":
        if not content:
            return "❌ 错误：add_rule 必须提供 content 参数（规则内容）"
        count = mm.rules.add(content=content, source=source)
        total = len(mm.rules.list_rules())
        return f"✅ 动态规则已添加（dynamic 层 {count} 条，总计 {total} 条）。重启 Agent 后将在系统提示词中生效。"

    elif action == "list_rules":
        rules = mm.rules.list_rules()
        if not rules:
            return "📋 当前无规则记忆。"
        lines = [f"📋 共 {len(rules)} 条规则：\n"]
        for i, rule in enumerate(rules):
            src_type = rule.get("source_type", "dynamic")
            src_tag = f" [{src_type}{'·只读' if src_type == 'base' else '·可改'}]"
            src = f"  [来源: {rule['source']}]" if rule.get("source") else ""
            content_preview = rule["content"][:80] + "..." if len(rule["content"]) > 80 else rule["content"]
            lines.append(f"  [{i}] {content_preview}{src_tag}{src}")
        return "\n".join(lines)

    elif action == "remove_rule":
        if index < 0:
            return "❌ 错误：remove_rule 必须提供 index 参数（从 list_rules 获取）"
        # 检查是否为 base 规则
        rules = mm.rules.list_rules()
        if 0 <= index < len(rules) and rules[index].get("source_type") == "base":
            return f"❌ 错误：规则 [{index}] 是 base 规则（来自 memory_rules.py），不可删除。仅可删除 [dynamic] 标记的规则。"
        ok = mm.rules.remove(index)
        if ok:
            return f"✅ 规则 [{index}] 已删除。重启 Agent 后生效。"
        return f"❌ 错误：索引 {index} 超出范围或为只读规则"

    elif action == "update_rule":
        if index < 0:
            return "❌ 错误：update_rule 必须提供 index 参数（从 list_rules 获取）"
        if not content:
            return "❌ 错误：update_rule 必须提供 content 参数（新的规则内容）"
        # 检查是否为 base 规则
        rules = mm.rules.list_rules()
        if 0 <= index < len(rules) and rules[index].get("source_type") == "base":
            return f"❌ 错误：规则 [{index}] 是 base 规则（来自 memory_rules.py），不可修改。仅可修改 [dynamic] 标记的规则。"
        ok = mm.rules.update(index=index, content=content, source=source)
        if ok:
            return f"✅ 规则 [{index}] 已修改。重启 Agent 后将在系统提示词中生效。"
        return f"❌ 错误：索引 {index} 超出范围"

    elif action == "set_preference":
        if not key:
            return "❌ 错误：set_preference 必须提供 key 参数"
        mm.preferences.set(key=key, value=value)
        return f"✅ 偏好已设置：{key} = {value}。重启 Agent 后将在系统提示词中生效。"

    elif action == "list_preferences":
        prefs = mm.preferences.list_all()
        if not prefs:
            return "📋 当前无偏好记录。"
        lines = [f"📋 共 {len(prefs)} 项偏好：\n"]
        for k, v in prefs.items():
            lines.append(f"  - {k}: {v}")
        return "\n".join(lines)

    else:
        return (
            f"❌ 未知操作：{action}\n"
            "可选值：add_rule / list_rules / update_rule / remove_rule / "
            "set_preference / list_preferences"
        )


manage_memory.metadata = {"category": "infra", "tags": ["memory", "rules"]}
