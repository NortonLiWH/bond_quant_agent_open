# -*- coding: utf-8 -*-
"""
基础设施 - 三层统一记忆系统

将当前分散的记忆机制统一管理：
- RuleMemory:       规则记忆（从 agent.py 硬编码迁移）
- FactMemory:       事实记忆（数据库·因子记忆 + 分析历史记录）
- PreferenceMemory: 偏好记忆（用户习惯、常用参数）

存储位置（记忆包数据区 bond_quant_agent/memory/）：
- rules.json            → bond_quant_agent/memory/rules.json
- analysis_history.json → bond_quant_agent/memory/analysis_history.json（FactMemory 兜底存储）
- user_preferences.json → bond_quant_agent/memory/user_preferences.json
注：factor_memory.json / factor_memory_index.json / factor_performance_index.json
    属「数据库·因子记忆分区」（Database/factor_memory/），由 factor_memory 工具管理，
    不在本模块管辖范围。
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _memory_dir() -> Path:
    """获取记忆层数据目录路径（bond_quant_agent/memory/，记忆包数据区）"""
    # __file__ → tools/infra/memory_manager.py → 3 层 parent 到 bond_quant_agent/
    package_dir = Path(__file__).parent.parent.parent
    d = package_dir / "memory"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# RuleMemory — 规则记忆
# ---------------------------------------------------------------------------
class RuleMemory:
    """规则记忆层（双层架构）

    双层记忆：
    - base rules:    来自 memory_rules.py 的 DEFAULT_RULES（只读，注入 Prompt）
    - dynamic rules: 来自 rules.json（LLM 可通过 manage_memory 工具增删改）

    运行时 to_prompt_section() 合并两层并按 content 去重。
    LLM 的 add/update/remove 仅作用于 dynamic rules（rules.json），
    base rules 不可修改。
    """

    def __init__(self, path: Optional[str] = None):
        self._path = Path(path) if path else _memory_dir() / "rules.json"
        self._dynamic_rules: List[Dict[str, str]] = []  # 来自 rules.json（LLM 可修改）
        self._base_rules: List[Dict[str, str]] = []     # 来自 memory_rules.py（只读）
        self._load()

    def _load(self) -> None:
        # 加载 base rules（来自 memory_rules.py 的 DEFAULT_RULES，只读）
        try:
            from bond_quant_agent.memory.knowledge.memory_rules import DEFAULT_RULES
            self._base_rules = list(DEFAULT_RULES)
        except ImportError:
            self._base_rules = []

        # 加载 dynamic rules（来自 rules.json，LLM 可修改）
        if self._path.exists():
            try:
                with open(self._path, encoding="utf-8") as f:
                    self._dynamic_rules = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._dynamic_rules = []
        else:
            self._dynamic_rules = []

    def list_rules(self) -> List[Dict[str, str]]:
        """列出所有规则（base + dynamic），按 content 去重

        返回的每条规则增加 'source_type' 字段：
        - 'base':    来自 memory_rules.py（只读）
        - 'dynamic': 来自 rules.json（LLM 可修改）
        """
        merged = []
        seen_contents = set()

        # base rules 优先
        for rule in self._base_rules:
            content_key = rule["content"].strip()
            if content_key not in seen_contents:
                seen_contents.add(content_key)
                r = dict(rule)
                r["source_type"] = "base"
                merged.append(r)

        # dynamic rules（去重：如果 content 与 base 重复则跳过）
        for rule in self._dynamic_rules:
            content_key = rule["content"].strip()
            if content_key not in seen_contents:
                seen_contents.add(content_key)
                r = dict(rule)
                r["source_type"] = "dynamic"
                merged.append(r)

        return merged

    def add(self, content: str, source: str = "") -> int:
        """添加规则到 rules.json（动态层），返回当前动态规则总数"""
        self._dynamic_rules.append({
            "content": content,
            "source": source,
            "added_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        self._save()
        return len(self._dynamic_rules)

    def remove(self, index: int) -> bool:
        """按索引移除动态规则（0-based，仅对 dynamic_rules 有效）

        注意：index 是 list_rules() 返回的合并列表中的索引。
        base rules 不可删除。
        """
        merged = self.list_rules()
        if 0 <= index < len(merged):
            rule = merged[index]
            if rule.get("source_type") == "base":
                return False  # base rules 不可删除
            # 从 _dynamic_rules 中找到并删除
            content_to_remove = rule["content"]
            for i, dr in enumerate(self._dynamic_rules):
                if dr["content"].strip() == content_to_remove.strip():
                    self._dynamic_rules.pop(i)
                    self._save()
                    return True
        return False

    def update(self, index: int, content: str, source: str = "") -> bool:
        """按索引修改动态规则（0-based，仅对 dynamic_rules 有效）

        注意：index 是 list_rules() 返回的合并列表中的索引。
        base rules 不可修改。
        """
        merged = self.list_rules()
        if 0 <= index < len(merged):
            rule = merged[index]
            if rule.get("source_type") == "base":
                return False  # base rules 不可修改
            # 从 _dynamic_rules 中找到并修改
            content_to_update = rule["content"]
            for dr in self._dynamic_rules:
                if dr["content"].strip() == content_to_update.strip():
                    dr["content"] = content
                    if source:
                        dr["source"] = source
                    dr["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    self._save()
                    return True
        return False

    def to_prompt_section(self) -> str:
        """转换为提示词文本段落（base + dynamic 合并去重）"""
        merged = self.list_rules()
        if not merged:
            return ""
        lines = ["## 规则记忆（持久化规则，优先级高于临时指令）\n"]
        for i, rule in enumerate(merged, 1):
            lines.append(f"{i}. {rule['content']}")
            if rule.get("source"):
                lines.append(f"   来源: {rule['source']}")
        return "\n".join(lines)

    def _save(self) -> None:
        """仅保存动态规则到 rules.json（base rules 在 memory_rules.py 中维护）"""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(self._dynamic_rules, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# FactMemory — 事实记忆
# ---------------------------------------------------------------------------
class FactMemory:
    """事实记忆层

    存储分析历史摘要（债券、日期、结论），支持"回顾"类查询。
    数据库·因子记忆（factor_memory.json）由 factor_memory 工具直接管理，
    本层记录更高层次的分析结论摘要。
    """

    def __init__(self, path: Optional[str] = None):
        self._path = Path(path) if path else _memory_dir() / "analysis_history.json"
        self._records: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            try:
                with open(self._path, encoding="utf-8") as f:
                    self._records = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._records = []
        else:
            self._records = []

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(self._records, f, ensure_ascii=False, indent=2)

    def add(self, bond_code: str, analysis_type: str, conclusion: str,
            metadata: Optional[Dict] = None, timestamp: Optional[str] = None) -> int:
        """记录分析摘要，返回当前记录总数

        Args:
            timestamp: 可选，记录时间戳（YYYY-MM-DD HH:MM:SS）。存量回填时
                       传入报告落盘时间以保留原始时序；缺省取当前时间。
        """
        record = {
            "bond_code": bond_code,
            "analysis_type": analysis_type,
            "conclusion": conclusion,
            "timestamp": timestamp or time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if metadata:
            record["metadata"] = metadata
        self._records.append(record)
        self._save()
        return len(self._records)

    def query(self, bond_code: Optional[str] = None,
              analysis_type: Optional[str] = None,
              limit: int = 10) -> List[Dict]:
        """查询历史记录"""
        results = self._records
        if bond_code:
            results = [r for r in results if r.get("bond_code") == bond_code]
        if analysis_type:
            results = [r for r in results if r.get("analysis_type") == analysis_type]
        # 按时间倒序返回最新的
        results = sorted(results, key=lambda r: r.get("timestamp", ""), reverse=True)
        return results[:limit]

    def list_all(self) -> List[Dict]:
        """列出所有记录"""
        return list(self._records)

    def to_prompt_section(self, limit: int = 5) -> str:
        """转换为提示词文本段落

        Args:
            limit: 最多返回的记录数（按时间倒序）

        Returns:
            格式化的摘要文本，空记录时返回空字符串
        """
        if not self._records:
            return ""
        recent = sorted(self._records, key=lambda r: r.get("timestamp", ""), reverse=True)[:limit]
        lines = ["## 近期分析摘要\n"]
        for r in recent:
            bond_code = r.get("bond_code", "?")
            analysis_type = r.get("analysis_type", "?")
            conclusion = r.get("conclusion", "")
            timestamp = r.get("timestamp", "")
            lines.append(f"- {bond_code} {analysis_type} ({timestamp}): {conclusion}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# PreferenceMemory — 偏好记忆
# ---------------------------------------------------------------------------
class PreferenceMemory:
    """偏好记忆层

    跨会话持久化用户习惯（常用债券、偏好周期、报告风格等）。
    LLM 自动学习并应用用户偏好。
    """

    def __init__(self, path: Optional[str] = None):
        self._path = Path(path) if path else _memory_dir() / "user_preferences.json"
        self._prefs: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            try:
                with open(self._path, encoding="utf-8") as f:
                    self._prefs = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._prefs = {}
        else:
            self._prefs = {}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(self._prefs, f, ensure_ascii=False, indent=2)

    def set(self, key: str, value: Any) -> None:
        """设置偏好项"""
        self._prefs[key] = {
            "value": value,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._save()

    def get(self, key: str, default: Any = None) -> Any:
        """获取偏好项的值"""
        entry = self._prefs.get(key)
        if entry is None:
            return default
        return entry.get("value", default) if isinstance(entry, dict) else entry

    def list_all(self) -> Dict[str, Any]:
        """列出所有偏好"""
        return {k: v.get("value", v) if isinstance(v, dict) else v
                for k, v in self._prefs.items()}

    def to_prompt_section(self) -> str:
        """转换为提示词文本段落"""
        if not self._prefs:
            return ""
        lines = ["## 用户偏好（跨会话持久化）\n"]
        for k, v in self._prefs.items():
            val = v.get("value", v) if isinstance(v, dict) else v
            lines.append(f"- {k}: {val}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# MemoryManager — 统一入口
# ---------------------------------------------------------------------------
class MemoryManager:
    """长期记忆系统入口（第 4 层）

    v2.6.0：4 层记忆架构重构后，本入口仅管理第 4 层（长期记忆层）的
    规则记忆和偏好记忆，注入系统提示词 <memory> 块。
    FactMemory（分析历史）已迁移到外部知识库（历史分析，不挂层号），
    通过 query_analysis_history 工具按需访问。

    通过单一接口访问子层：
    - rules:       RuleMemory       规则记忆（双层，注入 Prompt）
    - facts:       FactMemory       事实记忆（保留实例，供 Tool 访问，不再注入 Prompt）
    - preferences: PreferenceMemory 偏好记忆（注入 Prompt）

    规则记忆双层架构：
        memory_rules.py 的 DEFAULT_RULES ──加载──▶ _base_rules（只读，注入 Prompt）
        rules.json                        ──加载──▶ _dynamic_rules（LLM 可改）
                                            ↓
                          list_rules()/to_prompt_section() 合并去重
                                            ↓
                                  LLM 系统提示词

    权威性与持久化约定：
    - bond_quant_agent/llm_engine/memory_rules.py 的 DEFAULT_RULES 是 base rules
      的权威来源，LLM 只读不可修改（不写入 rules.json）。
    - rules.json（bond_quant_agent/memory/rules.json）仅存放 LLM 通过 manage_memory 工具
      增删改的 dynamic rules，_save() 只持久化 _dynamic_rules。
    - 运行时 list_rules()/to_prompt_section() 合并两层并按 content 去重，
      base rules 优先；重复的 dynamic 规则被跳过。
    - base rules 直接在 RuleMemory._load() 中从 memory_rules.py 加载，
      无需额外的 seed 填充步骤。
    """

    def __init__(self, knowledge_dir: Optional[str] = None):
        base = Path(knowledge_dir) if knowledge_dir else _memory_dir()
        self.rules = RuleMemory(str(base / "rules.json"))
        self.facts = FactMemory(str(base / "analysis_history.json"))
        self.preferences = PreferenceMemory(str(base / "user_preferences.json"))

    def to_prompt_section(self) -> str:
        """合并规则记忆和偏好记忆为提示词段落

        v2.6.0：FactMemory（分析历史）已迁移到外部知识库（历史分析，不挂层号），
        通过 query_analysis_history 工具按需访问，不再注入系统提示词。
        本方法仅输出第 4 层（长期记忆层）的规则记忆和偏好记忆。
        """
        sections = []
        rules_sec = self.rules.to_prompt_section()
        if rules_sec:
            sections.append(rules_sec)
        prefs_sec = self.preferences.to_prompt_section()
        if prefs_sec:
            sections.append(prefs_sec)
        return "\n\n".join(sections)
