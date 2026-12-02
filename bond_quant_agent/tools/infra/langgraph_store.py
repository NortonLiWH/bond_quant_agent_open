# -*- coding: utf-8 -*-
"""
LangGraph BaseStore 适配器 — MemoryStoreAdapter

将 MemoryManager 的运行时记忆对接到 LangGraph 的 BaseStore 接口，
让 StateGraph 节点可以通过 config["store"] 读写记忆。

Namespace 映射：
- "rules"       → RuleMemory（规则记忆）
- "facts"       → FactMemory（事实记忆/分析历史）
- "preferences" → PreferenceMemory（偏好记忆）

使用方式：
    store = MemoryStoreAdapter(memory_manager)
    # 在 StateGraph 节点中通过 config["store"] 访问
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from datetime import datetime

from langgraph.store.base import BaseStore, GetOp, PutOp, SearchOp, Item


def _ns_tuple(namespace) -> tuple:
    """确保 namespace 为 tuple[str, ...] 格式"""
    if isinstance(namespace, tuple):
        return namespace
    if isinstance(namespace, str):
        return (namespace,)
    return tuple(namespace)


def _now() -> datetime:
    return datetime.now()


class MemoryStoreAdapter(BaseStore):
    """将 MemoryManager 适配为 LangGraph BaseStore

    支持 get/put/search 操作，底层读写 MemoryManager 的 JSON 文件。
    StateGraph 节点可通过 config["store"] 访问此适配器。
    """

    def __init__(self, memory_manager):
        """
        Args:
            memory_manager: MemoryManager 实例
        """
        super().__init__()
        self._mm = memory_manager

    def get(self, namespace: str, key: str) -> Optional[Item]:
        """按 namespace + key 获取单条记忆

        Args:
            namespace: 命名空间（"rules" / "facts" / "preferences"）
            key: 键名（规则索引 / 分析ID / 偏好键名）

        Returns:
            Item 或 None
        """
        try:
            ns = _ns_tuple(namespace)
            if ns[0] == "rules":
                rules = self._mm.rules.list_rules()
                idx = int(key)
                if 0 <= idx < len(rules):
                    rule = rules[idx]
                    return Item(
                        namespace=ns, key=key, value=rule,
                        created_at=_now(), updated_at=_now(),
                    )
                return None

            elif ns[0] == "facts":
                records = self._mm.facts.list_all()
                idx = int(key)
                if 0 <= idx < len(records):
                    record = records[idx]
                    return Item(
                        namespace=ns, key=key, value=record,
                        created_at=_now(), updated_at=_now(),
                    )
                return None

            elif ns[0] == "preferences":
                value = self._mm.preferences.get(key)
                if value is not None:
                    return Item(
                        namespace=ns, key=key, value={"value": value},
                        created_at=_now(), updated_at=_now(),
                    )
                return None

        except (ValueError, IndexError, KeyError):
            return None

    def put(self, namespace: str, key: str, value: Dict[str, Any]) -> None:
        """写入单条记忆

        Args:
            namespace: 命名空间
            key: 键名
            value: 值字典
        """
        ns = _ns_tuple(namespace)
        if ns[0] == "rules":
            content = value.get("content", "")
            source = value.get("source", "")
            if content:
                self._mm.rules.add(content=content, source=source)

        elif ns[0] == "facts":
            bond_code = value.get("bond_code", "")
            analysis_type = value.get("analysis_type", "")
            conclusion = value.get("conclusion", "")
            metadata = value.get("metadata")
            if bond_code and conclusion:
                self._mm.facts.add(
                    bond_code=bond_code,
                    analysis_type=analysis_type,
                    conclusion=conclusion,
                    metadata=metadata,
                )

        elif ns[0] == "preferences":
            pref_value = value.get("value")
            if pref_value is not None:
                self._mm.preferences.set(key, pref_value)

    def search(
        self,
        namespace: str,
        *,
        query: Optional[str] = None,
        limit: int = 10,
    ) -> List[Item]:
        """搜索指定 namespace 下的记忆

        Args:
            namespace: 命名空间
            query: 可选的过滤查询（当前仅用于 facts 的 bond_code 过滤）
            limit: 最大返回数量

        Returns:
            Item 列表
        """
        results: List[Item] = []
        ns = _ns_tuple(namespace)

        if ns[0] == "rules":
            for i, rule in enumerate(self._mm.rules.list_rules()):
                results.append(Item(
                    namespace=ns, key=str(i), value=rule,
                    created_at=_now(), updated_at=_now(),
                ))

        elif ns[0] == "facts":
            if query:
                records = self._mm.facts.query(bond_code=query, limit=limit)
            else:
                records = self._mm.facts.list_all()[:limit]
            for i, record in enumerate(records):
                results.append(Item(
                    namespace=ns, key=str(i), value=record,
                    created_at=_now(), updated_at=_now(),
                ))

        elif ns[0] == "preferences":
            all_prefs = self._mm.preferences.list_all()
            for k, v in all_prefs.items():
                results.append(Item(
                    namespace=ns, key=k, value={"value": v},
                    created_at=_now(), updated_at=_now(),
                ))

        return results[:limit]

    def batch(self, ops: Iterable) -> list:
        """Execute multiple operations synchronously in a single batch."""
        results = []
        for op in ops:
            if isinstance(op, GetOp):
                ns = op.namespace[0] if op.namespace else ""
                results.append(self.get(ns, op.key))
            elif isinstance(op, PutOp):
                ns = op.namespace[0] if op.namespace else ""
                if op.value is None:
                    results.append(None)
                else:
                    self.put(ns, op.key, op.value)
                    results.append(None)
            elif isinstance(op, SearchOp):
                ns = op.namespace_prefix[0] if op.namespace_prefix else ""
                results.append(self.search(ns, query=op.query, limit=op.limit))
            else:
                results.append(None)
        return results

    async def abatch(self, ops: Iterable) -> list:
        """Execute multiple operations asynchronously in a single batch."""
        return self.batch(ops)
