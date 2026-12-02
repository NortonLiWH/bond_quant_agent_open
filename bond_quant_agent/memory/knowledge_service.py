# -*- coding: utf-8 -*-
"""认知导图只读服务（Phase 1）

工作层工具不直接触碰导图数据；所有查询都经过本服务。

约束：
- 只读：不写知识库、不写准则、不写规则、不写因子库、不写数据库。
- 导图由组合根在启动时生成一次，通过 set_knowledge_service() 注入。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from bond_quant_agent.memory.knowledge_map import (
    CATEGORY_DATABASE,
    CATEGORY_FACTOR_LIBRARY,
    CATEGORY_KNOWLEDGE_INTERNAL,
    CATEGORY_WORK_LAYER,
    render_cognitive_directory,
    validate_knowledge_map,
)

_CATEGORY_ORDER = (
    CATEGORY_WORK_LAYER,
    CATEGORY_DATABASE,
    CATEGORY_FACTOR_LIBRARY,
    CATEGORY_KNOWLEDGE_INTERNAL,
)


class KnowledgeMapService:
    """认知导图只读服务"""

    def __init__(self, map_data: Dict[str, Any]):
        self._map = map_data or {}
        self._entries: Dict[str, Dict[str, Any]] = {}
        for category in (self._map.get("categories") or {}).values():
            for entry in category.get("entries", []):
                entry_id = entry.get("id")
                if entry_id:
                    self._entries[entry_id] = entry

    # ---- 基本信息 ----

    @property
    def map_data(self) -> Dict[str, Any]:
        return self._map

    def index(self) -> Dict[str, Any]:
        """返回导图摘要（不返回条目正文）"""
        categories = []
        for key in _CATEGORY_ORDER:
            cat = (self._map.get("categories") or {}).get(key)
            if not cat:
                continue
            categories.append(
                {
                    "category": key,
                    "title": cat.get("title", key),
                    "count": cat.get("count", 0),
                    "subcategories": cat.get("subcategories", {}),
                    "hint": cat.get("hint", ""),
                }
            )
        return {
            "generated_at": self._map.get("generated_at", ""),
            "source_mode": self._map.get("source_mode", "read_only"),
            "categories": categories,
        }

    def render_directory(self) -> str:
        return render_cognitive_directory(self._map)

    def validate(self) -> List[str]:
        return validate_knowledge_map(self._map)

    # ---- 查询 ----

    def _category(self, category: str) -> Optional[Dict[str, Any]]:
        return (self._map.get("categories") or {}).get(category)

    @staticmethod
    def _compact(entry: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": entry.get("id", ""),
            "title": entry.get("title", ""),
            "summary": entry.get("summary", ""),
            "subcategory": entry.get("subcategory", ""),
            "source_type": entry.get("source_type", "base"),
        }

    def search(
        self,
        category: str,
        query: str = "",
        subcategory: str = "",
        limit: int = 20,
    ) -> Dict[str, Any]:
        """关键词检索（兜底）。query 为空时返回该入口/子类的全部条目。"""
        cat = self._category(category)
        if not cat:
            return {"success": False, "error": f"未知顶层入口：{category}"}

        entries = cat.get("entries", [])
        if subcategory:
            entries = [e for e in entries if e.get("subcategory") == subcategory]

        limit = max(1, min(int(limit or 20), 100))
        q = (query or "").strip().lower()
        if not q:
            items = [self._compact(e) for e in entries[:limit]]
            return {
                "success": True,
                "category": category,
                "title": cat.get("title", category),
                "query": "",
                "total": len(entries),
                "returned": len(items),
                "items": items,
                "hint": cat.get("hint", ""),
            }

        scored = []
        for entry in entries:
            title = (entry.get("title") or "").lower()
            summary = (entry.get("summary") or "").lower()
            content = (entry.get("content") or "").lower()
            tags = entry.get("tags") or {}
            tag_text = " ".join(
                str(v) for values in tags.values() for v in (values if isinstance(values, list) else [values])
            ).lower()

            score = 0
            if q in title:
                score += 6
            if q in summary:
                score += 3
            if q in tag_text:
                score += 2
            if q in content:
                score += 1
            if score:
                scored.append((score, entry))

        scored.sort(key=lambda item: (-item[0], item[1].get("title", "")))
        limit = max(1, min(int(limit or 20), 100))
        items = []
        for score, entry in scored[:limit]:
            item = self._compact(entry)
            item["score"] = score
            items.append(item)

        return {
            "success": True,
            "category": category,
            "title": cat.get("title", category),
            "query": query,
            "total": len(scored),
            "returned": len(items),
            "items": items,
        }

    def _resolve(self, key: str) -> List[Dict[str, Any]]:
        """按 id、标题、id 末段解析条目（目录只列标题，get 需兼容）"""
        key = (key or "").strip()
        if not key:
            return []
        exact = self._entries.get(key)
        if exact is not None:
            return [exact]
        by_title = [e for e in self._entries.values() if e.get("title") == key]
        if by_title:
            return by_title
        by_short = [e for e in self._entries.values() if e.get("short_name") == key]
        if by_short:
            return by_short
        short = key.rsplit(".", 1)[-1]
        return [
            e for e in self._entries.values()
            if e.get("id", "").rsplit(".", 1)[-1] == short
        ]

    def get(self, entry_id: str) -> Dict[str, Any]:
        matches = self._resolve(entry_id)
        if len(matches) == 1:
            return {"success": True, "entry": matches[0]}
        if len(matches) > 1:
            candidates = "、".join(e.get("id", "") for e in matches[:10])
            return {
                "success": False,
                "error": f"条目名不唯一：{entry_id}，可选：{candidates}",
            }
        return {"success": False, "error": f"未找到条目：{entry_id}"}


# ---------------------------------------------------------------------------
# 单例注入（组合根在启动时调用）
# ---------------------------------------------------------------------------
_SERVICE: Optional[KnowledgeMapService] = None


def set_knowledge_service(service: Optional[KnowledgeMapService]) -> None:
    """注入/清空认知导图服务（测试可传 None 清理）"""
    global _SERVICE
    _SERVICE = service


def get_knowledge_service() -> Optional[KnowledgeMapService]:
    return _SERVICE
