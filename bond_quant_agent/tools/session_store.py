# -*- coding: utf-8 -*-
"""
会话级数据仓库 — DataFrame 内存传递

工具间通过 tag 交换 pd.DataFrame，避免 CSV 序列化/反序列化开销。
CSV 仅在需要持久化存档时才写入磁盘。

Tag 命名约定：{bond_code}:{frequency}:{data_type}
示例：
    2600002:daily:kline     -- 日K线原始数据
    2600002:daily:factors   -- 日K线因子计算结果
    spread:2600002_260205:daily -- 利差数据
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


class SessionStore:
    """会话级内存数据仓库

    生命周期：
    - 每次 Agent 启动时创建空 Store
    - 工作流内部编排时 put/get 数据
    - 会话结束时 clear
    - 用户要求保存时，才调用 save() 写磁盘
    """

    def __init__(self):
        self._data: Dict[str, pd.DataFrame] = {}
        self._meta: Dict[str, Dict[str, Any]] = {}
        # 脏标记（2026-11-18）：记录自上次落盘后变更过的 tag，供会话要素按需保存
        self._dirty: set = set()

    def put(self, tag: str, df: pd.DataFrame, **metadata) -> str:
        """存储 DataFrame，返回 tag

        metadata 自动补充：rows, columns, created_at, source_tool
        """
        self._data[tag] = df
        self._meta[tag] = {
            "rows": len(df),
            "columns": list(df.columns),
            "created_at": datetime.now().isoformat(),
            **metadata,
        }
        self._dirty.add(tag)
        return tag

    def get(self, tag: str) -> pd.DataFrame:
        """按 tag 获取 DataFrame（内存引用，零拷贝）"""
        if tag not in self._data:
            available = ", ".join(self._data.keys()) or "(空)"
            raise KeyError(f"SessionStore 中不存在 tag='{tag}'，可用：{available}")
        return self._data[tag]

    def exists(self, tag: str) -> bool:
        """检查 tag 是否存在"""
        return tag in self._data

    def list(self) -> List[Dict[str, Any]]:
        """列出所有可用数据及其元数据"""
        result = []
        for tag, meta in self._meta.items():
            result.append({"tag": tag, **meta})
        return result

    def remove(self, tag: str) -> None:
        """移除指定 tag 的数据（记入脏标记，落盘时同步删除缓存文件）"""
        self._data.pop(tag, None)
        self._meta.pop(tag, None)
        self._dirty.add(tag)

    def save(self, tag: str, path: Path) -> None:
        """持久化存档（可选操作，仅在需要时调用）"""
        if tag not in self._data:
            raise KeyError(f"SessionStore 中不存在 tag='{tag}'")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._data[tag].to_csv(path, index=False, encoding="utf-8-sig")

    def clear(self) -> None:
        """会话结束时清理所有数据"""
        self._data.clear()
        self._meta.clear()
        self._dirty.clear()

    # ----- 会话要素保存支撑（2026-11-18） -----
    def dirty_tags(self) -> set:
        """自上次 mark_clean 以来变更过的 tag 集合"""
        return set(self._dirty)

    def mark_clean(self, tags=None) -> None:
        """清除脏标记；tags 为空时清除全部"""
        if tags is None:
            self._dirty.clear()
        else:
            self._dirty.difference_update(tags)

    def replace_all(self, data: Dict[str, pd.DataFrame],
                    meta: Dict[str, Dict[str, Any]]) -> None:
        """整体替换缓存内容（会话切换时原地覆盖，保持所有外部引用有效）"""
        self._data = dict(data or {})
        self._meta = dict(meta or {})
        self._dirty.clear()

    def summary(self) -> str:
        """生成摘要文本（用于启动时展示）"""
        if not self._data:
            return "SessionStore 为空"
        lines = [f"SessionStore 包含 {len(self._data)} 份数据："]
        for tag, meta in self._meta.items():
            rows = meta.get("rows", "?")
            cols = meta.get("columns", [])
            lines.append(f"  [{tag}] {rows}行 × {len(cols)}列")
        return "\n".join(lines)
