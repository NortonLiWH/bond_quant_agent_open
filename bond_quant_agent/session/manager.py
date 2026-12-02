# -*- coding: utf-8 -*-
"""
会话管理模块
============
运行架构中会话能力的唯一入口：新建 / 删除 / 切换 / 列表 / 会话要素保存。

三层运行模型（2026-11-18）：
- Agent 实例（进程级）：每次程序运行创建一个，持有本管理器；
- 会话空间（会话级）：`SessionSpace`（sid + thread_id），负责会话要素分区管控；
- 对话单元（轮级）：一轮对话 = 一次完整工作流。

会话要素（一个会话空间的特征）：
- 历史上下文：LangGraph checkpointer（按 thread_id），由本管理器切换；
- 缓存资源：SessionStore（运行时内存），由本管理器在切换时原地覆盖、落盘于
  `Sessionbase/cache/<sid>/`；
- 会话状态：sid / thread_id / 标题 / 时间等，落盘于 `Sessionbase/sessions/<sid>.json`。
"""

import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Dict, List, Optional

from bond_quant_agent.session import element_store


@dataclass
class SessionSpace:
    """会话空间：会话要素的容器标识"""

    sid: str
    thread_id: str
    created_at: str
    updated_at: str
    has_memory: bool = True          # 档案是否带可续接的 thread_id（旧会话可能没有）


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _new_sid() -> str:
    return f"sess_{datetime.now():%Y%m%d_%H%M%S_%f}"


class SessionManager:
    """会话管理模块：新建 / 删除 / 切换 / 列表 / 保存会话要素"""

    def __init__(self, session_store, checkpointer=None):
        self._store = session_store
        self._checkpointer = checkpointer
        self._current: Optional[SessionSpace] = None

    # ----- 当前会话空间 -----
    @property
    def current(self) -> Optional[SessionSpace]:
        return self._current

    def create(self) -> SessionSpace:
        """新建会话空间：新 sid + 新 thread_id + 空缓存（旧会话由调用方先保存）"""
        now = _now()
        self._current = SessionSpace(
            sid=_new_sid(),
            thread_id=str(uuid.uuid4()),
            created_at=now,
            updated_at=now,
        )
        self._store.clear()
        self._store.mark_clean()
        return self._current

    def save(self, messages: Optional[List[dict]] = None) -> Optional[SessionSpace]:
        """保存当前会话要素

        - messages 不为 None：写会话档案（会话状态 + 展示消息）；
        - messages 为 None：只保存缓存资源（CLI 等无展示消息的场景）；
        - 缓存资源始终落盘（仅脏 tag）。
        """
        if self._current is None:
            return None
        sid = self._current.sid
        tid = self._current.thread_id
        if messages is not None:
            try:
                element_store.save_profile(sid, tid, messages)
            except Exception as e:  # noqa: BLE001 - 记录后继续抛出，由调用方提示用户
                print(f"[WARN] 会话档案保存失败（{sid}）：{e}")
                raise
        try:
            element_store.save_cache(sid, self._store)
        except Exception as e:  # noqa: BLE001 - 记录后继续抛出，由调用方提示用户
            print(f"[WARN] 会话缓存保存失败（{sid}）：{e}")
            raise
        self._current = replace(self._current, updated_at=_now())
        return self._current

    def switch(self, sid: str) -> Optional[SessionSpace]:
        """切换到历史会话空间：载入档案 + 缓存（原地覆盖 SessionStore）

        Returns:
            切换后的会话空间；档案不存在返回 None。
            旧会话（无 thread_id）仍可切换（has_memory=False），会分配新线程，
            仅恢复展示消息与缓存，不承诺续接记忆。
        """
        profile = element_store.load_profile(sid)
        if profile is None:
            return None
        tid = profile.get("thread_id")
        has_memory = bool(tid)
        if not tid:
            tid = str(uuid.uuid4())
        element_store.load_cache(sid, self._store)
        self._current = SessionSpace(
            sid=str(profile.get("sid") or sid),
            thread_id=str(tid),
            created_at=profile.get("created_at") or _now(),
            updated_at=profile.get("updated_at") or _now(),
            has_memory=has_memory,
        )
        return self._current

    def delete(self, sid: str) -> bool:
        """删除会话空间的三类要素：档案 JSON + 缓存目录 + checkpointer 线程

        顺序：先删 checkpointer 线程；失败时保留档案与缓存并返回 False，便于用户重试。
        这样不会出现「档案/缓存已删、但对话记忆仍留在 checkpoints.sqlite」的半删除状态。
        """
        profile = element_store.load_profile(sid)
        tid = (profile or {}).get("thread_id")

        if tid and self._checkpointer is not None:
            try:
                self._checkpointer.delete_thread(str(tid))
            except Exception as e:  # noqa: BLE001 - 删除失败必须让调用方感知
                print(f"[WARN] 会话删除失败：checkpointer 线程删除异常（{sid}）：{e}")
                return False

        profile_existed = profile is not None
        cache_existed = (element_store.CACHE_DIR / element_store._safe_sid(sid)).exists()
        ok_profile = element_store.delete_profile(sid)
        ok_cache = element_store.delete_cache(sid)

        profile_ok = ok_profile or not profile_existed
        cache_ok = ok_cache or not cache_existed
        if not profile_ok:
            print(f"[WARN] 会话删除未完成：档案删除失败（{sid}）")
        if not cache_ok:
            print(f"[WARN] 会话删除未完成：缓存删除失败（{sid}）")
        return profile_ok and cache_ok

    def list_sessions(self) -> List[Dict[str, Any]]:
        """列出全部历史会话（不含 messages，按更新时间倒序）"""
        return element_store.list_profiles()

    def load_profile(self, sid: str) -> Optional[Dict[str, Any]]:
        """读取会话档案（供展示层恢复 messages）"""
        return element_store.load_profile(sid)
