# -*- coding: utf-8 -*-
"""
存储布局迁移（一次性、幂等）
============================
2026-11-18 架构重构：
1. 会话要素迁出数据库 → 会话要素库 `Sessionbase/`
   - `Database/chat_sessions/checkpoints.sqlite`（+ -wal / -shm）→ `Sessionbase/checkpoints.sqlite`
   - `Database/chat_sessions/sessions/*.json` → `Sessionbase/sessions/`
2. 因子记忆归入数据库 → `Database/factor_memory/`
   - `Factorsbase/factor_memory.json`
   - `Factorsbase/factor_memory_index.json`
   - `Factorsbase/factor_performance_index.json`

约束：
- 仅在目标不存在时迁移，绝不覆盖已有新数据；
- 迁移失败只告警，不阻断启动（旧文件保留，可在下次启动重试）；
- 由 `AgentCompositionRoot.build` 在打开 checkpointer 之前调用。
"""

import json
import shutil
import sqlite3
from pathlib import Path
from typing import Tuple

from bond_quant_agent.core.config import global_config


def _move_if_absent(src: Path, dst: Path) -> bool:
    """目标不存在时才移动；失败只告警，返回是否移动成功"""
    if not src.exists():
        return False
    if dst.exists():
        print(f"[WARN] 存储迁移跳过（目标已存在）：{src} → {dst}")
        return False
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return True
    except Exception as e:  # noqa: BLE001 - 迁移失败不阻断启动
        print(f"[WARN] 存储迁移失败：{src} → {dst}：{e}")
        return False


def _json_is_empty(path: Path) -> bool:
    """JSON 是否为空内容（{} / [] / null）——空文件可被旧文件替换"""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data in (None, {}, [])
    except Exception:  # noqa: BLE001 - 无法解析按非空处理，绝不覆盖
        return False


def _move_json_allow_empty_dst(src: Path, dst: Path) -> bool:
    """JSON 迁移：目标不存在，或目标为空内容时，用旧文件替换"""
    if not src.exists():
        return False
    if dst.exists():
        if not _json_is_empty(dst):
            print(f"[WARN] JSON 迁移跳过（目标已有数据）：{src} → {dst}")
            return False
        try:
            dst.unlink()
        except OSError as e:
            print(f"[WARN] 清理空 JSON 失败：{e}")
            return False
    return _move_if_absent(src, dst)


def _sqlite_has_no_checkpoints(path: Path) -> bool:
    """目标 sqlite 是否为空库（无 checkpoints 表或零行）——空库可被旧库替换"""
    try:
        conn = sqlite3.connect(str(path))
        try:
            cur = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'"
            )
            if cur.fetchone() is None:
                return True
            cur = conn.execute("SELECT COUNT(*) FROM checkpoints")
            return int(cur.fetchone()[0]) == 0
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 - 无法判定时按非空处理，绝不覆盖
        return False


def _migrate_checkpoints(legacy_dir: Path) -> int:
    """checkpointer 迁移：目标不存在，或目标为空库时，用旧库替换"""
    src = legacy_dir / "checkpoints.sqlite"
    dst = global_config.SESSION_BASE_DIR / "checkpoints.sqlite"
    if not src.exists():
        return 0
    if dst.exists():
        if not _sqlite_has_no_checkpoints(dst):
            print(f"[WARN] checkpointer 迁移跳过（目标已有会话数据）：{src} → {dst}")
            return 0
        try:
            for suffix in ("-wal", "-shm"):
                (dst.parent / f"checkpoints.sqlite{suffix}").unlink(missing_ok=True)
            dst.unlink()
        except OSError as e:
            print(f"[WARN] 清理空 checkpointer 失败：{e}")
            return 0

    moved = 0
    # WAL/SHM 先移，主库最后移（与 sqlite 的文件依赖顺序一致）
    for name in ("checkpoints.sqlite-wal", "checkpoints.sqlite-shm", "checkpoints.sqlite"):
        src_file = legacy_dir / name
        dst_file = global_config.SESSION_BASE_DIR / name
        if _move_if_absent(src_file, dst_file):
            moved += 1
    return moved


def _migrate_session_storage() -> int:
    """会话要素：Database/chat_sessions → Sessionbase"""
    legacy_dir = global_config.PROJECT_ROOT / "Database" / "chat_sessions"
    if not legacy_dir.exists():
        return 0

    moved = _migrate_checkpoints(legacy_dir)

    # 展示侧会话档案
    legacy_sessions = legacy_dir / "sessions"
    if legacy_sessions.is_dir():
        for src in legacy_sessions.glob("*.json"):
            dst = global_config.SESSION_BASE_DIR / "sessions" / src.name
            if _move_if_absent(src, dst):
                moved += 1
        try:
            legacy_sessions.rmdir()      # 仅在空目录时删除
        except OSError:
            pass

    try:
        legacy_dir.rmdir()
    except OSError:
        pass

    if moved:
        print(f"[OK] 会话要素已迁入 {global_config.SESSION_BASE_DIR}（{moved} 个文件）")
    return moved


def _migrate_factor_memory() -> int:
    """因子记忆：Factorsbase → Database/factor_memory"""
    names = (
        "factor_memory.json",
        "factor_memory_index.json",
        "factor_performance_index.json",
    )
    moved = 0
    for name in names:
        src = global_config.PROJECT_ROOT / "Factorsbase" / name
        dst = global_config.FACTOR_MEMORY_DIR / name
        if _move_json_allow_empty_dst(src, dst):
            moved += 1
    if moved:
        print(f"[OK] 因子记忆已迁入 {global_config.FACTOR_MEMORY_DIR}（{moved} 个文件）")
    return moved


def migrate_storage_layout() -> Tuple[int, int]:
    """执行全部迁移，返回 (会话要素迁移数, 因子记忆迁移数)"""
    return _migrate_session_storage(), _migrate_factor_memory()
