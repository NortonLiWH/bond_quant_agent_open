# -*- coding: utf-8 -*-
"""
会话要素保存子模块
==================
负责会话要素的落盘与读取（会话管理模块的存储面）：

- 历史上下文：`Sessionbase/checkpoints.sqlite`（LangGraph SqliteSaver，按 thread_id）
- 会话状态 + 展示消息：`Sessionbase/sessions/<sid>.json`（会话空间档案）
- 缓存资源：`Sessionbase/cache/<sid>/`（manifest.json + 每 tag 一份 parquet）

设计口径（2026-11-18）：
- 会话要素是**项目运行缓存**，不是分析结果沉淀，故不写入 `Database/`；
  与 `Database`（分析沉淀）、`Factorsbase`（因子库）平级，单独成库。
- 缓存资源按会话空间独立保存；每轮只落盘脏 tag，切换/新建/删除前强制全量保存。
- parquet 为主格式（运行环境已装 pyarrow）；单 tag 超限或序列化失败时跳过并记入
  manifest，不阻断会话保存。
"""

import hashlib
import json
import os
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from bond_quant_agent.core.config import global_config

# 会话要素库根目录（模块级常量，测试可 monkeypatch 到临时目录）
SESSION_BASE_DIR = global_config.SESSION_BASE_DIR
SESSIONS_DIR = SESSION_BASE_DIR / "sessions"
CACHE_DIR = SESSION_BASE_DIR / "cache"

_LOCK = threading.RLock()
_TITLE_MAX = 24                       # 标题截断长度（与右侧「对话导航」条目一致）
_MANIFEST_VERSION = 1                 # 缓存 manifest 版本
_MAX_TAG_BYTES = 100 * 1024 * 1024    # 单 tag 落盘上限 100 MB
_MAX_SESSION_BYTES = 512 * 1024 * 1024  # 单会话落盘上限 512 MB


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _safe_sid(sid: str) -> str:
    """会话 id 去噪：只保留文件名安全字符，避免路径穿越"""
    return "".join(c for c in str(sid) if c.isalnum() or c in "_-") or "unknown"


def _profile_path(sid: str) -> Path:
    return SESSIONS_DIR / f"{_safe_sid(sid)}.json"


def _cache_dir(sid: str) -> Path:
    return CACHE_DIR / _safe_sid(sid)


def _manifest_path(sid: str) -> Path:
    return _cache_dir(sid) / "manifest.json"


def _ensure_dirs() -> None:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _write_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    """临时文件 + 原子替换，避免写入中断留下半成品"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def _tag_filename(tag: str) -> str:
    """tag → 文件名（tag 含 ':' 与日期范围，用稳定哈希避免非法字符）"""
    return hashlib.sha1(str(tag).encode("utf-8")).hexdigest()[:16] + ".parquet"


# ---------------- 标题与分组（纯函数，可直接单测） ----------------

def title_from_messages(messages: Optional[List[dict]]) -> str:
    """会话标题 = 首条用户提问（空白折叠 + 截断 24 字）；无提问时回退占位"""
    for m in messages or []:
        if m.get("role") == "user":
            one = " ".join((m.get("content") or "").split())
            if one:
                return (one[:_TITLE_MAX] + "…") if len(one) > _TITLE_MAX else one
    return "（空会话）"


def group_bucket(updated_at: Optional[str], now: Optional[datetime] = None) -> str:
    """按最近更新时间分组：今天 / 昨天 / 本周内 / 更早（无法解析归入「更早」）"""
    now = now or datetime.now()
    try:
        dt = datetime.strptime(str(updated_at)[:19], "%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return "更早"
    days = (now.date() - dt.date()).days
    if days <= 0:
        return "今天"
    if days == 1:
        return "昨天"
    if days <= 7:
        return "本周内"
    return "更早"


# ---------------- 会话档案（会话状态 + 展示消息） ----------------

def save_profile(sid: str, thread_id: Optional[str],
                 messages: Optional[List[dict]]) -> Dict[str, Any]:
    """落盘一个会话档案（覆盖写）；created_at 沿用已有值，updated_at 更新为当前时间"""
    _ensure_dirs()
    path = _profile_path(sid)
    created_at = _now()
    if path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                created_at = json.load(f).get("created_at") or created_at
        except (json.JSONDecodeError, OSError):
            pass
    msgs = list(messages or [])
    rec = {
        "sid": str(sid),
        "thread_id": str(thread_id) if thread_id else None,
        "title": title_from_messages(msgs),
        "created_at": created_at,
        "updated_at": _now(),
        "message_count": len(msgs),
        "messages": msgs,
    }
    with _LOCK:
        _write_json_atomic(path, rec)
    return rec


def load_profile(sid: str) -> Optional[Dict[str, Any]]:
    """读取一个会话档案全量；不存在或损坏返回 None"""
    path = _profile_path(sid)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def list_profiles() -> List[Dict[str, Any]]:
    """列出全部会话元数据（不含 messages），按 updated_at 倒序（最近在前）"""
    if not SESSIONS_DIR.is_dir():
        return []
    out = []
    for p in SESSIONS_DIR.glob("*.json"):
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        out.append({
            "sid": rec.get("sid") or p.stem,
            "thread_id": rec.get("thread_id"),
            "title": rec.get("title") or "（空会话）",
            "created_at": rec.get("created_at"),
            "updated_at": rec.get("updated_at"),
            "message_count": rec.get("message_count", len(rec.get("messages") or [])),
        })
    out.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
    return out


def rename_profile(sid: str, title: str) -> bool:
    """改标题（只改 title 字段，不动消息）"""
    rec = load_profile(sid)
    if rec is None:
        return False
    rec["title"] = str(title).strip() or rec.get("title") or "（空会话）"
    with _LOCK:
        _write_json_atomic(_profile_path(sid), rec)
    return True


def delete_profile(sid: str) -> bool:
    """删除会话档案文件"""
    path = _profile_path(sid)
    if not path.exists():
        return False
    try:
        path.unlink()
        return True
    except OSError:
        return False


# ---------------- 缓存资源（SessionStore 落盘） ----------------

def _load_manifest(sid: str) -> Optional[Dict[str, Any]]:
    path = _manifest_path(sid)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def _meta_map(store) -> Dict[str, Dict[str, Any]]:
    """SessionStore.list() → {tag: meta}"""
    out = {}
    for item in store.list():
        tag = item.get("tag")
        if tag:
            out[tag] = {k: v for k, v in item.items() if k != "tag"}
    return out


def save_cache(sid: str, store, dirty_only: bool = True) -> Dict[str, Any]:
    """把 SessionStore 的缓存资源落盘到 `Sessionbase/cache/<sid>/`

    Args:
        sid: 会话空间 id
        store: SessionStore 实例
        dirty_only: True 时只写脏 tag（每轮保存）；False 时全量写（切换/新建前兜底）

    Returns:
        统计信息：saved / removed / skipped / evicted / total_bytes
    """
    with _LOCK:
        _ensure_dirs()
        cdir = _cache_dir(sid)
        cdir.mkdir(parents=True, exist_ok=True)

        old = _load_manifest(sid) or {}
        tags_meta: Dict[str, Dict[str, Any]] = dict(old.get("tags") or {})
        metas = _meta_map(store)
        dirty = store.dirty_tags() if dirty_only else set(metas.keys())

        saved, removed, skipped = [], [], []

        for tag in sorted(dirty):
            if store.exists(tag):
                df = store.get(tag)
                size = int(df.memory_usage(deep=True).sum()) if df is not None else 0
                if size > _MAX_TAG_BYTES:
                    skipped.append({"tag": tag, "reason": "单 tag 超限", "bytes": size})
                    continue
                fname = _tag_filename(tag)
                path = cdir / fname
                tmp = path.with_suffix(".parquet.tmp")
                try:
                    df.to_parquet(tmp)
                    os.replace(tmp, path)
                except Exception as e:  # noqa: BLE001 - 单 tag 失败不阻断整会话保存
                    try:
                        if tmp.exists():
                            tmp.unlink()
                    except OSError:
                        pass
                    skipped.append({"tag": tag, "reason": f"序列化失败：{e}", "bytes": size})
                    continue
                tags_meta[tag] = {
                    "file": fname,
                    "rows": int(len(df)),
                    "columns": [str(c) for c in df.columns],
                    "meta": metas.get(tag, {}),
                }
                saved.append(tag)
            else:
                # 会话内已移除的 tag → 同步删除落盘文件
                entry = tags_meta.pop(tag, None)
                if entry:
                    try:
                        (cdir / entry.get("file", "")).unlink(missing_ok=True)
                    except OSError:
                        pass
                removed.append(tag)

        # 容量治理：按 meta.created_at 最旧优先淘汰，直到低于单会话上限
        def _entry_size(entry: Dict[str, Any]) -> int:
            try:
                return int((cdir / entry.get("file", "")).stat().st_size)
            except OSError:
                return 0

        evicted = []
        total = sum(_entry_size(e) for e in tags_meta.values())
        if total > _MAX_SESSION_BYTES:
            ordered = sorted(
                tags_meta.items(),
                key=lambda kv: (kv[1].get("meta") or {}).get("created_at", ""),
            )
            for tag, entry in ordered:
                if total <= _MAX_SESSION_BYTES:
                    break
                size = _entry_size(entry)
                try:
                    (cdir / entry.get("file", "")).unlink(missing_ok=True)
                except OSError:
                    pass
                tags_meta.pop(tag, None)
                total -= size
                evicted.append({"tag": tag, "bytes": size})

        manifest = {
            "version": _MANIFEST_VERSION,
            "saved_at": _now(),
            "tags": tags_meta,
            "skipped": skipped,
            "evicted": evicted,
        }
        _write_json_atomic(_manifest_path(sid), manifest)
        store.mark_clean()

        return {
            "saved": saved,
            "removed": removed,
            "skipped": skipped,
            "evicted": evicted,
            "total_bytes": total,
        }


def load_cache(sid: str, store) -> Dict[str, Any]:
    """从 `Sessionbase/cache/<sid>/` 载入缓存资源，**原地覆盖** SessionStore

    原地覆盖（不重建实例）保证装配期已注入的闭包/工具引用继续有效。
    无 manifest / 版本不符 / 文件损坏时按空缓存处理（清空当前 store），不阻断切换。
    """
    with _LOCK:
        manifest = _load_manifest(sid)
        data: Dict[str, pd.DataFrame] = {}
        meta: Dict[str, Dict[str, Any]] = {}
        missing: List[str] = []

        if manifest and manifest.get("version") == _MANIFEST_VERSION:
            cdir = _cache_dir(sid)
            for tag, entry in (manifest.get("tags") or {}).items():
                path = cdir / entry.get("file", "")
                if not path.exists():
                    missing.append(tag)
                    continue
                try:
                    data[tag] = pd.read_parquet(path)
                    meta[tag] = dict(entry.get("meta") or {})
                except Exception:  # noqa: BLE001 - 单文件损坏跳过
                    missing.append(tag)

        store.replace_all(data, meta)
        return {"loaded": len(data), "missing": missing}


def delete_cache(sid: str) -> bool:
    """删除一个会话的缓存目录"""
    cdir = _cache_dir(sid)
    if not cdir.exists():
        return False
    try:
        shutil.rmtree(cdir)
        return True
    except OSError:
        return False


def delete_elements(sid: str) -> bool:
    """删除会话档案 + 缓存资源（历史上下文由调用方按 thread_id 删除）"""
    ok_profile = delete_profile(sid)
    ok_cache = delete_cache(sid)
    return ok_profile or ok_cache
