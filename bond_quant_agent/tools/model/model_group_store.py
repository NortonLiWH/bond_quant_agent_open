# -*- coding: utf-8 -*-
"""
模型组存储层（数据访问，不承载工具行为）
========================================
管理模式 Database/models/model_groups.json 的读写：
- slots:       工作流模型槽（slot -> group_id，一对一，可切换）；当前仅 model_group 一槽
- groups:      模型组列表（组 = 成员名单 roster + 组层指标 group_level_data + 元数据）
- train_params:训练参数暂存（展示用：供 Web 侧边栏「🧪 训练参数」实时显示；2026-10-10 起）

与因子组合/因子库对齐（用户定性，2026-10-08）：功能、逻辑、权限一致——
组合只存参赛名单、字段结构与生命周期（draft/active）、槽绑定语义完全对齐
factor_combo_store；差异仅在「模型库不做底层算子结构」。

历史迁移：旧模型循环槽 model_training_loop（存于 Database/models/model_store.json
的 slots.model_training_loop，值为模型名数组）在 load_store 时一次性迁移为新槽
model_group 的组绑定，并清空旧槽（幂等）。

本模块为纯数据层，不暴露为 LLM 工具；管理行为由 tools/model/model_store_tool.py 承载。
"""

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# 模型组存储文件：Database/models/model_groups.json
_STORE_PATH = (
    Path(__file__).parent.parent.parent.parent
    / "Database" / "models" / "model_groups.json"
)

# 旧模型存储文件（仅用于历史槽一次性迁移读取/清空）
_LEGACY_STORE_PATH = (
    Path(__file__).parent.parent.parent.parent
    / "Database" / "models" / "model_store.json"
)

_WRITE_LOCK = threading.Lock()

# 系统内已知的工作流模型槽（当前仅一个：模型组）
_KNOWN_SLOTS = ["model_group"]

# 旧槽名 → 新槽名（load_store 时一次性迁移，迁移后清空旧槽）
_LEGACY_SLOT = "model_training_loop"

# 单个模型组成员上限（防失控循环；训练工作流 recursion_limit 需覆盖逐模型步数）
MAX_GROUP_MODELS = 10


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _migrate_legacy_loop_slot(data: Dict[str, Any]) -> bool:
    """旧模型循环名单 → 新模型组槽（幂等，迁移后清空旧文件中的名单）

    旧结构：model_store.json 的 slots.model_training_loop = ["gbdt", "rnn"]
    迁移：若旧名单非空且新槽未绑定 → 在**同一 data 结构内**直接建组并绑定 model_group
    （不调用 create_group，避免嵌套 load/save 造成组丢失与递归）；随后清空旧名单
    （写回旧文件），保证再次调用不重复创建；返回 True 时由调用方 save_store(data) 落盘。
    """
    if not _LEGACY_STORE_PATH.exists():
        return False
    try:
        with open(_LEGACY_STORE_PATH, encoding="utf-8") as f:
            legacy = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False

    legacy_names = list((legacy.get("slots") or {}).get(_LEGACY_SLOT) or [])
    if not legacy_names:
        return False

    slots = data.setdefault("slots", {})
    migrated = False
    if not slots.get("model_group"):
        try:
            names = validate_members(legacy_names)
        except ValueError as e:
            names = []
            print(f"[MGROUP] 旧槽 {_LEGACY_SLOT} 名单无法迁移：{e}")
        if names:
            group_id = _next_group_id(data)
            data.setdefault("groups", []).append({
                "group_id": group_id,
                "name": "迁移自模型循环名单",
                "description": f"由旧槽 {_LEGACY_SLOT} 自动迁移生成（2026-10-08）",
                "status": "draft",
                "source": "legacy_migration",
                "created_at": _now(),
                "updated_at": _now(),
                "roster": [{"name": n} for n in names],
                "group_level_data": {},
            })
            slots["model_group"] = group_id
            print(f"[MGROUP] 模型槽迁移: {_LEGACY_SLOT} → model_group"
                  f"（旧名单 {len(names)} 个模型已建为组 {group_id}）")
            migrated = True

    # 清空旧名单（写回旧文件），保证幂等
    try:
        legacy.setdefault("slots", {})[_LEGACY_SLOT] = []
        legacy["updated_at"] = _now()
        with open(_LEGACY_STORE_PATH, "w", encoding="utf-8") as f:
            json.dump(legacy, f, ensure_ascii=False, indent=2)
    except OSError:
        pass
    return migrated


def load_store() -> Dict[str, Any]:
    """加载模型组存储；文件不存在或损坏时返回空结构

    含旧槽一次性迁移（幂等，迁移后写回磁盘）。
    """
    if not _STORE_PATH.exists():
        data = {"version": 1, "updated_at": None, "slots": {}, "groups": []}
    else:
        try:
            with open(_STORE_PATH, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            data = {"version": 1, "updated_at": None, "slots": {}, "groups": []}
    data.setdefault("version", 1)
    data.setdefault("slots", {})
    data.setdefault("groups", [])

    if _migrate_legacy_loop_slot(data):
        save_store(data)

    return data


def save_store(data: Dict[str, Any]) -> None:
    """持久化模型组存储；自动补齐 updated_at（临时文件 + 原子替换，防写入中断损坏）"""
    data["updated_at"] = _now()
    _STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _STORE_PATH.with_suffix(".json.tmp")
    with _WRITE_LOCK:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, _STORE_PATH)


def validate_members(names: List[str]) -> List[str]:
    """校验成员模型名（存在 + 已启用），返回清洗后的去重保序名单

    Raises:
        ValueError: 名单为空 / 含未注册模型 / 含未启用模型 / 超出上限
    """
    from bond_quant_agent.tools.model import model_library

    cleaned = [n.strip() for n in (names or []) if n and n.strip()]
    seen = set()
    cleaned = [n for n in cleaned if not (n in seen or seen.add(n))]
    if not cleaned:
        raise ValueError("模型组成员名单为空：请至少提供一个模型名")
    if len(cleaned) > MAX_GROUP_MODELS:
        raise ValueError(f"模型组最多 {MAX_GROUP_MODELS} 个模型（当前 {len(cleaned)} 个）")

    available = {m.get("name") for m in model_library.list_library()}
    missing = [n for n in cleaned if n not in available]
    if missing:
        raise ValueError(f"以下模型不在模型库中：{missing}，可用模型：{sorted(available)}")
    disabled = [n for n in cleaned if not model_library.is_enabled(n)]
    if disabled:
        raise ValueError(f"以下模型已停用，不能编入模型组：{disabled}")
    return cleaned


def list_groups(status: Optional[str] = None) -> List[Dict[str, Any]]:
    """列出全部模型组，可选按 status 过滤"""
    groups = load_store().get("groups", [])
    if status:
        groups = [g for g in groups if g.get("status") == status]
    return groups


def get_group(group_id: str) -> Optional[Dict[str, Any]]:
    """按 group_id 获取模型组"""
    for g in load_store().get("groups", []):
        if g.get("group_id") == group_id:
            return g
    return None


def _next_group_id(store: Dict[str, Any]) -> str:
    """生成下一个自增 group_id（group_YYYYMMDD_NNN）

    取当天已有 ID 的最大序号 + 1，而非按列表长度 + 1——
    否则删除任一同日组后新建会复用现存组的 ID。
    """
    date_part = datetime.now().strftime("%Y%m%d")
    prefix = f"group_{date_part}_"
    seqs = [
        int(str(g.get("group_id", ""))[len(prefix):])
        for g in store.get("groups", [])
        if str(g.get("group_id", "")).startswith(prefix)
        and str(g.get("group_id", ""))[len(prefix):].isdigit()
    ]
    return f"{prefix}{max(seqs, default=0) + 1:03d}"


def create_group(
    name: str,
    description: str,
    model_names: List[str],
) -> Dict[str, Any]:
    """创建新模型组（仅存名单与元数据）"""
    names = validate_members(model_names)
    store = load_store()
    group_id = _next_group_id(store)
    group = {
        "group_id": group_id,
        "name": name,
        "description": description,
        "status": "draft",
        "source": "manual",
        "created_at": _now(),
        "updated_at": _now(),
        "roster": [{"name": n} for n in names],
        "group_level_data": {},
    }
    store.setdefault("groups", []).append(group)
    save_store(store)
    return group


def update_group(
    group_id: str,
    name: Optional[str] = None,
    description: Optional[str] = None,
    model_names: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """更新模型组（名称/描述/成员名单）；组不存在返回 None"""
    names = validate_members(model_names) if model_names is not None else None
    store = load_store()
    for group in store.get("groups", []):
        if group.get("group_id") != group_id:
            continue
        if name is not None:
            group["name"] = name
        if description is not None:
            group["description"] = description
        if names is not None:
            group["roster"] = [{"name": n} for n in names]
        group["updated_at"] = _now()
        save_store(store)
        return group
    return None


def delete_group(group_id: str) -> bool:
    """删除模型组；若组正在被某槽引用则拒绝删除"""
    store = load_store()
    for slot, bound in store.get("slots", {}).items():
        if bound == group_id:
            raise ValueError(
                f"模型组 {group_id} 正被槽 {slot} 引用，请先 unbind 再删除"
            )
    before = len(store.get("groups", []))
    store["groups"] = [g for g in store.get("groups", []) if g.get("group_id") != group_id]
    if len(store["groups"]) == before:
        return False
    save_store(store)
    return True


def finalize_group(group_id: str) -> Optional[Dict[str, Any]]:
    """固化模型组：draft -> active（仅改状态，不动名单）"""
    if get_group(group_id) is None:
        return None
    return update_status(group_id, "active")


def update_status(group_id: str, status: str) -> Optional[Dict[str, Any]]:
    """更新模型组状态"""
    store = load_store()
    for group in store.get("groups", []):
        if group.get("group_id") != group_id:
            continue
        group["status"] = status
        group["updated_at"] = _now()
        save_store(store)
        return group
    return None


# ---- 工作流模型槽（slot） ----

def list_slots() -> Dict[str, Any]:
    """列出所有工作流模型槽的当前绑定（含未创建栏位的槽，值为 None）"""
    store = load_store()
    slots = dict(store.get("slots", {}))
    for slot in _KNOWN_SLOTS:
        slots.setdefault(slot, None)
    return slots


def get_slot_binding(slot: str) -> Optional[str]:
    """读取某模型槽当前绑定（未绑定返回 None）"""
    if slot not in _KNOWN_SLOTS:
        raise ValueError(f"未知的工作流模型槽：{slot}，可用：{_KNOWN_SLOTS}")
    store = load_store()
    return store.get("slots", {}).get(slot)


def bind_group(slot: str, group_id: str) -> Dict[str, Any]:
    """将模型组绑定到工作流模型槽（一对一）；组不存在或槽未知则抛出"""
    if slot not in _KNOWN_SLOTS:
        raise ValueError(f"未知的工作流模型槽：{slot}，可用：{_KNOWN_SLOTS}")
    group = get_group(group_id)
    if group is None:
        raise ValueError(f"模型组不存在：{group_id}")
    store = load_store()
    store.setdefault("slots", {})[slot] = group_id
    save_store(store)
    return {"slot": slot, "group_id": group_id}


def switch_group(slot: str, group_id: str) -> Dict[str, Any]:
    """将模型槽切换到另一模型组（同 bind 的写路径，语义强调换绑）"""
    return bind_group(slot, group_id)


def unbind_group(slot: str) -> Dict[str, Any]:
    """解绑工作流模型槽（恢复未绑定）"""
    if slot not in _KNOWN_SLOTS:
        raise ValueError(f"未知的工作流模型槽：{slot}，可用：{_KNOWN_SLOTS}")
    store = load_store()
    store.setdefault("slots", {})[slot] = None
    save_store(store)
    return {"slot": slot, "group_id": None}


# ---- 训练参数暂存（2026-10-10；供 Web 侧边栏「🧪 训练参数」实时显示） ----
#
# 定位：**展示用暂存**，不是执行配置——run_ml 的入参始终以调用参数为准。
# 写入时机：① Agent 呈现「参数确认清单」时（status="pending"，待确认）；
#           ② run_ml 训练成功后回写实际用参（status="used"，最近一次训练用参）。
# 读取方：Web 侧边栏「🤖 模型训练 → 🧪 训练参数」（web_app._render_init_sections）。

def save_train_params(params: Dict[str, Any], status: str = "pending") -> Dict[str, Any]:
    """记录训练参数暂存

    Args:
        params: 「展示项 → 文本」字典（如 {"数据来源": "260205_30min_Total_sorted.csv（本地文件）",
                "目标列": "target_binary"}）；文本由写入方提供、读取方原样展示，不做解析。
        status: pending=待确认 / used=最近一次训练用参
    """
    store = load_store()
    store["train_params"] = {
        "status": status,
        "updated_at": _now(),
        "params": {str(k): str(v) for k, v in dict(params or {}).items() if str(v).strip()},
    }
    save_store(store)
    return store["train_params"]


def get_train_params() -> Optional[Dict[str, Any]]:
    """读取训练参数暂存；无记录返回 None"""
    data = load_store().get("train_params")
    if not isinstance(data, dict) or not (data.get("params") or {}):
        return None
    return data