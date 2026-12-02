# -*- coding: utf-8 -*-
"""
因子生命周期状态存储层（数据访问，不承载工具行为）

管理 Factorsbase/factor_lifecycle.json 的读写，实现生命周期跨会话持久化：
- active_lifecycle: 当前进行中的生命周期（step / current_combo_id / last_action / history）
- completed_lifecycles: 已固化（finalize）的生命周期归档

设计原则（见《因子生命周期流程升级指引》v4.0）：
- 生命周期跨会话：通过 factor_lifecycle.json 持久化状态，中断可续做；
- 进程状态（step/history）与持久数据（factor_combinations.json）分离；
- 该文件是"状态跟踪"，组合名单本身仍以 factor_combinations.json 为准。

该模块为纯数据层，不暴露为 LLM 工具；行为编排由 factor_lifecycle 工具与
run_factor_analysis 工作流入口共同记录。
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional

# 存储路径（Factorsbase/factor_lifecycle.json，Factors 库数据区）
_STORE_PATH = (
    Path(__file__).parent.parent.parent.parent
    / "Factorsbase" / "factor_lifecycle.json"
)

# history 保留上限（防无限增长）
_MAX_HISTORY = 50


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# action -> 生命周期阶段 step 映射（四步生命周期：导入→建组合→绑槽→分析→固化）
# 值为 None 的 action 不改变当前阶段
_ACTION_STEP = {
    "import": "imported",
    "create_combo": "combo_created",
    "update_combo": None,
    "delete_combo": None,
    "bind_combo": "combo_bound",
    "switch_combo": "combo_bound",
    "unbind_combo": None,
    "finalize_combo": "finalized",
    "analyze": "analyzed",
}


def _default_store() -> Dict[str, Any]:
    return {
        "version": 1,
        "active_lifecycle": {
            "step": None,
            "current_combo_id": None,
            "last_action": None,
            "history": [],
        },
        "completed_lifecycles": [],
    }


def load_store() -> Dict[str, Any]:
    """加载生命周期状态；文件不存在或损坏时返回默认空结构"""
    if not _STORE_PATH.exists():
        return _default_store()
    try:
        with open(_STORE_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return _default_store()
    data.setdefault("version", 1)
    al = data.setdefault("active_lifecycle", {})
    al.setdefault("step", None)
    al.setdefault("current_combo_id", None)
    al.setdefault("last_action", None)
    al.setdefault("history", [])
    data.setdefault("completed_lifecycles", [])
    return data


def save_store(data: Dict[str, Any]) -> None:
    """持久化生命周期状态；自动补齐 updated_at"""
    data["updated_at"] = _now()
    _STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def record(action: str, **fields: Any) -> Dict[str, Any]:
    """记录一次生命周期操作：推进阶段、追加 history，返回更新后的 active_lifecycle

    action 为操作名（import/create_combo/bind_combo/.../analyze），
    fields 为随该操作记录的附加字段（如 combo_id/slot/count/periods）。
    """
    store = load_store()
    al = store["active_lifecycle"]

    entry = {"action": action, "time": _now()}
    entry.update(fields)
    al.setdefault("history", []).append(entry)
    if len(al["history"]) > _MAX_HISTORY:
        al["history"] = al["history"][-_MAX_HISTORY:]

    step = _ACTION_STEP.get(action)
    if step is not None:
        al["step"] = step

    combo_id = fields.get("combo_id")
    if action == "delete_combo" and combo_id and al.get("current_combo_id") == combo_id:
        al["current_combo_id"] = None
    elif combo_id:
        al["current_combo_id"] = combo_id

    al["last_action"] = action
    save_store(store)
    return al


def mark_finalized(combo_id: str, slot: Optional[str] = None) -> bool:
    """归档一个已固化（finalize）的生命周期到 completed_lifecycles；已存在返回 False"""
    store = load_store()
    done = store.setdefault("completed_lifecycles", [])
    if any(c.get("combo_id") == combo_id for c in done):
        return False
    done.append({
        "combo_id": combo_id,
        "slot": slot,
        "finalized_at": _now(),
    })
    save_store(store)
    return True
