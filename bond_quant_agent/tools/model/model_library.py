# -*- coding: utf-8 -*-
"""
模型库存储层（纯数据层）
========================
管理 Database/models/model_library.json 的读写：模型库元数据表
（模型的展示名/描述/默认参数/参数网格/启用开关）。

与因子库的差异（用户定性，2026-10-08）：
- 因子库承载「底层算子结构」（公式/表达式/可求值校验）；机器学习模型类由
  代码直接注册在 MODEL_REGISTRY（tools/model/model_registry.py，一行新增），
  因此**模型库只存元数据**，不做算子结构。
- 组合（模型组）与槽的读写由 model_group_store.py 承载。

本模块为纯数据层，不暴露为 LLM 工具；管理行为由 tools/model/model_store_tool.py 承载。
"""

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# 模型库存储文件：Database/models/model_library.json
_STORE_PATH = (
    Path(__file__).parent.parent.parent.parent
    / "Database" / "models" / "model_library.json"
)

_WRITE_LOCK = threading.Lock()

# 种子元数据（首次建库 / 新增代码注册模型时补种；幂等）
# 参数网格源为原 tuning_nodes._DEFAULT_PARAM_GRIDS（2026-10-08 迁入模型库元数据）
_SEED_META: Dict[str, Dict[str, Any]] = {
    "gbdt": {
        "display_name": "梯度提升树（GBDT）",
        "description": "基于梯度提升树的分类模型，特征重要性可解释，训练快",
        "default_params": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
        "param_grid": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
        },
    },
    "rnn": {
        "display_name": "循环神经网络（LSTM）",
        "description": "基于 PyTorch LSTM 的时序分类模型，按滑动窗口建模，训练较慢",
        "default_params": {"window_size": 5, "hidden_size": 32, "num_layers": 1},
        "param_grid": {
            "window_size": [3, 5],
            "hidden_size": [16, 32],
            "num_layers": [1, 2],
        },
    },
}


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _empty_store() -> Dict[str, Any]:
    return {"version": 1, "updated_at": None, "models": []}


def load_store() -> Dict[str, Any]:
    """加载模型库存储；文件不存在或损坏时返回空结构"""
    if not _STORE_PATH.exists():
        return _empty_store()
    try:
        with open(_STORE_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return _empty_store()
    data.setdefault("version", 1)
    data.setdefault("updated_at", None)
    data.setdefault("models", [])
    return data


def save_store(data: Dict[str, Any]) -> None:
    """持久化模型库存储；自动补齐 updated_at（临时文件 + 原子替换，防写入中断损坏）"""
    data["updated_at"] = _now()
    _STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _STORE_PATH.with_suffix(".json.tmp")
    with _WRITE_LOCK:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, _STORE_PATH)


def _seed_entry(name: str) -> Dict[str, Any]:
    """按种子元数据构造一个模型库条目（无种子则用通用兜底）"""
    seed = _SEED_META.get(name, {})
    return {
        "name": name,
        "display_name": seed.get("display_name", name),
        "description": seed.get("description", ""),
        "default_params": dict(seed.get("default_params", {})),
        "param_grid": dict(seed.get("param_grid", {})),
        "enabled": True,
        "source": "registry_seed",
        "created_at": _now(),
        "updated_at": _now(),
    }


def seed_from_registry() -> Dict[str, Any]:
    """遍历 MODEL_REGISTRY，为缺元数据的模型补种子条目（幂等，写回磁盘）

    已存在的条目原样保留（用户改过的元数据不被覆盖）。
    """
    from bond_quant_agent.tools.model.model_registry import MODEL_REGISTRY

    store = load_store()
    existing = {m.get("name") for m in store.get("models", [])}
    added: List[str] = []
    for name in MODEL_REGISTRY.keys():
        if name not in existing:
            store.setdefault("models", []).append(_seed_entry(name))
            added.append(name)
    if added:
        save_store(store)
        print(f"[MGROUP] 模型库补种 {len(added)} 个模型元数据：{', '.join(added)}")
    return store


def list_library() -> List[Dict[str, Any]]:
    """列出模型库全部条目（含未启用）"""
    return list(seed_from_registry().get("models", []))


def get_model(name: str) -> Optional[Dict[str, Any]]:
    """按名称获取模型库条目"""
    for m in load_store().get("models", []):
        if m.get("name") == name:
            return m
    return None


def get_param_grid(name: str) -> Optional[Dict[str, Any]]:
    """读取模型的默认参数网格（无条目或无网格返回 None）"""
    entry = get_model(name)
    if not entry:
        return None
    grid = entry.get("param_grid") or {}
    return dict(grid) if grid else None


def is_enabled(name: str) -> bool:
    """模型是否启用（条目缺失时按启用处理，避免误拦截）"""
    entry = get_model(name)
    if entry is None:
        return True
    return bool(entry.get("enabled", True))


def update_meta(
    name: str,
    display_name: Optional[str] = None,
    description: Optional[str] = None,
    default_params: Optional[Dict[str, Any]] = None,
    param_grid: Optional[Dict[str, Any]] = None,
    enabled: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """更新模型元数据（幂等；条目不存在返回 None）"""
    store = load_store()
    for m in store.get("models", []):
        if m.get("name") != name:
            continue
        if display_name is not None:
            m["display_name"] = display_name
        if description is not None:
            m["description"] = description
        if default_params is not None:
            m["default_params"] = dict(default_params)
        if param_grid is not None:
            m["param_grid"] = dict(param_grid)
        if enabled is not None:
            m["enabled"] = bool(enabled)
        m["updated_at"] = _now()
        save_store(store)
        return m
    return None