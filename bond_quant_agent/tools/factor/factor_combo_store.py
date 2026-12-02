# -*- coding: utf-8 -*-
"""
因子组合存储层（数据访问，不承载工具行为）

管理 Factorsbase/factor_combinations.json 的读写：
- slots: 工作流组合槽（slot -> combo_id，一对一，可切换）
- combos: 因子组合列表（组合 = 名单 roster + 组合层指标 combo_level_data + 元数据）
- fa_params: 分析参数暂存（展示用：供 Web 侧边栏「🧮 因子分析 → 🧪 分析参数」实时显示；2026-10-10 起）

设计原则（见《因子生命周期流程升级指引》v4.0）：
- 因子承载特征（公式/说明/评价指标），组合只是容器；
- 组合只存参赛名单（roster）与组合层指标（球队数据），不复制因子个人 IC；
- 每个工作流唯一组合槽绑一个组合，可 bind/switch/unbind 动态换绑。

该模块为纯数据层，不暴露为 LLM 工具；行为编排由 factor_lifecycle 工具承载。
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any

# 存储路径（Factorsbase/factor_combinations.json，Factors 库数据区）
_STORE_PATH = (
    Path(__file__).parent.parent.parent.parent
    / "Factorsbase" / "factor_combinations.json"
)

# 系统内已知的工作流组合槽
# 技术分析与期货技术分析按频率分绑（强制）：各自 :daily / :30min 两槽必须绑定组合，
# 未绑定由工具入口拦截提示；均不设整体槽
# （原 technical_analysis 整体槽 2026-09-01 移除；原 futures_technical_analysis 整体槽
#   2026-09-20 移除，load_store 自动将旧槽绑定迁移至两个频率槽）
# 现券日内 intraday_analysis 与期货日内 futures_intraday_analysis 均为**强制整体槽**：
# 未绑定时由工具入口预检查拦截（两者绑定逻辑一致，2026-10-23）
_KNOWN_SLOTS = [
    "factor_analysis",
    "technical_analysis:daily",
    "technical_analysis:30min",
    "intraday_analysis",
    "futures_intraday_analysis",
    "futures_technical_analysis:daily",
    "futures_technical_analysis:30min",
    "model_training",
]

# 历史槽 → 现行槽迁移表（load_store 时一次性执行，迁移后删除旧槽）
_LEGACY_SLOT_MIGRATIONS = {
    "futures_technical_analysis": [
        "futures_technical_analysis:daily",
        "futures_technical_analysis:30min",
    ],
    # 期货日内按频率槽 → 整体槽（2026-10-23 与现券 intraday_analysis 口径对齐）
    "futures_intraday_analysis:30min": ["futures_intraday_analysis"],
}


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_store() -> Dict[str, Any]:
    """加载组合存储；文件不存在或损坏时返回空结构

    含历史槽一次性迁移：旧整体槽（如 futures_technical_analysis）的绑定
    自动复制到对应按频率槽并删除旧槽（幂等，迁移后写回磁盘）。
    """
    if not _STORE_PATH.exists():
        return {"version": 1, "updated_at": None, "slots": {}, "combos": []}
    try:
        with open(_STORE_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"version": 1, "updated_at": None, "slots": {}, "combos": []}
    data.setdefault("version", 1)
    data.setdefault("slots", {})
    data.setdefault("combos", [])

    # 历史整体槽 → 按频率槽一次性迁移（幂等）
    migrated = False
    slots = data.get("slots", {})
    for legacy_slot, new_slots in _LEGACY_SLOT_MIGRATIONS.items():
        if legacy_slot in slots and slots.get(legacy_slot):
            for ns in new_slots:
                if not slots.get(ns):
                    slots[ns] = slots[legacy_slot]
            del slots[legacy_slot]
            migrated = True
            print(f"[MIGRATE] 组合槽迁移: {legacy_slot} → {' / '.join(new_slots)}"
                  f"（原绑定 {slots.get(new_slots[0], '')} 已复制到现行槽）")
    if migrated:
        save_store(data)

    return data


def save_store(data: Dict[str, Any]) -> None:
    """持久化组合存储；自动补齐 updated_at"""
    data["updated_at"] = _now()
    _STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def list_combos(status: Optional[str] = None) -> List[Dict[str, Any]]:
    """列出全部组合，可选按 status 过滤"""
    store = load_store()
    combos = store.get("combos", [])
    if status:
        combos = [c for c in combos if c.get("status") == status]
    return combos


def get_combo(combo_id: str) -> Optional[Dict[str, Any]]:
    """按 combo_id 获取组合"""
    for c in load_store().get("combos", []):
        if c.get("combo_id") == combo_id:
            return c
    return None


def _next_combo_id(store: Dict[str, Any]) -> str:
    """生成下一个自增 combo_id（combo_YYYYMMDD_NNN）"""
    seq = len(store.get("combos", [])) + 1
    date_part = datetime.now().strftime("%Y%m%d")
    return f"combo_{date_part}_{seq:03d}"


def create_combo(
    name: str,
    description: str,
    factor_names: List[str],
) -> Dict[str, Any]:
    """创建新组合（仅存名单与元数据，不存因子个人数据）"""
    store = load_store()
    combo_id = _next_combo_id(store)
    roster = [{"name": n} for n in factor_names]
    combo = {
        "combo_id": combo_id,
        "name": name,
        "description": description,
        "status": "draft",
        "source": "manual",
        "created_at": _now(),
        "updated_at": _now(),
        "roster": roster,
        "combo_level_data": {},
    }
    store.setdefault("combos", []).append(combo)
    save_store(store)
    return combo


def update_combo(
    combo_id: str,
    name: Optional[str] = None,
    description: Optional[str] = None,
    factor_names: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """更新组合（名称/描述/名单）；组合不存在返回 None"""
    store = load_store()
    for combo in store.get("combos", []):
        if combo.get("combo_id") != combo_id:
            continue
        if name is not None:
            combo["name"] = name
        if description is not None:
            combo["description"] = description
        if factor_names is not None:
            combo["roster"] = [{"name": n} for n in factor_names]
        combo["updated_at"] = _now()
        save_store(store)
        return combo
    return None


def delete_combo(combo_id: str) -> bool:
    """删除组合；若组合正在被某槽引用则拒绝删除"""
    store = load_store()
    # 检查槽引用
    for slot, bound in store.get("slots", {}).items():
        if bound == combo_id:
            raise ValueError(
                f"组合 {combo_id} 正被槽 {slot} 引用，请先 unbind 再删除"
            )
    before = len(store.get("combos", []))
    store["combos"] = [c for c in store.get("combos", []) if c.get("combo_id") != combo_id]
    if len(store["combos"]) == before:
        return False
    save_store(store)
    return True


def finalize_combo(combo_id: str) -> Optional[Dict[str, Any]]:
    """固化组合：draft -> active（仅改状态，不动名单/指标）"""
    if get_combo(combo_id) is None:
        return None
    return update_status(combo_id, "active")


def update_status(combo_id: str, status: str) -> Optional[Dict[str, Any]]:
    """更新组合状态"""
    store = load_store()
    for combo in store.get("combos", []):
        if combo.get("combo_id") != combo_id:
            continue
        combo["status"] = status
        combo["updated_at"] = _now()
        save_store(store)
        return combo
    return None


# ---- 工作流组合槽（slot） ----

def list_slots() -> Dict[str, Any]:
    """列出所有工作流组合槽的当前绑定（含未创建栏位的槽，值为 None）"""
    store = load_store()
    slots = dict(store.get("slots", {}))
    for slot in _KNOWN_SLOTS:
        slots.setdefault(slot, None)
    return slots


def get_slot_binding(slot: str) -> Optional[str]:
    """读取某工作的组合槽当前绑定（未绑定返回 None）"""
    if slot not in _KNOWN_SLOTS:
        raise ValueError(f"未知的工作流组合槽：{slot}，可用：{_KNOWN_SLOTS}")
    store = load_store()
    return store.get("slots", {}).get(slot)


def bind_combo(slot: str, combo_id: str) -> Dict[str, Any]:
    """将组合绑定到工作流组合槽（一对一）；组合不存在或槽未知则抛出"""
    if slot not in _KNOWN_SLOTS:
        raise ValueError(f"未知的工作流组合槽：{slot}，可用：{_KNOWN_SLOTS}")
    combo = get_combo(combo_id)
    if combo is None:
        raise ValueError(f"组合不存在：{combo_id}")
    if combo.get("status") != "active":
        # 允许 draft 绑定但提示（推荐 active 后消费）
        pass
    store = load_store()
    store.setdefault("slots", {})[slot] = combo_id
    save_store(store)
    return {"slot": slot, "combo_id": combo_id}


def switch_combo(slot: str, combo_id: str) -> Dict[str, Any]:
    """将组合槽切换到另一组合（同 bind 的写路径，语义强调换绑）"""
    return bind_combo(slot, combo_id)


def unbind_combo(slot: str) -> Dict[str, Any]:
    """解绑工作流组合槽（恢复未绑定 -> 回退原生因子）"""
    if slot not in _KNOWN_SLOTS:
        raise ValueError(f"未知的工作流组合槽：{slot}，可用：{_KNOWN_SLOTS}")
    store = load_store()
    store.setdefault("slots", {})[slot] = None
    save_store(store)
    return {"slot": slot, "combo_id": None}


# ---- 分析参数暂存（2026-10-10；供 Web 侧边栏「🧮 因子分析 → 🧪 分析参数」实时显示） ----
#
# 定位：**展示用暂存**，不是执行配置——run_factor_analysis 的入参始终以调用参数为准。
# 写入时机：run_factor_analysis 成功后回写实际用参（status="used"）。
# 读取方：Web 侧边栏「🧮 因子分析」（web_app._render_init_sections）。

def save_fa_params(params: Dict[str, Any], status: str = "used") -> Dict[str, Any]:
    """记录因子分析参数暂存

    Args:
        params: 「展示项 → 文本」字典（如 {"数据来源": "DM API", "分析因子组合": "combo_xxx"}）；
                文本由写入方提供、读取方原样展示，不做解析。
        status: used=最近一次分析用参（默认）
    """
    store = load_store()
    store["fa_params"] = {
        "status": status,
        "updated_at": _now(),
        "params": {str(k): str(v) for k, v in dict(params or {}).items() if str(v).strip()},
    }
    save_store(store)
    return store["fa_params"]


def get_fa_params() -> Optional[Dict[str, Any]]:
    """读取分析参数暂存；无记录返回 None"""
    data = load_store().get("fa_params")
    if not isinstance(data, dict) or not (data.get("params") or {}):
        return None
    return data