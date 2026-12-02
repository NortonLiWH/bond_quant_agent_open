# -*- coding: utf-8 -*-
"""
循环模块存储层（数据访问，不承载工具行为）
========================================
管理 Database/loop/loop_config.json 的读写：
- slots:       循环工作流槽（slot -> workflow 标识，槽模式；当前仅 loop_workflow 一槽）
- loop_params: 循环参数（参数模式：status 循环状态 + params 展示文本 + rules 机器规则）
- runtime:     调度运行态（周期去重桶 / 条件边缘触发态 / 冷却与单日计数 / 失败计数）

触发日志：Database/loop/logs/loop_log_YYYYMMDD.jsonl（按天 JSONL，逐行独立 JSON）。

对齐 model_group_store 范式：纯数据层，管理行为由 tools/infra/loop_tools.py 承载，
Web 侧边栏「🔁 循环模块」实时读取本层展示（一键开关也写本层）。
"""

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# 循环配置文件：Database/loop/loop_config.json
_STORE_PATH = (
    Path(__file__).parent.parent.parent.parent
    / "Database" / "loop" / "loop_config.json"
)
# 触发日志目录：Database/loop/logs/
_LOG_DIR = _STORE_PATH.parent / "logs"

# 系统内已知的循环工作流槽（当前仅一个）
_KNOWN_SLOTS = ["loop_workflow"]

# 循环工作流白名单（现券日内 + 国债期货日内；其余不纳入自动循环）
ALLOWED_WORKFLOWS = {
    "intraday_analysis": "日内走势分析",
    "futures_intraday_analysis": "期货日内走势分析",
}

# 工作流 → 标的类型（驱动条件监测取数、默认交易时段与展示文案）
WORKFLOW_INSTRUMENT = {
    "intraday_analysis": "bond",
    "futures_intraday_analysis": "futures",
}

# 各标的默认交易时段（切换循环工作流时用于同步）
DEFAULT_SESSIONS = {
    "bond": ["09:00-11:30", "13:00-17:00"],
    "futures": ["09:30-11:30", "13:00-15:15"],
}

# 默认机器规则（rules）：与架构文档「辅助参数」表一致
DEFAULT_RULES = {
    "bond_code": "2600004",
    "period": "hourly",              # hourly=整点触发 / half_hourly=每半小时 / off=关闭
    "cond_type": "close_change_bp",  # close_change_bp=现券收益率变动 / close_change_point=期货价格变动 / off=关闭
    "cond_direction": "down",        # down=下行 / up=上行 / both=双向（绝对值）
    "cond_threshold_bp": 0.5,        # 现券口径阈值（bp）
    "cond_threshold_point": 0.005,   # 期货口径阈值（元/点）
    "monitor_interval_min": 5,
    "cooldown_min": 30,
    "sessions": list(DEFAULT_SESSIONS["bond"]),
    "daily_limit": 20,
}

_FILE_LOCK = threading.RLock()   # 可重入：load→改→save 整体加锁时内部仍可再取
_LOG_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------- 配置读写 ----------------

def _default_config() -> Dict[str, Any]:
    """默认循环配置（文件不存在或损坏时的兜底结构）"""
    return {
        "version": 1,
        "updated_at": None,
        "slots": {"loop_workflow": "intraday_analysis"},
        "loop_params": {
            "status": "inactive",
            "params_pending": False,
            "updated_at": None,
            "params": _display_params(DEFAULT_RULES, "inactive"),
            "rules": dict(DEFAULT_RULES),
        },
        "runtime": {},
    }


def load_config() -> Dict[str, Any]:
    """加载循环配置；文件不存在或损坏时返回默认结构"""
    if not _STORE_PATH.exists():
        return _default_config()
    try:
        with _FILE_LOCK, open(_STORE_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return _default_config()
    # 补齐缺省键（向前兼容）
    data.setdefault("slots", {"loop_workflow": "intraday_analysis"})
    lp = data.setdefault("loop_params", {})
    rules = lp.setdefault("rules", {})
    for k, v in DEFAULT_RULES.items():
        rules.setdefault(k, v)
    # 条件口径随循环工作流标的归一（盘面数据单一：期货=价格点，现券=收益率bp；
    # cond_type=off 保持不变）。防止旧配置/手工改写出现跨标的口径错配。
    target = WORKFLOW_INSTRUMENT.get(
        (data.get("slots") or {}).get("loop_workflow", "intraday_analysis")
    )
    if target and rules.get("cond_type") != "off":
        rules["cond_type"] = "close_change_point" if target == "futures" else "close_change_bp"
    lp.setdefault("status", "inactive")
    lp.setdefault("params_pending", False)
    # 展示文本由 rules + slots 派生（看板即真源）：每次加载按当前口径重算，
    # 避免切换工作流后仍显示旧标的的条件文案（bp / 点）
    lp["params"] = _display_params(rules, lp.get("status", "inactive"))
    data.setdefault("runtime", {})
    return data


def save_config(data: Dict[str, Any]) -> None:
    """落盘循环配置（原子写：先写临时文件再替换）"""
    data["updated_at"] = _now()
    _STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _STORE_PATH.with_suffix(".tmp")
    with _FILE_LOCK:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        tmp.replace(_STORE_PATH)


def get_loop_params() -> Dict[str, Any]:
    """取循环参数块（status / params_pending / params / rules）"""
    return (load_config().get("loop_params") or {})


def set_loop_params(rules_patch: Optional[Dict[str, Any]] = None,
                    params_pending: Optional[bool] = None,
                    status: Optional[str] = None) -> Dict[str, Any]:
    """修改循环参数：合并 rules 补丁、刷新展示文本、打「📌 待确认」标记

    - rules_patch: 机器规则增量（如 {"period": "half_hourly"}）
    - params_pending: 显式设置待确认标记（None=按「参数被修改即置 True」自动处理）
    - status: 循环状态 active/inactive（None=不改）
    """
    with _FILE_LOCK:                     # 读改写整体原子：并发写不会互相覆盖
        data = load_config()
        lp = data.setdefault("loop_params", {})
        rules = lp.setdefault("rules", {})
        if rules_patch:
            for k, v in rules_patch.items():
                if v is not None:
                    rules[k] = v
            if params_pending is None:
                params_pending = True  # 参数被修改 → 📌 待确认
        if params_pending is not None:
            lp["params_pending"] = bool(params_pending)
        if status is not None:
            lp["status"] = status
        lp["params"] = _display_params(rules, lp.get("status", "inactive"))
        lp["updated_at"] = _now()
        save_config(data)
    return lp


def set_loop_state(active: bool) -> Dict[str, Any]:
    """一键开关：active=True 开启（确认生效，清待确认标记）/ False 关闭（⏸ 已暂停）"""
    return set_loop_params(status="active" if active else "inactive",
                           params_pending=False)


# ---------------- 槽（槽模式） ----------------

def list_slots() -> Dict[str, str]:
    """列出循环工作流槽绑定（slot -> workflow 标识）"""
    return dict(load_config().get("slots") or {})


def set_slot(name: str, value: str) -> None:
    """写入一个循环槽绑定（当前仅 loop_workflow）

    切换循环工作流时同步适配标的口径：
    - 条件类型 `cond_type` 强制切到目标标的的默认口径（现券 close_change_bp / 期货 close_change_point）
      ——盘面数据只有一种，误用另一标的的口径会算错；
    - 交易时段 `sessions` 仅在仍为「上一标的默认值」时替换为新标的默认值
      （用户已自定义的时段不覆盖）。
    """
    if name not in _KNOWN_SLOTS:
        raise ValueError(f"未知循环槽：{name}（已知：{_KNOWN_SLOTS}）")
    if name == "loop_workflow" and value not in ALLOWED_WORKFLOWS:
        raise ValueError(
            f"循环工作流不在白名单：{value}（允许：{sorted(ALLOWED_WORKFLOWS)}）"
        )
    with _FILE_LOCK:                     # 读改写整体原子
        data = load_config()
        previous = (data.get("slots") or {}).get(name)
        data.setdefault("slots", {})[name] = value
        # 切换工作流 → 同步标的口径（cond_type + 默认交易时段 + bond_code 校验）
        target = WORKFLOW_INSTRUMENT.get(value)
        lp = data.setdefault("loop_params", {})
        rules = lp.setdefault("rules", {})
        if target:
            # 1) cond_type 强制切到目标标的默认口径（盘面数据单一，误用会算错）
            rules["cond_type"] = "close_change_point" if target == "futures" else "close_change_bp"
            # 2) sessions 仅在「仍是上一标的默认值」时替换为新默认（用户自定义不覆盖）
            old_sessions = list(rules.get("sessions") or DEFAULT_RULES["sessions"])
            # 上一标的的默认值：若当前 sessions 命中任一标的默认，视为未自定义
            if old_sessions in (DEFAULT_SESSIONS.get("bond"), DEFAULT_SESSIONS.get("futures")):
                rules["sessions"] = list(DEFAULT_SESSIONS.get(target, DEFAULT_SESSIONS["bond"]))
            # 3) 刷新展示文本；工作流实际变更才打「📌 待确认」
            if previous != value:
                lp["params_pending"] = True
            lp["params"] = _display_params(rules, lp.get("status", "inactive"))
        save_config(data)


# ---------------- 运行态（scheduler 内部状态） ----------------

def get_runtime() -> Dict[str, Any]:
    return dict(load_config().get("runtime") or {})


def save_runtime(runtime: Dict[str, Any]) -> None:
    """写回调度运行态（周期桶 / 条件边缘触发态 / 冷却与计数 / 失败计数）"""
    with _FILE_LOCK:                     # 读改写整体原子：不覆盖并发的开关/参数变更
        data = load_config()
        data["runtime"] = runtime
        save_config(data)


# ---------------- 触发日志 ----------------

def append_log(record: Dict[str, Any]) -> None:
    """向 Database/loop/logs/loop_log_YYYYMMDD.jsonl 追加一行触发/保存记录"""
    rec = {"ts": _now(), **record}
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = _LOG_DIR / f"loop_log_{datetime.now():%Y%m%d}.jsonl"
    with _LOG_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_recent_logs(n: int = 5) -> List[Dict[str, Any]]:
    """读取最近 n 条触发日志（跨今天的文件，取当天文件倒序）"""
    path = _LOG_DIR / f"loop_log_{datetime.now():%Y%m%d}.jsonl"
    if not path.exists():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return []
    out = []
    for line in reversed(lines[-50:]):  # 尾部 50 行内倒序取 n 条
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(out) >= n:
            break
    return out


# ---------------- 待呈会话消息（自动轮次 → Web 会话的桥） ----------------
# 自动轮次在调度线程即时执行并产出报告后，写入 pending_messages.jsonl；
# Web 页面下次运行时取出并插入会话消息（挂「保存/暂不保存」按钮，不自动归档）。

_PENDING_PATH = _STORE_PATH.parent / "pending_messages.jsonl"


def append_pending_message(record: Dict[str, Any]) -> None:
    """追加一条待呈会话的自动轮次消息（含报告正文与思考过程）"""
    rec = {"ts": _now(), **record}
    _PENDING_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK:
        with open(_PENDING_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def take_pending_messages() -> List[Dict[str, Any]]:
    """取出全部待呈会话消息并清空（消费方：Web 页面消息注入）"""
    if not _PENDING_PATH.exists():
        return []
    with _LOG_LOCK:
        try:
            with open(_PENDING_PATH, encoding="utf-8") as f:
                lines = f.readlines()
            _PENDING_PATH.unlink(missing_ok=True)
        except OSError:
            return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def has_pending_messages() -> bool:
    """是否还有待呈会话消息（供 Web 页面轮询探针使用：**只探测、不消费**）"""
    try:
        return _PENDING_PATH.exists() and _PENDING_PATH.stat().st_size > 0
    except OSError:
        return False


# ---------------- 展示文本（参数模式看板即真源） ----------------
_PERIOD_LABELS = {
    "hourly": "整点触发（每小时 00 分）",
    "half_hourly": "每半小时（00、30 分）",
    "off": "关闭",
}


def _display_params(rules: Dict[str, Any], status: str) -> Dict[str, str]:
    """由机器规则生成侧边栏展示文本（与 train_params.params 同风格）

    条件文案按 `cond_type` 分流：现券收益率口径（bp）/ 期货价格口径（点）。
    """
    cond_type = rules.get("cond_type", "close_change_bp")
    if cond_type == "off":
        cond_text = "关闭"
    elif cond_type == "close_change_point":
        threshold = rules.get("cond_threshold_point", 0.005)
        dir_code = rules.get("cond_direction", "down")
        if dir_code == "both":
            cond_text = (
                f"5min 收盘价格较前一根变动绝对值 ≥ {threshold}点"
                f"（双向·任一方向达标触发额外分析）"
            )
        else:
            direction = "下行" if dir_code == "down" else "上行"
            cond_text = (
                f"5min 收盘价格较前一根{direction} ≥ {threshold}点"
                f"（触发额外分析）"
            )
    else:
        dir_code = rules.get("cond_direction", "down")
        if dir_code == "both":
            cond_text = (
                f"5min 收盘较前一根变动绝对值 ≥ {rules.get('cond_threshold_bp', 0.5)}bp"
                f"（双向·任一方向达标触发额外分析）"
            )
        else:
            direction = "下行" if dir_code == "down" else "上行"
            cond_text = (
                f"5min 收盘较前一根{direction} ≥ {rules.get('cond_threshold_bp', 0.5)}bp"
                f"（触发额外分析）"
            )
    sessions = rules.get("sessions") or DEFAULT_RULES["sessions"]
    return {
        "循环状态": "开启" if status == "active" else "关闭",
        "循环周期": _PERIOD_LABELS.get(rules.get("period", "hourly"), str(rules.get("period"))),
        "循环条件": cond_text,
        "目标标的": str(rules.get("bond_code", "2600004")),
        "监控频率": f"每 {rules.get('monitor_interval_min', 5)} 分钟",
        "触发冷却": f"{rules.get('cooldown_min', 30)} 分钟",
        "交易时段": " / ".join(sessions),
        "单日触发上限": f"{rules.get('daily_limit', 20)} 次",
    }
