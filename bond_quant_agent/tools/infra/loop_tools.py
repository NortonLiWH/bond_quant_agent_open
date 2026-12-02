# -*- coding: utf-8 -*-
"""
循环模块管理工具（LangChain 原生 @tool 版）
==========================================
LLM 对话内查看/调整循环模块配置的入口（Web 侧边栏一键开关走 loop_store 直连）。

参数模式 vs 槽模式（用户定标）：
- 循环状态 / 循环周期 / 循环条件 / 目标标的等 = 参数模式（本工具 set_params 调整）
- 循环工作流 = 槽模式（本工具 set_workflow 切换，白名单制）

行为约束（对齐「ML 训练触发约束」范式）：
- 仅指定/调整参数 ≠ 开启循环：set_params 只记录参数（📌 待确认）并回呈确认清单，
  不改变循环状态；用户明确说「开启循环」才允许 set_state(active=True)。
- 参数展示文本与 Web 侧边栏同源（loop_params.params），看板即真源。
"""

from typing import Optional

from langchain_core.tools import tool
from pydantic import Field

from bond_quant_agent.tools.infra import loop_store
from bond_quant_agent.tools.infra.loop_scheduler import _safe_print

# 规则字段 → 参数行展示名（与 loop_store._display_params 的键一一对应）
_RULE_TO_LABEL = {
    "period": "循环周期",
    "cond_type": "循环条件",
    "cond_direction": "循环条件",
    "cond_threshold_bp": "循环条件",
    "cond_threshold_point": "循环条件",
    "bond_code": "目标标的",
    "monitor_interval_min": "监控频率",
    "cooldown_min": "触发冷却",
    "sessions": "交易时段",
    "daily_limit": "单日触发上限",
}

_PERIOD_TEXT = {"hourly": "整点触发", "half_hourly": "每半小时", "off": "关闭"}


@tool
def manage_loop(
    action: str = Field(description=(
        "操作类型：get_status=查看循环配置与最近触发 / "
        "set_params=调整循环参数（记录为待确认，不改循环状态）/ "
        "set_state=开启或关闭循环（需用户明确指令）/ "
        "set_workflow=切换循环工作流槽 / recent_triggers=查看最近触发记录"
    )),
    period: Optional[str] = Field(
        default=None,
        description="循环周期：hourly=整点触发 / half_hourly=每半小时 / off=关闭（set_params 用）",
    ),
    cond_type: Optional[str] = Field(
        default=None,
        description="循环条件类型：close_change_bp=现券收益率变动（bp）/ close_change_point=期货价格变动（点）/ off=关闭（set_params 用）",
    ),
    cond_direction: Optional[str] = Field(
        default=None,
        description="条件方向：down=下行（现券=收益率下行/期货=价格下行）/ up=上行 / both=双向（绝对值，任一方向波动达标即触发）（set_params 用）",
    ),
    cond_threshold_bp: Optional[float] = Field(
        default=None, description="现券条件阈值（bp），如 0.5（set_params 用）",
    ),
    cond_threshold_point: Optional[float] = Field(
        default=None, description="期货条件阈值（价格点/元），如 0.005（set_params 用）",
    ),
    bond_code: Optional[str] = Field(
        default=None,
        description="目标标的代码：现券纯数字（如 2600004）/ 国债期货 T/TF/TS/TL+数字（如 T2612）（set_params 用）",
    ),
    monitor_interval_min: Optional[int] = Field(
        default=None, description="条件监测间隔（分钟），如 5（set_params 用）",
    ),
    cooldown_min: Optional[int] = Field(
        default=None, description="触发冷却（分钟），如 30（set_params 用）",
    ),
    daily_limit: Optional[int] = Field(
        default=None, description="单日触发上限（次），如 20（set_params 用）",
    ),
    sessions: Optional[str] = Field(
        default=None,
        description="交易时段（逗号分隔），如 '09:00-11:30,13:00-17:00'（set_params 用）",
    ),
    active: Optional[bool] = Field(
        default=None, description="循环状态：True=开启 / False=关闭（set_state 用）",
    ),
    workflow: Optional[str] = Field(
        default=None,
        description="循环工作流标识（set_workflow 用）：intraday_analysis=现券日内走势分析 / futures_intraday_analysis=期货日内走势分析",
    ),
) -> str:
    """管理循环模块：查看配置与触发记录、调整循环参数、开/关循环、切换循环工作流槽。

    循环模块四要素：循环状态（总开关）/ 循环周期（时间通路）/ 循环条件（市场通路）/
    循环工作流（槽模式）。循环状态开启时，按周期或条件命中自动执行循环工作流。

    参数：
    - action: 操作类型（见上）
    - period / cond_type / cond_direction / cond_threshold_bp / bond_code /
      monitor_interval_min / cooldown_min / daily_limit / sessions: 循环参数
      （set_params 时按需传入，未传的项保持不变）
    - active: 循环状态（set_state 用）
    - workflow: 循环工作流标识（set_workflow 用）

    行为约束：
    - set_params 只记录参数（📌 待确认）并回呈确认清单，**不改变循环状态**；
      仅当用户明确说「开启循环/开始循环」时才可调用 set_state(active=True)。
    - 参数展示与 Web 侧边栏「🔁 循环模块」同源实时显示。
    """
    try:
        # ── 查看配置与状态 ──
        if action == "get_status":
            lp = loop_store.get_loop_params()
            rules = lp.get("rules") or loop_store.DEFAULT_RULES
            disp = lp.get("params") or {}
            slots = loop_store.list_slots()
            wf = slots.get("loop_workflow", "intraday_analysis")
            state_text = "✅ 生效中" if lp.get("status") == "active" else "⏸ 已暂停"
            badge = "📌 待确认" if lp.get("params_pending") else state_text
            lines = [f"🔁 循环模块状态：{badge}"]
            for k, v in disp.items():
                lines.append(f"  - {k}：{v}")
            lines.append(
                f"  - 循环工作流（槽）：{loop_store.ALLOWED_WORKFLOWS.get(wf, wf)}（{wf}）"
            )
            return "执行成功：\n" + "\n".join(lines)

        # ── 调整参数（参数模式；📌 待确认，不改循环状态）──
        if action == "set_params":
            patch = {}
            if period is not None:
                if period not in _PERIOD_TEXT:
                    return f"执行失败：period 取值应为 hourly / half_hourly / off，当前：{period}"
                patch["period"] = period
            if cond_type is not None:
                if cond_type not in ("close_change_bp", "close_change_point", "off"):
                    return (
                        "执行失败：cond_type 取值应为 close_change_bp / "
                        f"close_change_point / off，当前：{cond_type}"
                    )
                # 口径须与当前循环工作流的标的匹配（盘面数据单一：现券收益率 / 期货价格）
                if cond_type != "off":
                    wf = loop_store.list_slots().get("loop_workflow", "intraday_analysis")
                    target = loop_store.WORKFLOW_INSTRUMENT.get(wf, "bond")
                    expected = "close_change_point" if target == "futures" else "close_change_bp"
                    if cond_type != expected:
                        label = loop_store.ALLOWED_WORKFLOWS.get(wf, wf)
                        return (
                            f"执行失败：当前循环工作流为「{label}」（{target} 标的），"
                            f"条件口径应为 {expected}；如需改口径请先 set_workflow 切换工作流"
                        )
                patch["cond_type"] = cond_type
            if cond_direction is not None:
                if cond_direction not in ("down", "up", "both"):
                    return f"执行失败：cond_direction 取值应为 down / up / both，当前：{cond_direction}"
                patch["cond_direction"] = cond_direction
            if cond_threshold_bp is not None:
                if cond_threshold_bp <= 0:
                    return "执行失败：cond_threshold_bp 必须为正数"
                patch["cond_threshold_bp"] = float(cond_threshold_bp)
            if cond_threshold_point is not None:
                if cond_threshold_point <= 0:
                    return "执行失败：cond_threshold_point 必须为正数"
                patch["cond_threshold_point"] = float(cond_threshold_point)
            if bond_code is not None:
                from bond_quant_agent.workflows.constants import is_futures_code
                code = bond_code.strip().split(".")[0]
                code_is_futures = is_futures_code(code)
                if not (code.isdigit() or code_is_futures):
                    return (
                        "执行失败：bond_code 应为纯数字债券代码（如 2600004）"
                        f"或期货合约（如 T2612），当前：{bond_code}"
                    )
                # 代码标的须与当前循环工作流匹配（否则条件监测会走错接口）
                wf = loop_store.list_slots().get("loop_workflow", "intraday_analysis")
                target = loop_store.WORKFLOW_INSTRUMENT.get(wf, "bond")
                if (target == "futures") != code_is_futures:
                    label = loop_store.ALLOWED_WORKFLOWS.get(wf, wf)
                    return (
                        f"执行失败：目标代码 {code} 与当前循环工作流「{label}」不匹配；"
                        "请先用 set_workflow 切换到匹配的工作流，或改用对应标的的代码"
                    )
                patch["bond_code"] = code.upper() if code_is_futures else code
            if monitor_interval_min is not None:
                if monitor_interval_min < 1:
                    return "执行失败：monitor_interval_min 必须 ≥ 1"
                patch["monitor_interval_min"] = int(monitor_interval_min)
            if cooldown_min is not None:
                if cooldown_min < 0:
                    return "执行失败：cooldown_min 不能为负"
                patch["cooldown_min"] = int(cooldown_min)
            if daily_limit is not None:
                if daily_limit < 1:
                    return "执行失败：daily_limit 必须 ≥ 1"
                patch["daily_limit"] = int(daily_limit)
            if sessions is not None:
                from bond_quant_agent.tools.infra.loop_scheduler import parse_session_window
                parsed = []
                for s in sessions.split(","):
                    s = s.strip()
                    if not s:
                        continue
                    if parse_session_window(s) is None:
                        return f"执行失败：交易时段格式应为 HH:MM-HH:MM，当前：{s}"
                    parsed.append(s)
                if not parsed:
                    return "执行失败：sessions 不能为空列表"
                patch["sessions"] = parsed
            if not patch:
                return "执行失败：set_params 未携带任何参数项（至少传入一项）"
            lp = loop_store.set_loop_params(rules_patch=patch)
            disp = lp.get("params") or {}
            changed_labels = sorted({_RULE_TO_LABEL.get(k, k) for k in patch})
            lines = [
                "执行成功：🔁 已记录循环参数（📌 待确认）——Web 侧边栏「🔁 循环模块」已同步显示。",
                f"本次调整项：{'、'.join(changed_labels)}",
                "参数清单确认：",
            ]
            for k, v in disp.items():
                lines.append(f"  - {k}：{v}")
            lines.append(
                "⚠️ 参数指定 ≠ 开启循环：如需立即开启，请明确说「开启循环」；"
                "也可在 Web 侧边栏一键开关。"
            )
            return "\n".join(lines)

        # ── 开 / 关循环（需用户明确指令）──
        if action == "set_state":
            if active is None:
                return "执行失败：set_state 需要提供 active（True=开启 / False=关闭）"
            if active:
                # 开环前置校验：目标标的须与循环工作流匹配（否则条件监测取错接口、整条循环空转）
                from bond_quant_agent.workflows.constants import is_futures_code
                lp0 = loop_store.get_loop_params()
                rules0 = lp0.get("rules") or {}
                wf0 = loop_store.list_slots().get("loop_workflow", "intraday_analysis")
                target0 = loop_store.WORKFLOW_INSTRUMENT.get(wf0, "bond")
                code0 = str(rules0.get("bond_code", ""))
                if (target0 == "futures") != is_futures_code(code0):
                    label0 = loop_store.ALLOWED_WORKFLOWS.get(wf0, wf0)
                    return (
                        f"执行失败：当前循环工作流「{label0}」与目标标的 {code0 or '（空）'} 不匹配，"
                        "开启后条件监测会取错数据接口。\n"
                        "处理步骤：① set_workflow 切换匹配的工作流；"
                        "② set_params(bond_code=...) 设置对应标的；③ 再开启循环。"
                    )
            lp = loop_store.set_loop_state(bool(active))
            state_text = "✅ 生效中" if lp.get("status") == "active" else "⏸ 已暂停"
            # 终端镜像（CLI 记录）：与侧边栏一键开关同口径，便于在启动终端追溯开/关操作
            _safe_print(f"[LOOP] 🔁 循环状态已{'开启' if active else '关闭'}（对话指令）")
            lines = [f"执行成功：🔁 循环状态已切换为「{state_text}」"]
            for k, v in (lp.get("params") or {}).items():
                lines.append(f"  - {k}：{v}")
            if active:
                lines.append("调度心跳将按上述参数自动判定触发（周期通路 / 条件通路）。")
            return "\n".join(lines)

        # ── 切换循环工作流槽（槽模式）──
        if action == "set_workflow":
            if not workflow:
                return "执行失败：set_workflow 需要提供 workflow"
            try:
                loop_store.set_slot("loop_workflow", workflow)
            except ValueError as e:
                return f"执行失败：{e}"
            from bond_quant_agent.workflows.constants import is_futures_code
            label = loop_store.ALLOWED_WORKFLOWS.get(workflow, workflow)
            target = loop_store.WORKFLOW_INSTRUMENT.get(workflow, "bond")
            lp = loop_store.get_loop_params()
            rules = lp.get("rules") or {}
            disp = lp.get("params") or {}
            lines = [
                f"执行成功：🔁 循环工作流槽已切换为「{label}」（{workflow}）",
                f"  - 条件口径：{disp.get('循环条件', '')}",
                f"  - 交易时段：{disp.get('交易时段', '')}",
            ]
            # 目标标的与工作流匹配校验（不匹配时仅提示，不阻断切换）
            code = str(rules.get("bond_code", ""))
            if (target == "futures") != is_futures_code(code):
                example = "T2612" if target == "futures" else "2600004"
                lines.append(
                    f"⚠️ 当前目标标的「{code}」与「{label}」不匹配："
                    f"请调用 set_params(bond_code='{example}') 设置对应标的后再开启循环。"
                )
            lines.append(
                "⚠️ 工作流切换属参数变更（📌 待确认）；确认无误后明确说「开启循环」即生效。"
            )
            return "\n".join(lines)

        # ── 最近触发记录 ──
        if action == "recent_triggers":
            logs = loop_store.read_recent_logs(n=5)
            if not logs:
                return "执行成功：今日暂无循环触发记录"
            lines = ["执行成功：🔁 最近触发记录："]
            for r in logs:
                lines.append(
                    f"  - {r.get('ts', '')}｜{r.get('channel', '')}｜"
                    f"{r.get('bond_code', '')}｜{r.get('workflow_label', r.get('workflow', ''))}｜"
                    f"{r.get('result', '')}"
                )
            return "\n".join(lines)

        return f"执行失败：未知 action：{action}（可用：get_status / set_params / set_state / set_workflow / recent_triggers）"
    except Exception as e:  # noqa: BLE001 - 工作层兜底，错误文本返回 LLM
        return f"执行失败：{e}"
