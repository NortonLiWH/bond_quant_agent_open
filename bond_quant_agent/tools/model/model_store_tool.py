# -*- coding: utf-8 -*-
"""
模型库与模型组管理工具（LangChain 原生 @tool，工厂注入 SessionStore）
====================================================================
供 LLM 查看/编辑「模型库（元数据）」与「模型组（成员集合 + 槽绑定）」，
以及**询问用户确认后**保存 ML 数据包（CSV → 每模型子文件夹）。

数据层：
- 模型库元数据 → tools/model/model_library.py（Database/models/model_library.json）
- 模型组 + 槽   → tools/model/model_group_store.py（Database/models/model_groups.json）

与因子组合管理（factor_lifecycle）对齐：全部写操作（增/改/删/固化/绑槽/改元数据）
默认仅返回预览、不落库，必须先征得用户同意，同意后携带 confirm_save=True 才执行。
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from bond_quant_agent.tools.model import model_library as lib
from bond_quant_agent.tools.model import model_group_store as store

# ML 数据包落盘根目录：Database/models/ml_exports
_EXPORTS_DIR = (
    Path(__file__).parent.parent.parent.parent / "Database" / "models" / "ml_exports"
)


def _safe_rel_parts(fname: str) -> Optional[List[str]]:
    """把数据包文件名解析为安全的相对路径分段（支持子文件夹）

    仅禁 `..` 与绝对路径/盘符；允许 `/` 作为子目录分隔（每模型一个子文件夹）。
    """
    raw = str(fname).replace("\\", "/")
    if raw.startswith("/") or raw.startswith("."):
        return None
    parts = [p for p in raw.split("/") if p not in ("", ".")]
    if not parts:
        return None
    if any(p == ".." or ":" in p for p in parts):
        return None
    return parts


def _group_success(group: dict, label: str) -> str:
    roster = [r["name"] for r in group.get("roster", [])]
    return (
        f"执行成功：✅ {label}：{group['group_id']}【{group.get('status')}】{group.get('name')}\n"
        f"成员模型（{len(roster)}）：{', '.join(roster)}"
    )


def _group_detail(group: dict) -> str:
    roster = [r["name"] for r in group.get("roster", [])]
    return (
        f"执行成功：📌 模型组详情 {group['group_id']}\n"
        f"  名称：{group.get('name')}\n"
        f"  描述：{group.get('description', '')}\n"
        f"  状态：{group.get('status')}\n"
        f"  成员模型（{len(roster)}）：{', '.join(roster)}"
    )


def make_model_store_tool(session_store):
    """工厂：注入 SessionStore（save_export_bundle 需从暂存 tag 读取数据包）"""

    @tool
    def model_store(
        action: str,
        model_name: Optional[str] = None,
        models: Optional[str] = None,
        group_id: Optional[str] = None,
        name: Optional[str] = None,
        description: Optional[str] = None,
        display_name: Optional[str] = None,
        enabled: Optional[bool] = None,
        param_grid: Optional[str] = None,
        slot: Optional[str] = None,
        status: Optional[str] = None,
        tag: Optional[str] = None,
        train_params: Optional[str] = None,
        report_text: Optional[str] = None,
        confirm_save: bool = False,
    ) -> str:
        """管理模型库与模型组：查看模型库元数据、创建/修改/删除/固化模型组、绑定模型组槽；保存 ML 数据包（保存前必须先征得用户同意）。

        action 可选：
        - list_library：查看模型库全表（模型名/展示名/是否启用/是否带参数网格）
        - get_model：查看单个模型元数据（需传 model_name）
        - update_model_meta：修改模型元数据（需传 model_name，可传 display_name/description/param_grid/enabled；**先征得用户同意**）
        - list_groups：查看全部模型组
        - get_group：查看单个模型组详情（需传 group_id）
        - create_group：创建模型组（需传 name + models；**先征得用户同意**）
        - update_group：修改模型组（需传 group_id，可传 name/description/models；**先征得用户同意**）
        - delete_group：删除模型组（需传 group_id；被槽引用时拒绝；**先征得用户同意**）
        - finalize_group：固化模型组（draft → active；需传 group_id；**先征得用户同意**）
        - list_slots：查看工作流模型槽当前绑定
        - bind_group / switch_group：把模型组绑定/切换到槽 model_group（需传 slot + group_id；**先征得用户同意**）
        - unbind_group：解绑槽（需传 slot；**先征得用户同意**）
        - set_train_params：记录训练参数暂存（需传 train_params；「待确认」状态，供 Web 侧边栏
          「🧪 训练参数」实时显示；**展示用无需用户确认**，训练成功后由 run_ml 自动更新为用参）
        - save_export_bundle：保存 ML 数据包（需传 tag=训练返回的数据包暂存 tag；**先征得用户同意**）；
          落盘位置 Database/models/ml_exports/{时间戳}_{name}/，顶层 data.csv + 每模型子文件夹
          （predictions.csv / confusion_matrix.csv）；name 传模型组名作为文件夹后缀；
          可选传 report_text（报告全文）→ 随包写入 report.md，使导出文件夹自含报告
          （2026-10-10 双存方案：报告同时归档报告库，见 save_report 工具）

        参数：
        - action: 操作类型（见上）
        - model_name: 模型名（get_model/update_model_meta 时使用）
        - models: 逗号分隔模型名清单（create_group/update_group 时使用，如 'gbdt,rnn'）
        - group_id: 模型组 ID（组操作时使用）
        - name: 模型组名称（create_group/update_group 时使用）；save_export_bundle 时作文件夹后缀
        - description: 模型组描述
        - display_name: 模型库展示名（update_model_meta 时使用）
        - enabled: 是否启用（update_model_meta 时使用）
        - param_grid: 参数网格 JSON 字符串（update_model_meta 时使用，如 '{"n_estimators":[50,100]}'）
        - slot: 工作流模型槽名（当前仅 'model_group'）
        - status: 模型组状态过滤（list_groups 时使用：draft/active）
        - tag: SessionStore 暂存 tag（save_export_bundle 时使用）
        - train_params: 训练参数 JSON 字符串（set_train_params 时使用；「展示项→文本」，
          推荐键名：数据来源 / 时间范围 / 目标列 / 模型组 / 特征来源 / 超参搜索 / 评价指标）
        - report_text: 训练报告全文 Markdown（save_export_bundle 时可选传入；随包写入 report.md，
          使导出文件夹自含报告）
        - confirm_save: 是否确认保存（写操作有效）。默认 False=仅返回预览不落库；
          硬性约束：模型库/模型组的保存必须先征得用户同意，同意后携带 confirm_save=True 重新调用。
        """
        try:
            # ── 训练参数暂存（2026-10-10；展示用，供 Web 侧边栏「🧪 训练参数」实时显示，无需 confirm） ──
            if action == "set_train_params":
                if not train_params:
                    return (
                        "执行失败：set_train_params 需要提供 train_params（JSON 字符串，"
                        "推荐键名：数据来源 / 时间范围 / 目标列 / 模型组 / 特征来源 / 超参搜索 / 评价指标）"
                    )
                try:
                    payload = json.loads(train_params)
                except (json.JSONDecodeError, TypeError) as e:
                    return f"执行失败：train_params 不是合法 JSON：{e}"
                if not isinstance(payload, dict) or not payload:
                    return "执行失败：train_params 应为「展示项→文本」的非空 JSON 对象"
                recorded = store.save_train_params(payload, status="pending")
                lines = [f"  - {k}：{v}" for k, v in recorded["params"].items()]
                return (
                    "执行成功：🧪 已记录训练参数（待确认）——Web 侧边栏「🤖 模型训练 → 🧪 训练参数」"
                    "已同步显示；训练成功后自动更新为「最近一次训练用参」。\n" + "\n".join(lines)
                )

            # ── 模型库（只读） ──
            if action == "list_library":
                entries = lib.list_library()
                if not entries:
                    return "执行成功：模型库为空（MODEL_REGISTRY 中暂无注册模型）"
                lines = [f"  模型库（{len(entries)} 个）："]
                for m in entries:
                    grid_flag = "有参数网格" if (m.get("param_grid") or {}) else "无参数网格"
                    state = "启用" if m.get("enabled", True) else "停用"
                    lines.append(
                        f"  - {m.get('name')}｜{m.get('display_name', '')}｜{state}｜{grid_flag}"
                        f"｜{m.get('description', '')}"
                    )
                return "执行成功：📚 模型库：\n" + "\n".join(lines)

            if action == "get_model":
                if not model_name:
                    return "执行失败：get_model 需要提供 model_name"
                m = lib.get_model(model_name)
                if m is None:
                    return f"执行失败：模型库中不存在模型：{model_name}（可用 list_library 查看）"
                return (
                    f"执行成功：📌 模型详情 {m.get('name')}\n"
                    f"  展示名：{m.get('display_name', '')}\n"
                    f"  描述：{m.get('description', '')}\n"
                    f"  状态：{'启用' if m.get('enabled', True) else '停用'}\n"
                    f"  默认参数：{m.get('default_params')}\n"
                    f"  参数网格：{m.get('param_grid')}"
                )

            # ── 模型组（只读） ──
            if action == "list_groups":
                groups = store.list_groups(status=status)
                if not groups:
                    return "执行成功：暂无模型组。可用 create_group 创建。"
                lines = [
                    f"  {g.get('group_id')}【{g.get('status')}】{g.get('name')}："
                    f"{len(g.get('roster', []))}个模型"
                    for g in groups
                ]
                return "执行成功：📋 模型组清单：\n" + "\n".join(lines)

            if action == "get_group":
                if not group_id:
                    return "执行失败：get_group 需要提供 group_id"
                g = store.get_group(group_id)
                if g is None:
                    return f"执行失败：模型组不存在：{group_id}"
                return _group_detail(g)

            if action == "list_slots":
                slots = store.list_slots()
                lines = [f"  {s}：{gid or '（未绑定）'}" for s, gid in slots.items()]
                return "执行成功：🗂️ 工作流模型槽绑定：\n" + "\n".join(lines)

            # ── 模型组（写操作，需 confirm_save） ──
            if action == "create_group":
                if not name or not models:
                    return "执行失败：create_group 需要提供 name 和 models"
                names = [m.strip() for m in models.split(",") if m.strip()]
                try:
                    names = store.validate_members(names)
                except ValueError as e:
                    return f"执行失败：{e}"
                if not confirm_save:
                    return (
                        "执行成功：📋 模型组预览已生成（尚未保存）。\n"
                        f"  拟保存模型组：{name}\n"
                        f"  描述：{description or '（无）'}\n"
                        f"  成员模型（{len(names)}）：{', '.join(names)}\n"
                        "⚠️ 硬性约束：模型组的保存必须先征得用户同意。请向用户展示以上预览并询问是否保存；"
                        "用户明确同意后携带 confirm_save=True 重新调用本操作完成落库。"
                    )
                group = store.create_group(name, description or "", names)
                return _group_success(group, "模型组已创建")

            if action == "update_group":
                if not group_id:
                    return "执行失败：update_group 需要提供 group_id"
                existing = store.get_group(group_id)
                if existing is None:
                    return f"执行失败：模型组不存在：{group_id}"
                names = None
                if models:
                    names = [m.strip() for m in models.split(",") if m.strip()]
                    try:
                        names = store.validate_members(names)
                    except ValueError as e:
                        return f"执行失败：{e}"
                if not confirm_save:
                    new_name = (name or existing.get("name", "") or "").strip()
                    new_desc = description if description is not None else existing.get("description", "")
                    new_roster = names if names is not None else [r["name"] for r in existing.get("roster", [])]
                    return (
                        "执行成功：📋 模型组修改预览已生成（尚未保存）。\n"
                        f"  目标模型组：{group_id}【{existing.get('status')}】\n"
                        f"  修改后名称：{new_name}\n"
                        f"  修改后描述：{new_desc or '（无）'}\n"
                        f"  修改后成员模型（{len(new_roster)}）：{', '.join(new_roster)}\n"
                        "⚠️ 硬性约束：模型组的保存必须先征得用户同意。请向用户展示以上预览并询问是否保存；"
                        "用户明确同意后携带 confirm_save=True 重新调用本操作完成落库。"
                    )
                group = store.update_group(group_id, name=name, description=description, model_names=names)
                if group is None:
                    return f"执行失败：模型组不存在：{group_id}"
                return _group_success(group, "模型组已更新")

            if action == "delete_group":
                if not group_id:
                    return "执行失败：delete_group 需要提供 group_id"
                existing = store.get_group(group_id)
                if existing is None:
                    return f"执行失败：模型组不存在：{group_id}"
                if not confirm_save:
                    bound_slots = [s for s, gid in store.list_slots().items() if gid == group_id]
                    roster = [r["name"] for r in existing.get("roster", [])]
                    lines = [
                        "执行成功：📋 模型组删除预览（尚未执行）。",
                        f"  待删除模型组：{group_id}【{existing.get('status')}】{existing.get('name')}",
                        f"  成员模型（{len(roster)}）：{', '.join(roster)}",
                    ]
                    if bound_slots:
                        lines.append(
                            f"  ⚠️ 该模型组正被槽 {'、'.join(bound_slots)} 引用，执行删除仍会被拒绝，需先 unbind_group。"
                        )
                    lines.append(
                        "⚠️ 硬性约束：删除模型组属于写操作，必须先征得用户同意。请向用户确认后，"
                        "携带 confirm_save=True 重新调用本操作执行删除。"
                    )
                    return "\n".join(lines)
                try:
                    ok = store.delete_group(group_id)
                except ValueError as e:
                    return f"执行失败：{e}"
                return f"执行成功：✅ 模型组 {group_id} 已删除。" if ok else f"执行失败：模型组不存在：{group_id}"

            if action == "finalize_group":
                if not group_id:
                    return "执行失败：finalize_group 需要提供 group_id"
                existing = store.get_group(group_id)
                if existing is None:
                    return f"执行失败：模型组不存在：{group_id}"
                if not confirm_save:
                    return (
                        "执行成功：📋 模型组固化预览（尚未执行）。\n"
                        f"  目标模型组：{group_id}【{existing.get('status')}】{existing.get('name')}\n"
                        "  固化后状态：active（draft -> active）\n"
                        "⚠️ 硬性约束：模型组的固化属于保存动作，必须先征得用户同意。请向用户确认后，"
                        "携带 confirm_save=True 重新调用本操作完成固化。"
                    )
                group = store.finalize_group(group_id)
                return _group_success(group, "模型组已固化")

            # ── 槽绑定（写操作，需 confirm_save） ──
            if action in ("bind_group", "switch_group"):
                if not slot or not group_id:
                    return f"执行失败：{action} 需要提供 slot 和 group_id"
                if not confirm_save:
                    existing = store.get_group(group_id)
                    roster = [r["name"] for r in (existing or {}).get("roster", [])]
                    return (
                        f"执行成功：📋 模型槽绑定预览（尚未保存）。\n"
                        f"  槽：{slot}\n"
                        f"  拟绑定模型组：{group_id}（{', '.join(roster) if roster else '未知/不存在'}）\n"
                        "⚠️ 硬性约束：槽绑定属于写操作，必须先征得用户同意。请向用户确认后，"
                        "携带 confirm_save=True 重新调用本操作完成绑定。"
                    )
                try:
                    res = store.bind_group(slot, group_id)
                except ValueError as e:
                    return f"执行失败：{e}"
                action_label = "已绑定" if action == "bind_group" else "已切换"
                return f"执行成功：✅ {res['slot']} 槽{action_label}到模型组 {group_id}（完全替换）。"

            if action == "unbind_group":
                if not slot:
                    return "执行失败：unbind_group 需要提供 slot"
                if not confirm_save:
                    return (
                        "执行成功：📋 模型槽解绑预览（尚未执行）。\n"
                        f"  槽：{slot}\n"
                        "⚠️ 硬性约束：槽解绑属于写操作，必须先征得用户同意。请向用户确认后，"
                        "携带 confirm_save=True 重新调用本操作完成解绑。"
                    )
                try:
                    store.unbind_group(slot)
                except ValueError as e:
                    return f"执行失败：{e}"
                return f"执行成功：✅ 已解绑 {slot} 槽。"

            # ── 模型元数据修改（写操作，需 confirm_save） ──
            if action == "update_model_meta":
                if not model_name:
                    return "执行失败：update_model_meta 需要提供 model_name"
                existing = lib.get_model(model_name)
                if existing is None:
                    return f"执行失败：模型库中不存在模型：{model_name}"
                parsed_grid = None
                if param_grid:
                    try:
                        parsed_grid = json.loads(param_grid)
                    except (json.JSONDecodeError, TypeError):
                        return "执行失败：param_grid 必须是合法的 JSON 字符串，如 '{\"n_estimators\":[50,100]}'"
                if not confirm_save:
                    return (
                        "执行成功：📋 模型元数据修改预览（尚未保存）。\n"
                        f"  目标模型：{model_name}\n"
                        f"  展示名：{display_name if display_name is not None else existing.get('display_name', '')}\n"
                        f"  描述：{description if description is not None else existing.get('description', '')}\n"
                        f"  参数网格：{parsed_grid if parsed_grid is not None else existing.get('param_grid')}\n"
                        f"  启用：{enabled if enabled is not None else existing.get('enabled', True)}\n"
                        "⚠️ 硬性约束：模型元数据的修改属于写操作，必须先征得用户同意。请向用户确认后，"
                        "携带 confirm_save=True 重新调用本操作完成落库。"
                    )
                m = lib.update_meta(
                    model_name,
                    display_name=display_name,
                    description=description,
                    param_grid=parsed_grid,
                    enabled=enabled,
                )
                return f"执行成功：✅ 模型 {model_name} 元数据已更新（启用：{m.get('enabled')}）。"

            # ── ML 数据包落盘（需用户确认） ──
            if action == "save_export_bundle":
                if not tag:
                    return "操作失败：save_export_bundle 需要 tag 参数（训练返回的数据包暂存 tag）"
                if session_store is None or not session_store.exists(tag):
                    return f"操作失败：暂存 tag 不存在 '{tag}'"
                bundle_df = session_store.get(tag)
                if bundle_df.empty or "filename" not in bundle_df.columns:
                    return "操作失败：数据包暂存内容为空或格式不符（需含 filename/csv_content 列）"
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                safe_name = "".join(c for c in (name or "bundle") if c.isalnum() or c in "-_") or "bundle"
                folder = _EXPORTS_DIR / f"{ts}_{safe_name}"
                folder.mkdir(parents=True, exist_ok=True)
                saved: List[str] = []
                for _, row in bundle_df.iterrows():
                    fname = str(row["filename"])
                    parts = _safe_rel_parts(fname)
                    if parts is None:
                        return f"操作失败：非法文件名 '{fname}'"
                    target = folder.joinpath(*parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(str(row["csv_content"]), encoding="utf-8")
                    saved.append(f"{'/'.join(parts)}（{row['description']}）")
                # 随包写入训练报告（2026-10-10 双存方案：导出文件夹自含报告）
                if report_text and str(report_text).strip():
                    (folder / "report.md").write_text(str(report_text), encoding="utf-8")
                    saved.append("report.md（训练报告全文）")
                return (
                    f"✅ ML 数据包已保存（经用户确认）：{folder}\n"
                    + "\n".join(f"  - {s}" for s in saved)
                )

            return (
                f"未知 action='{action}'，可选: list_library / get_model / update_model_meta / "
                "list_groups / get_group / create_group / update_group / delete_group / finalize_group / "
                "list_slots / bind_group / switch_group / unbind_group / set_train_params / save_export_bundle"
            )
        except ValueError as e:
            return f"操作失败：{e}"
        except Exception as e:
            return f"model_store 执行异常：{e}"

    return model_store


# loader 工厂识别标记（用 session_store 调用本工厂，注册返回的 @tool）
make_model_store_tool._IS_TOOL_FACTORY = True