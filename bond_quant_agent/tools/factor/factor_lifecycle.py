# -*- coding: utf-8 -*-
"""
因子生命周期管理工具（LangChain 原生 @tool 版本）

Agent 作为"领队"，按用户意愿编排因子生命周期：
- import        ：从 Excel/CSV 导入因子，校验通过统一进入因子库（无新旧区分）
- create_combo  ：从因子库选择因子创建组合（球队）
- update_combo  ：更新组合的名称/描述/名单
- delete_combo  ：删除组合（被槽引用时拒绝）
- list_combos / get_combo ：查询组合
- bind_combo    ：将组合绑定到指定工作流组合槽（唯一槽一对一）
- switch_combo  ：将组合槽切换到另一组合（动态换绑，不中断本次运行）
- unbind_combo  ：解绑某工作流组合槽（恢复回退原生因子）
- list_slots    ：查看各工作流组合槽当前绑定
- finalize_combo：固化组合（draft -> active）

设计原则（见《因子生命周期流程升级指引》v4.0）：
- 因子承载特征（公式/说明/评价指标），组合只是容器；
- 导入统一入库，无 new_ 前缀、无新旧区分；
- 完全替换语义：工作流只消费自己槽绑定的唯一组合。
"""

import json
from pathlib import Path
from typing import Optional

import pandas as pd
from langchain_core.tools import tool
from pydantic import Field

from Factorsbase.factors.expr_factory import make_expr_factor
from Factorsbase.factors.registry import get_registry
from bond_quant_agent.tools.factor import factor_combo_store as store
from bond_quant_agent.tools.factor import factor_lifecycle_store as lifecycle_store


def _track_lifecycle(action: str, **fields) -> None:
    """记录一次生命周期操作到 factor_lifecycle.json（持久化失败不影响主操作结果）"""
    try:
        lifecycle_store.record(action=action, **fields)
    except Exception:
        pass


def _track_finalized(combo_id: str) -> None:
    """归档已固化组合到 completed_lifecycles（自动查槽绑定，失败静默）"""
    try:
        slot = next((s for s, cid in store.list_slots().items() if cid == combo_id), None)
        lifecycle_store.mark_finalized(combo_id, slot=slot)
    except Exception:
        pass


def _load_excel_df(file_path: str) -> Optional[pd.DataFrame]:
    """读取 Excel/CSV 文件为 DataFrame；失败返回 None"""
    p = Path(file_path)
    if not p.exists():
        return None
    try:
        if p.suffix.lower() in (".xlsx", ".xls"):
            return pd.read_excel(p)
        return pd.read_csv(p)
    except Exception:
        return None


def _import_factors(file_path: str) -> str:
    """从 Excel/CSV 导入因子，统一注册进 FactorRegistry（无新旧区分）

    校验通过（name 唯一 + expr 可求值）才入库；失败因子返回清单。
    """
    df = _load_excel_df(file_path)
    if df is None:
        return f"执行失败：无法读取文件：{file_path}"

    required_cols = {"name", "expr", "category"}
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        rows = list(df.columns)
        return f"执行失败：缺少必需列：{missing}\n可用列：{rows}"

    registry = get_registry()
    ok_count = 0
    failed = []
    registry_auto_discover()

    for idx, row in df.iterrows():
        name = str(row.get("name", "")).strip()
        expr = str(row.get("expr", "")).strip()
        category = str(row.get("category", "")).strip()
        if not name or not expr or not category:
            failed.append({"row": idx + 2, "name": name or "(空)", "reason": "缺失必要字段"})
            continue
        if registry.get_factor(name) is not None:
            failed.append({"row": idx + 2, "name": name, "reason": "因子名已存在"})
            continue
        # expr 可求值校验（用最小 mock 数据验证语法 + 执行）
        try:
            _validate_expr(name, expr)
        except Exception as e:
            failed.append({"row": idx + 2, "name": name, "reason": f"表达式不可求值：{e}"})
            continue
        make_expr_factor(
            name=name,
            category=category,
            expr=expr,
            description=str(row.get("description", "") or "").strip(),
            library="native",
        )
        ok_count += 1

    msg = f"执行成功：✅ 已导入 {ok_count} 个因子到因子库（无新旧区分）。"
    if failed:
        msg += f"\n校验失败 {len(failed)} 个（未入库）："
        for f in failed:
            msg += f"\n  第{f['row']}行 {f['name']}：{f['reason']}"
    msg += "\n下一步：可用 create_combo 挑选因子组建组合，再用 bind_combo 绑定到工作流。"
    if ok_count > 0:
        _track_lifecycle("import", count=ok_count)
    return msg


def _validate_expr(name: str, expr: str) -> None:
    """用最小 mock 数据验证表达式可编译且可求值"""
    n = 60
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    mock = pd.DataFrame({
        "close": pd.Series(range(1, n + 1), index=idx, dtype=float),
        "open": pd.Series(range(1, n + 1), index=idx, dtype=float),
        "high": pd.Series(range(1, n + 1), index=idx, dtype=float),
        "low": pd.Series(range(1, n + 1), index=idx, dtype=float),
        "volume": pd.Series([100.0] * n, index=idx),
    })
    import math
    code = compile(expr, f"<validate:{name}>", "eval")
    ns_cols = {c: mock[c] for c in mock.columns}
    # 提供 minimal globals 供表达式引用
    eval(code, {"__builtins__": {"abs": abs, "min": min, "max": max}, "math": math, "pd": pd}, ns_cols)


def registry_auto_discover() -> None:
    """确保因子注册表已加载（首次导入时触发发现）"""
    from Factorsbase.factors.registry import auto_discover as _ad
    try:
        _ad()
    except Exception:
        pass


@tool
def factor_lifecycle(
    action: str = Field(
        description="操作类型：import / create_combo / update_combo / delete_combo / "
        "list_combos / get_combo / bind_combo / switch_combo / unbind_combo / "
        "list_slots / finalize_combo"
    ),
    file_path: Optional[str] = Field(default=None, description="（import 时用）Excel/CSV 因子定义文件路径"),
    combo_id: Optional[str] = Field(default=None, description="（组合操作时用）目标组合 ID"),
    name: Optional[str] = Field(default=None, description="（create_combo/update_combo 时用）组合名称"),
    description: Optional[str] = Field(default=None, description="（create_combo/update_combo 时用）组合描述"),
    factor_names: Optional[str] = Field(
        default=None, description="（create_combo/update_combo 时用）逗号分隔的因子名清单"
    ),
    slot: Optional[str] = Field(
        default=None,
        description="（bind/switch/unbind 时用）工作流组合槽名：factor_analysis / technical_analysis:daily（技术分析·日K，必绑） / "
        "technical_analysis:30min（技术分析·30分钟，必绑） / intraday_analysis（现券日内，必绑） / futures_technical_analysis:daily（期货技术分析·日K，必绑） / "
        "futures_technical_analysis:30min（期货技术分析·30分钟，必绑） / "
        "futures_intraday_analysis（期货日内分析，必绑） / "
        "model_training（模型训练，特征由该槽绑定的组合计算）。"
        "技术分析/期货技术分析按频率槽、现券日内/期货日内按整体槽，均要求绑定组合后才能运行",
    ),
    status: Optional[str] = Field(default=None, description="（list_combos 时用）按状态过滤：draft/active/archived"),
    confirm_save: bool = Field(
        default=False,
        description=(
            "是否确认保存（仅 create_combo/update_combo/finalize_combo 有效）。"
            "默认 False=仅校验并返回预览，不落库。硬性约束：因子组合的保存必须先征得用户同意，"
            "用户明确同意后携带 confirm_save=True 重新调用完成保存。禁止未经用户同意自动保存。"
        ),
    ),
) -> str:
    """因子生命周期管理工具（Agent 担任领队）。

    使用场景：Agent 按用户自然语言编排：
    - 导入新因子文件 -> 组建因子组合 -> 绑定到工作流组合槽 -> 执行分析。
    设计要点：
    - import 统一入库，无新旧区分，所有校验通过因子直接进因子库。
    - 组合是容器（只存名单），不存储因子个人 IC；IC 评估结论按 债券+频率+组合(combo_id) 分槽存入 factor_memory（同组合新旧对比）。
    - 每个工作流唯一组合槽绑一个组合（完全替换语义），可 bind/switch/unbind。
    - 硬性约束（2026-09-04）：组合的写操作（create_combo/update_combo/delete_combo/finalize_combo）
      默认仅校验并返回预览、不落库；必须先向用户确认，用户同意后携带 confirm_save=True 才执行（写入或删除 factor_combinations.json）。
    """
    action = action.strip()
    try:
        if action == "import":
            if not file_path:
                return "执行失败：import 需要提供 file_path"
            return _import_factors(file_path)

        elif action == "create_combo":
            if not name or not factor_names:
                return "执行失败：create_combo 需要提供 name 和 factor_names"
            names = [n.strip() for n in factor_names.split(",") if n.strip()]
            if not names:
                return "执行失败：factor_names 不能为空"
            # 校验因子都存在（只读校验，不落库）
            registry_auto_discover()
            known = set(get_registry().list_factor_names())
            o_like = [n for n in names if n.startswith('o_')]
            if o_like:
                return f"执行失败：O 层原始字段不能进入因子组合：{o_like}（O 层仅由 C/F 读取）"
            missing = [n for n in names if n not in known]
            if missing:
                return f"执行失败：以下因子不存在于因子库：{missing}\n可用因子见 list（factor_pool/因子库）"
            # 硬性约束：未经用户确认禁止落库，仅返回预览
            if not confirm_save:
                return (
                    "执行成功：📋 组合预览已生成（尚未保存）。\n"
                    f"  拟保存组合：{name}\n"
                    f"  描述：{description or '（无）'}\n"
                    f"  因子清单（{len(names)}）：{', '.join(names)}\n"
                    f"  层构成：{_layer_mix(names)}\n"
                    "⚠️ 硬性约束：因子组合的保存必须先征得用户同意。请向用户展示以上预览并询问是否保存；"
                    "用户明确同意后携带 confirm_save=True 重新调用本操作完成落库。"
                )
            combo = store.create_combo(name, description or "", names)
            _track_lifecycle("create_combo", combo_id=combo["combo_id"], factor_count=len(names))
            return _combo_success(combo, "组合已创建")

        elif action == "update_combo":
            if not combo_id:
                return "执行失败：update_combo 需要提供 combo_id"
            names = None
            if factor_names:
                names = [n.strip() for n in factor_names.split(",") if n.strip()]
                # 幂等兜底：新会话中注册表可能尚未加载（无任何工具触发过因子发现），
                # 空注册表会把全部因子误判为"不存在"。与 create_combo/import 对齐，校验前先自动发现。
                registry_auto_discover()
                known = set(get_registry().list_factor_names())
                o_like = [n for n in names if n.startswith('o_')]
                if o_like:
                    return f"执行失败：O 层原始字段不能进入因子组合：{o_like}（O 层仅由 C/F 读取）"
                missing = [n for n in names if n not in known]
                if missing:
                    return f"执行失败：以下因子不存在于因子库：{missing}"
            existing = store.get_combo(combo_id)
            if existing is None:
                return f"执行失败：组合不存在：{combo_id}"
            # 硬性约束：未经用户确认禁止落库，仅返回修改预览
            if not confirm_save:
                new_name = (name or existing.get("name", "") or "").strip()
                new_desc = description if description is not None else existing.get("description", "")
                new_roster = names if names is not None else [r["name"] for r in existing.get("roster", [])]
                return (
                    "执行成功：📋 组合修改预览已生成（尚未保存）。\n"
                    f"  目标组合：{combo_id}【{existing.get('status')}】\n"
                    f"  修改后名称：{new_name}\n"
                    f"  修改后描述：{new_desc or '（无）'}\n"
                    f"  修改后因子清单（{len(new_roster)}）：{', '.join(new_roster)}\n"
                    "⚠️ 硬性约束：因子组合的保存必须先征得用户同意。请向用户展示以上预览并询问是否保存；"
                    "用户明确同意后携带 confirm_save=True 重新调用本操作完成落库。"
                )
            combo = store.update_combo(combo_id, name=name, description=description, factor_names=names)
            if combo is None:
                return f"执行失败：组合不存在：{combo_id}"
            _track_lifecycle("update_combo", combo_id=combo_id)
            return _combo_success(combo, "组合已更新")

        elif action == "delete_combo":
            if not combo_id:
                return "执行失败：delete_combo 需要提供 combo_id"
            existing = store.get_combo(combo_id)
            if existing is None:
                return f"执行失败：组合不存在：{combo_id}"
            # 硬性约束：删除属于写操作，未经用户确认禁止执行，仅返回预览
            if not confirm_save:
                # 预检槽引用（只读），让用户在确认前就知道删除能否成功
                bound_slots = [s for s, cid in store.list_slots().items() if cid == combo_id]
                roster = [r["name"] for r in existing.get("roster", [])]
                lines = [
                    "执行成功：📋 组合删除预览（尚未执行）。",
                    f"  待删除组合：{combo_id}【{existing.get('status')}】{existing.get('name')}",
                    f"  因子清单（{len(roster)}）：{', '.join(roster)}",
                ]
                if bound_slots:
                    lines.append(
                        f"  ⚠️ 该组合正被槽 {'、'.join(bound_slots)} 引用，执行删除仍会被拒绝，需先 unbind_combo。"
                    )
                lines.append(
                    "⚠️ 硬性约束：删除组合属于写操作，必须先征得用户同意。请向用户确认后，"
                    "携带 confirm_save=True 重新调用本操作执行删除。"
                )
                return "\n".join(lines)
            try:
                ok = store.delete_combo(combo_id)
            except ValueError as e:
                return f"执行失败：{e}"
            if ok:
                _track_lifecycle("delete_combo", combo_id=combo_id)
            return f"执行成功：✅ 组合 {combo_id} 已删除。" if ok else f"执行失败：组合不存在：{combo_id}"

        elif action == "list_combos":
            combos = store.list_combos(status=status)
            if not combos:
                return "执行成功：暂无因子组合。可用 create_combo 创建。"
            lines = [f"  组合 {co['combo_id']}【{co['status']}】{co['name']}：{len(co.get('roster', []))}个因子"
                     for co in combos]
            return "执行成功：📋 因子组合清单：\n" + "\n".join(lines)

        elif action == "get_combo":
            if not combo_id:
                return "执行失败：get_combo 需要提供 combo_id"
            combo = store.get_combo(combo_id)
            if combo is None:
                return f"执行失败：组合不存在：{combo_id}"
            return _combo_detail(combo)

        elif action in ("bind_combo", "switch_combo"):
            if not slot or not combo_id:
                return f"执行失败：{action} 需要提供 slot 和 combo_id"
            try:
                res = store.bind_combo(slot, combo_id)
            except ValueError as e:
                return f"执行失败：{e}"
            action_label = "已绑定" if action == "bind_combo" else "已切换"
            _track_lifecycle(action, combo_id=combo_id, slot=slot)
            return f"执行成功：✅ {slot} 槽{action_label}到组合 {combo_id}（完全替换）。"

        elif action == "unbind_combo":
            if not slot:
                return "执行失败：unbind_combo 需要提供 slot"
            try:
                store.unbind_combo(slot)
            except ValueError as e:
                return f"执行失败：{e}"
            _track_lifecycle("unbind_combo", slot=slot)
            return f"执行成功：✅ 已解绑 {slot} 槽，该工作流将回退到全部注册因子。"

        elif action == "list_slots":
            slots = store.list_slots()
            lines = [f"  {s}：{cid or '（未绑定→回退全量因子）'}" for s, cid in slots.items()]
            return "执行成功：🗂️ 工作流组合槽绑定：\n" + "\n".join(lines)

        elif action == "finalize_combo":
            if not combo_id:
                return "执行失败：finalize_combo 需要提供 combo_id"
            existing = store.get_combo(combo_id)
            if existing is None:
                return f"执行失败：组合不存在：{combo_id}"
            # 硬性约束：未经用户确认禁止落库（固化也是一次保存），仅返回预览
            if not confirm_save:
                return (
                    "执行成功：📋 组合固化预览（尚未执行）。\n"
                    f"  目标组合：{combo_id}【{existing.get('status')}】{existing.get('name')}\n"
                    "  固化后状态：active（draft -> active，并归档生命周期）\n"
                    "⚠️ 硬性约束：因子组合的固化属于保存动作，必须先征得用户同意。请向用户确认后，"
                    "携带 confirm_save=True 重新调用本操作完成固化。"
                )
            combo = store.finalize_combo(combo_id)
            _track_lifecycle("finalize_combo", combo_id=combo_id)
            _track_finalized(combo_id)
            return _combo_success(combo, "组合已固化")

        else:
            return f"执行失败：未知 action：{action}"
    except Exception as e:
        return f"执行失败：{type(e).__name__}: {e}"


def _layer_mix(names) -> str:
    """统计组合名单的 C/F 层构成。"""
    registry = get_registry()
    c = f = 0
    for n in names:
        fac = registry.get_factor(n)
        if fac is None:
            continue
        if (fac.get_meta().tier or 'C').upper() == 'F':
            f += 1
        else:
            c += 1
    return f"C {c} 个 / F {f} 个"


def _combo_success(combo: dict, label: str) -> str:
    roster = [r["name"] for r in combo.get("roster", [])]
    return (
        f"执行成功：✅ {label}：{combo['combo_id']}【{combo.get('status')}】{combo.get('name')}\n"
        f"因子清单（{len(roster)}）：{', '.join(roster)}\n"
        f"层构成：{_layer_mix(roster)}"
    )


def _combo_detail(combo: dict) -> str:
    roster = [r["name"] for r in combo.get("roster", [])]
    return (
        f"执行成功：📌 组合详情 {combo['combo_id']}\n"
        f"  名称：{combo.get('name')}\n"
        f"  描述：{combo.get('description', '')}\n"
        f"  状态：{combo.get('status')}\n"
        f"  因子清单（{len(roster)}）：{', '.join(roster)}\n"
        f"  层构成：{_layer_mix(roster)}"
    )


factor_lifecycle.metadata = {"category": "factor", "tags": ["lifecycle", "combo", "routing"]}