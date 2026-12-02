# -*- coding: utf-8 -*-
"""
机器学习全链 StateGraph（ML_SG）
================================
按模型组循环的双层循环流水线（2026-10-08 重构：取消 single/loop 双模式；
2026-10-09：加载后新增数据核验节点，特征来源统一按因子组合，取消 data_file 特判）：

START → load_source_data → check_data_quality（数据质量核验 + 因子组合状态检测）
      → clean_training_data ─┬─ combo（槽已绑定组合）→ compute_training_factors
                             └─ manual（槽为空，用户指定缓存特征列）→ prepare_training_material
                                 → prepare_training_material
                                                       （组装XY → 缩放入库 → 时序三集划分）
      → select_next_model ⇄ ──────────────┐（循环 2：模型循环，遍历模型组成员）
          ↓ 选中一个模型                   │
        train_baseline_model              │（循环 1 第 1 步：基线训练）
        → search_hyperparams              │（循环 1 第 2 步：超参搜索）
        → retrain_with_best               │（循环 1 第 3 步：最优超参重训）
        → save_model_summary ─────────────┘（循环 1 第 4 步：保存 PKL + 该模型数据摘要）
      → assemble_report（逐模型汇总报告 + ML 数据包[CSV 暂存缓存，保存需用户确认]）→ END

说明：
- 循环 1（超参循环）在图上表现为 4 个串行节点各执行一次，真实循环发生在
  hyperparameter_tune 内部的 K 折 CV 搜索；
- 循环 2（模型循环）由 save_model_summary → select_next_model 的条件回边实现；
- check_data_quality 对三路数据统一执行：核验时序样本与原始数据能否支撑因子计算，
  并判定特征来源模式（combo/manual），不符合即终止并向用户说明原因；
- 全模型处理完毕后汇总为**一份逐模型报告**（不选冠军）。

错误处理：硬失败（error）→ END；单模型训练/调优软失败 → 记入该模型条目，报告标注，不终止。
assemble_report 不调用 LLM，仅组装「模板 + 各模型摘要」，由外层 Agent LLM 消费生成最终报告。
"""

from typing import List

from langgraph.graph import END, START, StateGraph

from bond_quant_agent.workflows.ml_state import MLState
from bond_quant_agent.workflows.tuning_nodes import check_error
from bond_quant_agent.workflows.training_nodes import (
    route_after_clean,
    route_after_model,
    route_after_select,
)


def build_ml_graph(nodes: dict):
    """构建 ML_SG 全链 StateGraph（模型组双层循环）

    Args:
        nodes: 节点函数字典（训练侧 + 调优侧 make_* 工厂产物）

    Returns:
        编译后的 StateGraph
    """
    graph = StateGraph(MLState)

    # 训练段节点（模型训练之前）
    graph.add_node("load_source_data", nodes["load_source_data"])
    graph.add_node("check_data_quality", nodes["check_data_quality"])
    graph.add_node("clean_training_data", nodes["clean_training_data"])
    graph.add_node("compute_training_factors", nodes["compute_training_factors"])
    graph.add_node("prepare_training_material", nodes["prepare_training_material"])
    # 模型循环（循环 2）入口
    graph.add_node("select_next_model", nodes["select_next_model"])
    # 超参循环（循环 1）：基线训练 → 超参搜索 → 最优重训 → 保存摘要
    graph.add_node("train_baseline_model", nodes["train_baseline_model"])
    graph.add_node("search_hyperparams", nodes["search_hyperparams"])
    graph.add_node("retrain_with_best", nodes["retrain_with_best"])
    graph.add_node("save_model_summary", nodes["save_model_summary"])
    # 汇总报告
    graph.add_node("assemble_report", nodes["assemble_report"])

    # 入口
    graph.add_edge(START, "load_source_data")

    # 训练流水线（模型训练之前）
    graph.add_conditional_edges("load_source_data", check_error,
                                {"continue": "check_data_quality", "error": END})
    graph.add_conditional_edges("check_data_quality", check_error,
                                {"continue": "clean_training_data", "error": END})
    graph.add_conditional_edges(
        "clean_training_data",
        route_after_clean,
        {"compute_factors": "compute_training_factors", "skip_factors": "prepare_training_material", "error": END},
    )
    graph.add_conditional_edges("compute_training_factors", check_error,
                                {"continue": "prepare_training_material", "error": END})
    graph.add_conditional_edges("prepare_training_material", check_error,
                                {"continue": "select_next_model", "error": END})

    # 循环 2：选下一个模型；无剩余模型 → 汇总报告
    graph.add_conditional_edges(
        "select_next_model",
        route_after_select,
        {"train": "train_baseline_model", "done": "assemble_report", "error": END},
    )
    # 循环 1：基线训练 → 超参搜索 → 最优重训 → 保存摘要
    graph.add_conditional_edges("train_baseline_model", check_error,
                                {"continue": "search_hyperparams", "error": END})
    graph.add_conditional_edges("search_hyperparams", check_error,
                                {"continue": "retrain_with_best", "error": END})
    graph.add_conditional_edges("retrain_with_best", check_error,
                                {"continue": "save_model_summary", "error": END})
    # 循环 2 回边：还有未处理模型 → 回 select_next_model；否则进报告
    graph.add_conditional_edges(
        "save_model_summary",
        route_after_model,
        {"loop": "select_next_model", "continue": "assemble_report", "error": END},
    )

    # 汇总报告 → END
    graph.add_conditional_edges("assemble_report", check_error, {"continue": END, "error": END})

    return graph.compile()


def prepare_ml_state(
    # 训练侧参数
    data_tag: str = None,
    target_column: str = "",
    data_source: str = "data_tag",
    data_file: str = None,
    bond_code: str = None,
    frequency: str = None,
    start_date: str = None,
    end_date: str = None,
    feature_columns: str = "",
    use_cache: bool = False,
    use_scaling: bool = True,
    use_split: bool = True,
    split_ratio: str = "0.7/0.15/0.15",
    embargo_bars: int = 21,
    model_group_id: str = "",
    selection_metric: str = "accuracy",
    # 超参搜索参数
    search_type: str = "grid_search",
    param_grid: dict = None,
) -> dict:
    """准备 MLState 初始状态（含模型组解析）

    Args:
        data_tag: 数据已在 SessionStore 时直接引用（data_source="data_tag"）
        target_column: 目标列名（用户自指定标签列，须存在于数据中）
        data_source: 数据来源模式 "data_tag" | "data_file" | "bond_code"（数据必须为K线）
        data_file: 本地数据文件路径（data_source="data_file"）
        bond_code: 债券代码（data_source="bond_code"）
        frequency: K线频率，如 "30min"/"daily"（data_source="bond_code"）
        start_date / end_date: 拉取日期区间（data_source="bond_code"）
        feature_columns: 用户指定的特征列（逗号分隔），仅当因子槽 model_training 未绑定组合时生效
        use_cache: 是否复用会话缓存
        use_scaling: 是否对特征列做 StandardScaler 缩放（默认 True）
        use_split: 是否按时间顺序切训练/验证/测试三集（默认 True）
        split_ratio: 三集划分比例（默认 "0.7/0.15/0.15"）
        embargo_bars: 段间隔离带根数（默认 21 = 最长滚动回看 20 根 + 「下一根」标签前瞻 1 根）
        model_group_id: 模型组 ID（留空用槽 model_group 绑定）；工作流按组内成员逐个循环
        selection_metric: 各模型超参搜索与 CV 的评分口径 "accuracy"（默认）| "roc_auc" | "f1"
        search_type: 超参搜索方式 "grid_search" | "random_search"
        param_grid: 自定义参数网格（None 用模型库默认网格）

    Returns:
        初始 state 字典（模型组解析失败时预置 error，首节点后跳 END）
    """
    from bond_quant_agent.tools.model import model_group_store, model_library

    selection_metric = (selection_metric or "accuracy").strip().lower()
    _ALLOWED_METRICS = ("accuracy", "roc_auc", "f1")

    # 用户指定特征列（兼容中英文逗号，去重保序；仅槽未绑定组合时生效）
    manual_feature_columns: List[str] = []
    for _c in str(feature_columns or "").replace("，", ",").split(","):
        _c = _c.strip()
        if _c and _c not in manual_feature_columns:
            manual_feature_columns.append(_c)

    # 确保模型库元数据已补种（供组校验与参数网格读取）
    model_library.seed_from_registry()

    # ── 模型组解析（参数优先，其次槽绑定）──────────────────────────
    group_id = (model_group_id or "").strip()
    group_name = ""
    error = None
    if not group_id:
        try:
            group_id = model_group_store.get_slot_binding("model_group") or ""
        except ValueError as e:
            error = str(e)
    if error is None:
        if not group_id:
            error = (
                "模型槽 model_group 未绑定任何模型组。请先用 model_store 工具 "
                "create_group 创建模型组并 bind_group(slot='model_group', group_id=...) 绑定；"
                "单一模型组（组内仅一个模型）即等价于过去的单模型模式"
            )
        else:
            group = model_group_store.get_group(group_id)
            if group is None:
                error = f"模型组不存在：{group_id}（可用 model_store 的 list_groups 查看）"
            else:
                roster = [r.get("name", "") for r in group.get("roster", []) if r.get("name")]
                disabled = [n for n in roster if not model_library.is_enabled(n)]
                if not roster:
                    error = f"模型组 {group_id} 的成员名单为空，请先用 model_store 的 update_group 补充模型"
                elif disabled:
                    error = f"模型组 {group_id} 含已停用模型：{disabled}，请先在模型库启用或移出模型组"
                else:
                    group_name = group.get("name", "") or group_id

    if error is None and selection_metric not in _ALLOWED_METRICS:
        error = (
            f"未知评分指标 '{selection_metric}'，可选: "
            + " / ".join(_ALLOWED_METRICS)
            + "（默认 accuracy）"
        )

    print(
        f"[StateGraph] ML 全链（模型组循环）：source='{data_source}', "
        f"group='{group_id or '未绑定'}', target='{target_column}', "
        f"metric='{selection_metric}', search='{search_type}'"
    )

    return {
        "messages": [],
        # 数据来源取值（两条真实源 data_file / bond_code + 缓存复用 data_tag，恰好取一个）
        "data_source": data_source or "data_tag",
        "data_file": data_file or "",
        "bond_code": bond_code or "",
        "frequency": frequency or "",
        "start_date": start_date or "",
        "end_date": end_date or "",
        "use_cache": bool(use_cache),
        # 数据输入
        "data_tag": data_tag or "",
        "target_column": target_column,
        # 数据加工产物
        "source_desc": "",
        "time_order_info": None,
        "data_quality": None,
        "feature_mode": "",
        "feature_columns": manual_feature_columns,
        "cleaning_stats": None,
        "factor_tag": "",
        "combo_id": "",
        "prepared_tag": "",
        "scaler": None,
        "use_scaling": bool(use_scaling),
        # 三集划分
        "use_split": bool(use_split),
        "split_ratio": split_ratio or "0.7/0.15/0.15",
        "embargo_bars": max(0, int(embargo_bars or 0)),
        "split_info": None,
        "X_train": None,
        "y_train": None,
        "X_val": None,
        "y_val": None,
        "X_test": None,
        "y_test": None,
        "feature_names": [],
        # 模型组循环（双层循环）
        "model_group_id": group_id,
        "group_name": group_name,
        "current_model": "",
        "models": [],
        "model_summary_tags": [],
        "selection_metric": selection_metric,
        # 超参搜索（循环 1）
        "search_type": search_type or "grid_search",
        "param_grid": param_grid,
        # 报告
        "tuning_report": "",
        "export_tag": "",
        "error": error,
    }