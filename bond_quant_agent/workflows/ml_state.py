# -*- coding: utf-8 -*-
"""
ML_SG 共享状态 — MLState

按模型组循环训练+调优的全链流程状态（2026-10-08 重构：取消 single/loop 双模式，
统一按模型组成员逐个走「基线训练 → 超参搜索 → 最优重训 → 保存摘要」双循环）。
"""

from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph.message import add_messages


class MLState(TypedDict):
    """机器学习全链工作流共享状态（模型组循环：训练 → 超参搜索 → 重训 → 汇总报告）

    Attributes:
        messages:         LangGraph 消息列表（自动累积）
        ── 数据来源 ──
        data_source:      "data_tag" | "data_file" | "bond_code"
        data_file / bond_code / frequency / start_date / end_date: 来源参数
        use_cache:        是否复用会话缓存
        ── 数据输入 ──
        data_tag:         数据 tag（随节点流转）
        target_column:    目标列名
        ── 数据加工产物 ──
        source_desc:      数据来源描述
        time_order_info:  时序行序规范化结果（{status, time_source, note}）
        data_quality:     数据质量核验与特征来源检测结果（check_data_quality 节点写入）
        feature_mode:     特征来源模式（"combo"=因子组合计算 / "manual"=用户指定缓存列）
        feature_columns:  用户指定的特征列（仅槽未绑定组合时生效；槽有组合时被忽略）
        cleaning_stats:   清洗统计
        factor_tag:       因子宽表 tag
        combo_id:         slot.model_training 绑定的组合 ID
        prepared_tag:     缩放后训练原材料 tag
        scaler:           StandardScaler 对象
        use_scaling:      是否缩放特征列
        ── 三集划分 ──
        use_split / split_ratio / embargo_bars: 划分开关/比例/段间隔离带根数
        split_info / X_train/y_train/...: 划分明细（含各段类别比例）与三集
        X_train/y_train/X_val/y_val/X_test/y_test: 三集
        feature_names:    特征名
        ── 模型组循环（双层循环）──
        model_group_id:   本次运行的模型组 ID
        group_name:       模型组名称（报告与数据包命名）
        current_model:    当前正在处理的模型名（循环 2 流转）
        models:           逐模型结果列表（每项含基线/CV/最优参数/调优后指标/产物路径/摘要 tag/error）
        model_summary_tags: 逐模型数据摘要缓存 tag 列表（{prepared_tag}:model_summary:{模型名}）
        selection_metric: 各模型超参搜索与 CV 的评分口径（"accuracy" | "roc_auc" | "f1"，默认 accuracy）
        ── 超参搜索（循环 1 第 2 步）──
        search_type:      "grid_search" | "random_search"
        param_grid:       自定义参数网格（None 用模型库默认网格）
        ── 报告 ──
        tuning_report:    最终报告（assemble_report 汇总逐模型明细，素材含各模型摘要缓存）
        export_tag:       ML 数据包缓存 tag（{prepared_tag}:export_bundle；落盘需用户确认）
        error:            错误信息（非 None 时工作流提前终止）
    """

    messages: Annotated[list, add_messages]
    # 数据来源
    data_source: str
    data_file: str
    bond_code: str
    frequency: str
    start_date: str
    end_date: str
    use_cache: bool
    # 数据输入
    data_tag: str
    target_column: str
    # 数据加工产物
    source_desc: str
    time_order_info: Optional[Dict[str, Any]]
    data_quality: Optional[Dict[str, Any]]
    feature_mode: str
    feature_columns: List[str]
    cleaning_stats: Optional[Dict[str, Any]]
    factor_tag: str
    combo_id: str
    prepared_tag: str
    scaler: Any
    use_scaling: bool
    # 三集划分
    use_split: bool
    split_ratio: str
    embargo_bars: int
    split_info: Optional[Dict[str, Any]]
    X_train: Any
    y_train: Any
    X_val: Any
    y_val: Any
    X_test: Any
    y_test: Any
    feature_names: List[str]
    # 模型组循环（双层循环）
    model_group_id: str
    group_name: str
    current_model: str
    models: List[Dict[str, Any]]
    model_summary_tags: List[str]
    selection_metric: str
    # 超参搜索（循环 1）
    search_type: str
    param_grid: Optional[Dict[str, Any]]
    # 报告
    tuning_report: str
    export_tag: str
    error: Optional[str]