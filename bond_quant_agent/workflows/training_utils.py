# -*- coding: utf-8 -*-
"""
建模工作流共享工具函数
======================
ML_SG 各节点共用的数据加载、摘要提取和模板加载函数。
避免各节点重复实现相同的数据处理逻辑。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import contextlib
import io

import numpy as np
import pandas as pd


# 模板文件目录
_TEMPLATES_DIR = Path(__file__).parent.parent.parent / "Database" / "templates"

# 建模类报告模板映射（2026-10-08：两份模板合并为一份逐模型汇总报告）
_MODEL_TEMPLATE_FILES = {
    "model_group_report": "model_group_report.md",
}


@contextlib.contextmanager
def quiet_stdout():
    """静默 stdout 上下文：吞掉循环 1 中间过程的逐次训练输出

    2026-10-09 用户定标：模型训练不逐次输出（基线训练/CV/超参搜索/最优重训的内部
    日志一律静默），由 save_model_summary 在每轮循环 1 结束时统一汇报一次。
    """
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def load_report_template(template_type: str) -> str:
    """加载建模类报告模板文件

    Args:
        template_type: 模板类型，当前仅 "model_group_report"（逐模型汇总报告）

    Returns:
        模板文本

    Raises:
        ValueError: 未知模板类型
        FileNotFoundError: 模板文件不存在
    """
    filename = _MODEL_TEMPLATE_FILES.get(template_type)
    if not filename:
        raise ValueError(
            f"未知模板类型: {template_type}，可选: {list(_MODEL_TEMPLATE_FILES.keys())}"
        )
    filepath = _TEMPLATES_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"模板文件不存在: {filepath}")
    return filepath.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------

def prepare_xy(
    session_store,
    data_tag: str,
    feature_columns: Optional[List[str]],
    target_column: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """从 SessionStore 读取 DataFrame，提取特征矩阵 X 和目标向量 y

    Args:
        session_store: SessionStore 实例
        data_tag: 数据 tag（SessionStore 中的 key）
        feature_columns: 特征列名列表；None 则自动推断（排除 target_column 和非数值列）
        target_column: 目标列名

    Returns:
        (X, y, feature_names): 特征矩阵、目标向量、特征名列表

    Raises:
        KeyError: data_tag 不存在
        ValueError: target_column 不在 DataFrame 中
    """
    if not session_store.exists(data_tag):
        available = session_store.list()
        raise KeyError(
            f"SessionStore 中不存在 tag='{data_tag}'，"
            f"可用数据: {available}"
        )

    df = session_store.get(data_tag)

    if target_column not in df.columns:
        raise ValueError(
            f"目标列 '{target_column}' 不在数据中，"
            f"可用列: {list(df.columns)}"
        )

    # 确定特征列
    if feature_columns:
        feat_cols = [c for c in feature_columns if c in df.columns and c != target_column]
        if not feat_cols:
            raise ValueError(
                f"指定的特征列 {feature_columns} 在数据中均不存在"
            )
    else:
        # 自动推断：数值列，排除目标列和常见 ID/日期列
        _skip = {target_column, "date", "trade_date", "issue_date", "datetime",
                 "index", "id", "bond_code", "security_id"}
        feat_cols = [
            c for c in df.columns
            if c not in _skip
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        if not feat_cols:
            raise ValueError("无法自动推断数值特征列，请显式指定 feature_columns")

    print(f"[INFO] prepare_xy: {len(feat_cols)} 个特征列，目标列='{target_column}'")

    # 提取 X/y（去除 NaN 行）
    subset = df[feat_cols + [target_column]].dropna()
    if len(subset) == 0:
        raise ValueError("去除 NaN 后数据为空，无法训练")

    X = subset[feat_cols].values.astype(np.float64)
    y = subset[target_column].values

    # 二分类标签处理：如果 y 不是整数类型，转为 0/1
    if not np.issubdtype(y.dtype, np.integer):
        # 如果目标列只有两个唯一值，自动转为二分类
        unique_vals = np.unique(y)
        if len(unique_vals) == 2:
            y = (y == unique_vals[1]).astype(int)
            print(f"[INFO] 目标列已自动转为二分类标签: {unique_vals[0]}->0, {unique_vals[1]}->1")
        else:
            print(f"[WARN] 目标列非整数且有 {len(unique_vals)} 个唯一值，将直接使用原始值")

    print(f"[OK] prepare_xy: {X.shape[0]} 行 x {X.shape[1]} 列，目标分布: {np.unique(y, return_counts=True)}")

    return X, y, feat_cols


# ---------------------------------------------------------------------------
# 摘要提取（供 generate_report Tool 消费）
# ---------------------------------------------------------------------------

def evaluate_baseline_classifier(model_obj, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """对已训练的分类模型做完整评估（供 evaluate_baseline 辅助函数消费）

    Returns:
        {metrics(accuracy/precision/recall/f1/roc_auc), confusion_matrix(嵌套list),
         report_dict(per-class precision/recall/f1/support)}
    """
    from sklearn.metrics import confusion_matrix, classification_report

    metrics = model_obj.evaluate(X, y)
    y_pred = model_obj.predict(X)
    cm = confusion_matrix(y, y_pred)
    report = classification_report(y, y_pred, output_dict=True, zero_division=0)
    return {
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "report_dict": report,
    }


def extract_data_overview(
    feature_names: List[str],
    data_shape: Tuple[int, int],
    split_info: Optional[Dict] = None,
    feature_source: str = "",
) -> str:
    """构建「数据概览」章节素材（最终报告第一章取材）

    Args:
        feature_names: 特征名列表
        data_shape: (n_samples, n_features)（n_samples=训练集样本数）
        split_info: 三集划分明细（比例/各集行数/隔离带/各段类别比例/三集 tag；None=未划分）
        feature_source: 特征来源描述（因子组合 / 用户指定缓存特征列；空串则不输出该行）

    Returns:
        格式化的数据概览文本
    """
    parts = ["== 数据概览 =="]
    if split_info:
        n_total = split_info.get("n_total") or (
            split_info.get('n_train', 0) + split_info.get('n_val', 0) + split_info.get('n_test', 0)
        )
        parts.append(
            f"训练数据（按时间顺序划分）：总样本 {n_total} → "
            f"训练 {split_info.get('n_train', 0)} / 验证 {split_info.get('n_val', 0)} / "
            f"测试 {split_info.get('n_test', 0)}（比例 {split_info.get('ratio')}），"
            f"特征 {data_shape[1]} 个"
        )
    else:
        parts.append(f"训练数据：{data_shape[0]} 个样本（未划分，全量用于训练），{data_shape[1]} 个特征")
    if feature_source:
        parts.append(f"特征来源：{feature_source}")
    parts.append(f"特征列：{', '.join(feature_names[:20])}" + ("..." if len(feature_names) > 20 else ""))
    if split_info:
        parts.append(
            f"三集 tag：{split_info.get('train_tag')} / {split_info.get('val_tag')} / "
            f"{split_info.get('test_tag')}"
        )
        if split_info.get("purged_rows"):
            parts.append(
                f"段间隔离带（purge + embargo）：训练/验证各削尾 {split_info.get('embargo_bars')} 根，"
                f"共剔除 {split_info.get('purged_rows')} 行（剔除行 tag='{split_info.get('purged_tag', '')}'）"
            )
        if split_info.get("time_source"):
            parts.append(f"行序依据：按 {split_info.get('time_source')} 升序（已做时序规范化）")
        seg = split_info.get("segments") or {}
        for key, label in (("train", "训练"), ("val", "验证"), ("test", "测试")):
            s = seg.get(key)
            if not s:
                continue
            rng = f"，时间 {s.get('start')} ～ {s.get('end')}" if s.get("start") else ""
            parts.append(
                f"{label}段类别比例：正类 {s.get('n_pos')} / 负类 {s.get('n_neg')}"
                f"（正类占比 {s.get('pos_ratio')}），**多数类基准准确率 {s.get('majority_baseline')}**{rng}"
            )
        parts.append(
            "⚠️ 报告须对照「多数类基准」：某段 accuracy 若未高于该段多数类基准，说明模型没有信息量"
            "（例如正类占比 0.55 → 恒定预测多数类即可得 0.55 accuracy）"
        )
    return "\n".join(parts)


def _fmt_metrics(m: Optional[Dict]) -> str:
    """accuracy / roc_auc / precision / recall / f1 并列展示（缺失的指标跳过）"""
    if not m:
        return "未评估"
    return ", ".join(
        f"{k}={float(m[k]):.4f}"
        for k in ("accuracy", "roc_auc", "precision", "recall", "f1")
        if isinstance(m.get(k), (int, float))
    ) or "无可用指标"


def extract_model_summary(
    entry: Dict[str, Any],
    data_shape: Tuple[int, int],
    selection_metric: str = "accuracy",
) -> str:
    """构建单个模型的完整训练摘要（最终报告「逐模型明细」章节取材）

    2026-10-08 模型组重构：取代原 extract_eval_summary（冠军语义）与
    extract_tuning_summary（单模型调优），改为「一模型一段」的完整摘要。
    2026-10-09 用户定标：性能部分仅保留「调优后 CV + 调优后三段指标 + 基线测试集」
    （移除产物路径与基线其余指标）；搜索过程逐行展示；混淆矩阵仅输出调优后模型
    （测试集为准）并按 Markdown 表格给出。

    Args:
        entry: state["models"] 中该模型的条目
        data_shape: (n_samples, n_features)
        selection_metric: 超参搜索与 CV 评分口径

    Returns:
        格式化的单模型摘要文本
    """
    name = entry.get("model_name", "?")
    parts = [f"== 模型：{name} ==", f"训练数据：{data_shape[0]} 个样本，{data_shape[1]} 个特征"]

    if entry.get("error"):
        parts.append(f"⚠️ 基线训练失败：{entry['error']}")
        return "\n".join(parts)

    search = entry.get("search_data") or {}
    all_results = search.get("all_results") or []
    best_cv = next((r for r in all_results if isinstance(r.get("mean_score"), (int, float))), None)

    # ── 性能部分（2026-10-09 用户定标：仅保留 调优后CV + 调优后三段指标 + 基线测试集）──
    parts.append("")
    parts.append("== 调优后指标 ==")
    if best_cv is not None:
        ms, ss = best_cv.get("mean_score"), best_cv.get("std_score")
        cv_txt = (
            f"{float(ms):.4f} ± {float(ss):.4f}"
            if isinstance(ms, (int, float)) and isinstance(ss, (int, float))
            else f"{float(ms):.4f}"
        )
        parts.append(f"  调优后 walk-forward CV（训练段时序 5 折，口径 {selection_metric}）：{cv_txt}")
    else:
        parts.append("  调优后 walk-forward CV：未执行（调优未完成）")
    parts.append(f"  训练集：{_fmt_metrics(entry.get('tuned_metrics'))}")
    if entry.get("tuned_val_metrics"):
        parts.append(f"  验证集：{_fmt_metrics(entry.get('tuned_val_metrics'))}")
    if entry.get("tuned_test_metrics"):
        parts.append(f"  测试集：{_fmt_metrics(entry.get('tuned_test_metrics'))}")
    parts.append(f"  基线模型·测试集：{_fmt_metrics(entry.get('test_metrics'))}")

    # ── 超参搜索与调优（搜索过程逐行展示，供报告按行排版）──
    parts.append("")
    parts.append("== 超参搜索与调优 ==")
    tune_err = entry.get("tune_stage_error")
    if tune_err:
        parts.append(f"  ⚠️ 调优未完成：{tune_err}（训练成果不受影响，基线模型已落盘）")
    else:
        parts.append(f"  搜索方式：{entry.get('search_type', '')}（评分口径 {selection_metric}）")
        parts.append(f"  最优参数：{entry.get('best_params')}")
        if all_results:
            parts.append(f"  搜索过程 Top 5（共 {len(all_results)} 组，每条独占一行、行首序号）：")
            for i, r in enumerate(all_results[:5], 1):
                ps = ", ".join(f"{k}={v}" for k, v in (r.get("params") or {}).items())
                ms = r.get("mean_score")
                ss = r.get("std_score")
                score_txt = (
                    f"[{float(ms):.4f}±{float(ss):.4f}]"
                    if isinstance(ms, (int, float)) and isinstance(ss, (int, float))
                    else "[分数缺失]"
                )
                parts.append(f"    {i}) {score_txt} {ps}")

    # ── 分类详情（仅调优后模型混淆矩阵；测试集为准，无测试集回退 val→train）──
    tcls = entry.get("tuned_classification") or {}
    cm = tcls.get("confusion_matrix") or []
    parts.append("")
    parts.append(f"== 分类详情（调优后模型，{tcls.get('basis', 'test')} 集） ==")
    if cm:
        size = len(cm)
        parts.append("  混淆矩阵（行=实际，列=预测；报告须按下表原样展开为 Markdown 表格）：")
        parts.append("    | 实际\\预测 | " + " | ".join(str(i) for i in range(size)) + " |")
        parts.append("    | --- | " + " | ".join("---" for _ in range(size)) + " |")
        for i, row in enumerate(cm):
            parts.append("    | " + str(i) + " | " + " | ".join(str(v) for v in row) + " |")
    else:
        parts.append("  （调优后模型未产出混淆矩阵——调优未完成或无可用评估集）")

    # 特征重要性
    feat_imp = entry.get("feature_importance") or {}
    if feat_imp:
        parts.append("")
        parts.append("== 特征重要性 Top 10 ==")
        for i, (fname, imp) in enumerate(
            sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)[:10], 1
        ):
            parts.append(f"  {i:2d}. {fname:<20s} {imp:.4f}")

    return "\n".join(parts)

