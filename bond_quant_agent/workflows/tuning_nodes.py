# -*- coding: utf-8 -*-
"""
ML_SG 逐模型调优与汇总报告节点函数（2026-10-08：模型组双层循环重构）

遵循 make_xxx() 工厂函数模式注入依赖。
每个节点函数签名 (state: MLState) -> dict。

循环 1（超参循环，每个模型走一遍）：
  train_baseline_model（training_nodes）→ search_hyperparams（评估 + 超参搜索）
  → retrain_with_best（最优参数重训 + 落盘 {模型名}_tuned.pkl）
  → save_model_summary（写该模型训练摘要缓存）
循环 2（模型循环，由 training_nodes.route_after_model 回边驱动）：
  处理完一个模型 → 回 select_next_model 选下一个；全部完成 → assemble_report

不再有「冠军」概念：每个模型各自完成 基线训练 → 评估 → 超参搜索 → 最优重训 → 保存，
最后汇总为**一份逐模型报告**（数据概览 + 模型组总览 + 逐模型明细 + 数据包清单）。

软失败语义：单个模型的评估/搜索/重训失败只写当前模型 entry 内的字段（error /
tune_stage_error），不终止整图；其余模型继续处理，报告如实标注。
"""

import math
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from bond_quant_agent.tools.model import model_library
from bond_quant_agent.tools.model.model_registry import get_model_class
from bond_quant_agent.workflows.ml_state import MLState
from bond_quant_agent.workflows.training_nodes import evaluate_baseline
from bond_quant_agent.workflows.training_utils import (
    evaluate_baseline_classifier,
    extract_data_overview,
    extract_model_summary,
    load_report_template,
    quiet_stdout,
)


# 模型输出目录
_MODELS_TRAINED_DIR = Path(__file__).parent.parent.parent / "Database" / "models" / "trained"

# 内置参数网格兜底（当 state["param_grid"] 与模型库元数据均未提供时使用）
_DEFAULT_PARAM_GRIDS = {
    "gbdt": {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
    },
    "rnn": {
        # 8 组 × 5 折 ≈ 40 次 fit（RNN 单次训练耗时远高于 gbdt，需控制网格规模）
        "window_size": [3, 5],
        "hidden_size": [16, 32],
        "num_layers": [1, 2],
    },
}


def _fmt_acc(metrics: Any) -> str:
    """accuracy 数值 → 4 位小数文本（缺失/非数值显示「未评估」；循环 1 收尾汇总块用）"""
    if isinstance(metrics, dict) and isinstance(metrics.get("accuracy"), (int, float)):
        return f"{float(metrics['accuracy']):.4f}"
    return "未评估"


def _loop1_cli_summary(entry: Dict[str, Any], tag: str, summary_chars: int) -> str:
    """循环 1 收尾统一输出块（2026-10-09 用户定标：训练过程静默，每模型结束输出一次）"""
    name = entry.get("model_name", "?")
    lines = [f"[OK] 模型 {name} 完成（循环 1：基线训练 → 评估+搜索 → 最优重训 → 摘要入缓存）"]
    search = entry.get("search_data") or {}
    all_results = search.get("all_results") or []
    best_cv = next((r for r in all_results if isinstance(r.get("mean_score"), (int, float))), None)
    if best_cv is not None:
        ms, ss = best_cv.get("mean_score"), best_cv.get("std_score")
        cv_txt = (
            f"{float(ms):.4f}±{float(ss):.4f}"
            if isinstance(ss, (int, float)) else f"{float(ms):.4f}"
        )
        lines.append(
            f"    调优后 CV（训练段5折）：{cv_txt}"
            f"｜训练集 acc={_fmt_acc(entry.get('tuned_metrics'))}"
            f"｜验证集 acc={_fmt_acc(entry.get('tuned_val_metrics'))}"
            f"｜测试集 acc={_fmt_acc(entry.get('tuned_test_metrics'))}"
        )
        lines.append(
            f"    基线模型·测试集 acc={_fmt_acc(entry.get('test_metrics'))}"
            f"｜最优参数={entry.get('best_params')}"
        )
    else:
        lines.append(
            f"    ⚠️ 调优未完成（{entry.get('tune_stage_error') or '无搜索结果'}）"
            f"｜基线模型·测试集 acc={_fmt_acc(entry.get('test_metrics'))}"
        )
    lines.append(f"    摘要 tag='{tag}'（{summary_chars} 字符）")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 路由函数
# ---------------------------------------------------------------------------

def check_error(state: MLState) -> str:
    """条件路由：检查是否有错误"""
    if state.get("error"):
        return "error"
    return "continue"


# ---------------------------------------------------------------------------
# 节点函数
# ---------------------------------------------------------------------------

def make_search_hyperparams(registry, session_store):
    """节点：循环 1 第 2 步——评估 current_model 基线（"评估模型"） + 超参搜索

    第 0 阶段（评估模型）：调用 training_nodes.evaluate_baseline 对 current_model
      做三段核心指标 + 分类详情 + 训练段 walk-forward 时序 5 折 CV，结果就地写回
      state["models"] 中该模型条目（不选冠军、不写 eval_summary_tag）。
    第 1 阶段（超参搜索）：参数网格取 state["param_grid"]（全组统一自定义）优先，
      其次模型库元数据（model_library.get_param_grid），再次内置兜底 _DEFAULT_PARAM_GRIDS；
      在训练集上做 CV 搜索，最优参数与搜索明细写入当前模型 entry。

    评分口径：state["selection_metric"]（默认 accuracy，可 roc_auc / f1）；
    模型不支持该指标（如无概率输出 → 无 roc_auc）时回退 accuracy 并打印 WARN。
    best_score 须为真实有限分数，否则视为软失败（防假最优参数）。

    软失败语义：搜索失败写 entry["tune_stage_error"]，不 raise、不终止整图
    （评估结果已保留，报告如实标注）。

    依赖：registry（hyperparameter_tune 工具）、session_store（签名统一，当前未使用）
    """
    def search_hyperparams(state: MLState) -> dict:
        if state.get("error"):
            return {}

        name = (state.get("current_model") or "").strip()
        if not name:
            return {"error": "current_model 为空，无法执行超参搜索（请检查 select_next_model）"}

        # ── 第 0 阶段：评估当前模型基线（"评估模型"步骤）──
        updates = evaluate_baseline(state)
        if updates.get("error"):
            return updates
        models = list(updates.get("models") or state.get("models") or [])
        entry = next((m for m in models if m.get("model_name") == name), None)
        if entry is None:
            return {"error": f"未找到模型 {name} 的训练结果，无法搜索超参（请检查 train_baseline_model）"}

        # 基线训练失败 → 跳过该模型的搜索（软失败，其余模型继续）
        if entry.get("error") or entry.get("model_obj") is None:
            print(f"[WARN] 模型 {name} 基线不可用，跳过超参搜索")
            return {"models": models}

        X = state.get("X_train")
        y = state.get("y_train")
        if X is None or y is None:
            entry["tune_stage_error"] = "训练集为空，无法搜索超参"
            return {"models": models}

        search_type = state.get("search_type", "grid_search")
        selection_metric = (state.get("selection_metric") or "accuracy").strip().lower() or "accuracy"
        entry["search_type"] = search_type

        # 参数网格：state 自定义 > 模型库元数据 > 内置兜底
        param_grid = state.get("param_grid")
        if param_grid is None:
            param_grid = model_library.get_param_grid(name) or _DEFAULT_PARAM_GRIDS.get(name)
        if not param_grid:
            entry["tune_stage_error"] = (
                f"模型 '{name}' 无可用参数网格（模型库未配置且无内置兜底），请显式指定 param_grid"
            )
            return {"models": models}

        # 评分口径：模型不支持该指标（如无概率输出 → 无 roc_auc）时回退 accuracy
        scoring = selection_metric
        if scoring != "accuracy" and scoring not in (entry.get("train_metrics") or {}):
            scoring = "accuracy"
            print(f"[WARN] 模型 {name} 不支持 {selection_metric} 指标，搜索评分回退 accuracy")
        entry["search_scoring"] = scoring

        tune_tool = registry.get("hyperparameter_tune")
        if tune_tool is None:
            entry["tune_stage_error"] = "Registry 中不存在 hyperparameter_tune 工具"
            return {"models": models}

        try:
            model_cls = get_model_class(name)
            # 循环 1 中间过程静默（2026-10-09 用户定标）：搜索内部逐候选/逐折日志不再输出，
            # 收尾由 save_model_summary 统一汇报
            with quiet_stdout():
                result = tune_tool.invoke(
                    model_class=model_cls,
                    X=X,
                    y=y,
                    search_type=search_type,
                    param_grid=param_grid,
                    scoring=scoring,
                )
            if not result.success:
                entry["tune_stage_error"] = f"参数搜索失败: {result.error}"
                return {"models": models}
            search_data = result.data or {}
            best_params = search_data.get("best_params", {})
            best_score = search_data.get("best_score")
        except Exception as e:
            entry["tune_stage_error"] = f"参数搜索异常: {e}"
            return {"models": models}

        if not best_params:
            entry["tune_stage_error"] = "参数搜索未返回 best_params"
            return {"models": models}
        # 守住「不能因 0/-inf 分选出一组假的最优参数」：best_score 必须是真实有限分数
        if best_score is None or not math.isfinite(float(best_score)):
            entry["tune_stage_error"] = (
                f"参数搜索未得到有效分数（评分={scoring}，best_score={best_score}），"
                f"请检查评分指标是否可用或数据是否可分"
            )
            return {"models": models}

        entry["best_params"] = best_params
        entry["search_data"] = search_data
        entry["tune_stage_error"] = None
        return {"models": models}

    return search_hyperparams


def make_retrain_with_best(registry, session_store):
    """节点：循环 1 第 3 步——用最优参数重训 current_model 并落盘

    以 entry["best_params"] 重建模型 → 训练集 fit → **三段指标补评（train/val/test）**
    + **分类详情（仅测试集混淆矩阵，无测试集回退 val→train）** → 落盘
    `{模型名}_tuned.pkl`；结果写回当前模型 entry 的 tuned_metrics / tuned_val_metrics /
    tuned_test_metrics / tuned_classification / tuned_model_path。

    软失败语义：搜索未完成（无 best_params）或重训/保存失败时写 entry["tune_stage_error"]，
    不 raise、不终止整图（基线模型已落盘，训练成果保留）。

    依赖：registry（签名统一，当前未使用）、session_store（签名统一，当前未使用）
    """
    def retrain_with_best(state: MLState) -> dict:
        if state.get("error"):
            return {}

        name = (state.get("current_model") or "").strip()
        if not name:
            return {}
        models = list(state.get("models") or [])
        entry = next((m for m in models if m.get("model_name") == name), None)
        if entry is None:
            return {}
        if entry.get("tune_stage_error") or not entry.get("best_params"):
            print(f"[INFO] 模型 {name} 无最优参数（搜索未完成），跳过最优重训")
            return {}

        X = state.get("X_train")
        y = state.get("y_train")
        if X is None or y is None:
            entry["tune_stage_error"] = "训练集为空，无法重训"
            return {"models": models}

        best_params = entry["best_params"]

        # ── 最优参数重训 + 评估（模型对象保留，供持久化）──
        # 2026-10-09：重训后补评三段指标 + 分类详情（报告性能部分与混淆矩阵取材）
        try:
            model_cls = get_model_class(name)
            model = model_cls(**best_params)
            with quiet_stdout():   # 循环 1 中间过程静默，收尾由 save_model_summary 统一汇报
                model.fit(X, y)
            X_val, y_val = state.get("X_val"), state.get("y_val")
            X_test, y_test = state.get("X_test"), state.get("y_test")
            entry["tuned_metrics"] = model.evaluate(X, y)
            entry["tuned_val_metrics"] = model.evaluate(X_val, y_val) if X_val is not None else None
            entry["tuned_test_metrics"] = model.evaluate(X_test, y_test) if X_test is not None else None
            # 分类详情（仅混淆矩阵）：测试集为准，无测试集回退 val → train
            X_c, y_c, basis = (
                (X_test, y_test, "test") if X_test is not None
                else ((X_val, y_val, "val") if X_val is not None else (X, y, "train"))
            )
            detail = evaluate_baseline_classifier(model, X_c, y_c)
            entry["tuned_classification"] = {
                "basis": basis,
                "confusion_matrix": detail["confusion_matrix"],
            }
        except Exception as e:
            entry["tune_stage_error"] = f"最优参数重训失败: {e}"
            return {"models": models}

        # ── 持久化（直接保存重训模型对象）──
        try:
            _MODELS_TRAINED_DIR.mkdir(parents=True, exist_ok=True)
            model_path = _MODELS_TRAINED_DIR / f"{name}_tuned.pkl"
            with quiet_stdout():
                entry["tuned_model_path"] = model.save_model(str(model_path))
        except Exception as e:
            entry["tune_stage_error"] = f"调优模型保存失败: {e}"
            return {"models": models}

        return {"models": models}

    return retrain_with_best


def make_save_model_summary(session_store):
    """节点：循环 1 第 4 步——写当前模型的完整训练摘要入缓存，并统一输出循环 1 收尾汇报

    汇总当前模型 entry 的全部训练信息（调优后 CV + 调优后三段指标 + 基线测试集 +
    特征重要性 Top10 + 最优参数 + 搜索过程（逐行）+ 调优后模型混淆矩阵）为文本，
    写入 SessionStore 缓存 tag `{prepared_tag}:model_summary:{模型名}`，
    并把该 tag 追加进 state["model_summary_tags"]（供 assemble_report 逐模型取材）。
    同时在终端输出**一行收尾块**（循环 1 的中间过程已静默，每模型仅此处输出一次）。

    摘要构建失败仅告警（不降级训练成果，报告侧兜底标注）。

    依赖：session_store
    """
    def save_model_summary(state: MLState) -> dict:
        if state.get("error"):
            return {}

        name = (state.get("current_model") or "").strip()
        if not name:
            return {}
        models = list(state.get("models") or [])
        entry = next((m for m in models if m.get("model_name") == name), None)
        if entry is None:
            return {}

        prepared_tag = state.get("prepared_tag", "")
        feature_names = state.get("feature_names", [])
        selection_metric = (state.get("selection_metric") or "accuracy").strip().lower() or "accuracy"
        X_train = state.get("X_train")
        data_shape = (
            (len(X_train), len(feature_names)) if X_train is not None else (0, len(feature_names))
        )

        tags = list(state.get("model_summary_tags") or [])
        tag = f"{prepared_tag}:model_summary:{name}"
        try:
            summary = extract_model_summary(entry, data_shape, selection_metric)
            session_store.put(tag, pd.DataFrame([{"summary": summary}]),
                              source="ml_model_summary", model_name=name)
            if tag not in tags:
                tags.append(tag)
            # 循环 1 收尾统一输出（2026-10-09 用户定标：训练过程静默，每模型只汇报一次）
            print(_loop1_cli_summary(entry, tag, len(summary)))
        except Exception as e:
            print(f"[StateGraph WARN] 模型 {name} 训练摘要写入缓存失败（报告侧将兜底标注）: {e}")

        return {"model_summary_tags": tags}

    return save_model_summary


def make_assemble_report(session_store):
    """节点：循环 2 收尾——逐模型汇总报告组装 + ML 数据包构建

    职责一（逐模型汇总报告）：
    - 模板：model_group_report.md（一份报告，四章：数据概览 / 模型组总览 / 逐模型明细 / 数据包清单）
    - 数据概览：extract_data_overview（划分比例/隔离带/各段类别比例/三集 tag/特征来源）
    - 模型组总览：组名 + 成员清单
    - 逐模型明细：读 state["model_summary_tags"] 逐个取缓存摘要（save_model_summary 写入）
    - 组装进 state["tuning_report"]，由外层 LLM 一次生成最终报告

    职责二（ML 数据包）：顶层 data.csv（清洗后原始数据）+ **每个模型一个子目录**
      （子目录名 = 模型名，内放 predictions.csv + confusion_matrix.csv）→ 以 CSV 文本
      暂存 SessionStore tag `{prepared_tag}:export_bundle`（export_tag），
      **落盘需用户确认**——报告输出后询问，经 model_store 工具
      （action='save_export_bundle'）写入 `Database/models/ml_exports/{时间戳}_{组名}/`。
      构建失败仅告警不降级报告（数据包缺省标注）。

    依赖：session_store（读逐模型摘要缓存 + 数据包暂存）
    """
    def assemble_report(state: MLState) -> dict:
        if state.get("error"):
            return {}

        prepared_tag = state.get("prepared_tag", "")
        models = list(state.get("models") or [])
        feature_names = state.get("feature_names", [])
        split_info = state.get("split_info") or {}
        group_id = state.get("model_group_id", "")
        group_name = state.get("group_name", "")
        X_train = state.get("X_train")
        data_shape = (
            (len(X_train), len(feature_names)) if X_train is not None else (0, len(feature_names))
        )

        # ── 职责一：逐模型汇总报告 ──
        try:
            template = load_report_template("model_group_report")
        except Exception as e:
            print(f"[StateGraph WARN] 加载模型组报告模板失败: {e}")
            template = ""

        # 特征来源描述（combo=因子组合 / manual=用户指定缓存特征列；报告第一章「特征来源」行取材）
        feature_mode = state.get("feature_mode") or ""
        combo_id = state.get("combo_id", "")
        if feature_mode == "manual":
            cols_preview = "、".join(feature_names[:10]) + ("……" if len(feature_names) > 10 else "")
            feature_source = f"用户指定缓存特征列（{len(feature_names)} 个）：{cols_preview}"
        elif combo_id:
            feature_source = f"因子组合 {combo_id}（实际产出特征 {len(feature_names)} 个）"
        else:
            feature_source = ""
        overview = extract_data_overview(feature_names, data_shape, split_info or None,
                                         feature_source=feature_source)

        roster = [m.get("model_name") for m in models if m.get("model_name")]
        group_overview = "\n".join([
            f"模型组：{group_name or '（未命名）'}（{group_id}）",
            f"成员模型（{len(roster)}）：{', '.join(roster) or '（无）'}",
            f"评分口径：{state.get('selection_metric', 'accuracy')}",
        ])

        model_sections: List[str] = []
        for tag in (state.get("model_summary_tags") or []):
            if tag and session_store.exists(tag):
                df = session_store.get(tag)
                model_sections.append(str(df.iloc[0]["summary"]))
            else:
                model_sections.append(f"（模型摘要缓存缺失：tag='{tag or '未设置'}'）")
        if not model_sections:
            model_sections.append("（无模型摘要缓存：全部模型训练可能均失败）")
        detail = "\n\n".join(model_sections)

        report_input = (
            f"## 报告模板（逐模型汇总报告）\n{template}\n\n"
            f"## 数据概览\n{overview}\n\n"
            f"## 模型组总览\n{group_overview}\n\n"
            f"## 逐模型明细（{len(models)} 个模型）\n{detail}\n"
        )

        # ── 职责二：ML 数据包构建（顶层 data.csv + 每模型子目录，暂存缓存，保存需用户确认）──
        export_tag = ""
        try:
            export_items: List[Dict[str, Any]] = []

            # ① 清洗后原始数据（顶层）
            src_tag = state.get("data_tag") or ""
            if src_tag and session_store.exists(src_tag):
                export_items.append({
                    "filename": "data.csv",
                    "description": "清洗后原始数据",
                    "df": session_store.get(src_tag).copy(),
                })

            # 评估基准集（预测/混淆矩阵统一基准）：test → val → train 回退
            X_eval, y_eval, eval_basis = (
                (state.get("X_test"), state.get("y_test"), "test")
                if state.get("X_test") is not None
                else ((state.get("X_val"), state.get("y_val"), "val")
                      if state.get("X_val") is not None
                      else (state.get("X_train"), state.get("y_train"), "train"))
            )

            # ② 每个模型一个子目录：predictions.csv + confusion_matrix.csv
            for m in models:
                name = m.get("model_name", "")
                if not name:
                    continue
                model_obj = m.get("model_obj")
                if m.get("error") or model_obj is None or X_eval is None:
                    continue
                try:
                    pred_df = pd.DataFrame({
                        "y_true": list(y_eval),
                        "y_pred": list(model_obj.predict(X_eval)),
                    })
                    export_items.append({
                        "filename": f"{name}/predictions.csv",
                        "description": f"{name} 预测结果（{eval_basis} 集）",
                        "df": pred_df,
                    })
                except Exception as e:
                    print(f"[StateGraph WARN] 模型 {name} 预测导出失败: {e}")

                cls = m.get("classification") or {}
                cm = cls.get("confusion_matrix") or []
                if cm:
                    size = len(cm)
                    cm_df = pd.DataFrame(
                        cm,
                        index=[f"actual_{i}" for i in range(size)],
                        columns=[f"pred_{i}" for i in range(size)],
                    ).reset_index(names="actual\\pred")
                    export_items.append({
                        "filename": f"{name}/confusion_matrix.csv",
                        "description": (
                            f"{name} 混淆矩阵（{cls.get('basis', eval_basis)} 集，行=实际 列=预测）"
                        ),
                        "df": cm_df,
                    })

            if export_items:
                bundle_df = pd.DataFrame([{
                    "filename": item["filename"],
                    "description": item["description"],
                    "csv_content": item["df"].to_csv(index=False),
                } for item in export_items])
                export_tag = f"{prepared_tag}:export_bundle"
                session_store.put(export_tag, bundle_df, source="ml_export_bundle",
                                  group_id=group_id, files=len(export_items))
                names = ", ".join(item["filename"] for item in export_items)
                print(
                    f"[OK] ML 数据包已暂存缓存 tag='{export_tag}'"
                    f"（{len(export_items)} 个文件: {names}；保存需用户确认）"
                )
            else:
                print("[StateGraph WARN] ML 数据包构建为空（缺数据/模型对象），跳过暂存")
        except Exception as e:
            print(f"[StateGraph WARN] ML 数据包构建失败（报告不受影响，保存将不可用）: {e}")

        return {
            "tuning_report": report_input,
            "export_tag": export_tag,
        }

    return assemble_report