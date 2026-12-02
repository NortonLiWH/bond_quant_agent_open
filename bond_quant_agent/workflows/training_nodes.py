# -*- coding: utf-8 -*-
"""
ML_SG 训练段节点函数

遵循 make_xxx() 工厂函数模式注入依赖。
每个节点函数签名 (state: MLState) -> dict。

节点列表（ML_SG 模型组双层循环，2026-10-08 重构；2026-10-09 新增数据核验节点）：
  load_source_data → check_data_quality（数据质量核验 + 因子组合状态检测）
  → clean_training_data → compute_training_factors（仅 combo 模式）
  → prepare_training_material（组装XY → 时序三集划分 → 仅训练集拟合缩放 → 入库）
  → select_next_model（循环 2：遍历模型组成员，选中 current_model）
  → train_baseline_model（循环 1 第 1 步：基线训练）
  → search_hyperparams（循环 1 第 2 步：超参搜索）
  → retrain_with_best（循环 1 第 3 步：最优超参重训）
  → save_model_summary（循环 1 第 4 步：保存 PKL + 该模型数据摘要入缓存）
  → 回 select_next_model 或 → assemble_report（逐模型汇总报告）

数据获取与核验（2026-10-09 起，特征来源统一，取消 data_file 特判）：
  ① load_source_data          从 DM API / 本地文件 / 已有 data_tag 加载原始数据进 SessionStore
  ② check_data_quality        数据质量核验（时序样本 + 原始数据能否支撑因子计算）
                              + 因子组合状态检测（slot 有组合 → combo 模式全来源统一算因子；
                              槽为空 → 用户指定缓存特征列 manual 模式；两者皆无 → 终止引导交互）
                              不符合一律终止并向用户说明原因
  ③ clean_training_data       仅空白行剔除（IQR 剪裁已关闭）+ ML 格式检查，明细记录进 cleaning_stats
  ④ compute_training_factors  按 slot.model_training 绑定的因子组合计算因子值宽表（combo 模式）
训练原材料准备（⑤ 三工序合一，2026-09-18）：
  ⑤ prepare_training_material 组装 X/Y（combo=组合 roster∩因子列 / manual=用户指定缓存列）
                             → 时序三集划分 → StandardScaler 缩放（scaler 仅用训练集拟合）
                             → 入库 ml_ready → :train/:val/:test 切片落 SS（与三集矩阵逐行对齐）
模型组循环（2026-10-08）：
  ⑥ select_next_model         遍历模型组成员，选出下一个未处理模型 → current_model
  ⑦ train_baseline_model      对 current_model 训练基线（fit + 落盘 {模型名}_baseline.pkl + prep_scaler）
  （⑧-⑩ search_hyperparams / retrain_with_best / save_model_summary / assemble_report 见 tuning_nodes.py）

evaluate_baseline()（本模块辅助函数，非图节点，由 tuning_nodes.search_hyperparams 节点
在超参搜索前调用）评估 current_model：三段指标 + 分类详情 + walk-forward CV 记入该模型条目，
不选冠军、不写 eval_summary_tag；逐模型摘要由 save_model_summary 节点写入缓存，
外层 Agent LLM 生成最终报告。

2026-09-21 时序口径修订（用户定标三项全做）：
  ① 行序规范化：load_source_data 统一按时间升序稳定重排（time_order_info 留痕），
     factor_pool 同步「先排序后前向填充」；
  ② 段间隔离带：三集切点前各削尾 embargo_bars 根（默认 21），剔除行落 SS 留痕，
     并断言各段首尾时间递增；
  ③ 选优口径：冠军改为按训练段 walk-forward 5 折 CV 均值选出，验证段为独立确认集。
"""

import copy
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from bond_quant_agent.tools.data.data_loader import normalize_time_order, resolve_time_series
from bond_quant_agent.tools.factor import factor_combo_store
from bond_quant_agent.tools.model.model_registry import get_model_class
from bond_quant_agent.workflows.constants import (
    FREQ_DISPLAY_MAP,
    FREQ_TO_KLINE_TYPE,
    build_tag,
)
from bond_quant_agent.workflows.ml_state import MLState
from bond_quant_agent.workflows.training_utils import (
    evaluate_baseline_classifier,
    prepare_xy,
    quiet_stdout,
)


# 模型输出目录
_MODELS_TRAINED_DIR = Path(__file__).parent.parent.parent / "Database" / "models" / "trained"


# ---------------------------------------------------------------------------
# 错误检查路由（与 nodes.py 中 NodeFactory.check_error 保持一致）
# ---------------------------------------------------------------------------

def check_error(state: MLState) -> str:
    """条件路由：检查是否有错误"""
    if state.get("error"):
        return "error"
    return "continue"


def _group_roster(state: MLState) -> List[str]:
    """读取当前模型组的成员名单（组不存在返回空）"""
    from bond_quant_agent.tools.model import model_group_store

    gid = (state.get("model_group_id") or "").strip()
    if not gid:
        return []
    group = model_group_store.get_group(gid)
    if not group:
        return []
    return [r.get("name", "") for r in group.get("roster", []) if r.get("name")]


def _remaining_models(state: MLState) -> List[str]:
    """模型组内尚未处理的模型（按组内顺序，保留未进入 models 条目的成员）"""
    roster = _group_roster(state)
    done = {m.get("model_name") for m in (state.get("models") or [])}
    return [n for n in roster if n not in done]


def route_training(state: MLState) -> str:
    """（已废弃）旧训练自环路由，保留仅为兼容引用方"""
    if state.get("error"):
        return "error"
    return "continue"


def route_after_select(state: MLState) -> str:
    """循环 2 选择路由（select_next_model 后）：
    train → 进超参循环（循环 1）；done → 全部模型已处理完，进汇总报告；错误 → error
    """
    if state.get("error"):
        return "error"
    if state.get("current_model"):
        return "train"
    return "done"


def route_after_model(state: MLState) -> str:
    """循环 2 回边路由（save_model_summary 后）：
    模型组内还有未处理模型 → loop（回 select_next_model 选下一个）；全处理完 → continue（汇总报告）
    """
    if state.get("error"):
        return "error"
    return "loop" if _remaining_models(state) else "continue"


# ---------------------------------------------------------------------------
# 节点函数
# ---------------------------------------------------------------------------

def make_load_source_data(registry, session_store):
    """节点①：从三种来源加载原始数据进 SessionStore

    数据来源（state["data_source"]）：真实数据源只有两条 —— data_file（本地文件）/
    bond_code（DM API），取到的数据一律先落缓存；data_tag 是「复用会话缓存」入口（非数据源）：
    - data_tag（默认）：数据已在会话缓存，直通校验
    - data_file：本地文件（CSV/Excel），经 data_loader 工具加载，tag 规则 user:{文件名}
    - bond_code：DM API 拉取K线（bond_code + frequency + start_date/end_date），
      tag 规则与 fetch_kline 一致（{代码}:{频率}:bond_kline:{起}_{止}）

    **时序行序规范化**（2026-09-21 新增）：三路数据取得后统一按时间升序稳定重排
    （完整时间戳优先 → 日期+时间两列合成 → 纯日期列），结果原地覆盖同一 tag，
    并按 {status, time_source, note} 记入 state["time_order_info"]——
    滚动/EMA 类因子与「下一根」标签都依赖行序，行序错乱会让因子与标签整体错位。

    依赖：registry（data_loader / dm_api 工具）、session_store
    """
    def load_source_data(state: MLState) -> dict:
        if state.get("error"):
            return {}

        data_source = (state.get("data_source") or "data_tag").strip()
        use_cache = bool(state.get("use_cache", False))
        store = session_store

        def _normalize_order(tag: str) -> dict:
            """把 SS 中该 tag 的数据规范化为时间升序（原地覆盖），返回 info"""
            try:
                _df = store.get(tag)
            except Exception as e:
                return {"status": "no_data", "time_source": "", "note": f"读取失败: {e}"}
            _ordered, _info = normalize_time_order(_df)
            if _info["status"] == "unsorted_fixed":
                store.put(tag, _ordered, source="time_order_normalize",
                          rows=len(_ordered), time_source=_info["time_source"])
                print(f"[OK] 时序规范化：tag='{tag}' 按 {_info['time_source']} 重排为时间升序（原行序乱序）")
            elif _info["status"] == "no_time_col":
                print(f"[WARN] tag='{tag}' 未找到时间列，行序未规范化（时序划分/滚动因子需谨慎）")
            else:
                print(f"[OK] 时序行序检查：tag='{tag}' 已是时间升序（依据 {_info['time_source']}）")
            return _info

        # ── 分支一：data_tag 直通（数据已在缓存） ─────────────────────────
        if data_source == "data_tag":
            data_tag = (state.get("data_tag") or "").strip()
            if not data_tag:
                return {
                    "error": "data_source='data_tag' 但未提供 data_tag，"
                             f"可用数据: {store.list()}"
                }
            if not store.exists(data_tag):
                return {
                    "error": f"SessionStore 中不存在 tag='{data_tag}'，"
                             f"可用数据: {store.list()}"
                }
            print(f"[StateGraph] 数据来源=已有缓存，tag='{data_tag}'")
            return {
                "data_tag": data_tag,
                "source_desc": f"已有会话数据（tag={data_tag}）",
                "time_order_info": _normalize_order(data_tag),
            }

        # ── 分支二：本地文件（CSV/Excel） ────────────────────────────────
        if data_source == "data_file":
            data_file = (state.get("data_file") or "").strip()
            if not data_file:
                return {"error": "data_source='data_file' 但未提供 data_file 路径"}
            suffix = Path(data_file).suffix.lower()
            file_type = "excel" if suffix in (".xlsx", ".xls") else "csv"
            loader = registry.get("data_loader")
            if loader is None:
                return {"error": "Registry 中不存在 data_loader 工具"}
            try:
                result = loader.invoke(file_path=data_file, file_type=file_type)
                if not result.success:
                    return {"error": f"加载本地文件失败: {result.error or result.message}"}
                loaded_tag = (result.data or {}).get("data_tag", "")
                if not loaded_tag or not store.exists(loaded_tag):
                    return {"error": "数据加载后未写入 SessionStore（缺少 data_tag）"}
                shape = (result.data or {}).get("shape", "")
                print(f"[OK] 本地文件已加载: tag='{loaded_tag}'")
                return {
                    "data_tag": loaded_tag,
                    "source_desc": f"本地文件 {data_file}（{shape}）",
                    "time_order_info": _normalize_order(loaded_tag),
                }
            except Exception as e:
                return {"error": f"加载本地文件异常: {e}"}

        # ── 分支三：DM API 拉取K线 ──────────────────────────────────────
        if data_source == "bond_code":
            bond_code = (state.get("bond_code") or "").strip()
            frequency = (state.get("frequency") or "daily").strip()
            start_date = (state.get("start_date") or "").strip()
            end_date = (state.get("end_date") or "").strip()
            if not bond_code:
                return {"error": "data_source='bond_code' 但未提供 bond_code"}
            if frequency not in FREQ_TO_KLINE_TYPE:
                return {
                    "error": f"不支持的频率 '{frequency}'，"
                             f"可用: {list(FREQ_TO_KLINE_TYPE.keys())}"
                }
            if not start_date or not end_date:
                return {"error": "data_source='bond_code' 需要提供 start_date 与 end_date（如 2026-01-01）"}

            # tag 含日期范围后缀，不同范围不命中同一缓存（与 fetch_kline 一致）
            kline_tag = build_tag(bond_code, frequency, "bond_kline", date_range=(start_date, end_date))

            # 缓存判定：use_cache=True 且 SS 命中才复用
            if use_cache and store.exists(kline_tag):
                print(f"[StateGraph CACHE] LLM 声明复用缓存，K线 tag='{kline_tag}'")
            else:
                dm_api = registry.get("dm_api")
                if dm_api is None:
                    return {"error": "Registry 中不存在 dm_api 工具"}
                kt_code = FREQ_TO_KLINE_TYPE[frequency]
                label = FREQ_DISPLAY_MAP.get(frequency, frequency)
                print(f"[StateGraph] {label}K线 拉取: {bond_code} {start_date} ~ {end_date}")
                try:
                    result = dm_api.invoke(
                        data_type="bond_kline",
                        security_id_list=[bond_code],
                        kline_type=kt_code,
                        start_datetime=start_date,
                        end_datetime=end_date,
                    )
                    if not result.success:
                        return {"error": f"获取{label}K线失败: {result.error or result.message}"}
                    # dm_api 内部用旧格式 tag put 了数据，取出后用带日期范围的新 tag 重新 put
                    actual_tag = (result.data or {}).get("data_tag", "")
                    if actual_tag and actual_tag != kline_tag and store.exists(actual_tag):
                        df = store.get(actual_tag)
                        store.put(kline_tag, df, source="dm_api", data_type="bond_kline", rows=len(df))
                except Exception as e:
                    return {"error": f"DM API 拉取异常: {e}"}

            rows = store.get(kline_tag).shape[0] if store.exists(kline_tag) else 0
            print(f"[OK] K线数据就绪: tag='{kline_tag}'，{rows} 行")
            return {
                "data_tag": kline_tag,
                "source_desc": f"DM API K线 {bond_code} {frequency}（{start_date} ~ {end_date}，{rows} 行）",
                "time_order_info": _normalize_order(kline_tag),
            }

        return {
            "error": f"未知 data_source='{data_source}'，可选: data_tag / data_file / bond_code"
        }

    return load_source_data


# ---------------------------------------------------------------------------
# 数据核验辅助（check_data_quality 节点消费；列名映射口径与 factor_pool 对齐）
# ---------------------------------------------------------------------------

# 因子所需的基础价格类列（映射后的标准列名；required_columns 中的其余名字可能是依赖因子名）
_BASE_PRICE_COLS = ("close", "open", "high", "low", "volume")

# 基础列 → 原始列名来源（按价格族判定；volume 可用 trade_num 成交笔数代理）
_PRICE_FAMILY_SOURCES = {
    "yield": {"close": "close_yield", "open": "open_yield",
              "high": "high_yield", "low": "low_yield"},
    "net_price": {"close": "close_net_price", "open": "open_net_price",
                  "high": "high_net_price", "low": "low_net_price"},
    "price": {"close": "close_price", "open": "open_price",
              "high": "high_price", "low": "low_price"},
}


def _resolve_price_family(df: pd.DataFrame) -> str:
    """判定数据所属价格族（与 factor_pool / compute_training_factors 的映射规则一致）"""
    if "close_yield" in df.columns:
        return "yield"
    if "close_net_price" in df.columns:
        return "net_price"
    if "close_price" in df.columns:
        return "price"
    return "net_price"


def _factor_closure(roster: List[str]):
    """取因子组合 roster 的依赖闭包

    Returns:
        (registry, closure{因子名: 因子对象}, unregistered)：unregistered 为未注册的名单因子
    """
    from Factorsbase.factors import FactorRegistry, discover_factors

    reg = FactorRegistry()
    if not reg.list_factor_names():
        discover_factors()
    unregistered = [n for n in roster if reg.get_factor(n) is None]
    closure: Dict[str, Any] = {}
    stack = list(roster)
    while stack:
        name = stack.pop()
        if name in closure:
            continue
        factor = reg.get_factor(name)
        if factor is None:
            continue
        closure[name] = factor
        for dep in factor.get_meta().dependencies:
            if dep not in closure:
                stack.append(dep)
    return reg, closure, unregistered


def make_check_data_quality(session_store):
    """节点②：数据质量核验 + 因子组合状态检测（加载后、清洗前，三路数据统一执行）

    2026-10-09 用户定标（三项调整）：
    1. **数据质量核验**——加载后先做一轮检测：样本是否满足时间序列（时间列可解析、
       行数 ≥ 10）、原始数据是否满足后续特征指标计算条件（组合依赖的基础价格类列齐备且
       非全 NaN），不符合 → 终止工作流并向用户说明原因（错误信息带原因与补救建议）；
    2. **因子组合状态检测**——slot.model_training 有绑定（且组合存在、名单非空）→
       feature_mode="combo"（无论数据来源为本地文件还是 API，一律由因子组合计算特征矩阵）；
       槽为空且用户已指定 feature_columns → feature_mode="manual"（直接取缓存数据列作特征）；
       槽为空且未指定 → 终止，返回可用数值列清单，引导 Agent 与用户交互后带参重跑；
    3. **不再区分本地文件 / API 数据的因子计算差异**——route_after_clean 按本节点写入的
       feature_mode 分流，data_file 不再跳过因子计算。

    **严格拦截（用户拍板）**：组合闭包内任一因子依赖的基础列（close/open/high/low/volume）
    缺失（无来源列或全列 NaN）→ 终止，列出缺失列、受影响因子与补救建议；
    组合名单含未注册因子 → 同样终止。

    核验结果写入 state["data_quality"]（passed/feature_mode/combo_id/checks/notes 等），
    供 run_ml 返回块与报告留痕。

    依赖：session_store（读加载后数据；时间列/行序依据复用 load 阶段 time_order_info）
    """
    def check_data_quality(state: MLState) -> dict:
        if state.get("error"):
            return {}

        data_tag = (state.get("data_tag") or "").strip()
        target_column = (state.get("target_column") or "").strip()
        user_features = [c for c in (state.get("feature_columns") or []) if c]
        store = session_store

        if not data_tag or not store.exists(data_tag):
            return {"error": f"待核验数据不存在: tag='{data_tag}'，请先执行 load_source_data"}

        df = store.get(data_tag)
        columns = list(df.columns)
        n_rows = len(df)
        time_order_info = state.get("time_order_info") or {}
        time_source = str(time_order_info.get("time_source") or "")

        checks: List[Dict[str, Any]] = []
        notes: List[str] = []
        feature_mode = ""
        combo_id = ""
        manual_columns: List[str] = []
        price_family = ""
        roster: List[str] = []

        # ── 第一段：因子组合状态检测（实时读槽，不依赖 state 残留）──
        try:
            combo_id = factor_combo_store.get_slot_binding("model_training") or ""
        except ValueError as e:
            return {"error": f"因子组合槽检测失败：{e}"}

        if combo_id:
            combo = factor_combo_store.get_combo(combo_id)
            if not combo:
                return {"error": f"因子槽 model_training 绑定的组合不存在: {combo_id}，"
                                 f"请用 factor_lifecycle 修复绑定或解绑后重试"}
            roster = [f.get("name", "") for f in combo.get("roster", []) if f.get("name")]
            if not roster:
                return {"error": f"因子槽绑定的组合 {combo_id} 因子名单为空，"
                                 f"请先补齐组合名单，或解绑后在 feature_columns 中指定缓存特征列"}
            feature_mode = "combo"
            checks.append({
                "check": "因子组合状态",
                "actual": f"已绑定 {combo_id}（{len(roster)} 因子）→ 全来源统一由因子组合计算特征",
                "passed": True,
            })
            if user_features:
                notes.append("因子槽已绑定组合（组合优先），你指定的 feature_columns 未生效")
        else:
            manual_columns = list(user_features)
            if target_column and target_column in manual_columns:
                manual_columns = [c for c in manual_columns if c != target_column]
                notes.append(f"你指定的特征列含目标列 '{target_column}'，已剔除（标签列不能作特征）")
            if manual_columns:
                invalid = [c for c in manual_columns if c not in columns]
                if invalid:
                    avail = [c for c in columns if c != target_column]
                    return {"error": (
                        f"你指定的特征列在数据中不存在: {invalid}\n"
                        f"请与用户确认缓存数据（tag='{data_tag}'）中的特征指标列后重试；可用列: {avail}"
                    )}
                non_numeric = [c for c in manual_columns if not pd.api.types.is_numeric_dtype(df[c])]
                if non_numeric:
                    avail_num = [c for c in columns
                                 if c != target_column and pd.api.types.is_numeric_dtype(df[c])]
                    return {"error": (
                        f"你指定的特征列非数值列，无法作为特征: {non_numeric}\n可用数值列: {avail_num}"
                    )}
                feature_mode = "manual"
                checks.append({
                    "check": "因子组合状态",
                    "actual": f"槽未绑定组合 → 使用你指定的缓存特征列（{len(manual_columns)} 个）",
                    "passed": True,
                })
            else:
                avail_num = [c for c in columns
                             if c != target_column and pd.api.types.is_numeric_dtype(df[c])]
                return {"error": (
                    "因子槽 model_training 未绑定组合，也未提供特征列（feature_columns）。\n"
                    "请先与用户交互，确认使用缓存数据中的哪些列作为特征指标，"
                    "然后带 feature_columns 参数重新调用 run_ml；"
                    "或先用 factor_lifecycle 工具 bind_combo(slot='model_training', combo_id=...) 绑定因子组合。\n"
                    f"缓存数据可用数值列（tag='{data_tag}'）: {avail_num}"
                )}

        # ── 第二段：时序样本核验（所有模式）──
        dq_status = str(time_order_info.get("status") or "")
        if dq_status == "no_data":
            return {"error": f"数据质量核验未通过：读取缓存 tag='{data_tag}' 失败"
                             f"（{time_order_info.get('note', '')}），请重新加载数据"}
        if dq_status == "no_time_col" or not time_source:
            return {"error": (
                f"数据质量核验未通过：tag='{data_tag}' 未找到可用时间列，不满足时序样本条件。\n"
                "滚动/EMA 类因子与「下一根」标签、时序三集划分都依赖时间升序，"
                "请为数据补充时间列（transact_time / datetime，或 issue_date + issue_time）后重试"
            )}
        checks.append({"check": "时间列可解析", "actual": f"{time_source}（行序已规范化升序）",
                       "passed": True})

        if n_rows < 10:
            return {"error": f"数据质量核验未通过：样本量不足（{n_rows} 行 < 10 行），"
                             f"无法支撑时序划分与训练，请补充数据后重试"}
        checks.append({"check": "样本量 ≥ 10", "actual": f"{n_rows} 行", "passed": True})

        # ── 第三段：原始数据特征核验（仅 combo 模式：是否满足因子计算条件）──
        if feature_mode == "combo":
            _, closure, unregistered = _factor_closure(roster)
            if unregistered:
                return {"error": (
                    f"数据质量核验未通过：因子组合 {combo_id} 含未注册因子: {unregistered}，无法计算。\n"
                    "请用 factor_lifecycle 检查组合名单（移除或替换未注册因子）后重试"
                )}
            price_family = _resolve_price_family(df)
            family_src = _PRICE_FAMILY_SOURCES[price_family]

            # 闭包内各基础列的直接需求方（因子名）；close 为因子计算入口，恒定检查
            base_required: Dict[str, List[str]] = {}
            for fname, factor in closure.items():
                for col in factor.get_meta().required_columns:
                    if col in _BASE_PRICE_COLS:
                        base_required.setdefault(col, []).append(fname)
            base_required.setdefault("close", ["（因子计算入口需 close 映射列）"])

            missing_lines: List[str] = []
            for base in sorted(base_required):
                src_candidates = ([family_src[base]] if base != "volume"
                                  else ["volume", "trade_num"])
                ok = any((c in df.columns) and bool(df[c].notna().any()) for c in src_candidates)
                if not ok:
                    missing_lines.append(
                        f"  ✗ {base}：无可用来源列（{' / '.join(src_candidates)}），"
                        f"受影响因子: {base_required[base]}"
                    )
            if missing_lines:
                return {"error": (
                    "数据质量核验未通过：因子组合依赖的原始数据列缺失，流程拦截：\n"
                    + "\n".join(missing_lines)
                    + "\n建议：为该数据补充对应价格列（或统一价格族命名），或调整因子组合"
                      "（移除受影响因子）后重试；\n若希望不经因子计算、直接用缓存数据列作特征，"
                      "可先解绑 slot.model_training 并指定 feature_columns"
                )}
            checks.append({
                "check": "原始数据支撑因子计算",
                "actual": f"价格族 {price_family}；闭包所需基础列 {sorted(base_required)} 齐备（含有效性检查）",
                "passed": True,
            })

        data_quality = {
            "passed": True,
            "feature_mode": feature_mode,
            "combo_id": combo_id,
            "manual_feature_columns": manual_columns,
            "price_family": price_family if feature_mode == "combo" else "",
            "checks": checks,
            "notes": notes,
            "n_rows": n_rows,
            "time_source": time_source,
        }
        mode_label = "因子组合计算（combo）" if feature_mode == "combo" else "用户指定缓存特征列（manual）"
        print(f"[OK] 数据质量核验通过（{len(checks)} 项）：特征来源={mode_label}"
              + (f"；备注：{'；'.join(notes)}" if notes else ""))
        return {"feature_mode": feature_mode, "combo_id": combo_id, "data_quality": data_quality}

    return check_data_quality


def make_clean_training_data(registry, session_store):
    """节点③：清洗数据（仅空白行剔除，IQR 剪裁关闭）+ 剔除行入缓存 + ML 格式检查

    2026-09-18 按用户定标：
    - 不做 IQR 异常值剪裁（clip_outliers=False，仅影响本工作流，共享工具默认不变）
    - 只剔除空白行；**剔除行写入缓存 tag `{原tag}:removed_rows`**，供报告留痕
    - 清洗后执行 **ML 数据格式检查**，不满足条件 → 报错拦截流程（硬失败）：
      ① 总行数 ≥ 10（可训练性下限；check_data_quality 已在原始数据层做同类粗检，
         此处针对清洗结果复检）
      ② 数值特征候选列 ≥ 1
      ③ 数值列无全 NaN 列（全 NaN 列无法参与训练）
    - **目标列相关检查延后**（2026-09-21 修）：target_column 已指定 / 存在于数据中 /
      非全空 / 唯一值 ≥ 2。目标列不存在于清洗结果时记为「延后至准备层校验」（passed=True，
      不拦截）——内置标签 target_binary/target_return 由后续因子计算才生成；目标列已存在时
      仍照常做非全空/唯一值≥2 的真实校验。真实性最终由 prepare_training_material 把关。
    - 检查结果记入 cleaning_stats["format_check"]（含 deferred 标记），随报告留痕

    清洗结果写入新 tag '{原tag}:cleaned'，不污染原始数据。清洗失败降级用原始 tag，
    但 cleaning_stats 如实记录 cleaning_skipped 原因（不静默）。

    依赖：registry（data_cleaner 工具）、session_store
    """
    def clean_training_data(state: MLState) -> dict:
        if state.get("error"):
            return {}

        data_tag = (state.get("data_tag") or "").strip()
        target_column = (state.get("target_column") or "").strip()
        use_cache = bool(state.get("use_cache", False))
        store = session_store

        if not data_tag or not store.exists(data_tag):
            return {"error": f"待清洗数据不存在: tag='{data_tag}'，请先执行 load_source_data"}

        # 输入已是清洗数据时跳过（避免 :cleaned:cleaned 叠加）
        if data_tag.endswith(":cleaned"):
            print(f"[StateGraph] 输入已是清洗数据 tag='{data_tag}'，跳过清洗")
            return {"data_tag": data_tag}

        cleaned_tag = f"{data_tag}:cleaned"

        # 缓存判定：use_cache=True 且 SS 命中才复用
        if use_cache and store.exists(cleaned_tag):
            print(f"[StateGraph CACHE] LLM 声明复用缓存，清洗数据 tag='{cleaned_tag}'")
            return {
                "data_tag": cleaned_tag,
                "cleaning_stats": {"cache_reused": True, "cleaned_tag": cleaned_tag},
            }

        cleaner = registry.get("data_cleaner")
        if cleaner is None:
            return {"error": "Registry 中不存在 data_cleaner 工具"}

        # 剔除行提取：空白行判定（整行全 NaN 或全空白字符串，与 data_cleaner 口径一致）
        raw_df = store.get(data_tag)
        blank_mask = raw_df.isna()
        for col in raw_df.columns:
            if raw_df[col].dtype == object:
                blank_mask[col] = blank_mask[col] | raw_df[col].astype(str).str.strip().eq("")
        removed_df = raw_df[blank_mask.all(axis=1)].copy()

        try:
            result = cleaner.invoke(data_tag=data_tag, clip_outliers=False)
            if not (result.success and (result.data or {}).get("data_tag")):
                # 清洗失败 → 降级用原始 tag，但如实记录（不静默）
                reason = result.error or result.message or "未知原因"
                print(f"[WARN] 清洗失败，降级使用原始数据: {reason}")
                return {
                    "data_tag": data_tag,
                    "cleaning_stats": {"cleaning_skipped": reason},
                }

            stats = dict(result.data or {})
            cleaned_df = store.get(cleaned_tag)

            # 剔除行入缓存（报告留痕）
            if len(removed_df) > 0:
                removed_tag = f"{data_tag}:removed_rows"
                store.put(removed_tag, removed_df, source="ml_removed_rows",
                          rows=len(removed_df))
                stats["removed_rows_count"] = len(removed_df)
                stats["removed_rows_tag"] = removed_tag
                print(f"[OK] 剔除行已写入缓存 tag='{removed_tag}'（{len(removed_df)} 行，报告留痕）")
            stats["clip_applied"] = False
            stats["clip_note"] = "IQR 剪裁已关闭（2026-09-18 用户定标：仅剔除空白行）"

            # ── ML 数据格式检查（不满足 → 报错拦截流程）──
            checks: List[Dict[str, Any]] = []
            n_rows = len(cleaned_df)
            checks.append({"check": "总行数 ≥ 10", "actual": n_rows,
                           "passed": n_rows >= 10})

            # 目标列相关检查：目标列此刻可能尚不存在——内置标签 target_binary（未来收益率>0）
            # / target_return 由后续 compute_training_factors（因子计算）才生成，manual 模式
            # （用户指定缓存列）则自带标签。因此目标列不在清洗结果中时「延后至准备层校验」（不拦截流程）；
            # 已存在时仍照常做真实性校验（非全空 / 唯一值 ≥ 2）。
            target_deferred = (not target_column) or (target_column not in cleaned_df.columns)
            if target_deferred:
                if not target_column:
                    reason = "未指定"
                else:
                    reason = f"不存在（可用列: {list(cleaned_df.columns)}）"
                defer_note = f"{reason} → 延后至准备层校验（可能由因子计算生成）"
                checks.append({"check": "target_column 已指定", "actual": defer_note,
                               "passed": True, "deferred": True})
                checks.append({"check": f"目标列 '{target_column}' 存在于数据中", "actual": defer_note,
                               "passed": True, "deferred": True})
                checks.append({"check": "目标列非全空", "actual": defer_note,
                               "passed": True, "deferred": True})
                checks.append({"check": "目标列唯一值 ≥ 2（分类标签最少两类）", "actual": defer_note,
                               "passed": True, "deferred": True})
            else:
                t_series = cleaned_df[target_column]
                t_valid = int(t_series.notna().sum())
                n_unique = int(t_series.dropna().nunique())
                checks.append({"check": "目标列非全空", "actual": f"有效值 {t_valid}/{n_rows}",
                               "passed": t_valid > 0})
                checks.append({"check": "目标列唯一值 ≥ 2（分类标签最少两类）",
                               "actual": n_unique, "passed": n_unique >= 2})

            numeric_cols = [c for c in cleaned_df.columns
                            if c != target_column and pd.api.types.is_numeric_dtype(cleaned_df[c])]
            checks.append({"check": "数值特征候选列 ≥ 1", "actual": len(numeric_cols),
                           "passed": len(numeric_cols) >= 1})

            all_nan_cols = [c for c in numeric_cols if cleaned_df[c].isna().all()]
            checks.append({"check": "数值列无全 NaN 列", "actual": f"全 NaN 列: {all_nan_cols or '无'}",
                           "passed": len(all_nan_cols) == 0})

            failed = [c for c in checks if not c["passed"]]
            stats["format_check"] = {
                "passed": not failed,
                "checks": checks,
                # 目标列相关项被延后至准备层校验（供报告显示区分「真通过」与「延后」）
                "deferred": target_deferred,
            }
            if failed:
                fail_lines = "\n".join(f"  ✗ {c['check']}（实际: {c['actual']}）" for c in failed)
                return {
                    "data_tag": stats["data_tag"],
                    "cleaning_stats": stats,
                    "error": f"ML 数据格式检查未通过，流程拦截：\n{fail_lines}\n"
                             f"请修正数据后重试（目标列须为可分类的数值/二值列，且至少 1 个数值特征列）",
                }
            print(f"[OK] ML 数据格式检查通过（{len(checks)} 项）")

            print(
                f"[OK] 数据清洗完成: '{data_tag}' → '{stats.get('data_tag')}'，"
                f"剔除空白行 {stats.get('blank_rows_removed', 0)} 行（IQR 剪裁已关闭）"
            )
            return {
                "data_tag": stats["data_tag"],
                "cleaning_stats": stats,
            }
        except Exception as e:
            print(f"[WARN] 清洗异常，降级使用原始数据: {e}")
            return {
                "data_tag": data_tag,
                "cleaning_stats": {"cleaning_skipped": str(e)},
            }

    return clean_training_data


def route_after_clean(state: MLState) -> str:
    """条件路由（clean 后）：按特征来源模式分流

    2026-10-09 用户定标：不再区分本地文件 / API 数据的因子计算差异——
    - combo（slot.model_training 已绑定组合，check_data_quality 判定）：
      无论数据来源（含 data_file），一律走因子组合计算特征；
    - manual（槽未绑定组合、用户已指定缓存特征列）：直通准备层，不跑因子计算。

    模式由 check_data_quality 节点写入 state["feature_mode"]。
    """
    if state.get("error"):
        return "error"
    return "compute_factors" if (state.get("feature_mode") or "") == "combo" else "skip_factors"


def make_compute_training_factors(registry, session_store):
    """节点④：按 slot.model_training 绑定的因子组合计算因子值宽表（仅 combo 模式）

    2026-10-09 用户定标：本节点对所有数据来源统一执行（含 data_file，route_after_clean
    已按 feature_mode 分流）；组合绑定由 check_data_quality 前置确认（state["combo_id"]，
    兜底实时读槽）。
    复用 factor_pool 工具（内部完成列名映射/依赖闭包计算/前导NaN裁剪/SS落库）。
    price_type 按清洗后数据列名自动判定：close_yield → yield，否则 net_price。

    依赖：registry（factor_pool 工具）、session_store
    """
    def compute_training_factors(state: MLState) -> dict:
        if state.get("error"):
            return {}

        data_tag = (state.get("data_tag") or "").strip()
        use_cache = bool(state.get("use_cache", False))
        store = session_store

        if not data_tag or not store.exists(data_tag):
            return {"error": f"待计算因子的数据不存在: tag='{data_tag}'，请先执行 clean_training_data"}

        # 组合绑定：优先用核验节点写入的 state["combo_id"]，兜底实时读槽
        combo_id = (state.get("combo_id") or "").strip()
        if not combo_id:
            combo_id = factor_combo_store.get_slot_binding("model_training") or ""
        if not combo_id:
            return {
                "error": "因子槽 model_training 未绑定组合（应在前置核验节点拦截）。请先用 "
                         "factor_lifecycle 工具 bind_combo(slot='model_training', combo_id=...) "
                         "绑定一个因子组合，或在解绑后通过 feature_columns 指定缓存特征列"
            }
        combo = factor_combo_store.get_combo(combo_id)
        if not combo:
            return {"error": f"槽 model_training 绑定的组合不存在: {combo_id}"}
        roster = [f.get("name", "") for f in combo.get("roster", []) if f.get("name")]
        if not roster:
            return {"error": f"组合 {combo_id} 的因子名单为空"}

        # 缓存判定：use_cache=True 且 SS 命中 {data_tag}:factors 才复用
        factor_tag = f"{data_tag}:factors"
        if use_cache and store.exists(factor_tag):
            print(f"[StateGraph CACHE] LLM 声明复用缓存，因子宽表 tag='{factor_tag}'")
            return {"factor_tag": factor_tag, "combo_id": combo_id}

        # price_type 自动判定（与 factor_pool 列名映射规则对齐）
        df = store.get(data_tag)
        price_type = "yield" if "close_yield" in df.columns else "net_price"

        factor_pool_tool = registry.get("factor_pool")
        if factor_pool_tool is None:
            return {"error": "Registry 中不存在 factor_pool 工具"}

        try:
            print(f"[StateGraph] 因子计算: 组合={combo_id}（{len(roster)} 个因子），price_type={price_type}")
            result = factor_pool_tool.invoke(
                action="compute",
                data_tag=data_tag,
                factor_names=",".join(roster),
                price_type=price_type,
            )
            if not result.success:
                return {"error": f"因子计算失败: {result.error or result.message}"}
            actual_tag = (result.data or {}).get("data_tag", "")
            if not actual_tag or not store.exists(actual_tag):
                return {"error": "因子计算结果未写入 SessionStore（缺少 data_tag）"}
            n_cols = len((result.data or {}).get("columns", []) or [])
            print(f"[OK] 因子宽表就绪: tag='{actual_tag}'（{n_cols} 列）")
            return {"factor_tag": actual_tag, "combo_id": combo_id}
        except Exception as e:
            return {"error": f"因子计算异常: {e}"}

    return compute_training_factors


def make_prepare_training_material(session_store):
    """节点⑤：训练原材料准备（组装 X/Y → 三集划分 → 仅训练集拟合缩放 → 入库，三工序合一）

    2026-09-18 按用户确认合并原 assemble_xy_matrix / scale_training_material /
    load_training_material 三节点：纯直线串联、同一语义单元（因子宽表 → 可训练三集），
    合并后 matrix 不再经 state 中转，训练原材料写缓存后供划分切片与复查复用。

    第 1 步 组装 X/Y 宽表（按特征来源模式，2026-10-09 修订）：
      - **combo 模式**（slot.model_training 已绑定组合）：特征列 = 组合 roster ∩ 因子宽表实际列
        （全 NaN 因子已被 factor_pool 丢弃，特征数可能小于组合数，如实记录）
      - **manual 模式**（槽未绑定组合、用户指定缓存特征列）：特征列 = 用户指定列
        （不跑因子计算；全部列须存在于清洗后数据，否则报错并列出可用列）
      target_column 不在宽表 → 报错并列出可用列（提示内置 target_binary/target_return 可直接指定）；
      随后补做目标列真实性校验（非全空 + 唯一值 ≥ 2）——清洗节点对不存在的目标列延后至此把关
    第 2 步 读回：复用 prepare_xy（dropna + 二分类标签转换）→ X_all/y_all，
      与后续划分、缩放共用同一行序
    第 3 步 三集划分：use_split=True（默认）按 split_ratio 沿行序时序切
      （矩阵行按时间升序：前段训练→中段验证→后段测试，无未来信息泄漏），
      任一段为 0 行报错；use_split=False 全量作训练集（旧语义），val/test 为 None
      **段间隔离带（purge + embargo，2026-09-21 新增）**：切点前再丢弃 embargo_bars 根
      （默认 21 = 最长滚动回看 20 根 + 「下一根」标签前瞻 1 根），训练/验证两段各自削尾，
      使边界两侧样本不再共享滚动窗口与标签前瞻信息（否则是轻度泄漏）；被剔除行数记入
      split_info["purged_rows"]，剔除明细落 SS tag `{prepared_tag}:purged`
      **行序断言**：切完后校验「训练段末时间 ≤ 验证段首时间 ≤ 测试段首时间」，
      不满足 → error（行序错乱会让因子与标签整体错位，必须硬拦截）
      **各段类别比例**：每段样本数 / 正负计数 / 正类占比 / 多数类基准准确率记入
      split_info["segments"]（报告须与「多数类基准」对照，accuracy 不高于基准即无信息量）
    第 4 步 缩放：use_scaling=True 时 StandardScaler **只用训练集 fit**，
      验证/测试集只 transform（先划分后缩放，防测试集信息泄漏）；False 直通（scaler=None）
    第 5 步 入库：prepared tag = {source_tag}:ml_ready（combo 模式={factor_tag}，manual 模式={cleaned_tag}），
      宽表 = 三集变换后按原时间序拼接（特征列已缩放、标签列原样），
      metadata 挂 scaling/scaler_fit/feature_names/target_column——可复用于复查
    第 6 步 三集切片落 SS：{prepared_tag}:train/:val/:test（与 X_train/X_val/X_test 逐行对齐），
      供调优（建议吃 :train tag）与复查复用；use_split=False 不落三 tag

    错误语义：任一步失败 → error → check_error 跳转 END（硬失败）。

    输出：prepared_tag / scaler / X_train,y_train,X_val,y_val,X_test,y_test /
         split_info / feature_names / error

    依赖：session_store
    """
    def prepare_training_material(state: MLState) -> dict:
        if state.get("error"):
            return {}

        factor_tag = (state.get("factor_tag") or "").strip()
        data_tag = (state.get("data_tag") or "").strip()
        feature_mode = (state.get("feature_mode") or "").strip()
        manual_columns = list(state.get("feature_columns") or [])
        combo_id = state.get("combo_id", "")
        target_column = (state.get("target_column") or "").strip()
        use_scaling = bool(state.get("use_scaling", True))
        use_split = bool(state.get("use_split", True))
        split_ratio_str = (state.get("split_ratio") or "0.7/0.15/0.15").strip()
        embargo_bars = max(0, int(state.get("embargo_bars", 21) or 0))
        store = session_store

        # ── 第 1 步：组装 X/Y 宽表（按特征来源模式：combo=因子组合 / manual=用户指定缓存列）──
        if feature_mode == "combo":
            if not factor_tag:
                return {"error": "特征来源为因子组合模式，但缺少因子宽表 tag（factor_tag），"
                                 "请先执行 compute_training_factors"}
            source_tag = factor_tag
        elif feature_mode == "manual":
            if not data_tag:
                return {"error": "特征来源为用户指定列模式，但缺少清洗后数据 tag（data_tag）"}
            source_tag = data_tag
        else:
            return {"error": f"特征来源模式未检测（feature_mode='{feature_mode}'），"
                             f"请先通过 check_data_quality 节点核验与检测"}
        if not source_tag or not store.exists(source_tag):
            return {"error": f"数据宽表不存在: tag='{source_tag}'，请先执行前置节点"}
        if not target_column:
            return {"error": "未指定目标列（target_column），请在调用时明确标签列"}

        df = store.get(source_tag)
        if target_column not in df.columns:
            return {
                "error": f"目标列 '{target_column}' 不在宽表中，可用列: {list(df.columns)}；"
                         f"提示：factor_pool 内置标签 target_binary（未来收益率>0）与 target_return 可直接指定"
            }

        # 目标列真实性校验（清洗节点对不存在的目标列已延后至此）：
        # 此时因子已算完，内置 target_binary/target_return 已生成；manual 模式
        # 则为缓存数据自带标签。非全空 + 唯一值 ≥ 2（分类标签最少两类），不满足 → 硬失败。
        t_series = df[target_column]
        t_valid = int(t_series.notna().sum())
        t_unique = int(t_series.dropna().nunique())
        target_failed: List[str] = []
        if t_valid <= 0:
            target_failed.append(f"  ✗ 目标列非全空（实际: 有效值 0/{len(df)}）")
        if t_unique < 2:
            target_failed.append(f"  ✗ 目标列唯一值 ≥ 2（分类标签最少两类）（实际: {t_unique}）")
        if target_failed:
            return {
                "error": "目标列校验未通过，流程拦截：\n" + "\n".join(target_failed) +
                         f"\n目标列 '{target_column}' 须为可分类的数值/二值列"
                         f"（非全空且至少两类），请检查标签生成或改用其他标签列"
            }

        dropped: List[str] = []
        if feature_mode == "combo":
            combo = factor_combo_store.get_combo(combo_id) or {}
            roster = [f.get("name", "") for f in combo.get("roster", []) if f.get("name")]
            # 特征列 = roster ∩ 实际列（因子名不会与K线原始列重名，天然隔离）
            feature_names = [n for n in roster if n in df.columns and n != target_column]
            dropped = [n for n in roster if n not in df.columns]
        else:
            # manual 模式：直接取用户指定的缓存特征列（不跑因子计算；全部列须存在）
            feature_names = [c for c in manual_columns if c != target_column]
            missing_cols = [c for c in feature_names if c not in df.columns]
            if missing_cols:
                return {"error": f"你指定的特征列不在数据中: {missing_cols}；"
                                 f"可用列: {list(df.columns)}（请与用户确认后重试）"}
            if not feature_names:
                return {"error": "未指定任何特征列（feature_columns 为空或仅含目标列），无法组装特征矩阵"}
            print("[OK] 特征组装（用户指定缓存列模式）: 跳过因子计算，直接使用指定列作特征")
        if not feature_names:
            return {"error": "未组装出可用特征列（因子列全 NaN 被丢弃或数据无数值列），无法组装特征矩阵"}

        matrix = df[feature_names + [target_column]].copy()
        print(
            f"[OK] X/Y 矩阵组装完成: {len(matrix)} 行 × {len(feature_names)} 特征"
            + (f"（{len(dropped)} 个组合因子全 NaN 未产出）" if dropped else "")
        )

        # ── 第 2 步：读回宽表 → dropna/标签转换（划分与缩放共用同一行序）──
        prepared_tag = f"{source_tag}:ml_ready"
        try:
            X_all, y_all, feat_names = prepare_xy(
                session_store=session_store,
                data_tag=source_tag,
                feature_columns=feature_names,
                target_column=target_column,
            )
        except Exception as e:
            return {"error": f"加载训练原材料失败: {e}"}

        n = len(y_all)

        # 时间列对齐（供行序断言与各段起止时间披露）：
        # 用与 prepare_xy 完全相同的 dropna 口径取下有效样本行，保证与 X_all/y_all 逐行对齐
        aligned = False
        df_valid = None
        ts_all = None
        ts_source = ""
        _mask = df[feature_names + [target_column]].notna().all(axis=1).values
        if int(_mask.sum()) == n:
            aligned = True
            df_valid = df[_mask].reset_index(drop=True)
            _ts_raw, ts_source = resolve_time_series(df)
            ts_all = _ts_raw[_mask].reset_index(drop=True) if _ts_raw is not None else None
        if ts_all is None:
            print("[WARN] 未找到可用时间列，无法校验三集行序是否为时间升序（划分正确性依赖行序）")

        def _seg_stats(y_seg, ts_seg) -> dict:
            """单段样本数与类别比例（供报告对照「多数类基准」）"""
            y_arr = np.asarray(y_seg)
            n_seg = int(len(y_arr))
            n_pos = int((y_arr == 1).sum())
            n_neg = n_seg - n_pos
            has_ts = ts_seg is not None and len(ts_seg) > 0
            return {
                "n": n_seg,
                "start": str(ts_seg.iloc[0])[:19] if has_ts else "",
                "end": str(ts_seg.iloc[-1])[:19] if has_ts else "",
                "n_pos": n_pos,
                "n_neg": n_neg,
                "pos_ratio": round(n_pos / n_seg, 4) if n_seg else 0.0,
                "majority_baseline": round(max(n_pos, n_neg) / n_seg, 4) if n_seg else 0.0,
            }

        # ── 第 3 步：时序三集划分（先划分后缩放，防测试集信息泄漏）──────
        if use_split:
            try:
                parts = [float(p) for p in split_ratio_str.replace("／", "/").split("/")]
            except ValueError:
                return {"error": f"split_ratio 格式错误: '{split_ratio_str}'，应为三个数字如 '0.7/0.15/0.15'"}
            if len(parts) != 3 or any(p < 0 for p in parts) or abs(sum(parts) - 1.0) > 1e-6:
                return {
                    "error": f"split_ratio '{split_ratio_str}' 无效：需要三个非负数且总和为 1"
                             f"（当前 {'+'.join(str(p) for p in parts) if parts else '空'}）"
                }
            r_train, r_val, r_test = parts

            # 按行序时序切（矩阵行按时间升序）
            n_train = int(n * r_train)
            n_val = int(n * r_val)
            # 余数全部归测试集，保证三段并集 = 全量
            # 段间隔离带（purge + embargo）：训练段与验证段各削尾 embargo_bars 根，
            # 使边界两侧样本不再共享滚动窗口（最长回看 20 根）与「下一根」标签前瞻
            cut_train = max(0, n_train - embargo_bars)
            cut_val = max(0, n_val - embargo_bars)
            X_fit, y_fit = X_all[:cut_train], y_all[:cut_train]
            X_v, y_v = X_all[n_train:n_train + cut_val], y_all[n_train:n_train + cut_val]
            X_t, y_t = X_all[n_train + n_val:], y_all[n_train + n_val:]
            purged_rows = (n_train - cut_train) + (n_val - cut_val)

            if len(X_fit) == 0 or len(X_v) == 0 or len(X_t) == 0:
                return {
                    "error": f"三集划分后存在空集（训练 {len(X_fit)} / 验证 {len(X_v)} / 测试 {len(X_t)}，"
                             f"总样本 {n}，隔离带各剔除 {embargo_bars} 根）：请增加数据量、"
                             f"缩小 embargo_bars，或关闭划分（use_split=False）"
                }
            if len(X_fit) < 6:
                print(f"[WARN] 训练集仅 {len(X_fit)} 行，少于 CV 折数 5 所需的最小样本，交叉验证可能失败")
            if purged_rows:
                print(f"[OK] 段间隔离带：训练/验证各削尾 {embargo_bars} 根，共剔除 {purged_rows} 行（purge + embargo）")

            # 行序断言：各段首尾时间必须递增（行序错乱 → 滚动因子与标签整体错位，硬拦截）
            if ts_all is not None:
                ts_tr = ts_all[:cut_train]
                ts_vv = ts_all[n_train:n_train + cut_val]
                ts_tt = ts_all[n_train + n_val:]
                if len(ts_tr) and len(ts_vv) and ts_tr.iloc[-1] > ts_vv.iloc[0]:
                    return {"error": f"三集行序校验失败：训练段末（{ts_tr.iloc[-1]}）晚于验证段首"
                                     f"（{ts_vv.iloc[0]}），说明矩阵行序不是时间升序，"
                                     f"滚动因子与标签会整体错位，已硬拦截"}
                if len(ts_vv) and len(ts_tt) and ts_vv.iloc[-1] > ts_tt.iloc[0]:
                    return {"error": f"三集行序校验失败：验证段末（{ts_vv.iloc[-1]}）晚于测试段首"
                                     f"（{ts_tt.iloc[0]}），说明矩阵行序不是时间升序，已硬拦截"}
        else:
            # 未划分：全量作训练集（旧语义）
            r_train, r_val, r_test = 1.0, 0.0, 0.0
            n_train, n_val = n, 0
            cut_train, cut_val, purged_rows = n, 0, 0
            X_fit, y_fit = X_all, y_all
            X_v = y_v = X_t = y_t = None

        # ── 第 4 步：StandardScaler 缩放特征列（标签列原样；False 直通）──
        # scaler **只用训练集拟合**；验证/测试集只做 transform（否则验证集均值方差
        # 会提前进入特征变换，即测试集信息泄漏，指标虚高）
        if use_scaling:
            scaler = StandardScaler()
            X_fit = scaler.fit_transform(X_fit)
            if X_v is not None:
                X_v = scaler.transform(X_v)
            if X_t is not None:
                X_t = scaler.transform(X_t)
            print(
                f"[OK] StandardScaler 缩放完成（{len(feat_names)} 特征列，标签列原样；"
                f"scaler 仅用训练集拟合，验证/测试集只做变换）"
            )
        else:
            scaler = None
            print("[OK] 缩放未启用（use_scaling=False），特征矩阵直通")

        # ── 第 5 步：训练原材料入库（与三集切片同序对齐，可复用于复查）──
        seg_X = [a for a in (X_fit, X_v, X_t) if a is not None]
        seg_y = [a for a in (y_fit, y_v, y_t) if a is not None]
        prepared = pd.DataFrame(np.vstack(seg_X), columns=feat_names)
        prepared[target_column] = np.concatenate(seg_y)
        store.put(
            prepared_tag,
            prepared,
            source="training_material",
            scaling=use_scaling,
            scaler_fit=("train" if use_split else "all"),
            feature_names=list(feat_names),
            target_column=target_column,
        )
        print(f"[OK] 训练原材料已写入 SessionStore: tag='{prepared_tag}'（{len(prepared)} 行）")

        if not use_split:
            print(f"[OK] 训练原材料准备完成（未划分）: {n} 样本, {X_fit.shape[1]} 特征")
            return {
                "prepared_tag": prepared_tag,
                "scaler": scaler,
                "X_train": X_fit,
                "y_train": y_fit,
                "X_val": None,
                "y_val": None,
                "X_test": None,
                "y_test": None,
                "feature_names": feat_names,
                "split_info": None,
            }

        # ── 第 6 步：三段子集宽表切片落 SS（与 X_train/X_val/X_test 逐行对齐）──
        train_df = prepared.iloc[:len(X_fit)]
        val_df = prepared.iloc[len(X_fit):len(X_fit) + len(X_v)]
        test_df = prepared.iloc[len(X_fit) + len(X_v):]
        train_tag = f"{prepared_tag}:train"
        val_tag = f"{prepared_tag}:val"
        test_tag = f"{prepared_tag}:test"
        store.put(train_tag, train_df, source="training_material", split="train",
                  rows=len(train_df), ratio=r_train)
        store.put(val_tag, val_df, source="training_material", split="val",
                  rows=len(val_df), ratio=r_val)
        store.put(test_tag, test_df, source="training_material", split="test",
                  rows=len(test_df), ratio=r_test)

        # 隔离带剔除行落 SS 留痕（purge + embargo，供报告与复查；行序与 X_all 对齐）
        purged_tag = ""
        if purged_rows > 0 and aligned and df_valid is not None:
            purged_tag = f"{prepared_tag}:purged"
            _gap_train = df_valid.iloc[cut_train:n_train]
            _gap_val = df_valid.iloc[n_train + cut_val:n_train + n_val]
            store.put(purged_tag, pd.concat([_gap_train, _gap_val]),
                      source="training_material", split="purged",
                      rows=purged_rows, embargo_bars=embargo_bars)
            print(f"[OK] 隔离带剔除行已写入 SessionStore: tag='{purged_tag}'（{purged_rows} 行）")

        split_info = {
            "mode": "chronological",
            "ratio": [r_train, r_val, r_test],
            "n_total": n,
            "n_train": len(X_fit),
            "n_val": len(X_v),
            "n_test": len(X_t),
            "embargo_bars": embargo_bars,
            "purged_rows": purged_rows,
            "purged_tag": purged_tag,
            "time_source": ts_source if ts_all is not None else "",
            "segments": {
                "train": _seg_stats(y_fit, ts_all[:len(X_fit)] if ts_all is not None else None),
                "val": _seg_stats(y_v, ts_all[len(X_fit):len(X_fit) + len(X_v)] if ts_all is not None else None),
                "test": _seg_stats(y_t, ts_all[len(X_fit) + len(X_v):] if ts_all is not None else None),
            },
            "scaler_fit": "train" if use_scaling else "none",
            "train_tag": train_tag,
            "val_tag": val_tag,
            "test_tag": test_tag,
        }
        print(
            f"[OK] 训练原材料准备完成: 总 {n} 样本 → "
            f"训练 {len(X_fit)} / 验证 {len(X_v)} / 测试 {len(X_t)}（按时间顺序）"
        )
        print(f"[OK] 三集已写入 SessionStore: '{train_tag}' / '{val_tag}' / '{test_tag}'")

        return {
            "prepared_tag": prepared_tag,
            "scaler": scaler,
            "X_train": X_fit,
            "y_train": y_fit,
            "X_val": X_v,
            "y_val": y_v,
            "X_test": X_t,
            "y_test": y_t,
            "feature_names": feat_names,
            "split_info": split_info,
        }

    return prepare_training_material


def make_select_next_model(session_store):
    """节点⑤：循环 2（模型循环）入口——选出模型组内下一个未处理模型

    从模型组（model_group_store，按 state["model_group_id"]）读取成员名单，
    与已进入 state["models"] 的模型比对，选出下一个未处理模型写入 current_model；
    全部处理完 → current_model 置空（路由 route_after_select 据此进汇总报告）。

    依赖：session_store（保留签名统一，当前未使用）
    """
    def select_next_model(state: MLState) -> dict:
        if state.get("error"):
            return {}

        gid = (state.get("model_group_id") or "").strip()
        if not gid:
            return {"error": "未指定模型组（model_group_id 为空），请先用 model_store 绑定模型组槽"}

        roster = _group_roster(state)
        if not roster:
            return {"error": f"模型组 {gid} 不存在或成员名单为空，请先用 model_store 检查模型组"}

        remaining = _remaining_models(state)
        if not remaining:
            print(f"[OK] 模型组 {gid} 全部成员已处理完（{len(roster)} 个），进入汇总报告")
            return {"current_model": ""}

        name = remaining[0]
        print(f"[INFO] 循环 2 选中模型: {name}（剩余待处理 {len(remaining)} / 组内共 {len(roster)}）")
        return {"current_model": name}

    return select_next_model


def make_train_baseline_model():
    """节点⑥：循环 1 第 1 步——对 current_model 训练基线模型

    模型库（MODEL_REGISTRY）按名取类 → 训练集 fit → 立即落盘
    {模型名}_baseline.pkl + {模型名}_prep_scaler.pkl → 结果追加进 state["models"]
    （含 model_obj/scaler_obj 内存对象，供 evaluate_baseline 节点评估）。
    单模型失败不终止整图（error 记入该项，继续处理其余模型）。

    无外部依赖
    """
    def train_baseline_model(state: MLState) -> dict:
        if state.get("error"):
            return {}

        name = (state.get("current_model") or "").strip()
        if not name:
            return {}
        models = list(state.get("models") or [])
        if any(m.get("model_name") == name for m in models):
            return {}

        X_train = state.get("X_train")
        y_train = state.get("y_train")
        feature_names = state.get("feature_names", [])
        scaler = state.get("scaler")
        use_scaling = bool(state.get("use_scaling", True))

        if X_train is None or y_train is None:
            return {"error": "训练集为空，请先执行 prepare_training_material 节点"}

        entry: Dict[str, Any] = {
            "model_name": name,
            "model_obj": None,
            "scaler_obj": None,
            "model_path": None,
            "scaler_path": None,
            "feature_importance": {},
            "train_metrics": None,
            "val_metrics": None,
            "test_metrics": None,
            "classification": None,
            "cv_metrics": None,
            "best_params": None,
            "tuned_metrics": None,
            "tuned_val_metrics": None,
            "tuned_test_metrics": None,
            "tuned_classification": None,
            "tuned_model_path": None,
            "tune_stage_error": None,
            "summary_tag": "",
            "error": None,
        }

        try:
            model_cls = get_model_class(name)
            model = model_cls()
            # 循环 1 中间过程静默（2026-10-09 用户定标），收尾由 save_model_summary 统一汇报
            with quiet_stdout():
                model.fit(X_train, y_train)
            entry["model_obj"] = model
            entry["scaler_obj"] = scaler
            if hasattr(model, "get_feature_importance"):
                entry["feature_importance"] = model.get_feature_importance(feature_names) or {}

            # 立即落盘：基线模型 + 准备层 scaler（自包含，预测可复现同一变换）
            _MODELS_TRAINED_DIR.mkdir(parents=True, exist_ok=True)
            model_path = _MODELS_TRAINED_DIR / f"{name}_baseline.pkl"
            with quiet_stdout():
                entry["model_path"] = model.save_model(str(model_path))
            if use_scaling and scaler is not None:
                try:
                    scaler_path = _MODELS_TRAINED_DIR / f"{name}_prep_scaler.pkl"
                    with open(scaler_path, "wb") as f:
                        pickle.dump(scaler, f)
                    entry["scaler_path"] = str(scaler_path)
                except Exception as e:
                    print(f"[WARN] 准备层 scaler 保存失败（不影响模型本体）: {e}")
        except Exception as e:
            entry["error"] = str(e)
            print(f"[WARN] 模型 {name} 训练失败，跳过继续: {e}")

        models.append(entry)

        # 兜底：该模型训练失败也不终止整图，由报告如实标注（循环继续处理其余模型）
        return {"models": models}

    return train_baseline_model


def evaluate_baseline(state: MLState) -> dict:
    """（循环 1 第 2 步·前半段）评估 current_model 基线模型（不选冠军）

    对 state["current_model"] 在 state["models"] 中的条目就地补全评估：
      ① 三段核心指标：train / val / test（无划分时缺省的段不评估）
      ② 分类详情：混淆矩阵 + per-class 分类报告（基准集 test → val → train 回退）
      ③ 训练段 walk-forward 时序 5 折 CV（稳健性指标；无概率输出模型 roc_auc 回退 accuracy）

    2026-10-08 模型组重构：取消「选冠军」——不再回填 model_name / X_data / y_data，
    不再写 eval_summary_tag；逐模型摘要由 save_model_summary 节点写入缓存。
    评估失败仅打印告警（软失败），不置 state["error"]、不终止整图。

    非图节点：由 tuning_nodes.make_search_hyperparams 在超参搜索前调用。

    Returns:
        {"models": models}（评估字段就地更新）；结构性问题（模型条目缺失/基准集为空）返回 error
    """
    if state.get("error"):
        return {}

    name = (state.get("current_model") or "").strip()
    if not name:
        return {}

    models = list(state.get("models") or [])
    entry = next((m for m in models if m.get("model_name") == name), None)
    if entry is None:
        return {"error": f"未找到模型 {name} 的训练结果，无法评估（请检查 select_next_model/train_baseline_model）"}
    model_obj = entry.get("model_obj")
    if entry.get("error") or model_obj is None:
        print(f"[WARN] 模型 {name} 基线训练失败或对象缺失，跳过评估")
        return {}

    selection_metric = (state.get("selection_metric") or "accuracy").strip().lower() or "accuracy"

    # 评估基准集：test（一次性泛化）→ 回退 val → 回退 train
    X_eval, y_eval, eval_basis = (
        (state.get("X_test"), state.get("y_test"), "test")
        if state.get("X_test") is not None
        else ((state.get("X_val"), state.get("y_val"), "val")
              if state.get("X_val") is not None
              else (state.get("X_train"), state.get("y_train"), "train"))
    )
    if X_eval is None:
        return {"error": "评估基准集为空（train/val/test 均缺失），无法评估"}

    # ① 三段核心指标
    try:
        entry["train_metrics"] = model_obj.evaluate(state.get("X_train"), state.get("y_train"))
        if state.get("X_val") is not None:
            entry["val_metrics"] = model_obj.evaluate(state.get("X_val"), state.get("y_val"))
        if state.get("X_test") is not None:
            entry["test_metrics"] = model_obj.evaluate(state.get("X_test"), state.get("y_test"))
    except Exception as e:
        print(f"[WARN] 模型 {name} 三段指标评估失败: {e}")

    # ② 分类详情（混淆矩阵 + per-class 分类报告，基于评估基准集；静默，收尾统一汇报）
    try:
        detail = evaluate_baseline_classifier(model_obj, X_eval, y_eval)
        entry["classification"] = {
            "basis": eval_basis,
            "confusion_matrix": detail["confusion_matrix"],
            "report_dict": detail["report_dict"],
        }
    except Exception as e:
        print(f"[WARN] 模型 {name} 分类详情评估失败: {e}")

    # ③ 训练段 walk-forward 时序 5 折 CV（稳健性指标，不再用于选冠军）
    X_cv = state.get("X_train")
    y_cv = state.get("y_train")
    if X_cv is None or y_cv is None:
        print(f"[WARN] 模型 {name} 训练集缺失，跳过 walk-forward CV")
        return {"models": models}

    metric_used = selection_metric
    if metric_used == "roc_auc" and not hasattr(model_obj, "predict_proba"):
        metric_used = "accuracy"
        print(f"[WARN] 模型 {name} 无概率输出，CV 指标按 accuracy 执行")

    from bond_quant_agent.tools.model.cross_validation import CrossValidation

    try:
        # 深拷贝：CV 每折都会重新 fit，不能污染已训练好的基线模型对象
        # 循环 1 中间过程静默（2026-10-09 用户定标），收尾由 save_model_summary 统一汇报
        with quiet_stdout():
            cv_res = CrossValidation(n_splits=5, cv_type="timeseries").run_cv(
                copy.deepcopy(model_obj), X_cv, y_cv, scoring=metric_used,
            )
        entry["cv_metrics"] = {
            "n_splits": int(cv_res["n_splits"]),
            "scoring": cv_res["scoring"],
            "mean_score": round(float(cv_res["mean_score"]), 4),
            "std_score": round(float(cv_res["std_score"]), 4),
            "min_score": round(float(cv_res["min_score"]), 4),
            "max_score": round(float(cv_res["max_score"]), 4),
            "fold_scores": [round(float(s), 4) for s in cv_res["scores"]],
        }
    except Exception as e:
        entry["cv_metrics"] = {"error": str(e)}
        print(f"[WARN] {name} walk-forward CV 失败: {e}")

    return {"models": models}

