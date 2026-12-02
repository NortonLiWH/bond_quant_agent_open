# -*- coding: utf-8 -*-
"""
分析数据存储层（纯数据访问，不承载工具行为）

管理 Database/factor_analysis/<bond_code>/<frequency>/<combo_slot>/<analysis_id>/ 目录
（组合目录分层 2026-09-08：combo_slot = 组合 ID，未绑定组合归 native 槽）：
- meta.json                  # 分析元数据（combo_id、时间、频率、价格类型）
- ic_metrics.json            # IC 评估结果（按 |IC| 降序）
- factor_values.parquet / factor_values.csv  # 因子值 DataFrame（含原始K线列 + 因子列 + target）；无 parquet 引擎时回退 csv
- correlation_matrix.csv     # 组合层指标：因子相关系数矩阵（球队数据，仅组合因子列 + target_return）

设计原则（见《因子生命周期流程升级指引》v4.0）：
- 两级数据模型：ic_metrics / factor_values 按因子维度（IC 评估结论按组合分槽沉淀到 factor_memory）；
  correlation_matrix 是组合层"球队数据"（跟随组合，组合通过 combo_level_data.correlation_matrix_id 引用）。
- analysis_id 保持纯身份（analysis_<bond>_<freq>_<时间戳>，不含组合）——组合是属性，记在 meta 与
  目录层级中；所有查询走 meta 自描述扫描或索引键，从不解析 ID 字符串。
- 该模块为纯数据层，不暴露为 LLM 工具；查询/管理行为由 manage_analysis_data 工具承载。
"""

import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

_ANALYSIS_ROOT = (
    Path(__file__).parent.parent.parent.parent / "Database" / "factor_analysis"
)

# 非快照目录（一级遍历时跳过：归档区）
_NON_SNAPSHOT_DIRS = {"_archived"}

# 未绑定组合的快照归入 native 槽（与名录 _combo_key 口径一致）
_NATIVE_SLOT = "native"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _combo_slot(combo_id: Optional[str]) -> str:
    """组合槽目录名：有绑定用 combo_id，未绑定归 native 槽"""
    return combo_id.strip() if (combo_id and combo_id.strip()) else _NATIVE_SLOT


def _analysis_dir(bond_code: str, frequency: str, combo_id: Optional[str], analysis_id: str) -> Path:
    return _ANALYSIS_ROOT / bond_code / frequency / _combo_slot(combo_id) / analysis_id


def gen_analysis_id(bond_code: str, frequency: str) -> str:
    """生成分析数据 ID：analysis_<bond_code>_<frequency>_<YYYYmmdd_HHMMSS>

    ID 保持纯身份（不含组合）——组合是属性，记在 meta.json 与目录层级中。
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"analysis_{bond_code}_{frequency}_{ts}"


def save_analysis_data(
    bond_code: str,
    frequency: str,
    combo_id: Optional[str],
    price_type: str,
    df: pd.DataFrame,
    evaluations: List[Dict[str, Any]],
    sample_size: int,
) -> Dict[str, Any]:
    """落盘一份分析数据（meta/ic_metrics/factor_values/correlation_matrix）

    Args:
        bond_code:     债券代码
        frequency:     数据频率
        combo_id:      消费的因子组合 ID（可为 None → 归 native 槽）
        price_type:    价格类型
        df:            因子 DataFrame（含原始K线列 + 因子列 + target）
        evaluations:   IC 评估结果列表（每项含 name/ic/ic_rank/rating）
        sample_size:   样本量

    Returns:
        {"analysis_id", "dir", "correlation_matrix_id", "path"}
    """
    analysis_id = gen_analysis_id(bond_code, frequency)
    dir_path = _analysis_dir(bond_code, frequency, combo_id, analysis_id)
    dir_path.mkdir(parents=True, exist_ok=True)
    ts = _now()

    # 1. meta.json（含 C/F 层构成，2026-10-29）
    factor_layers = {'C': 0, 'F': 0}
    try:
        from Factorsbase.factors.registry import auto_discover, get_registry
        auto_discover()
        reg = get_registry()
        for col in df.columns:
            f = reg.get_factor(str(col))
            if f is not None:
                tier = (f.get_meta().tier or 'C').upper()
                if tier in factor_layers:
                    factor_layers[tier] += 1
    except Exception:
        pass
    meta = {
        "analysis_id": analysis_id,
        "bond_code": bond_code,
        "frequency": frequency,
        "combo_id": combo_id,
        "price_type": price_type,
        "sample_size": sample_size,
        "created_at": ts,
        "factor_layers": factor_layers,
    }
    (dir_path / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. ic_metrics.json（按 |IC| 降序）
    evals_sorted = sorted(evaluations, key=lambda x: abs(x.get("ic", 0)), reverse=True)
    ic_data = {"bond_code": bond_code, "frequency": frequency, "combo_id": combo_id,
               "created_at": ts, "evaluations": evals_sorted}
    (dir_path / "ic_metrics.json").write_text(
        json.dumps(ic_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 3. factor_values（含 target_return 列供后续复用）
    #    优先写 parquet（更紧凑）；无 parquet 引擎（pyarrow/fastparquet）时回退 csv，
    #    避免落盘因缺引擎失败（该文件只写不读，格式回退无消费方影响）
    factor_df = df.reset_index(drop=True)
    factor_file = "factor_values.parquet"
    try:
        factor_df.to_parquet(dir_path / factor_file, index=False)
    except Exception:
        factor_file = "factor_values.csv"
        factor_df.to_csv(dir_path / factor_file, index=False, encoding="utf-8-sig")

    # 4. correlation_matrix.csv（组合层指标：球队数据）
    #    口径：仅组合因子列（取自 IC 评估名单）+ target_return，不卷入K线基础列
    corr_cols = [e["name"] for e in evaluations if e.get("name") in df.columns]
    if "target_return" in df.columns:
        corr_cols.append("target_return")
    if corr_cols:
        corr_matrix = df[corr_cols].corr()
        corr_matrix.to_csv(dir_path / "correlation_matrix.csv", encoding="utf-8-sig")

    return {
        "analysis_id": analysis_id,
        "dir": str(dir_path),
        "correlation_matrix_id": analysis_id,  # 组合层指标ID = analysis_id
        "path": str(dir_path / factor_file),
    }


def _iter_snapshot_dirs():
    """一级/二级/三级遍历辅助：yield (bond_dir, freq_dir, combo_dir)（跳过归档区与报告库）"""
    if not _ANALYSIS_ROOT.exists():
        return
    for bond_dir in sorted(_ANALYSIS_ROOT.iterdir()):
        if not bond_dir.is_dir() or bond_dir.name in _NON_SNAPSHOT_DIRS:
            continue
        for freq_dir in sorted(bond_dir.iterdir()):
            if not freq_dir.is_dir():
                continue
            for combo_dir in sorted(freq_dir.iterdir()):
                if not combo_dir.is_dir():
                    continue
                yield bond_dir, freq_dir, combo_dir


def list_analysis_data(combo_id: Optional[str] = None, bond_code: Optional[str] = None):
    """列出分析数据（可按 combo_id / bond_code 过滤；_archived 归档区不出现）"""
    results = []
    for bond_dir, freq_dir, combo_dir in _iter_snapshot_dirs():
        bc = bond_dir.name
        if bond_code and bc != bond_code:
            continue
        for entry in combo_dir.iterdir():
            if not entry.is_dir():
                continue
            meta_file = entry / "meta.json"
            if not meta_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                meta = {}
            if combo_id and meta.get("combo_id") != combo_id:
                continue
            results.append({
                "analysis_id": entry.name,
                "bond_code": bc,
                "frequency": freq_dir.name,
                "combo_id": meta.get("combo_id"),
                "price_type": meta.get("price_type"),
                "sample_size": meta.get("sample_size"),
                "created_at": meta.get("created_at"),
                "path": str(entry),
            })
    # 按创建时间降序
    results.sort(key=lambda x: x["created_at"] or "", reverse=True)
    return results


def get_analysis_data(analysis_id: str) -> Optional[Dict[str, Any]]:
    """获取单次分析数据明细（meta + ic_metrics 摘要 + 文件清单 + correlation 摘要）"""
    for entry in _iter_all_analysis_dir():
        if entry["analysis_id"] == analysis_id:
            return entry
    return None


def _iter_all_analysis_dir() -> Iterator[Dict[str, Any]]:
    """遍历所有分析数据目录，返回带 meta 的条目字典（不含 DataFrame；_archived 归档区不出现）"""
    for bond_dir, freq_dir, combo_dir in _iter_snapshot_dirs():
        for entry in sorted(combo_dir.iterdir()):
            if not entry.is_dir():
                continue
            meta_file = entry / "meta.json"
            if not meta_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                meta = {}
            has_files = {
                "meta": (entry / "meta.json").exists(),
                "ic_metrics": (entry / "ic_metrics.json").exists(),
                "factor_values": (entry / "factor_values.parquet").exists() or (entry / "factor_values.csv").exists(),
                "correlation_matrix": (entry / "correlation_matrix.csv").exists(),
            }
            yield {
                "analysis_id": entry.name,
                "bond_code": bond_dir.name,
                "frequency": freq_dir.name,
                "combo_id": meta.get("combo_id"),
                "price_type": meta.get("price_type"),
                "sample_size": meta.get("sample_size"),
                "created_at": meta.get("created_at"),
                "path": str(entry),
                "files": has_files,
            }


def read_ic_metrics(analysis_id: str) -> Optional[Dict[str, Any]]:
    """读取 ic_metrics.json"""
    for entry in _iter_all_analysis_dir():
        if entry["analysis_id"] == analysis_id:
            ic_file = Path(entry["path"]) / "ic_metrics.json"
            try:
                return json.loads(ic_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return None
    return None


def _find_snapshot_dir(bond_code: str, frequency: str, analysis_id: str) -> Optional[Path]:
    """在 <bond>/<frequency>/<组合槽>/ 各槽下定位指定 analysis_id 的快照目录

    组合目录分层后，id → 路径需经槽位一层；调用方通常已知组合（get_metric_series
    带 combo_id），但此处统一按槽扫描定位，对槽位误传保持健壮。
    """
    freq_root = _ANALYSIS_ROOT / bond_code / frequency
    if not freq_root.exists():
        return None
    for combo_dir in sorted(freq_root.iterdir()):
        if not combo_dir.is_dir():
            continue
        candidate = combo_dir / analysis_id
        if candidate.is_dir():
            return candidate
    return None


def get_metric_series(
    bond_code: str,
    frequency: str,
    combo_id: Optional[str],
    analysis_ids: List[str],
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """按 analysis_id 列表批量读取各快照 ic_metrics.json（趋势序列专用，方案B新增）

    供 factor_memory 索引层调用：索引给出 analysis_ids，本函数按 id 定位快照
    （组合目录分层后经 <bond>/<freq>/<组合槽>/ 扫描定位）读取明细——数据层不感知索引存在。

    Args:
        bond_code/frequency: 快照目录定位（Database/factor_analysis/<bond>/<freq>/<combo_slot>/<id>/）
        combo_id:            **一致性校验**——逐份校验 meta.json 的 combo_id，
                             不一致的条目跳过并 WARN（拦截调用方误传，防御性设计）
        analysis_ids:        待读取的快照 ID 列表（时间降序由调用方/索引保证）
        limit:               最多返回份数（趋势窗口）

    Returns:
        [{"analysis_id", "created_at", "evaluations_by_name": {因子名: {"ic","ic_rank","rating"}}}]
        按 created_at 降序；快照缺失/已归档/损坏/combo 不一致的条目跳过（不抛错，尽力而为）
    """
    series: List[Dict[str, Any]] = []
    for aid in analysis_ids:
        if len(series) >= limit:
            break
        dir_path = _find_snapshot_dir(bond_code, frequency, aid)
        if dir_path is None:
            continue  # 快照缺失/已归档：尽力而为，跳过
        meta_file = dir_path / "meta.json"
        ic_file = dir_path / "ic_metrics.json"
        try:
            meta = (
                json.loads(meta_file.read_text(encoding="utf-8"))
                if meta_file.exists() else {}
            )
            if combo_id is not None and (meta.get("combo_id") or None) != (combo_id or None):
                print(f"[WARN] 分析快照 {aid} combo_id 不一致（meta={meta.get('combo_id')}），跳过")
                continue
            ic_data = json.loads(ic_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARN] 分析快照 {aid} 读取失败，跳过: {e}")
            continue
        by_name = {
            ev.get("name", ""): {
                "ic": ev.get("ic"),
                "ic_rank": ev.get("ic_rank"),
                "rating": ev.get("rating", ""),
            }
            for ev in ic_data.get("evaluations", [])
            if ev.get("name")
        }
        series.append({
            "analysis_id": aid,
            "created_at": ic_data.get("created_at") or meta.get("created_at") or "",
            "sample_size": meta.get("sample_size", 0),
            "price_type": meta.get("price_type", "yield"),
            "evaluations_by_name": by_name,
        })
    series.sort(key=lambda x: x["created_at"], reverse=True)
    return series


def archive_snapshot(analysis_id: str) -> bool:
    """软删除：将快照目录移入 _archived/<bond>/<freq>/<combo_slot>/<analysis_id>（方案B·D8）

    与 prune / 运维删除统一使用：物理文件保留（回溯与回退可恢复），但读路径
    （get_metric_series / read_ic_metrics / list_analysis_data）不再命中。

    Returns:
        True=归档成功；False=未找到该快照
    """
    for bond_dir, freq_dir, combo_dir in _iter_snapshot_dirs():
        for entry in combo_dir.iterdir():
            if entry.is_dir() and entry.name == analysis_id:
                dest_parent = _ANALYSIS_ROOT / "_archived" / bond_dir.name / freq_dir.name / combo_dir.name
                dest_parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(entry), str(dest_parent / analysis_id))
                print(f"[OK] 分析快照 {analysis_id} 已归档 → {dest_parent / analysis_id}")
                return True
    return False


def save_report_text(analysis_id: str, report: str, data_summary: str) -> bool:
    """向快照目录补写报告文字两文件（方案B v1.2·D10，经用户同意后由工作层调用）

    - report.md       : 报告全文（LLM 分析结论文字）
    - data_summary.md : 数据底稿（工作流数据摘要）
    不动 meta/ic_metrics/factor_values/correlation_matrix 四件套。

    Returns:
        True=写入成功；False=快照不存在或写入失败
    """
    for bond_dir, freq_dir, combo_dir in _iter_snapshot_dirs():
        entry = combo_dir / analysis_id
        if entry.is_dir():
            try:
                (entry / "report.md").write_text(report, encoding="utf-8")
                (entry / "data_summary.md").write_text(data_summary, encoding="utf-8")
                print(f"[OK] 报告文字已补写入快照 {analysis_id}（report.md + data_summary.md）")
                return True
            except OSError as e:
                print(f"[WARN] 快照 {analysis_id} 报告文字写入失败: {e}")
                return False
    return False


def query_snapshots(
    bond_code: Optional[str] = None,
    frequency: Optional[str] = None,
    combo_id: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """四维查询（方案B v1.2·D11/D12）：标的/周期/组合/时间 任意筛选组合

    扫快照库按 meta.json 自描述过滤（不依赖 factor_memory 索引），
    未登记索引的快照同样可查。按 created_at 降序，封顶 limit。
    时间维度闭区间：start_time <= created_at <= end_time（"YYYY-MM-DD HH:MM:SS"）。
    """
    items = list_analysis_data(combo_id=combo_id, bond_code=bond_code)
    results = []
    for it in items:
        if frequency and it.get("frequency") != frequency:
            continue
        created = it.get("created_at") or ""
        if start_time and created < start_time:
            continue
        if end_time and created > end_time:
            continue
        results.append(it)
    return results[:max(0, limit)]
