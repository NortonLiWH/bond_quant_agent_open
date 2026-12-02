# -*- coding: utf-8 -*-
"""
因子注册表与自动发现
"""

from typing import Dict, List, Optional, Type, Tuple
from pathlib import Path
from collections import deque
import importlib
import pkgutil

import pandas as pd

from Factorsbase.factors.base import FactorBase


class FactorRegistry:
    """因子注册表单例"""

    _instance = None
    _factors: Dict[str, FactorBase] = {}  # name -> instance
    _factor_classes: Dict[str, Type[FactorBase]] = {}  # name -> class

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def register(self, factor_class: Type[FactorBase]) -> Type[FactorBase]:
        """
        注册因子类

        Args:
            factor_class: FactorBase 子类

        Returns:
            原始类（便于作为装饰器使用）
        """
        meta = factor_class.get_meta()
        name = meta.name
        if name in self._factor_classes:
            print(f"[WARN] 因子 '{name}' 已注册，将被覆盖")
        self._factor_classes[name] = factor_class
        # 实例化并缓存
        self._factors[name] = factor_class()
        return factor_class

    def get_factor(self, name: str) -> Optional[FactorBase]:
        """获取因子实例"""
        return self._factors.get(name)

    def get_all_factors(self) -> List[FactorBase]:
        """获取所有已注册的因子实例"""
        return list(self._factors.values())

    # ---- 按 layer（内在属性，由 dependencies 推导）----
    def get_raw_layer(self) -> List[FactorBase]:
        """获取原始层因子（layer='raw'，直接从价格构建，无因子依赖，是地基）"""
        return [f for f in self._factors.values() if f.get_meta().layer == 'raw']

    def get_application_layer(self) -> List[FactorBase]:
        """获取应用层因子（layer='application'，由原始层因子组装/交叉计算获得）"""
        return [f for f in self._factors.values() if f.get_meta().layer == 'application']

    # ---- 按 library（因子库归属，用于双库分离索引）----
    def get_by_library(self, library: str) -> List[FactorBase]:
        """按因子库归属获取因子（如 'native'/'alpha158'）"""
        return [f for f in self._factors.values() if f.get_meta().library == library]

    # ---- 按 tier（O/C/F 三层）----
    def get_by_tier(self, tier: str) -> List[FactorBase]:
        """按层级获取因子（'C' 算子层 / 'F' 高级因子层）"""
        t = (tier or '').upper()
        return [f for f in self._factors.values() if (f.get_meta().tier or 'C').upper() == t]

    def list_libraries(self) -> List[str]:
        """列出所有已注册的因子库（去重，保持首次出现顺序）"""
        seen: List[str] = []
        for f in self._factors.values():
            lib = f.get_meta().library
            if lib not in seen:
                seen.append(lib)
        return seen

    def list_factor_names(self, library: Optional[str] = None) -> List[str]:
        """列出因子名称，可按因子库归属过滤"""
        if library is not None:
            return [f.get_name() for f in self.get_by_library(library)]
        return list(self._factor_classes.keys())

    # ---- 金字塔分层执行支持 ----
    def topo_sort(self, factors: List[FactorBase]) -> List[FactorBase]:
        """
        按 dependencies 拓扑排序：被依赖的因子（原始层）在前，依赖者（应用层）在后。

        Args:
            factors: 待排序的因子列表

        Returns:
            按计算顺序排列的因子列表

        Raises:
            ValueError: 依赖图存在环
        """
        name_to_factor = {f.get_name(): f for f in factors}
        names = set(name_to_factor.keys())
        in_degree = {n: 0 for n in names}
        dependents: Dict[str, List[str]] = {n: [] for n in names}
        for f in factors:
            fname = f.get_name()
            for dep in f.get_meta().dependencies:
                if dep in names:  # 只考虑集合内的依赖
                    in_degree[fname] += 1
                    dependents[dep].append(fname)
        queue = deque(sorted([n for n in names if in_degree[n] == 0]))
        result: List[FactorBase] = []
        while queue:
            n = queue.popleft()
            result.append(name_to_factor[n])
            for child in sorted(dependents[n]):
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
        if len(result) != len(factors):
            remaining = names - {f.get_name() for f in result}
            raise ValueError(f"因子依赖图存在环，涉及: {remaining}")
        return result

    def compute_with_dependencies(
        self, data: pd.DataFrame, target_factors: List[FactorBase]
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        金字塔计算：求目标因子的传递依赖闭包，按拓扑序在生长式上下文中计算。

        原始层因子先算（从价格），输出回填 context；应用层因子后算，消费 context
        中的原始层列。每个因子在本次调用中只计算一次（算一次、被复用），消除扁平
        模型中应用层各自重算原始指标 的冗余。

        Args:
            data: 价格数据 DataFrame
            target_factors: 需要计算的目标因子列表

        Returns:
            (context, computed_names)：context 为含全部闭包列的 DataFrame，
            computed_names 为实际完成计算的因子名列表（按拓扑序）。
        """
        # 1. 求传递依赖闭包
        closure: Dict[str, FactorBase] = {}

        def resolve(factor: FactorBase) -> None:
            fname = factor.get_name()
            if fname in closure:
                return
            closure[fname] = factor
            for dep in factor.get_meta().dependencies:
                dep_factor = self.get_factor(dep)
                if dep_factor is None:
                    print(f"[WARN] 因子 '{fname}' 依赖的 '{dep}' 未注册，跳过该依赖")
                    continue
                resolve(dep_factor)

        for f in target_factors:
            resolve(f)

        # 2. 拓扑排序（原始层在前，应用层在后）
        sorted_factors = self.topo_sort(list(closure.values()))

        # 3. 生长式上下文计算：每个因子消费 context，输出回填 context
        context = data.copy()
        # O 键与价格别名双向兼容：o_close ↔ close（C/F 可用任一口径读取）
        for o_key, legacy in {
            'o_close': 'close', 'o_open': 'open', 'o_high': 'high', 'o_low': 'low',
            'o_volume': 'volume', 'o_trade_num': 'trade_num',
            'o_gvn_trade_num': 'gvn_trade_num', 'o_tkn_trade_num': 'tkn_trade_num',
        }.items():
            if o_key not in context.columns and legacy in context.columns:
                context[o_key] = context[legacy]
            elif legacy not in context.columns and o_key in context.columns:
                context[legacy] = context[o_key]
        computed_names: List[str] = []
        for idx, factor in enumerate(sorted_factors):
            try:
                result_df = factor.calculate(context)
                for col in result_df.columns:
                    if result_df[col].notna().sum() > 0:
                        context[col] = result_df[col]
                    else:
                        # 静默失败可观测性：全 NaN 的输出列不回填 context，
                        # 下游依赖此列的因子会报"缺少必需的列"。此处显式告警，
                        # 暴露根因（上游因子全 NaN，常由数据量不足/rolling 窗口过大引起）。
                        print(f"[WARN] 因子 {factor.get_name()} 输出列 '{col}' 全 NaN，未回填 context"
                              f"（下游若依赖此列将报'缺少必需的列'，请检查数据量是否满足窗口要求）")
                computed_names.append(factor.get_name())
            except Exception as e:
                print(f"[WARN] 因子 {factor.get_name()} 计算失败: {e}")
            # 定期去碎片化：逐列赋值会令 DataFrame 高度碎片化（Alpha158 共 157 列时
            # 显著拖慢），每 30 个因子做一次 copy() 重组，将碎片控制在 30 列以内。
            # 数据内容不变，仅重组内部块布局。
            if (idx + 1) % 30 == 0:
                context = context.copy()

        return context, computed_names

    def validate_dependency_graph(self) -> bool:
        """
        校验依赖图完整性：所有 dependencies 引用已注册因子、无自依赖、无环。
        在 discover_factors() 末尾自动调用。

        Returns:
            True 表示通过校验
        """
        all_names = set(self._factors.keys())
        ok = True
        for f in self.get_all_factors():
            fname = f.get_name()
            for dep in f.get_meta().dependencies:
                if dep == fname:
                    print(f"[ERROR] 因子 '{fname}' 自依赖")
                    ok = False
                elif dep not in all_names:
                    print(f"[ERROR] 因子 '{fname}' 依赖未注册的因子 '{dep}'")
                    ok = False
        if ok:
            try:
                self.topo_sort(self.get_all_factors())
            except ValueError as e:
                print(f"[ERROR] {e}")
                ok = False
        # 分层守卫：C 不得依赖 F（F 可依赖 C/F）
        ok = self.validate_tier_rules() and ok
        return ok

    def validate_tier_rules(self) -> bool:
        """校验 O/C/F 分层约束：C 因子不得依赖 F 因子（F 内部可互相依赖）。"""
        ok = True
        for f in self.get_all_factors():
            meta = f.get_meta()
            if (meta.tier or 'C').upper() != 'C':
                continue
            for dep in meta.dependencies:
                dep_factor = self.get_factor(dep)
                if dep_factor is not None and (dep_factor.get_meta().tier or 'C').upper() == 'F':
                    print(f"[ERROR] 分层越界：C 因子 '{meta.name}' 依赖 F 因子 '{dep}'")
                    ok = False
        return ok

    def clear(self):
        """清空注册表（主要用于测试）"""
        self._factors.clear()
        self._factor_classes.clear()


# 全局注册表实例
_registry = FactorRegistry()


def register_factor(factor_class: Type[FactorBase]) -> Type[FactorBase]:
    """
    因子注册装饰器

    用法：
        @register_factor
        class Momentum20(FactorBase):
            META = FactorMeta(name='momentum_20', ...)
            def calculate(self, data):
                ...
    """
    return _registry.register(factor_class)


def get_registry() -> FactorRegistry:
    """获取全局因子注册表"""
    return _registry


# 并入 factors/ 的非因子子包（自动发现时跳过）：metrics 为评估指标库
_NON_FACTOR_CATEGORIES = {'metrics'}


def discover_factors(base_package: str = 'Factorsbase.factors') -> None:
    """
    自动发现并注册所有因子

    扫描指定包下的所有子模块，触发 @register_factor 装饰器执行

    Args:
        base_package: 要扫描的基础包名
    """
    try:
        package = importlib.import_module(base_package)
    except ImportError as e:
        print(f"[ERROR] 无法导入因子库包 {base_package}: {e}")
        return

    package_path = Path(package.__file__).parent

    # C 层单文件字典（Factorsbase/factors/c_factors.py）优先导入
    try:
        importlib.import_module(f"{base_package}.c_factors")
    except Exception as e:
        print(f"[WARN] 导入 C 层单文件失败: {e}")

    # 扫描所有类别子目录（当前仅 f/ 承载 F 层单因子脚本）
    for category_dir in sorted(package_path.iterdir()):
        if not category_dir.is_dir():
            continue
        if category_dir.name.startswith('_') or category_dir.name.startswith('.'):
            continue

        category = category_dir.name
        if category in _NON_FACTOR_CATEGORIES:
            continue
        category_package = f"{base_package}.{category}"

        # 扫描该类别目录下的所有 .py 文件
        try:
            category_mod = importlib.import_module(category_package)
        except ImportError:
            continue

        for importer, modname, ispkg in pkgutil.iter_modules(category_mod.__path__):
            full_modname = f"{category_package}.{modname}"
            try:
                importlib.import_module(full_modname)
            except Exception as e:
                print(f"[WARN] 导入因子模块 {full_modname} 失败: {e}")

    print(f"[OK] 因子库自动发现完成，共注册 {len(_registry.list_factor_names())} 个因子")
    # 校验依赖图：悬挂依赖、自依赖、环
    _registry.validate_dependency_graph()


# 首次导入时自动触发发现（延迟导入避免循环依赖）
def auto_discover():
    """触发自动发现（可被外部调用确保因子已注册）"""
    if len(_registry.list_factor_names()) == 0:
        discover_factors()
