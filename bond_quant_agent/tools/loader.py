# -*- coding: utf-8 -*-
"""
工具自动发现加载器

扫描 tools/ 下所有子包，自动发现并注册 BaseTool 子类和 @tool 原生工具。

v2.1.0 更新：
- 改为 opt-in 扫描模式：仅扫描 __init__.py 中声明了 `_TOOLS_PKG = True` 的子目录
- 移除硬编码的 _SKIP_DIRS 黑名单，提升可维护性

v2.3.1 更新：
- 限定仅扫描 tools/ 下的工具子包，工作流入口与 StateGraph 不在此扫描范围内

v2.4.0 更新：
- 新增 discover_all_tools() 统一扫描 BaseTool + @tool，注册到同一 registry
- 保留 discover_and_load() / discover_native_tools() 向后兼容

扫描规则：
- 遍历 tools/ 下的子目录
- 仅扫描 __init__.py 中存在 `_TOOLS_PKG = True` 标记的目录
- 跳过 __init__.py / base.py / registry.py / loader.py
- 在每个标记目录中导入所有 .py 文件
- 找到继承 BaseTool 的类，实例化并注册到 registry
- 找到 @tool 装饰器产物，注册到 registry
"""

import importlib
import inspect
from pathlib import Path
from typing import Type

from bond_quant_agent.tools.base import BaseTool
from bond_quant_agent.tools.registry import ToolRegistry


# 不参与扫描的文件
_SKIP_FILES = {"__init__.py", "base.py", "registry.py", "loader.py"}


def _is_tool_class(obj) -> bool:
    """判断是否为 BaseTool 的具体子类（非抽象）"""
    return (
        inspect.isclass(obj)
        and issubclass(obj, BaseTool)
        and obj is not BaseTool
        and not inspect.isabstract(obj)
    )


def _instantiate_and_register(cls: Type[BaseTool], registry: ToolRegistry) -> bool:
    """实例化工具类并注册到 registry

    Args:
        cls: BaseTool 子类
        registry: 注册中心

    Returns:
        是否注册成功
    """
    try:
        instance = cls()

        # 启动时健康检查：跳过不可用的工具
        available, reason = instance.health_check()
        if not available:
            name = getattr(instance, 'name', cls.__name__)
            print(f"  [UNAVAILABLE] {name}：{reason}（跳过注册）")
            return False

        registry.register(instance)
        return True
    except Exception as e:
        print(f"  [WARN] 工具注册失败 {cls.__name__}: {e}")
        return False


def _is_opt_in_dir(subdir: Path, package_path: str) -> bool:
    """检查目录是否为 opt-in 扫描目录（__init__.py 中声明了 _TOOLS_PKG = True）"""
    init_file = subdir / "__init__.py"
    if not init_file.exists():
        return False
    try:
        subpkg = importlib.import_module(f"{package_path}.{subdir.name}")
    except Exception:
        return False
    return getattr(subpkg, "_TOOLS_PKG", False)


def discover_all_tools(
    registry: ToolRegistry,
    session_store=None,
    package_path: str = "bond_quant_agent.tools",
) -> int:
    """统一扫描 BaseTool 子类 + @tool 原生工具 + 工厂函数工具，全部注册到 registry

    扫描规则：
    1. 遍历 _TOOLS_PKG 标记的子目录
    2. 在每个目录中扫描所有 .py 文件
    3. 工厂函数（make_xxx 标注 _IS_TOOL_FACTORY=True）→ 用 session_store 调用，注册返回的 @tool
    4. BaseTool 子类 → 实例化后 registry.register()
    5. @tool 产物 → registry.register_native()（工厂版本已注册的会因重名跳过）

    工厂函数识别约定：
    - 函数名以 ``make_`` 开头
    - 函数对象标注 ``_IS_TOOL_FACTORY = True`` 属性
    - 接收 SessionStore 作为参数，返回 LangChain @tool 实例
    - 非 @tool 工厂（如 make_report_tool）不标注此属性，不受影响

    Args:
        registry: 工具注册中心
        session_store: SessionStore 实例（用于调用工厂函数；None 时跳过工厂扫描，向后兼容）
        package_path: 包名（默认 "bond_quant_agent.tools"）

    Returns:
        成功注册的工具数量
    """
    from langchain_core.tools import BaseTool as LCBaseTool

    tools_pkg = importlib.import_module(package_path)
    tools_dir = Path(tools_pkg.__path__[0])

    count = 0
    errors = []
    seen_names = set()

    for subdir in sorted(tools_dir.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith("_"):
            continue
        if not _is_opt_in_dir(subdir, package_path):
            continue

        for py_file in sorted(subdir.glob("*.py")):
            if py_file.name in _SKIP_FILES:
                continue

            module_name = f"{package_path}.{subdir.name}.{py_file.stem}"
            try:
                module = importlib.import_module(module_name)
            except Exception as e:
                errors.append(f"{module_name}: {e}")
                continue

            # 1. 优先扫描工厂函数（确保工厂版本先注册，模块级同名 @tool 因重名跳过）
            if session_store is not None:
                for attr_name in dir(module):
                    if attr_name.startswith("_") or not attr_name.startswith("make_"):
                        continue
                    obj = getattr(module, attr_name, None)
                    if not callable(obj) or not getattr(obj, "_IS_TOOL_FACTORY", False):
                        continue
                    try:
                        factory_tool = obj(session_store)
                        if isinstance(factory_tool, LCBaseTool) and factory_tool.name not in seen_names:
                            registry.register_native(factory_tool)
                            seen_names.add(factory_tool.name)
                            count += 1
                    except Exception as e:
                        errors.append(f"{module_name}.{attr_name}: {e}")

            # 2. 扫描 BaseTool 子类
            for attr_name, obj in inspect.getmembers(module, inspect.isclass):
                if _is_tool_class(obj) and obj.__module__ == module_name:
                    if _instantiate_and_register(obj, registry):
                        count += 1
                        seen_names.add(obj.meta.name)

            # 3. 扫描 @tool 原生工具（工厂版本已注册的会因 seen_names 跳过）
            for attr_name in dir(module):
                if attr_name.startswith("_"):
                    continue
                obj = getattr(module, attr_name)
                if isinstance(obj, LCBaseTool) and obj.name not in seen_names:
                    try:
                        registry.register_native(obj)
                        seen_names.add(obj.name)
                        count += 1
                    except ValueError as e:
                        errors.append(f"{module_name}.{attr_name}: {e}")

    if errors:
        print(f"  [WARN] 工具加载过程中有 {len(errors)} 个错误：")
        for err in errors:
            print(f"    - {err}")

    return count


def discover_and_load(registry: ToolRegistry, package_path: str = "bond_quant_agent.tools") -> int:
    """扫描 tools/ 下所有子包，自动发现并注册 BaseTool 子类（向后兼容）

    注意：新代码应使用 discover_all_tools() 统一扫描。
    本函数仅扫描 BaseTool 子类，不扫描 @tool 原生工具。
    """
    tools_pkg = importlib.import_module(package_path)
    tools_dir = Path(tools_pkg.__path__[0])

    count = 0
    errors = []

    for subdir in sorted(tools_dir.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith("_"):
            continue
        if not _is_opt_in_dir(subdir, package_path):
            continue

        for py_file in sorted(subdir.glob("*.py")):
            if py_file.name in _SKIP_FILES:
                continue

            module_name = f"{package_path}.{subdir.name}.{py_file.stem}"
            try:
                module = importlib.import_module(module_name)
            except Exception as e:
                errors.append(f"{module_name}: {e}")
                continue

            for name, obj in inspect.getmembers(module, inspect.isclass):
                if _is_tool_class(obj) and obj.__module__ == module_name:
                    if _instantiate_and_register(obj, registry):
                        count += 1

    if errors:
        print(f"  [WARN] 工具加载过程中有 {len(errors)} 个错误：")
        for err in errors:
            print(f"    - {err}")

    return count


def discover_native_tools(package_path: str = "bond_quant_agent.tools") -> list:
    """收集所有子包中声明的 LangChain 原生工具（向后兼容）

    注意：新代码应使用 discover_all_tools() 统一扫描。
    """
    from langchain_core.tools import BaseTool as LCBaseTool

    tools_pkg = importlib.import_module(package_path)
    tools_dir = Path(tools_pkg.__path__[0])

    native_tools = []
    seen_names = set()

    for subdir in sorted(tools_dir.iterdir()):
        if not subdir.is_dir() or subdir.name.startswith("_"):
            continue
        init_file = subdir / "__init__.py"
        if not init_file.exists():
            continue
        try:
            subpkg = importlib.import_module(f"{package_path}.{subdir.name}")
        except Exception:
            continue
        if not getattr(subpkg, "_TOOLS_PKG", False):
            continue

        for py_file in sorted(subdir.glob("*_native.py")):
            module_name = f"{package_path}.{subdir.name}.{py_file.stem}"
            try:
                module = importlib.import_module(module_name)
            except Exception:
                continue
            for attr_name in dir(module):
                if attr_name.startswith("_"):
                    continue
                obj = getattr(module, attr_name)
                if isinstance(obj, LCBaseTool) and obj.name not in seen_names:
                    native_tools.append(obj)
                    seen_names.add(obj.name)

    return native_tools
