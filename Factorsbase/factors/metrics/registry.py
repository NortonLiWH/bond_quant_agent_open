# -*- coding: utf-8 -*-
"""
指标注册表
"""

from typing import Dict, List, Optional, Type


class MetricRegistry:
    """指标注册表单例"""

    _instance = None
    _metrics: Dict[str, object] = {}  # name -> instance
    _metric_classes: Dict[str, Type] = {}  # name -> class

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def register(self, metric_class: Type) -> Type:
        """
        注册指标类

        Args:
            metric_class: MetricBase 子类

        Returns:
            原始类（便于作为装饰器使用）
        """
        meta = metric_class.get_meta()
        name = meta.name
        if name in self._metric_classes:
            print(f"[WARN] 指标 '{name}' 已注册，将被覆盖")
        self._metric_classes[name] = metric_class
        self._metrics[name] = metric_class()
        return metric_class

    def get_metric(self, name: str) -> Optional[object]:
        """获取指标实例"""
        return self._metrics.get(name)

    def get_all_metrics(self) -> List[object]:
        """获取所有已注册的指标实例"""
        return list(self._metrics.values())

    def get_enabled_metrics(self) -> List[object]:
        """获取所有默认启用的指标（enabled_by_default=True）"""
        return [m for m in self._metrics.values() if m.get_meta().enabled_by_default]

    def list_metric_names(self, enabled_only: bool = False) -> List[str]:
        """列出所有指标名称"""
        if enabled_only:
            return [m.get_name() for m in self.get_enabled_metrics()]
        return list(self._metric_classes.keys())

    def clear(self):
        """清空注册表（主要用于测试）"""
        self._metrics.clear()
        self._metric_classes.clear()


# 全局注册表实例
_registry = MetricRegistry()


def register_metric(metric_class: Type) -> Type:
    """
    指标注册装饰器

    用法：
        @register_metric
        class PearsonIC(MetricBase):
            META = MetricMeta(name='ic', ...)
            def evaluate(self, factor_values, target_returns):
                ...
    """
    return _registry.register(metric_class)


def get_registry() -> MetricRegistry:
    """获取全局指标注册表"""
    return _registry
