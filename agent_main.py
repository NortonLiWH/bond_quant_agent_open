#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
债券量化分析 Agent - 主启动入口

基于 LangChain / LangGraph 架构。
v2.0.0 架构升级：迁移至 bond_quant_agent 顶层包。

使用方式：
    python agent_main.py                  # 使用环境变量 DEEPSEEK_API_KEY 或 .env 文件
    python agent_main.py --api-key sk-xxx # 直接传入 API Key
    python agent_main.py --help           # 查看帮助

.env 文件格式（项目根目录）：
    DEEPSEEK_API_KEY=sk-xxx
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

# 抑制 requests 库的字符编码检测依赖警告（charset_normalizer 已装但版本兼容性问题）
warnings.filterwarnings("ignore", message="Unable to find acceptable character detection dependency")

# 抑制因子计算中「空值(NaN)参与运算」的 RuntimeWarning 家族（invalid value encountered in
# subtract/divide/dot 等）。空值传播是量化计算常规现象：Alpha158 因子回看期开头必然产生
# NaN，相关矩阵/减法等运算遇空值结果仍为空，后续 IC 评估会自动跳过空值，仅统计有效数据。
# 此类提示不影响计算正确性，只污染终端日志。按前缀匹配覆盖 numpy 全部运算变体
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message=r".*invalid value encountered.*",
)

# 确保项目根目录在 path 中
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def _load_env_file(env_path: Path) -> None:
    """从 .env 文件加载环境变量（不依赖 python-dotenv）"""
    if not env_path.exists():
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip("\"'").strip()
            if key:
                os.environ.setdefault(key, value)
    print(f"[INFO] 已加载环境变量文件: {env_path.name}")


def _clear_cache_on_startup() -> None:
    """启动时清理 DM API 数据缓存

    清理 temporal_data/raw/dm_api_cache/ 目录下的所有缓存 CSV 文件，
    确保每次重新运行 Agent 都从最新数据开始，避免使用过期缓存。
    """
    from bond_quant_agent.core.config import global_config

    cache_dir = global_config.DATA_RAW_DIR / 'dm_api_cache'
    if not cache_dir.exists():
        return

    count = 0
    for f in cache_dir.glob('*.csv'):
        try:
            f.unlink()
            count += 1
        except Exception as e:
            print(f"  [WARN] 删除缓存文件失败：{f.name}: {e}")

    if count > 0:
        print(f"[CACHE] 已清除 {count} 个 DM API 缓存文件")


def main():
    parser = argparse.ArgumentParser(
        description="债券量化分析 Agent - LangChain 驱动的智能量化平台",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法：
    # 使用环境变量中的 API Key
    export DEEPSEEK_API_KEY="sk-xxx"
    python agent_main.py

    # 直接传入 API Key
    python agent_main.py --api-key sk-xxx

    # 指定模型
    python agent_main.py --model deepseek-v4-pro
        """,
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="DeepSeek API Key（也可通过环境变量 DEEPSEEK_API_KEY 设置）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-flash",
        help="LLM 模型名称（默认：deepseek-flash，可选：deepseek-v4-pro）",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://api.deepseek.com",
        help="API 基础 URL（默认：https://api.deepseek.com）",
    )

    args = parser.parse_args()

    # 尝试从 .env 文件加载环境变量
    _load_env_file(project_root / ".env")

    # 如果命令行没传 api_key，尝试从环境变量读
    if not args.api_key:
        args.api_key = os.environ.get("DEEPSEEK_API_KEY")

    # 启动时格式化缓存
    _clear_cache_on_startup()

    # 导入 CLI
    from bond_quant_agent.interaction import BondAgentCLI

    # 创建并运行 CLI
    cli = BondAgentCLI(
        api_key=args.api_key,
        model=args.model,
        base_url=args.base_url,
    )

    print("=" * 60)
    print("  债券量化分析 Agent v3.2.0")
    print("  bond_quant_agent · LangChain / LangGraph · 智能工具调用")
    print("=" * 60)
    print()

    try:
        cli.run()
    except KeyboardInterrupt:
        print("\n\n[INFO] 用户中断，退出。")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] 运行异常：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
