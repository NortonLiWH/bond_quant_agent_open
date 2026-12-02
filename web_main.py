#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
债券量化分析 Agent - Web 界面启动入口

感知层双通道之一：与 agent_main.py（CLI 通道）并列的 Web 启动器。
启动后在本机浏览器打开 Streamlit 聊天界面，CLI 通道（python agent_main.py）不受影响，
两套界面可同时使用（共用同一个 Agent 引擎）。

使用方式：
    python web_main.py                  # 使用环境变量 DEEPSEEK_API_KEY 或 .env 文件
    python web_main.py --api-key sk-xxx # 直接传入 API Key
    python web_main.py --model deepseek-v4-pro  # 指定模型（重启生效）
    python web_main.py --port 8502      # 生产版端口（开发默认 8501）

说明：
- 启动时行为与 agent_main.py 一致：加载 .env → 清理 DM API 数据缓存
- 浏览器默认地址 http://localhost:8501（开发环境默认端口；生产版默认 8502，
  若端口被占用 Streamlit 会自动换端口，实际地址以控制台打印为准）
"""

import argparse
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

# 确保项目根目录在 path 中（用于 import agent_main 的启动辅助函数）
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def main():
    parser = argparse.ArgumentParser(
        description="债券量化分析 Agent - Web 界面（Streamlit）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法：
    python web_main.py                       # 从 .env / 环境变量读取 API Key
    python web_main.py --api-key sk-xxx      # 直接传入 API Key
    python web_main.py --model deepseek-v4-pro  # 指定模型（重启生效）
        """,
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="DeepSeek API Key（也可通过环境变量 DEEPSEEK_API_KEY 或 .env 设置）",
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
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Web 服务端口（开发默认 8501；生产版默认 8502）",
    )
    args = parser.parse_args()

    # 复用 agent_main 的启动辅助逻辑：加载 .env + 清理 DM API 缓存（与 CLI 通道行为一致）
    from agent_main import _load_env_file, _clear_cache_on_startup

    _load_env_file(project_root / ".env")
    _clear_cache_on_startup()

    # API Key 兜底：命令行 > 环境变量（.env 已注入）
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")

    # 通过环境变量把配置传给 Streamlit 子进程（web_app.py 读取 AGENT_* 变量）
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"  # 防 Windows GBK 控制台下 emoji/中文 print 报错
    env["AGENT_API_KEY"] = api_key or ""
    env["AGENT_MODEL"] = args.model
    env["AGENT_BASE_URL"] = args.base_url

    app_path = project_root / "bond_quant_agent" / "interaction" / "web_app.py"
    url = f"http://localhost:{args.port}"

    print("=" * 60)
    print("  债券量化分析 Agent v3.2.0 · Web 界面")
    print(f"  地址：{url}（端口被占用时以 Streamlit 控制台打印为准）")
    print(f"  模型：{args.model}")
    print("  CLI 通道不受影响：python agent_main.py 仍可正常使用")
    print("  停止服务：本窗口按 Ctrl+C")
    print("=" * 60)
    print()

    # 启动 Streamlit 服务（列表传参，规避项目路径含空格被截断的问题）
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(app_path),
         "--server.headless", "true", "--server.port", str(args.port)],
        cwd=str(project_root),
        env=env,
    )

    # headless 模式下自动打开浏览器（延迟 3 秒等服务就绪）
    threading.Timer(3.0, lambda: webbrowser.open(url)).start()

    try:
        proc.wait()
    except KeyboardInterrupt:
        print("\n[INFO] 正在停止 Web 服务...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("[INFO] Web 服务已停止。CLI 通道不受影响。")
        sys.exit(0)


if __name__ == "__main__":
    main()
