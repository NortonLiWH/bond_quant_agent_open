# -*- coding: utf-8 -*-
"""
债券量化分析 Agent - Web 界面（Streamlit）

感知层双通道之一：与 interaction/cli.py 并列的 Web 交互界面。
由项目根 web_main.py 启动（配置经 AGENT_* 环境变量传入），也可手动启动：
    python -m streamlit run bond_quant_agent/interaction/web_app.py

会话模型（2026-11-18 运行架构）：
- Agent 实例经 st.cache_resource 缓存，服务生命周期内只构建一次
- 会话空间由「会话管理模块」管理：新建/删除/切换 + 会话要素保存
- 会话要素（历史上下文 / 缓存资源 / 会话状态）落 `Sessionbase/`，切换会话即恢复
  （页面消息存 st.session_state，每轮结束同步写入会话档案）

对接方式（不改 agent.py 一行）：
- 对话：调用 agent.chat(用户输入)，同步等待完整回复
- 过程展示：agent 内部的工具调用过程（🔧/📥/👁️）全部经 print() 走 stdout，
  后台线程用 redirect_stdout 捕获；实时片段（st.fragment，每秒自动重跑）把最新
  「思考过程」与正文增量刷新上屏——执行期间思考明细直接可见（与 CLI 端一致）；
  结束后思考过程保留在正文上方，形成「思考过程 + 正文」的最终版式
- 图表内嵌：从回复文本中提取 .png 绝对路径，文件存在则内嵌显示
"""

import html
import json
import os
import re
import sys
import threading
import time
import warnings
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import pandas as pd

# 屏蔽 requests 编码检测依赖警告（与 agent_main.py 同款，Web 子进程独立应用）
warnings.filterwarnings("ignore", message="Unable to find acceptable character detection dependency")

# 静音 Windows asyncio「客户端断连」噪声（无害但会刷启动终端）：
# 浏览器/预览连接被强制关闭时，asyncio 的 Proactor 传输在 _call_connection_lost 收尾阶段
# 对已重置的 socket 做 shutdown，抛 ConnectionResetError(WinError 10054)，经 asyncio 默认
# 异常处理器打到日志。这里只对 asyncio 日志加过滤器丢弃这一类记录，其余日志照常输出。
import logging as _logging


class _AsyncioConnResetFilter(_logging.Filter):
    """丢弃 asyncio 的「客户端断连」噪声记录（仅此一类）"""

    def filter(self, record) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001 - 取消息失败则放行
            return True
        return not ("_call_connection_lost" in msg or "WinError 10054" in msg)


_logging.getLogger("asyncio").addFilter(_AsyncioConnResetFilter())

# Streamlit 只把本脚本所在目录加入 sys.path，不含项目根（与 cli.py 同款处理）
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st

st.set_page_config(
    page_title="债券量化分析 Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 界面样式：侧边栏紧凑化 + 整体美化（卡片化气泡/渐变侧边栏/按钮动效/深色日志终端）
st.markdown(
    """
    <style>
    /* ===== 全局 ===== */
    /* 顶部留白 4rem：Streamlit 顶栏为悬浮固定，留白不足时欢迎区顶部会被顶栏遮挡 */
    .block-container {padding-top: 4rem; padding-bottom: 5rem;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    hr {border: none; border-top: 1px solid #e6ebf3;}
    ::-webkit-scrollbar {width: 8px; height: 8px;}
    ::-webkit-scrollbar-thumb {background: #c7d3e3; border-radius: 4px;}
    ::-webkit-scrollbar-thumb:hover {background: #a9bcd4;}

    /* ===== 侧边栏（紧凑：以小字号为主，保留默认结构间距防重叠） ===== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f7fafd 0%, #eef3f9 100%);
        border-right: 1px solid #e3e9f2;
        font-size: 0.86rem;
    }
    [data-testid="stSidebar"] .stMarkdown p {font-size: 0.86rem; margin-bottom: 0.1rem;}
    [data-testid="stSidebar"] pre {
        font-size: 0.75rem; line-height: 1.3;
        background: #0f172a !important; color: #d7e3f2;
        border-radius: 8px;
    }
    [data-testid="stSidebar"] h5 {font-size: 0.9rem !important; margin: 0.3rem 0 0.25rem 0;}
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {font-size: 1.05rem;}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {font-size: 0.74rem;}
    [data-testid="stSidebar"] [data-testid="stExpander"] {
        border: 1px solid #dde6f1; border-radius: 10px;
        background: rgba(255,255,255,0.65);
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary {font-size: 0.86rem;}
    [data-testid="stSidebar"] [data-testid="stExpander"] .stMarkdown p {font-size: 0.82rem;}
    [data-testid="stSidebar"] [data-testid="stButton"] button {font-size: 0.86rem;}
    [data-testid="stSidebar"] hr {margin: 0.4rem 0;}

    /* ===== 聊天气泡卡片化 ===== */
    [data-testid="stChatMessage"] {
        border: 1px solid #e6ebf3;
        border-radius: 14px;
        padding: 0.6rem 1rem;
        background: #ffffff;
        box-shadow: 0 1px 3px rgba(16,42,83,0.05);
        margin-bottom: 0.45rem;
    }

    /* ===== 顶部右上角会话操作图标栏（历史 / 新会话 / 重启 Agent）===== */
    /* 隐藏 Streamlit 自带 Deploy 按钮（本地服务无部署需求，避免与自定义图标栏抢位） */
    [data-testid="stAppDeployButton"] {display: none !important;}
    .st-key-top_actions {
        position: fixed; top: 0.42rem; right: 3.15rem; z-index: 999991;
        width: auto !important; background: transparent;
    }
    .st-key-top_actions [data-testid="stHorizontalBlock"] {
        gap: 0.12rem; align-items: center; width: auto; flex-wrap: nowrap;
    }
    .st-key-top_actions [data-testid="stColumn"] {
        width: auto !important; flex: 0 0 auto !important; min-width: 0 !important;
    }
    .st-key-top_actions [data-testid="stButton"] button,
    .st-key-top_actions [data-testid="stPopover"] button {
        width: 2.2rem; height: 2.2rem; min-height: 2.2rem;
        padding: 0 !important; border-radius: 9px;
        border: 1px solid transparent; background: transparent;
        color: #33475b; display: inline-flex; align-items: center; justify-content: center;
    }
    .st-key-top_actions [data-testid="stButton"] button:hover,
    .st-key-top_actions [data-testid="stPopover"] button:hover {
        background: #e8f1fb !important; border-color: #d4e3f3 !important;
        transform: none;
    }
    .st-key-top_actions [data-testid="stIconMaterial"] {font-size: 1.18rem;}
    /* 图标按钮：隐藏文字标签与弹层默认的下拉箭头，只留图标 */
    .st-key-top_actions [data-testid="stButton"] button [data-testid="stMarkdownContainer"],
    .st-key-top_actions [data-testid="stPopoverButton"] [data-testid="stMarkdownContainer"],
    .st-key-top_actions [data-testid="stPopoverButton"] div[aria-hidden="true"],
    .st-key-top_actions [data-testid="stPopoverButton"] svg[aria-hidden="true"] {display: none;}
    /* 历史会话弹层：加宽 + 限高滚动（弹层可能挂在 portal 下，用全局选择器兜底） */
    [data-testid="stPopoverBody"] {
        min-width: 348px; width: 348px; max-height: 70vh; overflow-y: auto;
    }

    /* ===== 按钮（示例指令 / 新会话）===== */
    [data-testid="stButton"] > button {
        border-radius: 10px;
        border: 1px solid #cfe0f3;
        background: linear-gradient(180deg, #ffffff, #f2f7fd);
        color: #17456e;
        font-weight: 500;
        transition: all 0.15s ease;
    }
    [data-testid="stButton"] > button:hover {
        border-color: #1b6dc1;
        background: #eaf3fd;
        transform: translateY(-1px);
    }
    [data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(180deg, #2f81d6, #1b6dc1);
        color: #ffffff; border: none;
    }

    /* ===== 执行状态与日志终端风 ===== */
    [data-testid="stStatus"] {border-radius: 10px;}
    .stStatus pre {background: #0f172a !important; color: #d7e3f2; border-radius: 8px;}

    /* ===== 报告表格紧凑化（全部 Markdown 表通用）===== */
    .stMarkdown table {font-size: 0.83rem; border-collapse: collapse;}
    .stMarkdown th, .stMarkdown td {padding: 0.3rem 0.65rem;}
    .stMarkdown tbody tr:nth-child(even) td {background: rgba(27,109,193,0.045);}

    /* ===== 全景表增强容器（_enhance_tables 生成）===== */
    .pano-wrap {max-height: 460px; overflow-y: auto; border: 1px solid #e6ebf3;
                border-radius: 10px; margin: 0.35rem 0; background: #ffffff;}
    .pano-wrap table {width: 100%;}
    .pano-wrap th {position: sticky; top: 0; background: #eef3fa; z-index: 1;
                   border-bottom: 2px solid #d7e3f2;}
    .pano-num {font-variant-numeric: tabular-nums; font-weight: 600;}
    .pano-flat td {color: #94a3b8; background: #f8fafc !important;}

    /* ===== 思考过程（_steps_to_html 生成）===== */
    .proc-tl {margin: 0.15rem 0 0.3rem 0;}
    .proc-item {position: relative; padding-left: 1.35rem; padding-bottom: 0.62rem;}
    .proc-item:last-child {padding-bottom: 0;}
    .proc-item::before {
        content: ""; position: absolute; left: 0.28rem; top: 0.95rem; bottom: 0;
        width: 1px; background: #e2e8f2;
    }
    .proc-item:last-child::before {display: none;}
    .proc-dot {
        position: absolute; left: 0; top: 0.42rem; width: 0.62rem; height: 0.62rem;
        border-radius: 50%; background: #cbd5e1; box-sizing: border-box;
        box-shadow: 0 0 0 1px #dbe3ee;
    }
    .proc-done .proc-dot {background: #1a9e6b; box-shadow: 0 0 0 1px #1a9e6b;}
    /* 去掉脉冲动画（2026-10-14）：每次元素重绘都会重启 CSS 动画，视觉上表现为
       「闪动/抽搐」——改为纯色点 + 状态标签表达「进行中」，静止无抖动 */
    .proc-active .proc-dot {background: #1b6dc1; box-shadow: 0 0 0 2px #cfe4f8;}
    .proc-failed .proc-dot {background: #d64541; box-shadow: 0 0 0 1px #d64541;}
    .proc-row {display: flex; align-items: flex-start; gap: 0.45rem;}
    .proc-icon {font-size: 0.9rem; line-height: 1.35rem;}
    .proc-main {flex: 1 1 auto; min-width: 0; display: flex; flex-direction: column;}
    .proc-title {font-size: 0.86rem; font-weight: 500; color: #17456e; line-height: 1.35rem;}
    .proc-sum {font-size: 0.76rem; color: #64748b; line-height: 1.15rem; word-break: break-word;}
    .proc-tag {
        flex: 0 0 auto; font-size: 0.7rem; line-height: 1.05rem; padding: 0 0.42rem;
        border-radius: 999px; border: 1px solid #dde6f1; color: #94a3b8; margin-top: 0.12rem;
    }
    .proc-done .proc-tag {color: #1a9e6b; border-color: #a9e0c8;}
    .proc-active .proc-tag {color: #17456e; border-color: #9ec6ea; background: #eef5fd;}
    .proc-failed .proc-tag {color: #d64541; border-color: #f0bcb8; background: #fdf2f1;}
    .proc-details {margin: 0.1rem 0 0.1rem 1.65rem;}
    .proc-details > summary {font-size: 0.74rem; color: #8fa3ba; cursor: pointer;}
    .proc-details > summary::-webkit-details-marker {display: none;}
    .proc-details > summary::before {content: "▸ ";}
    .proc-details[open] > summary::before {content: "▾ ";}
    .proc-details pre {
        margin: 0.25rem 0 0.4rem 0; padding: 0.45rem 0.6rem; font-size: 0.74rem;
        line-height: 1.55; background: #0f172a; color: #d7e3f2; border-radius: 8px;
        white-space: pre-wrap; word-break: break-word;
    }
    /* ===== 规划/思考正文·分行结构（取代单 <pre> 的「一大坨」，2026-10-20 用户定标）===== */
    .proc-line {white-space: pre-wrap; word-break: break-word; line-height: 1.7;
                font-size: 0.79rem; color: #33475b; margin: 0.12rem 0;}
    .proc-line.proc-label {font-weight: 600; color: #17456e; margin-top: 0.3rem;}
    .proc-gap {height: 0.32rem;}
    /* 实时视图（live=True）：思考明细直接可见、无 <details> 折叠——不含交互状态，
       片段每秒自动重跑不会重置任何展开状态。字号与行距放宽、块间留白加大，
       保证缩进层级与分行清晰可读（2026-10-14 可读性） */
    .proc-live {
        margin: 0.3rem 0 0.55rem 0; padding: 0.5rem 0.65rem; font-size: 0.78rem;
        line-height: 1.65; background: #f4f7fc; color: #33475b; border-radius: 8px;
        border: 1px solid #e4ecf6;
        white-space: pre-wrap; word-break: break-word;
    }
    .proc-empty {font-size: 0.82rem; color: #94a3b8;}

    /* ===== 右侧「对话导航」：按轮次跳转（2026-10-20 用户定标）===== */
    html, [data-testid="stMain"] {scroll-behavior: smooth;}
    .turn-nav {
        position: fixed; right: 14px; top: 5.2rem; width: 190px;
        max-height: calc(100vh - 11rem); overflow-y: auto;
        background: rgba(255,255,255,0.97);
        border: 1px solid #dbe3ee; border-radius: 12px;
        box-shadow: 0 8px 24px rgba(15,23,42,0.10);
        padding: 0.5rem 0.45rem; z-index: 60;
    }
    .turn-nav .tn-title {
        font-size: 0.72rem; color: #8fa3ba; padding: 0 0.32rem 0.35rem;
        display: flex; justify-content: space-between; gap: 0.35rem;
        border-bottom: 1px solid #eef3fa; margin-bottom: 0.3rem;
    }
    .turn-nav a.tn-item {
        display: block; font-size: 0.76rem; line-height: 1.35; color: #33475b;
        text-decoration: none; padding: 0.32rem 0.45rem; margin: 0.05rem 0;
        border-radius: 7px; border-left: 3px solid transparent;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .turn-nav a.tn-item:hover {
        background: #eef5fd; border-left-color: #1b6dc1; color: #17456e;
    }
    /* 轮次锚点：零高、跳转时留出顶部固定头高度 */
    .round-anchor {display: block; height: 0; scroll-margin-top: 5.5rem;}
    [data-testid="stMarkdownContainer"]:has(> .round-anchor) {margin: 0 !important;}
    /* 宽屏时为右侧导航预留空间，避免压住正文 */
    @media (min-width: 1180px) {
        [data-testid="stMainBlockContainer"] {padding-right: 224px;}
    }

    /* ===== 输入框 ===== */
    [data-testid="stBottom"] > div {border-radius: 14px;}

    /* ================= 视觉升级 v2（2026-10-26，用户定标） ================= */
    /* 设计方向：机构级债券研究终端——冷静的精确感。
       浅色画布 + 深海军蓝文字 + 单一金融蓝强调色 + 细发丝线 + 克制的层次阴影。
       保留既有功能选择器，本段仅做覆盖式视觉增强。 */
    :root {
      --bq-ink: #0F2438;
      --bq-body: #34485F;
      --bq-muted: #5F7489;
      --bq-faint: #7C90A6;
      --bq-line: #DFE8F3;
      --bq-line-strong: #C8D8E9;
      --bq-blue: #1B6DC1;
      --bq-blue-deep: #0F4E8C;
      --bq-blue-soft: #EAF3FC;
      --bq-teal: #0E9384;
      --bq-canvas: #F5F8FC;
      --bq-shadow-sm: 0 1px 2px rgba(15,36,56,.05);
      --bq-shadow-md: 0 8px 24px rgba(15,36,56,.07);
    }

    /* ---- 画布与排版 ---- */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei UI", "Microsoft YaHei", system-ui, sans-serif;
    }
    [data-testid="stAppViewContainer"] {
      background:
        radial-gradient(1100px 520px at 82% -12%, rgba(27,109,193,.09), transparent 62%),
        radial-gradient(900px 480px at 6% 108%, rgba(14,147,132,.055), transparent 60%),
        linear-gradient(rgba(15,36,56,.022) 1px, transparent 1px),
        linear-gradient(90deg, rgba(15,36,56,.022) 1px, transparent 1px),
        var(--bq-canvas);
      background-size: auto, auto, 34px 34px, 34px 34px, auto;
      color: var(--bq-body);
    }
    .block-container {
      max-width: 1200px; margin: 0 auto;
      padding-top: 4.6rem; padding-bottom: 7.5rem;
    }
    h1, h2, h3, h4, h5, h6 {color: var(--bq-ink); letter-spacing: -0.01em;}
    .stMarkdown p, .stMarkdown li {color: var(--bq-body);}
    hr {border-top: 1px solid var(--bq-line);}
    ::-webkit-scrollbar {width: 9px; height: 9px;}
    ::-webkit-scrollbar-thumb {
      background: #C6D5E5; border-radius: 999px;
      border: 2px solid transparent; background-clip: padding-box;
    }
    ::-webkit-scrollbar-thumb:hover {background: #A9BFD6; background-clip: padding-box;}
    :focus-visible {outline: 2px solid rgba(27,109,193,.45); outline-offset: 2px;}

    /* ---- 侧边栏 ---- */
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #FCFDFF 0%, #F3F7FB 100%);
      border-right: 1px solid var(--bq-line);
      font-size: .86rem;
    }
    [data-testid="stSidebarUserContent"] {padding-top: .35rem;}
    [data-testid="stSidebar"] .stMarkdown p {color: var(--bq-body); line-height: 1.55;}
    [data-testid="stSidebar"] h5 {color: var(--bq-ink); letter-spacing: 0;}
    [data-testid="stSidebar"] hr {margin: .9rem 0; border-color: var(--bq-line);}

    /* 品牌区（侧边栏顶部，替换原 emoji 标题） */
    .bq-brand {display: flex; align-items: center; gap: .6rem; padding: .1rem 0 .15rem;}
    .bq-brand-mark {
      width: 2rem; height: 2rem; flex: 0 0 auto;
      display: flex; align-items: center; justify-content: center;
      border-radius: 9px; color: #fff; font-weight: 700; font-size: .72rem;
      letter-spacing: .04em;
      background: linear-gradient(145deg, #2B7FD4, #0F4E8C);
      box-shadow: 0 4px 12px rgba(27,109,193,.28), inset 0 1px 0 rgba(255,255,255,.22);
    }
    .bq-brand-title {font-size: .94rem; font-weight: 650; color: var(--bq-ink); line-height: 1.25;}
    .bq-brand-sub {font-size: .58rem; letter-spacing: .16em; color: var(--bq-faint); margin-top: .1rem;}
    .bq-model-chip {
      display: inline-flex; align-items: center; gap: .38rem;
      margin: .55rem 0 .2rem; padding: .2rem .55rem;
      border: 1px solid var(--bq-line); border-radius: 999px;
      background: #fff; color: var(--bq-muted);
      font-size: .68rem; letter-spacing: .02em; box-shadow: var(--bq-shadow-sm);
    }
    .bq-model-chip .bq-dot {
      width: .42rem; height: .42rem; border-radius: 50%; background: var(--bq-teal);
      box-shadow: 0 0 0 3px rgba(14,147,132,.12);
    }
    .bq-mini-label {
      font-size: .62rem; letter-spacing: .14em; color: var(--bq-faint);
      text-transform: uppercase; margin: .3rem 0 .35rem;
    }

    /* 指标卡 */
    [data-testid="stSidebar"] [data-testid="stMetric"] {
      background: #fff;
      border: 1px solid var(--bq-line);
      border-radius: 12px;
      padding: .62rem .72rem .58rem;
      box-shadow: var(--bq-shadow-sm);
    }
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
      font-size: .66rem !important; color: var(--bq-muted) !important; letter-spacing: .03em;
    }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {
      font-size: 1.12rem; color: var(--bq-ink); font-weight: 650;
      font-variant-numeric: tabular-nums; line-height: 1.3;
    }

    /* 折叠栏目：白卡片 + 悬浮反馈 */
    [data-testid="stSidebar"] [data-testid="stExpander"] {
      border: 1px solid var(--bq-line);
      border-radius: 12px;
      background: rgba(255,255,255,.92);
      box-shadow: var(--bq-shadow-sm);
      overflow: hidden;
      transition: border-color .16s ease, box-shadow .16s ease;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"]:hover {
      border-color: var(--bq-line-strong); box-shadow: var(--bq-shadow-md);
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary {
      font-size: .82rem; font-weight: 550; color: var(--bq-ink); padding: .15rem .2rem;
    }
    [data-testid="stSidebar"] [data-testid="stExpanderDetails"] {padding-top: .2rem;}
    [data-testid="stSidebar"] [data-testid="stExpander"] .stMarkdown p {font-size: .79rem;}
    [data-testid="stSidebar"] [data-testid="stButton"] button {
      font-size: .82rem; border-radius: 9px; background: #fff; border-color: var(--bq-line);
    }

    /* ---- 聊天气泡 ---- */
    [data-testid="stChatMessage"] {
      border: 1px solid var(--bq-line);
      border-radius: 16px;
      padding: .95rem 1.15rem .85rem;
      background: #fff;
      box-shadow: var(--bq-shadow-sm);
      margin-bottom: .7rem;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
      background: linear-gradient(180deg, #F4FAFF 0%, #E9F3FD 100%);
      border-color: #CFE2F5;
      box-shadow: inset 3px 0 0 #BFD9F1, var(--bq-shadow-sm);
    }
    [data-testid="stChatMessageAvatarAssistant"],
    [data-testid="stChatMessageAvatarUser"] {
      background: #fff !important;
      border: 1px solid var(--bq-line);
      box-shadow: 0 2px 8px rgba(15,36,56,.06);
      border-radius: 10px !important;
    }
    [data-testid="stChatMessageContent"] {padding-left: .2rem;}

    /* ---- 顶部图标栏：精致化 ---- */
    .st-key-top_actions {top: .48rem; right: 3.2rem;}
    .st-key-top_actions [data-testid="stButton"] button,
    .st-key-top_actions [data-testid="stPopover"] button {
      width: 2.28rem; height: 2.28rem; min-height: 2.28rem;
      border-radius: 10px; color: var(--bq-muted);
      transition: background .16s ease, color .16s ease, border-color .16s ease;
    }
    .st-key-top_actions [data-testid="stButton"] button:hover,
    .st-key-top_actions [data-testid="stPopover"] button:hover {
      background: #fff !important; border-color: var(--bq-line) !important;
      color: var(--bq-blue) !important; box-shadow: var(--bq-shadow-sm);
    }

    /* ---- 欢迎英雄区 ---- */
    .bq-hero {
      position: relative; overflow: hidden;
      background:
        radial-gradient(760px 300px at 100% 0%, rgba(27,109,193,.10), transparent 62%),
        linear-gradient(150deg, #FFFFFF 0%, #F8FBFE 100%);
      border: 1px solid var(--bq-line);
      border-radius: 20px;
      padding: 1.6rem 1.75rem 1.45rem;
      box-shadow: var(--bq-shadow-md);
      margin-bottom: 1.1rem;
    }
    .bq-hero::after {
      content: ""; position: absolute; right: -72px; top: -86px;
      width: 250px; height: 250px; border-radius: 50%;
      border: 1px solid rgba(27,109,193,.13);
    }
    .bq-hero::before {
      content: ""; position: absolute; right: -24px; top: -38px;
      width: 150px; height: 150px; border-radius: 50%;
      border: 1px solid rgba(27,109,193,.09);
    }
    .bq-hero-head {display: flex; align-items: center; gap: .55rem; margin-bottom: .9rem;}
    .bq-hero-mark {
      width: 1.85rem; height: 1.85rem;
      display: inline-flex; align-items: center; justify-content: center;
      border-radius: 8px; color: #fff; font-size: .66rem; font-weight: 700; letter-spacing: .04em;
      background: linear-gradient(145deg, #2B7FD4, #0F4E8C);
      box-shadow: 0 4px 12px rgba(27,109,193,.25);
    }
    .bq-hero-kicker {font-size: .64rem; letter-spacing: .18em; color: #6E849B; font-weight: 600;}
    .bq-hero-title {
      font-size: 1.62rem; line-height: 1.35; font-weight: 700; color: var(--bq-ink);
      margin: 0 0 .45rem; letter-spacing: -.015em;
    }
    .bq-hero-title em {font-style: normal; color: var(--bq-blue-deep);}
    .bq-hero-sub {
      font-size: .9rem; line-height: 1.7; color: var(--bq-muted);
      margin: 0 0 1rem; max-width: 46rem;
    }
    .bq-hero-chips {display: flex; flex-wrap: wrap; gap: .42rem;}
    .bq-hero-chips span {
      font-size: .72rem; color: #3C5A78; background: #fff;
      border: 1px solid var(--bq-line); border-radius: 999px;
      padding: .24rem .62rem; box-shadow: var(--bq-shadow-sm);
    }
    .bq-example-label {
      display: flex; align-items: baseline; gap: .5rem;
      margin: .2rem 0 .55rem; font-size: .72rem; letter-spacing: .12em;
      color: var(--bq-muted); text-transform: uppercase;
    }
    .bq-example-label span {
      font-size: .72rem; letter-spacing: 0; text-transform: none; color: var(--bq-muted);
    }

    /* 示例指令卡 */
    .st-key-example_cards [data-testid="stHorizontalBlock"] {gap: .7rem;}
    .st-key-example_cards [data-testid="stButton"] button {
      min-height: 3.1rem;
      padding: .72rem .95rem;
      border-radius: 12px;
      background: #fff;
      border: 1px solid var(--bq-line);
      box-shadow: var(--bq-shadow-sm);
      color: var(--bq-ink);
      font-size: .86rem;
      font-weight: 500;
      display: flex;
      justify-content: flex-start;
      text-align: left !important;
      transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
    }
    .st-key-example_cards [data-testid="stButton"] button > div {
      flex: 1 1 auto; justify-content: flex-start !important; min-width: 0;
    }
    .st-key-example_cards [data-testid="stButton"] button > div > span {
      justify-content: flex-start !important; width: 100% !important;
    }
    .st-key-example_cards [data-testid="stButton"] button [data-testid="stMarkdownContainer"] {
      flex: 1 1 auto; min-width: 0;
    }
    .st-key-example_cards [data-testid="stButton"] button [data-testid="stMarkdownContainer"] p {
      text-align: left !important; width: 100%; margin: 0;
    }
    .st-key-example_cards [data-testid="stIconMaterial"] {
      color: var(--bq-blue); font-size: 1.05rem; margin-right: .5rem;
    }
    .st-key-example_cards [data-testid="stButton"] button::after {
      content: "→"; margin-left: auto; color: #A5B8CB; font-weight: 400;
      transition: color .16s ease, transform .16s ease;
    }
    .st-key-example_cards [data-testid="stButton"] button:hover {
      border-color: #A9C8E6; background: #fff;
      transform: translateY(-2px);
      box-shadow: 0 10px 24px rgba(15,36,56,.08);
    }
    .st-key-example_cards [data-testid="stButton"] button:hover::after {
      color: var(--bq-blue); transform: translateX(2px);
    }

    /* ---- 通用按钮 ---- */
    [data-testid="stButton"] > button {
      border-radius: 10px;
      border: 1px solid var(--bq-line);
      background: #fff;
      color: var(--bq-ink);
      font-weight: 500;
      box-shadow: var(--bq-shadow-sm);
      transition: background .16s ease, border-color .16s ease, box-shadow .16s ease, transform .16s ease;
    }
    [data-testid="stButton"] > button:hover {
      border-color: #A9C8E6; background: #F6FAFE; color: var(--bq-blue-deep);
      box-shadow: 0 6px 16px rgba(15,36,56,.07);
    }
    [data-testid="stButton"] > button[kind="primary"] {
      background: linear-gradient(180deg, #2B7FD4, #1761AE);
      border: 1px solid #1761AE; color: #fff;
      box-shadow: 0 6px 16px rgba(27,109,193,.25);
    }

    /* ---- 执行面板 ---- */
    [data-testid="stStatus"] {
      border: 1px solid var(--bq-line);
      border-radius: 12px;
      background: #FBFDFF;
      box-shadow: var(--bq-shadow-sm);
    }
    [data-testid="stStatus"] summary {font-weight: 600; color: var(--bq-ink);}
    [data-testid="stStatus"] pre {background: #0E1B2B !important; color: #D6E3F2; border-radius: 9px;}
    .st-key-stop_row button {
      color: #B42318 !important;
      border-color: #F1C7C2 !important;
      background: #FFF8F7 !important;
    }
    .st-key-stop_row button:hover {
      background: #FDF0EE !important; border-color: #E7A79F !important;
      box-shadow: 0 6px 16px rgba(180,35,24,.10);
    }

    /* ---- 输入区 ---- */
    [data-testid="stBottom"] {
      background: linear-gradient(180deg, rgba(245,248,252,0), rgba(245,248,252,.94) 42%, var(--bq-canvas) 100%);
    }
    [data-testid="stBottomBlockContainer"] {
      max-width: 1200px; margin: 0 auto;
      padding: .8rem 0 1.15rem;
    }
    [data-testid="stChatInput"] {
      background: #fff;
      border: 1px solid #D6E3F1;
      border-radius: 18px;
      box-shadow: 0 14px 36px rgba(15,36,56,.10), 0 1px 2px rgba(15,36,56,.05);
      transition: border-color .18s ease, box-shadow .18s ease;
    }
    [data-testid="stChatInput"]:focus-within {
      border-color: #8DB8E2;
      box-shadow: 0 0 0 4px rgba(27,109,193,.10), 0 14px 36px rgba(15,36,56,.10);
    }
    [data-testid="stChatInputTextArea"] {
      font-size: .92rem; padding: .95rem 1.05rem; color: var(--bq-ink);
    }
    [data-testid="stChatInputTextArea"]::placeholder {color: var(--bq-faint);}
    [data-testid="stChatInputSubmitButton"] {
      background: linear-gradient(180deg, #2B7FD4, #1761AE) !important;
      color: #fff !important;
      border-radius: 11px !important;
      box-shadow: 0 4px 12px rgba(27,109,193,.28) !important;
      transition: transform .16s ease, box-shadow .16s ease;
    }
    [data-testid="stChatInputSubmitButton"]:hover {
      transform: translateY(-1px);
      box-shadow: 0 6px 16px rgba(27,109,193,.35) !important;
    }

    /* ---- 右侧对话导航 ---- */
    .turn-nav {
      background: rgba(255,255,255,.96);
      border: 1px solid var(--bq-line);
      border-radius: 14px;
      box-shadow: var(--bq-shadow-md);
      padding: .55rem .45rem;
      backdrop-filter: blur(8px);
    }
    .turn-nav .tn-title {color: var(--bq-faint); border-bottom-color: var(--bq-line);}
    .turn-nav a.tn-item {color: var(--bq-body); border-radius: 8px;}
    .turn-nav a.tn-item:hover {
      background: var(--bq-blue-soft); border-left-color: var(--bq-blue); color: var(--bq-blue-deep);
    }

    /* ---- 表格 ---- */
    .stMarkdown table {font-size: .82rem;}
    .stMarkdown th {
      background: #F1F6FC; color: var(--bq-ink); font-weight: 600;
      border-bottom: 1px solid var(--bq-line-strong) !important;
    }
    .stMarkdown td {border-bottom: 1px solid #EDF2F8 !important;}
    .stMarkdown tbody tr:hover td {background: #F7FAFE;}
    .pano-wrap {border-color: var(--bq-line); box-shadow: var(--bq-shadow-sm);}
    .pano-wrap th {background: #F1F6FC; border-bottom-color: var(--bq-line-strong);}

    /* ---- 动效与可访问性 ---- */
    @media (max-width: 720px) {
      .bq-hero {padding: 1.25rem 1.2rem 1.15rem; border-radius: 16px;}
      .bq-hero-title {font-size: 1.35rem;}
      .bq-hero-sub {font-size: .86rem;}
      .st-key-example_cards [data-testid="stHorizontalBlock"] {flex-wrap: wrap;}
      .st-key-example_cards [data-testid="stColumn"] {
        flex: 1 1 100% !important; min-width: 100% !important;
      }
    }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {transition: none !important; animation: none !important;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- Agent 构建 ----------------


@st.cache_resource(show_spinner="Agent 初始化中（工具发现 + 工作流构建，约数秒）...")
def build_agent():
    """构建并缓存 Agent 实例（服务生命周期内只执行一次）

    组装方式与 cli.py setup() 完全一致：ToolRegistry → AgentConfig → 组合根 build。
    配置来源：web_main.py 写入的 AGENT_* 环境变量（AGENT_API_KEY 兜底 DEEPSEEK_API_KEY）。

    构建期间的输出经 redirect_stdout 收进缓冲（不上屏、不再对外展示），返回 agent 实例。
    """
    from bond_quant_agent.llm_engine.composition_root import AgentCompositionRoot
    from bond_quant_agent.llm_engine.config import AgentConfig
    from bond_quant_agent.tools.registry import ToolRegistry

    api_key = os.environ.get("AGENT_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or ""
    model = os.environ.get("AGENT_MODEL", "deepseek-flash")
    base_url = os.environ.get("AGENT_BASE_URL", "https://api.deepseek.com")

    if not api_key:
        raise RuntimeError(
            "未找到 DeepSeek API Key。请将 DEEPSEEK_API_KEY 写入项目根 .env 文件后重启 web_main.py，"
            "或运行：python web_main.py --api-key sk-xxx"
        )

    registry = ToolRegistry()
    config = AgentConfig(api_key=api_key, model=model, base_url=base_url)
    with redirect_stdout(_Tee()):  # 构建输出收进丢弃缓冲，不上屏
        agent = AgentCompositionRoot.build(config, registry=registry)
    return agent


# ---------------- 过程输出捕获 ----------------


class _Tee:
    """线程安全的输出收集器：redirect_stdout 的目标，收集全部 print 内容

    line_sink（可选）：每凑齐一行完整输出（遇换行符）回调一次，用于会话日志
    逐行落盘；空白行不回调。收集与回调共用同一把锁，保证行序与输出一致。
    """

    def __init__(self, line_sink=None):
        self._parts = []
        self._lock = threading.Lock()
        self._line_sink = line_sink
        self._tail = ""  # 未凑齐整行的残段

    def write(self, s):
        with self._lock:
            self._parts.append(s)
            if self._line_sink is not None:
                self._tail += s
                while "\n" in self._tail:
                    line, self._tail = self._tail.split("\n", 1)
                    if line.strip():
                        self._line_sink(line.rstrip())
        return len(s)

    def flush_sink(self):
        """把未以换行结尾的残段作为最后一行交给 sink（轮次结束时调用兜底）"""
        with self._lock:
            if self._line_sink is not None and self._tail.strip():
                self._line_sink(self._tail.rstrip())
            self._tail = ""

    def flush(self):
        pass

    def getvalue(self):
        with self._lock:
            return "".join(self._parts)


# ---------------- 思考过程解析：原始日志流 → 思考过程步骤 ----------------
# 目的：把 agent.py / 工具 / 工作流 print 的原始日志，翻译成「人看的思考过程」
#  ① 分级：按 emoji/标签前缀判定每一行属于 规划/思考/知识/报告流程/工具/工作流/费用
#  ② 聚合：Action + Input 合成一步、Observation 挂为其结果、低层节点行归拢
#     （并行调用时未归类行归「最近发起且未收到 Observation」的步骤，防旧步骤截走）
#  ③ 分离：实时视图（live=True）思考明细全部直接可见（与 CLI 端一致，无折叠交互）；
#     历史版式规划/思考正文默认展开，计算细节（SessionStore 写入、NaN 填充、
#     因子注册…）折叠进细节区默认收起
# 不改 agent.py / 工作流 / CLI 一行：解析只作用于已有 stdout 文本。

# 工具名 → 中文语义（展示用；未收录回退原工具名）
_TOOL_LABELS = {
    "get_current_time": "获取当前时间",
    "query_domain_knowledge": "查询领域知识",
    "query_decision_logic": "查询决策逻辑",
    "query_analysis_history": "查询历史分析",
    "run_technical_analysis": "日度技术分析",
    "run_futures_technical_analysis": "期货技术分析",
    "run_intraday_analysis": "日内走势分析",
    "run_futures_intraday_analysis": "期货日内走势分析",
    "run_factor_analysis": "因子分析",
    "run_factor_combo": "组合因子",
    "run_ml": "机器学习全链",
    "review_report": "报告审阅定稿",
    "factor_memory": "数据库·因子记忆",
    "plot_chart": "绘制图表",
    "manage_memory": "长期记忆管理",
    "factor_lifecycle": "因子组合管理",
    "model_store": "模型库/模型组管理",
    "manage_analysis_data": "分析数据管理",
}

# 工作流类工具（run_*）：其内部 [StateGraph]/[OK] 行归拢到该步骤细节区
_WORKFLOW_TOOLS = {
    "run_technical_analysis", "run_futures_technical_analysis", "run_intraday_analysis",
    "run_factor_analysis", "run_factor_combo", "run_ml",
}

# 步骤类型 → 图标
_KIND_ICONS = {
    "plan": "📋", "thought": "💭",
    "tool": "🔧", "workflow": "⚙️", "review": "🔍", "other": "▫️",
    # 过程可见性扩展（2026-10-14，用户定标）：知识/准则层注入、报告生成流程、
    # API 费用三类行独立成行直接可见，不再埋进工具步骤的折叠详情区
    "knowledge": "🧠", "report": "📄", "cost": "💰",
}
_STEP_STATUS_LABEL = {"running": "进行中", "done": "完成", "failed": "失败"}

# 计算细节判据（命中即归入细节区，不进主视图摘要）
_NOISE_MARKERS = (
    "SessionStore", "列前向填充", "[COMBO]",
    "因子库自动发现完成", "已添加",
)
_NOISE_PREFIXES = ("[INFO]",)


def _summarize_tool_args(buf_lines) -> str:
    """把 Action Input 的 JSON 文本压成一行关键参数摘要（解析失败返回空串）"""
    try:
        data = json.loads("\n".join(buf_lines))
    except Exception:
        return ""  # 流式中途 JSON 尚不完整：下一轮轮询再取
    if not isinstance(data, dict):
        return ""
    parts = [f"{k}={v}" for k, v in data.items() if isinstance(v, (str, int, float, bool))]
    return " · ".join(parts[:4])


def _is_computation_detail(line: str) -> bool:
    """判断一行是否属于「计算的具体」（管道细节），供折叠而非主视图展示

    先去除缩进再判定：思考过程明细保留原始缩进（层级可见），[INFO] 类前缀
    在带缩进时也应被识别为管道噪声。
    """
    s = (line or "").strip()
    return s.startswith(_NOISE_PREFIXES) or any(m in s for m in _NOISE_MARKERS)


def _fmt_dur(sec: float) -> str:
    """秒数 → 紧凑时长文案（<1 分钟 '42s'，否则 '3m05s'）"""
    s = int(round(sec))
    return f"{s}s" if s < 60 else f"{s // 60}m{s % 60:02d}s"


_STEP_CLOCK = {}  # 步骤计时（每次任务启动时清空）：key → {"t0": 首见时间, "end": 状态落定时间}


def _step_dur(idx: int, title: str, status: str):
    """步骤耗时：首次出现记起点、done/failed 落定时冻结（轮询 1 秒粒度）。

    总时长不足 1 秒的快步骤返回 None（显示 0s 无意义）。"""
    now = time.time()
    rec = _STEP_CLOCK.setdefault(f"{idx}|{title}", {"t0": now, "end": None})
    if rec["end"] is None and status in ("done", "failed"):
        rec["end"] = now
    dur = (rec["end"] or now) - rec["t0"]
    return dur if dur >= 1 else None


def _build_process_steps(raw: str, finalize: bool = False) -> list:
    """原始过程日志 → 思考过程步骤列表（每步：kind / title / summary / status / details）

    finalize=True 用于任务收尾：把仍标记「进行中」的末步补为「完成」。
    """
    steps = []

    def new_step(kind, title, summary="", tool=None):
        steps.append({"kind": kind, "title": title, "summary": summary,
                      "status": "running", "details": [], "tool": tool})
        return steps[-1]

    def current():
        if not steps:
            new_step("other", "执行日志")
        return steps[-1]

    in_json = False
    json_buf = []
    json_step = None
    tool_index = {}  # 工具名 → 步骤下标（模型可并行发起多个工具调用，结果需按名回挂）
    pending_idx = []  # 已发起 Action、尚未收到 Observation 的步骤下标：并行调用时未归类行
                      #   应归「最近发起且仍在执行」的那个，避免被先返回结果的旧步骤截走
    active = None    # 当前活跃步骤：缩进细节行（返回预览等）归属它

    def target():
        return active if active is not None else current()

    for raw_line in (raw or "").split("\n"):
        line = raw_line.rstrip()
        if not line.strip():
            continue

        # ① Action Input 的 JSON 块（跨多行）：整块吞掉 → 压成一行参数摘要
        if in_json:
            json_buf.append(line)
            if line.strip() == "}":
                in_json = False
                if json_step is not None:
                    json_step["summary"] = _summarize_tool_args(json_buf)
                json_buf = []
            continue

        if line.startswith("📥 Action Input:"):
            payload = line[len("📥 Action Input:"):].strip()
            json_step = target()
            if payload.endswith("}"):
                json_step["summary"] = _summarize_tool_args([payload])
            else:
                in_json = True
                json_buf = [payload]
            continue

        # ② 缩进行（3 空格起）：规划正文 / 返回预览 / 错误详情 → 归入活跃步骤细节
        if line.startswith("   "):
            stripped = line.strip()
            # 工具返回预览提升为主行摘要（直接可见，不再埋进折叠详情）——2026-10-14
            if stripped.startswith("📄 返回预览"):
                if target()["summary"]:  # 原参数摘要降级进折叠详情，腾出主行给返回预览
                    target()["details"].insert(0, target()["summary"])
                target()["summary"] = stripped[:160]
            else:
                # 保留原始缩进（分行层级可见：推理 / 步骤 / 子项各自缩进，与 CLI 端一致）
                # ——2026-10-14 可读性：不再 strip，避免所有明细齐平左顶格
                target()["details"].append(line.rstrip())
            continue

        # ③ 强前缀分类
        if line.startswith("📋 触发规划"):
            active = new_step("plan", line.replace("📋", "", 1).strip())
        elif line.startswith("🧭"):
            if steps and steps[-1]["kind"] == "plan":
                active = steps[-1]
            else:
                active = new_step("plan", "规划思考")
            active["details"].append(line.strip())
        elif line.startswith("💭"):
            active = new_step("thought", line.replace("💭", "", 1).strip()[:160])
        elif line.startswith("🔧 Action:"):
            tool = line.split(":", 1)[1].strip()
            if tool == "review_report":
                kind = "review"
            elif tool in _WORKFLOW_TOOLS:
                kind = "workflow"
            else:
                kind = "tool"
            label = _TOOL_LABELS.get(tool)
            active = new_step(kind, f"{label} · {tool}" if label else tool, tool=tool)
            tool_index[tool] = len(steps) - 1
            pending_idx.append(len(steps) - 1)
        elif line.startswith("👁️ Observation"):
            # 结果按「(工具名)」回挂到对应步骤：并行调用时结果晚于后续 Action 到达
            m = re.match(r"👁️ Observation\s*\(([^)]*)\)", line)
            idx = tool_index.get((m.group(1).strip() if m else ""), len(steps) - 1)
            if idx in pending_idx:
                pending_idx.remove(idx)
            active = steps[idx] if 0 <= idx < len(steps) else current()
            active["status"] = "failed" if "失败" in line else "done"
            active["details"].append(line.strip())
        elif line.startswith("🧠"):
            # 知识层/准则层注入标记：独立成行（用户要看到记忆层注入全过程）——2026-10-14
            active = new_step("knowledge", line.replace("🧠", "", 1).strip()[:160])
        elif line.startswith("[报告流程]"):
            # 报告生成/审阅流程节点：独立成行（草稿/审阅耗时可见）——2026-10-14
            active = new_step("report", line.replace("[报告流程]", "", 1).strip()[:160])
        elif line.startswith("[API费用]"):
            # 费用行：独立成行（不再按计算细节隐藏）——2026-10-14
            active = new_step("cost", line.strip()[:160])
        else:
            # [StateGraph] 节点 / [OK] 里程碑 / 其余：归「最近未完结的工具步骤」
            #   （并行调用时后发起的 Action 正在执行，其内部 print 应归它；无未完结工具时
            #   回落到活跃/当前步骤）
            step = steps[pending_idx[-1]] if pending_idx else target()
            if not step["summary"] and not step["details"] and not _is_computation_detail(line):
                step["summary"] = line.strip()[:160]
            step["details"].append(line.strip())

    # 状态收尾：后面已出现新步骤的「进行中」步骤，视为已完成
    for i in range(len(steps) - 1):
        if steps[i]["status"] == "running":
            steps[i]["status"] = "done"
    if finalize:
        for s in steps:
            if s["status"] == "running":
                s["status"] = "done"
    # 耗时标注：按步骤序号挂时长（_step_dur 首见记起点、落定冻结）
    for i, s in enumerate(steps):
        s["elapsed"] = _step_dur(i, s["title"], s["status"])
    return steps


def _render_brain_lines(detail_lines) -> str:
    """规划/思考正文 → 分行结构（每行独立成块 + 保留缩进层级 + 段标加粗）

    取代把整块塞进单个 <pre> 的「一大坨」写法（2026-10-20 用户定标：规划保留步骤卡，
    卡内内容要分行）。要点：
    - 每一条明细各自成一个 <div>，行与行之间天然断行（不依赖 pre 的换行保留）；
    - 前导空格转成左缩进（0.5rem/格）表达层级（推理/步骤/子项各自缩进，与 CLI 端一致）；
    - 以「：」结尾的短行（如 🧭 规划思考…: / 推理： / 步骤：）判为段标、加粗；
    - 空行转成留白（分段）。
    """
    rows = []
    for d in detail_lines:
        s = (d or "").rstrip()
        if not s.strip():
            rows.append('<div class="proc-gap"></div>')
            continue
        indent = len(s) - len(s.lstrip(" "))
        text = s.strip()
        is_label = text.endswith(("：", ":")) and len(text) <= 40
        cls = "proc-line proc-label" if is_label else "proc-line"
        rows.append(
            f'<div class="{cls}" style="margin-left:{indent * 0.5:.2f}rem;">'
            f"{html.escape(text)}</div>"
        )
    return "".join(rows)


def _steps_to_html(steps: list, live: bool = False) -> str:
    """思考过程步骤列表 → 思考过程 HTML（Streamlit 原生渲染）

    live=True（执行期间实时视图）：思考明细**全部直接可见、无 <details> 折叠**——
    与 CLI 端逐行输出一致；视图内不含任何交互元素，片段每秒自动重跑不会重置展开状态。
    live=False（历史消息版式）：折叠区差异化——规划/思考正文默认展开（「思考详情」），
    工具/工作流/审阅的管道细节默认折叠（对应「展示思考与操作步骤、隐藏具体计算」）。
    """
    if not steps:
        return '<div class="proc-empty">（等待 Agent 输出...）</div>'
    rows = []
    for s in steps:
        icon = _KIND_ICONS.get(s["kind"], "•")
        cls = {"running": "proc-active", "done": "proc-done", "failed": "proc-failed"}.get(s["status"], "")
        tag = _STEP_STATUS_LABEL.get(s["status"], "")
        if s.get("elapsed") is not None:  # 状态标签追加耗时（<1 秒的快步骤不显示）
            tag = f"{tag} · {_fmt_dur(s['elapsed'])}" if tag else _fmt_dur(s["elapsed"])
        head = (
            f'<div class="proc-row">'
            f'<span class="proc-icon">{icon}</span>'
            f'<span class="proc-main"><span class="proc-title">{html.escape(s["title"])}</span>'
            + (f'<span class="proc-sum">{html.escape(s["summary"])}</span>' if s["summary"] else "")
            + f'</span><span class="proc-tag">{tag}</span></div>'
        )
        detail = ""
        if s["details"]:
            if s["kind"] in ("plan", "thought"):
                # 规划/思考正文：分行结构（每行独立成块 + 保留缩进），卡内内容**默认折叠**
                # （2026-10-20 用户定标：不再默认展开，回看/实时两处一致折叠）
                n = len(s["details"])
                lines = (s["details"] if not live
                         else [d for d in s["details"] if not _is_computation_detail(d)])
                brain = _render_brain_lines(lines)
                detail = (f'<details class="proc-details">'
                          f'<summary>思考详情（{n} 行）</summary>{brain}</details>')
            elif live:
                # 实时视图：明细直接可见（屏蔽低层管道噪声），无折叠、无交互状态
                shown = [d for d in s["details"] if not _is_computation_detail(d)]
                body_live = "\n".join(shown)
                if body_live:
                    detail = f'<pre class="proc-live">{html.escape(body_live)}</pre>'
            else:
                body = html.escape("\n".join(s["details"]))
                fold_label = f"计算细节（{len(s['details'])} 行）"
                detail = (
                    f'<details class="proc-details"><summary>{fold_label}</summary>'
                    f"<pre>{body}</pre></details>"
                )
        rows.append(f'<div class="proc-item {cls}"><span class="proc-dot"></span>{head}{detail}</div>')
    return '<div class="proc-tl">' + "".join(rows) + "</div>"


# ---------------- 会话日志（文件存档 + 终端实时镜像：按天一个 JSONL，只追加不修改） ----------------

_CHAT_LOG_LOCK = threading.Lock()  # 主线程（提问/收尾）与后台线程（过程流水）共用


def _console_echo(rec: dict) -> None:
    """把一条日志记录镜像到启动终端（运行视图）。

    必须写 sys.__stdout__（进程启动时的真实控制台）而非 sys.stdout：_run_chat
    执行期间 redirect_stdout 把 sys.stdout 换成了页面收集器 _Tee，普通 print
    会让过程行再次进入收集器→再次触发 line_sink→无限回环；__stdout__ 不受
    redirect 影响。Windows 真控制台原生支持中文/emoji；输出被重定向到文件等
    场景编码降级为 GBK 时，不可编码字符用 _replace 兜底，控制台不可用则静默。
    """
    out = sys.__stdout__
    if out is None:
        return
    ts = rec["ts"][11:19]  # HH:MM:SS
    t = rec["type"]
    if t == "process":
        line = f"[{ts}] {rec['text']}"
    elif t == "message":
        line = f"\n[{ts}] 💬 用户提问：{rec['content']}"
    elif t == "final":
        # 费用/轮次允许缺省：循环自动轮次等的 final 记录可能不带这两项，
        # 缺省时显示 "--"，任何记录都不得让终端镜像抛异常（终端只是旁路视图）
        cost = rec.get("cost")
        rounds = rec.get("rounds")
        fee = f"费用 ¥{cost:.4f}" if isinstance(cost, (int, float)) else "费用 --"
        rnd = f"轮次 {rounds}" if rounds is not None else "轮次 --"
        line = (f"[{ts}] ✅ 回复完成（开始 {rec.get('started_at', '--:--:--')} / "
                f"{fee} / {rnd}）"
                f"\n{'-' * 60}\n{rec['content']}\n{'-' * 60}")
    elif t == "error":
        line = f"[{ts}] ⚠️ 执行出错：{rec['error']}"
    elif t == "stop_request":
        line = f"[{ts}] ⏹ 用户在界面点击了停止按钮"
    elif t == "cancelled":
        line = (f"[{ts}] ⏹ 本轮已停止（开始 {rec.get('started_at', '--:--:--')} / "
                f"耗时 {rec.get('elapsed', '?')} 秒），未产出报告")
    else:  # lifecycle
        line = f"[{ts}] 🚀 {rec['event']}（{rec['session']}）"
    try:
        print(line, file=out, flush=True)
    except UnicodeEncodeError:
        enc = out.encoding or "utf-8"
        print(line.encode(enc, "replace").decode(enc), file=out, flush=True)
    except Exception:
        pass  # 控制台不可用时静默跳过，页面与日志文件不受影响


def _chat_log(session: str, role: str, type_: str, mirror: bool = True, **fields) -> None:
    """向 Database/chat_history/chat_YYYYMMDD.jsonl 追加一行 JSON 日志，
    并同步镜像一份到启动终端（文件=存档视图，终端=运行视图，同一出口两份输出）。

    字段约定：ts 时间戳 / session 会话 ID / role（user|assistant|system）/
    type（lifecycle|message|process|final|error|stop_request|cancelled|loop_*）+
    各类型自有字段。每行独立 JSON（ensure_ascii=False 保中文可读），支持事后翻查/检索/回放。

    mirror=False：只写文件、不镜像终端（供循环模块 log_sink 使用——循环的终端视图已由
    调度器 `_safe_print` 独立产生，若此处再镜像会重复打印同一行）。
    """
    rec = {"ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "session": session, "role": role, "type": type_, **fields}
    log_dir = os.path.join(str(project_root), "Database", "chat_history")
    path = os.path.join(log_dir, f"chat_{datetime.now():%Y%m%d}.jsonl")
    with _CHAT_LOG_LOCK:
        os.makedirs(log_dir, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if mirror:
        _console_echo(rec)


def _live_log(holder) -> str:
    """过程日志实时读数：后台输出缓冲优先（执行期间逐秒增长），线程结束后的快照兜底。

    修复（2026-10-13）：holder["log"] 原先只在线程结束的 finally 里赋值，执行期间
    页面轮询读到的一直是空串，思考过程全程空白（规划思考发生时上不了屏）。
    """
    buf = holder.get("buf")
    return buf.getvalue() if buf is not None else holder.get("log", "")


# 孤轮登记：用户点停止后，若后台线程正卡在不可即时打断的步骤（工具 / 工作流内部，
# 该阶段不产出任何事件流），界面立即释放，而该线程继续占用同一个 Agent
# （checkpointer / SessionStore / 工作流轮内状态均为共享单例）。因此新一轮启动必须
# 等它真正退出——这就是「孤轮闸门」（2026-10-16 实测：日内工作流步骤可长达数十秒）。
# 登记表用 cache_resource 单例：Streamlit 每次脚本运行都会重建顶层模块命名空间，
# 普通模块级变量存不住（而 Agent 本身即服务级共享单例，登记表与之同生命周期）。
@st.cache_resource(show_spinner=False)
def _orphan_registry() -> dict:
    """服务级孤轮登记表（进程内跨会话共享，与共享 Agent 同口径）"""
    return {"lock": threading.Lock(), "threads": []}


def _register_orphan(thread) -> None:
    """登记一条已停止、但仍在后台收尾的轮次线程"""
    reg = _orphan_registry()
    with reg["lock"]:
        reg["threads"].append(thread)


def _has_live_orphans() -> bool:
    """是否仍有孤轮在后台收尾（顺带清掉已结束的登记）"""
    reg = _orphan_registry()
    with reg["lock"]:
        reg["threads"][:] = [t for t in reg["threads"] if t.is_alive()]
        return bool(reg["threads"])


def _wait_for_orphans() -> None:
    """孤轮闸门等待体：1 秒粒度轮询提示，直到后台孤轮全部退出（由 _start_task 调用）"""
    box = st.info("⏳ 上一轮已停止，后台当前步骤仍在收尾，正在等待其结束…（结束后自动执行你的指令）")
    waited = 0
    while _has_live_orphans():
        time.sleep(1)
        waited += 1
        box.info(f"⏳ 上一轮已停止，后台当前步骤仍在收尾（已等 {waited} 秒）…结束后自动执行你的指令")
    box.empty()


def _current_loop_scheduler():
    """取当前服务级循环调度器（已装配则复用缓存实例；装配失败返回 None）

    _get_loop_scheduler 是 st.cache_resource 单例，页面每次运行开头（早于本函数任何调用点）
    已装配完成，故此处只会取到同一实例、不会触发重复装配。
    """
    try:
        return _get_loop_scheduler()
    except Exception:  # noqa: BLE001 - 调度器不可用时不得阻断手动任务
        return None


def _session_ops_busy() -> bool:
    """会话操作（新建 / 切换 / 删除 / 重启）是否应禁用

    同一 Agent 的 checkpointer / SessionStore 为共享单例：手动轮执行中
    （running）或循环自动轮执行中（LoopScheduler.busy）都不允许切换会话空间。
    """
    if bool(st.session_state.get("running")):
        return True
    sched = _current_loop_scheduler()
    return bool(sched is not None and getattr(sched, "busy", False))


def _wait_for_loop_round(sched) -> None:
    """循环自动轮闸门等待体（与孤轮闸门同口径）：循环轮执行中时轮询直到其结束

    同一 Agent 的 checkpointer / SessionStore / 工作流轮内状态均为共享单例，用户手动轮与
    循环自动轮不得并发。`LoopScheduler.manual_busy` 已挡住「手动 → 循环」方向；此处补齐
    「循环 → 手动」方向——循环轮由侧边栏开关开启后随时可能触发，且执行期间 `running` 仍为
    False，界面此前不会拦下用户在此时提交的指令。
    """
    if sched is None or not sched.busy:
        return
    box = st.info("⏳ 循环自动轮正在执行（数据/工作流步骤不可即时打断），正在等待其结束…（结束后自动执行你的指令）")
    waited = 0
    while sched.busy:
        time.sleep(1)
        waited += 1
        box.info(f"⏳ 循环自动轮正在执行（已等 {waited} 秒）…结束后自动执行你的指令")
    box.empty()


def _request_stop() -> None:
    """停止按钮回调（仅对话区执行面板）：置取消信号 → 后台线程在下一个输出点收尾。

    机制（2026-10-16，阶段0 实测确认）：Streamlit 在脚本阻塞运行期间收到按钮点击，
    会中断当前脚本运行并立刻重跑；回调在新一轮运行开头执行，故取消信号一经置位，
    本轮运行的实时面板即可读到并进入「正在中断…」等待段。回调内只置标志，不做
    任何重活（不等待、不渲染）。
    """
    task = st.session_state.task if "task" in st.session_state else None
    holder = task.get("holder") if isinstance(task, dict) else None
    ev = (holder or {}).get("cancel")
    if ev is not None:
        ev.set()
    _chat_log(st.session_state.session_id, "user", "stop_request", content="用户点击停止按钮")


def _run_chat(agent, user_input, holder):
    """后台线程执行体：消费 chat_live 事件流（真流式）

    holder（dict）结果约定：reply=完整回复 / error=异常文本 / buf=过程输出缓冲
    （_Tee，主脚本经 _live_log 实时读取刷新思考过程）/ log=过程日志快照（线程结束时定格）/
    live=正文直播缓冲（_Tee，delta 事件逐段写入，主脚本轮询读取实现逐字上屏）/
    thinking=思考活跃度心跳（thinking 事件，正文开始后置 None）/
    cancel=取消信号（threading.Event，停止按钮置位）/ cancelled=是否因停止而提前退出。
    过程 print（🔧/📥/👁️）由 chat_live 沿用 stdout 通道，redirect_stdout 捕获，
    并经 line_sink 逐行同步落会话日志（type=process）；退出 with 块时自动恢复
    原 stdout（contextlib 保证）。
    """
    buf = _Tee(line_sink=lambda line: _chat_log(holder["session"], "system", "process", text=line))
    holder["buf"] = buf  # 启动即挂到 holder：实时片段逐秒读取，思考过程不再等线程结束
    cancel = holder.get("cancel")  # 停止按钮置位的取消信号（可能为旧会话的 None，逐处判空）
    live = holder["live"]
    try:
        with redirect_stdout(buf):
            for ev in agent.chat_live(user_input):
                if cancel is not None and cancel.is_set():
                    # 用户已点停止：置「已中断」标记并立刻退出事件循环（后续 LLM/工具
                    # 调用不再发生；本轮已产生的 API 费用照常计入）
                    holder["cancelled"] = True
                    break
                if ev["type"] == "delta":
                    holder["thinking"] = None  # 正文已到达：思考提示让位给正文直播
                    live.write(ev["text"])
                elif ev["type"] == "thinking":
                    # 思考/生成活跃度心跳：仅记录最新一条，主脚本每秒渲染（方案A）
                    holder["thinking"] = ev
                elif ev["type"] == "reviewing":
                    # 审阅层状态：与思考心跳共用展示位，但显示“审阅中”
                    holder["thinking"] = {
                        "elapsed": 0.0,
                        "fragments": 0,
                        "reviewing": True,
                    }
                elif ev["type"] == "final":
                    # 数据入口剥除协议标签泄漏：历史消息/JSONL 落盘/终端镜像随之全干净
                    holder["reply"] = _strip_protocol_tags(ev["text"])
    except Exception as e:  # noqa: BLE001 - 展示层兜底，异常转为消息文本
        holder["error"] = f"{e}"
    finally:
        buf.flush_sink()  # 末行无换行符结尾时兜底落日志
        holder["log"] = buf.getvalue()


def _start_task(agent, prompt: str, display: str = None) -> None:
    """提交一条用户指令并启动后台流式任务（聊天输入框与示例指令按钮共用入口）

    display：仅用于聊天界面展示与日志落盘的文本（默认同 prompt）。保存确认按钮会把上一轮
    报告正文随指令注入 prompt（避免模型被上下文滑窗裁掉正文后无法保存），但界面上仍只显示
    一句简短确认语——正文不入气泡、不污染会话日志（2026-10-20）。

    孤轮闸门（2026-10-16）：上一轮被停止、其线程仍在后台收尾时（工具/工作流步骤无法
    即时打断），本轮先等其退出再启动——同一 Agent 上的并发对话会互相污染会话
    checkpointer 与工作流轮内状态。等待期间给状态提示，退出后自动继续执行本条指令。
    循环自动轮闸门：循环轮执行中同样要等（补齐「循环 → 手动」方向，见 _wait_for_loop_round）。
    """
    if _has_live_orphans():
        _wait_for_orphans()
    sched = _current_loop_scheduler()
    _wait_for_loop_round(sched)
    if sched is not None:
        # 立即置互斥（不等下一次页面重跑）：本函数随后 start 线程并 st.rerun()，新一轮渲染
        # 才重算 manual_busy——若只靠那次重算，线程启动到重算之间存在极小窗口，循环可能
        # 在此窗口内派发第二轮，与刚启动的手动轮并发。
        sched.manual_busy = True
    shown = prompt if display is None else display
    st.session_state.messages.append({"role": "user", "content": shown})
    started_at = datetime.now().strftime("%H:%M:%S")  # 交互开始时点（结果处时间戳用）
    _chat_log(st.session_state.session_id, "user", "message", content=shown)
    _STEP_CLOCK.clear()  # 新任务：步骤计时器归零
    holder = {"reply": None, "error": None, "log": "", "live": _Tee(), "thinking": None,
              "session": st.session_state.session_id, "started_at": started_at,
              "started_ts": time.time(),
              "cancel": threading.Event(), "cancelled": False}  # 停止按钮：取消信号 + 已中断标记
    thread = threading.Thread(
        target=_run_chat, args=(agent, prompt, holder), daemon=True,
    )
    thread.start()
    st.session_state.running = True
    st.session_state.task = {"thread": thread, "holder": holder}
    st.rerun()  # 跳过本次剩余渲染，进入实时面板分支


def _finalize_task(agent, holder) -> None:
    """任务收尾：结果写回历史消息（思考过程 + 正文），并整页重跑呈现最终版式。

    由实时面板在线程结束、正文定格后调用；st.rerun(scope="app") 显式整页重跑
    （scope 参数在片段外等价于默认行为，此处保留以便实时面板将来包进片段时仍正确）。

    三个分支（优先级：已停止 > 出错 > 正常）：停止分支由停止按钮触发（holder["cancelled"]），
    历史里留一条「本轮已停止」，同样附思考过程供回看。
    """
    elapsed = (round(time.time() - holder["started_ts"], 1)
               if holder.get("started_ts") else None)
    if holder.get("cancelled"):
        st.session_state.messages.append({
            "role": "assistant",
            "content": "⏹ **本轮已停止**（未产出报告）。如需继续，请直接输入新指令。",
            "images": [],
            "started_at": holder.get("started_at"),
            "elapsed": elapsed,
            "proc": holder.get("log") or _live_log(holder),  # 已跑出的思考过程仍可回看
        })
        _chat_log(st.session_state.session_id, "assistant", "cancelled",
                  started_at=holder.get("started_at"), elapsed=elapsed,
                  cost=round(agent.total_cost, 4))
    elif holder.get("error"):
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"⚠️ 执行出错：{holder['error']}",
            "images": [],
            "started_at": holder.get("started_at"),
            "elapsed": elapsed,
        })
        _chat_log(st.session_state.session_id, "assistant", "error", error=holder["error"],
                  started_at=holder.get("started_at"))
    else:
        reply = holder.get("reply") or "（Agent 无返回内容）"
        st.session_state.messages.append({
            "role": "assistant",
            "content": reply,
            "images": extract_png_paths(reply),
            "started_at": holder.get("started_at"),
            "elapsed": elapsed,
            "confirm": _detect_save_ask(reply),
            "proc": holder.get("log") or _live_log(holder),  # 思考过程随消息保留（可回看）
        })
        _chat_log(st.session_state.session_id, "assistant", "final", content=reply,
                  cost=round(agent.total_cost, 4), rounds=agent.round_count,
                  started_at=holder.get("started_at"))
    st.session_state.running = False
    st.session_state.task = None
    _persist_current_session(agent)   # 每轮结束自动存档（供「💬 历史会话」进入继续）
    st.rerun(scope="app")


def _render_live_panel(agent) -> None:
    """执行期间的实时面板：停止按钮 + 思考过程实时输出 + 正文实时直播，结束后收尾

    采用「单次脚本运行内**原地更新占位符**」的写法（不用 st.fragment 每秒重跑）：
    占位符（st.empty）只在内容**真正发生变化**时才刷新——内容未变时不产生任何
    元素增量，浏览器不会整块重建 DOM，从根本上消除每秒重绘导致的闪动/抽搐
    （2026-10-14 用户反馈修复）。线程存活期间循环轮询（1 秒粒度）。

    停止链路（2026-10-16）：面板内「⏹ 停止生成」按钮渲染在阻塞轮询之前，点击由
    _request_stop 置取消信号。后台线程若处于「LLM 出字 / 思考心跳」阶段，会被取消
    信号拦下并立即退出；若正卡在工具 / 工作流内部（该阶段不产出任何事件，无法即时
    打断），则界面**立即释放**（不阻塞等待），线程登记为孤轮在后台自然收尾，新一轮
    启动由 _start_task 的孤轮闸门挡在其退出之后（同一 Agent 不可并发对话）。
    """
    task = st.session_state.task
    holder = task["holder"]
    thread = task["thread"]
    cancel = holder.get("cancel")  # 取消信号（旧会话 holder 可能没有，判空）
    stopped = cancel is not None and cancel.is_set()  # 用户已点停止（权威判据）

    with st.chat_message("assistant"):
        # 停止按钮：渲染在阻塞轮询之前，生成中即可见可点；点击后置位取消信号
        with st.container(key="stop_row"):
            st.button(
                "⏹ 停止生成",
                key="stop_live",
                disabled=stopped,
                on_click=_request_stop,
                help="立即中断本轮分析：界面马上释放（后台若正卡在数据/因子步骤，会在后台自然收尾后再接新一轮）；已产生的 API 费用照常计入",
            )
        status = st.status("Agent 执行中（思考过程实时输出中）…", expanded=True)
        steps_box = status.empty()   # 思考过程（过程日志解析后的可读视图）
        think_box = st.empty()       # 思考活跃度提示（静默期可见）
        live_box = st.empty()        # 正文（实时增量 / 终稿）

        last_steps = None    # 最近一次渲染的思考过程 HTML（相同则不重绘）
        last_label = None    # 最近一次状态标题
        last_think = None    # 最近一次思考活跃度文案
        last_body = None     # 最近一次正文快照

        while thread.is_alive() and not stopped:
            steps = _build_process_steps(_live_log(holder))
            html = _steps_to_html(steps, live=True)
            if html != last_steps:               # 仅内容变化时刷新（防闪动）
                steps_box.markdown(html, unsafe_allow_html=True)
                last_steps = html
            running = next((s for s in reversed(steps) if s["status"] == "running"), None)
            label = f"Agent 执行中 · {running['title']}" if running else None
            if label and label != last_label:
                status.update(label=label)
                last_label = label

            live_text = holder["live"].getvalue()
            if live_text:
                if last_think is not None:       # 正文已到达：撤掉思考提示
                    think_box.empty()
                    last_think = None
                if live_text != last_body:
                    live_box.markdown(_safe_markdown(live_text) + " ▌")
                    last_body = live_text
            else:
                think = holder.get("thinking")
                cap = None
                if think:
                    if think.get("reviewing"):
                        cap = "🔍 正在审阅初稿…"
                    else:
                        # 思考文本被 LangChain 流式层丢弃，以静默秒数+片段数作活跃度代理
                        cap = (f"🧠 模型思考中… 本轮静默 {think['elapsed']:.1f} 秒"
                               f"（思考片段 {think['fragments']}，正文稍后开始输出）")
                if cap and cap != last_think:
                    think_box.caption(cap)
                    last_think = cap
            time.sleep(1)
            stopped = cancel is not None and cancel.is_set()

        if stopped:
            holder["cancelled"] = True
            if thread.is_alive():     # 后台仍在收尾 → 登记孤轮，界面不等它
                _register_orphan(thread)

        # 线程结束 / 已停止：思考过程定格（finalize）+ 正文以权威终稿兜底渲染
        steps_box.markdown(
            _steps_to_html(_build_process_steps(_live_log(holder), finalize=True), live=True),
            unsafe_allow_html=True,
        )
        think_box.empty()
        if holder.get("cancelled"):
            live_box.markdown("⏹ **本轮已停止**（未产出报告）")
            status.update(label="本轮已停止", state="complete", expanded=True)
        else:
            final_text = holder.get("reply") or holder["live"].getvalue()
            if final_text:
                html_text, hit = _enhance_tables(_safe_markdown(final_text), store=_agent_store(agent))
                live_box.markdown(html_text, unsafe_allow_html=hit)
            status.update(label="执行完成", state="complete", expanded=True)

    _finalize_task(agent, holder)


# ---------------- 循环模块（🔁）：调度器装配 + 自动轮次派发 ----------------

# 循环模块在项目主日志（chat_YYYYMMDD.jsonl）里的固定会话名：调度线程无浏览器会话，
# 循环事件统一以 session="loop"、role="system" 归集，便于按会话名检索/分离。
_LOOP_LOG_SESSION = "loop"


def _loop_log_sink(type_: str, fields: dict) -> None:
    """循环模块日志汇：把循环事件写入项目主日志（与产出报告并轨）

    循环心跳 / 触发 / 闸门拦截 / 取数异常 / 连续失败自停 / 调度生命周期，
    统一落 Database/chat_history/chat_YYYYMMDD.jsonl（mirror=False，终端视图由
    调度器 `_safe_print` 独立产生，避免重复打印）。任何异常都不得影响调度线程。
    """
    try:
        _chat_log(_LOOP_LOG_SESSION, "system", type_, mirror=False, **fields)
    except Exception:  # noqa: BLE001 - 日志旁路兜底
        pass


@st.cache_resource(show_spinner=False)
def _get_loop_scheduler():
    """构建并缓存 LoopScheduler（服务生命周期内只建一个；无参缓存避免 agent 参与哈希）

    派发回调在调度线程内同步执行一轮 agent.chat（自动轮次）：拉起循环工作流、
    生成报告初稿（审阅由 ReviewLayer 统一执行），报告呈会话（挂「保存/暂不保存」按钮，不自动归档）。
    心跳常驻，是否判定由 loop_config 的循环状态决定（开关切换即时生效）。
    """
    from bond_quant_agent.tools.infra.loop_scheduler import LoopScheduler

    agent = build_agent()  # 缓存实例（服务内唯一），与页面用的是同一个

    def _dispatch(info: dict) -> bool:
        return _run_loop_round(agent, info)

    sched = LoopScheduler(dispatch=_dispatch, log_sink=_loop_log_sink)
    sched.start()
    return sched


def _run_loop_round(agent, info: dict) -> bool:
    """自动轮次执行体（调度线程内）：跑一轮 agent.chat 并把报告挂入待呈消息队列

    产出不自动归档——报告正文挂「保存/暂不保存」按钮，用户点击保存后才走
    save_report 落盘（沿用全项目「确认式保存」口径）。

    思考过程双通道（2026-10-19 补）：缓冲挂 line_sink，逐行经 `_chat_log` 写项目主日志
    （`session="loop"`、`type="process"`）并镜像 CLI 终端——与手动轮同口径；此前 `_Tee()`
    不带 sink 且自身不回显，导致循环轮的思考过程**既不上 CLI 也不落盘**（只存内存 → 注入
    Web 会话消息），事后无法回溯。
    """
    from bond_quant_agent.tools.infra import loop_store

    prompt = info.get("prompt") or ""
    buf = _Tee(line_sink=lambda line: _chat_log(_LOOP_LOG_SESSION, "system", "process", text=line))
    reply = ""
    error = None
    try:
        with redirect_stdout(buf):
            reply = agent.chat(prompt)
        reply = _strip_protocol_tags(reply)
    except Exception as e:  # noqa: BLE001 - 自动轮次兜底，异常记日志不中断调度
        error = str(e)
    finally:
        buf.flush_sink()  # 末行无换行结尾时兜底落盘（与手动轮 finally 同口径）
    if error:
        loop_store.append_pending_message({
            "kind": "loop",
            "content": f"🔁 循环触发自动执行失败（{info.get('bond_code', '')}）：{error}",
            "proc": buf.getvalue(),
            "trigger": info,
            "images": [],
            "cost": round(agent.total_cost, 4),
            "rounds": agent.round_count,
        })
        return False
    loop_store.append_pending_message({
        "kind": "loop",
        "content": reply or "（自动轮次无返回内容）",
        "proc": buf.getvalue(),
        "trigger": info,
        "images": extract_png_paths(reply),
        "confirm": _detect_save_ask(reply),
        "cost": round(agent.total_cost, 4),
        "rounds": agent.round_count,
    })
    return True


def _inject_pending_loop_messages(agent=None) -> None:
    """把自动轮次产出的待呈消息插入会话历史（页面每次运行时消费）"""
    try:
        from bond_quant_agent.tools.infra import loop_store
        pending = loop_store.take_pending_messages()
    except Exception:  # noqa: BLE001 - 展示层兜底
        return
    if not pending:
        return
    for rec in pending:
        trig = rec.get("trigger") or {}
        hm = (rec.get("ts") or "")[11:16]               # HH:MM（触发时刻，供导航条目）
        wf = trig.get("workflow_label") or ""
        bond = trig.get("bond_code") or ""
        prefix = f"🔁 **循环触发**（{trig.get('channel', '')}）· {bond}"
        content = rec.get("content") or ""
        if trig:
            content = f"{prefix}\n\n{content}"
        st.session_state.messages.append({
            "role": "assistant",
            "kind": "loop",                              # 标记循环轮（供右侧「对话导航」收录）
            "loop_label": f"🔁 {hm} {wf}·{bond}".strip(),  # 导航条目文案
            "loop_trigger": trig or None,                # 导航悬停详情
            "content": content,
            "images": rec.get("images") or [],
            "started_at": (rec.get("ts") or "")[11:19] or None,
            "elapsed": None,
            "confirm": rec.get("confirm"),
            "proc": rec.get("proc") or "",
        })
        _chat_log(st.session_state.session_id, "assistant", "final",
                  content=content, loop_trigger=trig or None,
                  cost=rec.get("cost"), rounds=rec.get("rounds"),
                  started_at=(rec.get("ts") or "")[11:19] or None)
    if agent is not None:                       # 循环轮并入后同样存档当前会话
        _persist_current_session(agent)


@st.fragment(run_every=5.0)
def _watch_pending_loop_messages() -> None:
    """无人值守：周期性探测待呈消息，有新报告就整页重跑一次（让它自动进会话）

    待呈消息只在「页面运行」时才被 `_inject_pending_loop_messages` 消费注入会话；
    页面空闲（长时间无交互）时，循环产出的报告会一直等不到注入。本探针片段每 5 秒探一次
    队列（**只探测、不消费**），发现新报告就 `st.rerun(scope="app")` 触发整页重跑——
    报告随即自动出现在会话里，无需用户手动刷新。片段不渲染可见内容、不产生重绘闪动；
    整页重跑只在真有新报告时发生（频率 ≈ 循环触发频率）。
    """
    try:
        from bond_quant_agent.tools.infra import loop_store
        if loop_store.has_pending_messages():
            st.rerun(scope="app")
    except Exception:  # noqa: BLE001 - 展示层兜底：探测失败不阻塞页面
        return


# ---------------- 图表内嵌：.png 路径提取 ----------------

# Windows 绝对路径：允许路径含空格（项目路径 "Trae CN" 含空格），
# 排除换行/引号/markdown 括号等终止字符；懒惰匹配在第一个 .png 处收尾
_PNG_PATH_RE = re.compile(r"[A-Za-z]:\\[^\r\n\"'<>|*?\[\]]+?\.png", re.IGNORECASE)
# 兜底：LLM 可能只复述文件名（chart 工具默认文件名 kline_时间戳.png）
_PNG_NAME_RE = re.compile(r"kline_\d{8}_\d{6}\.png", re.IGNORECASE)


def extract_png_paths(text: str) -> list:
    """从回复文本中提取真实存在的 .png 图片路径（去重保序）"""
    from bond_quant_agent.core.config import global_config

    found = []

    def _try_add(p):
        p = p.rstrip("，。；、！？）】》'\" \t")
        try:
            if Path(p).is_file() and p not in found:
                found.append(p)
        except OSError:
            pass

    for m in _PNG_PATH_RE.finditer(text or ""):
        _try_add(m.group(0))
    if not found:
        # 兜底：只匹配到文件名时，与默认图表目录拼接
        for m in _PNG_NAME_RE.finditer(text or ""):
            _try_add(str(global_config.RESULTS_PLOTS_DIR / m.group(0)))
    return found


# ---------------- 消息渲染 ----------------


# 保存确认询问识别：回复里向用户征求「是否保存/存档」时，消息下方改挂界面上的
# 确认按钮（点击即用户手动确认，仍满足"保存动作一律经用户确认"的门禁；不点不保存）
_SAVE_ASK_RE = re.compile(
    r"(是否|要不要|是否要|请确认|如需|需要我|帮我)[^\n。！]{0,30}(保存|存档|落盘)"
    r"|(保存|存档)[^\n。]{0,10}(吗|呢|？|\?)"
)

# 按钮类型 → （保存按钮文案，点击后自动发送的确认指令）
_CONFIRM_LABELS = {
    "bundle": ("📁 保存报告与数据包",
               "确认保存本次训练报告与 ML 数据包（我已在界面点击保存按钮确认），请按双存流程执行保存。"),
    "snapshot": ("💾 保存快照",
                 "确认保存分析快照（我已在界面点击保存按钮确认），请执行保存。"),
    "generic": ("💾 确认保存",
                "确认保存（我已在界面点击保存按钮确认），请执行保存。"),
}


def _detect_save_ask(reply: str):
    """识别回复中的保存确认询问，返回按钮类型：bundle=ML数据包 / snapshot=分析快照 / generic / None"""
    if not reply or not _SAVE_ASK_RE.search(reply):
        return None
    if "数据包" in reply:
        return "bundle"
    if any(k in reply for k in ("快照", "存档", "save_analysis_snapshot")):
        return "snapshot"
    return "generic"


def _strip_save_ask(text: str) -> str:
    """剥去回复末尾的「是否保存」询问段（含其前置分隔线/空行），只留报告正文

    典型结尾：``\\n\\n---\\n\\n以上报告基于…。是否需要将本次报告文字保存至 …？``
    从末尾逐行回剥：先剥空行与匹配 `_SAVE_ASK_RE` 的询问行，再剥紧邻的空行与分隔线
    （`---`/`***`/`___`）；遇到正文内容即停止，正文中间的普通分隔线不受影响。
    """
    lines = (text or "").split("\n")
    i = len(lines)
    while i > 0 and (not lines[i - 1].strip() or _SAVE_ASK_RE.search(lines[i - 1])):
        i -= 1
    while i > 0:
        s = lines[i - 1].strip()
        if not s:
            i -= 1
        elif re.fullmatch(r"[-*_]{3,}", s):
            i -= 1
        else:
            break
    return "\n".join(lines[:i]).rstrip()


# 报告正文注入标记（供保存确认指令包裹正文；模型据此界定 save_report 的 content 边界）
_REPORT_BODY_BEGIN = "<<<<< 报告正文开始（以下内容原样，未经改写） >>>>>"
_REPORT_BODY_END = "<<<<< 报告正文结束 >>>>>"


def _confirm_input(msg: dict, confirm: str, canned: str) -> str:
    """保存确认按钮实际发送给 Agent 的输入（正文随指令一并下发，2026-10-20 修）

    背景：点保存按钮只发固定指令、报告正文只存在于上一轮回复里，而送模型的短期记忆
    滑窗（`_CONTEXT_MAX_TURNS=6` / `_CONTEXT_MAX_TOKENS=24000`）会把上一轮**整轮丢弃**
    （上一轮含工作流回吐的完整上下文，远超预算），导致模型拿不到正文、无法调用
    `save_report(content=...)`。故此处把该条回复的正文随确认指令一起注入。

    bundle（ML 报告 + 数据包）的落盘物由工作流产出，不经正文注入，保持原 canned 指令。
    """
    if confirm == "bundle":
        return canned
    body = _strip_save_ask(msg.get("content") or "")
    if not body:
        return canned
    return (
        f"{canned}\n\n"
        "【待保存报告正文】以下两行标记之间即上一轮报告正文（原样，未经改写），"
        "供 save_report 的 content 参数使用。\n"
        f"{_REPORT_BODY_BEGIN}\n{body}\n{_REPORT_BODY_END}\n\n"
        "调用保存工具时，content 参数**必须且只能是**上述两个标记行之间的正文，"
        "不得包含本提示行、标记行与结尾的保存询问句；"
        "其余参数（债券代码 / 报告类型 / 日期）按正文内容填写，未提及的字段按上一轮上下文补齐。"
    )


# 兜底清洗 1：数值/日期区间中的半角 ~（如 2.1715~2.1730、04-15~07-07）会被 Markdown
# 解析为单波浪线删除线（成对 ~ 之间的整段文字被划掉），统一替换为全角 ～（语义不变）
_TILDE_RANGE_RE = re.compile(r"(?<=\d)~(?=\d)")
# 兜底清洗 2：LLM 自加的装饰性分隔线（如标题前"──────"长横线串，≥6 连横线在网页端
# 连成整条长线且与标题挤同行）；走势列短符号 ─┐ ├─ 仅 1-2 个横线不受影响，≥6 必为装饰线
_DECOR_LINE_RE = re.compile(r"[─━—]{6,}")
# 兜底清洗 3：模型偶发把"工具调用协议信封"当正文输出——review_report 调用的
# <review_report>/<report_content> 信封标签、<analysis_type> 参数行、平台协议
# 特殊标记 ｜｜DSML｜｜ 系列泄漏进报告正文（2026-09-15/16 实测两起，混入 final
# 回复落盘 JSONL）。均为高特异性模式，正常报告（纯 Markdown）不会包含，剥除
_PROTOCOL_TAG_RE = re.compile(
    r"</?｜｜DSML｜｜[^>]*>"                    # 平台协议特殊标记（开/闭标签）
    r"|<analysis_type>[^<>]*</analysis_type>"   # 工具参数行（含内容整体删除）
    r"|</?(?:review_report|report_content)>"    # 审阅信封开/闭标签
)


def _strip_protocol_tags(text: str) -> str:
    """剥除模型误输出的工具调用协议标签（信封标签/参数行/DSML 特殊标记）"""
    return _PROTOCOL_TAG_RE.sub("", text or "")


def _safe_markdown(text: str) -> str:
    """渲染前清洗 Markdown 文本：消除误触发的删除线语法、移除装饰性长横线串、
    剥除模型误输出的工具调用协议标签"""
    text = _strip_protocol_tags(text)
    text = _TILDE_RANGE_RE.sub("～", text or "")
    return _DECOR_LINE_RE.sub("", text)


# ---------------- 报告表格渲染增强（全景表 HTML 升级 + SVG 迷你走势图） ----------------

# 全景表识别：表头同时含「时间 / 收益率 / 走势」列（日内走势全景 5min K线表）
_PANO_SEP_RE = re.compile(r"^\|[\s:\-|]+\|?\s*$")
_PANO_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_RED, _GREEN, _GRAY = "#d64541", "#1a9e6b", "#64748b"  # 红涨绿跌（中国市场习惯）
# K线图数据源定位：报告内债券代码（「一、XXXXXX 日内走势全景」）+ 日期（标题 YYYY-MM-DD）
_PANO_BOND_RE = re.compile(r"([A-Za-z]{1,2}\d{3,4}|\d{6,})\s*日内(?:价格|走势)全景")
_PANO_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
# 表格/行情时间单元格：兼容 HH:MM、H:MM、HH:MM–HH:MM（连接符不限，全角/半角均可）
_PANO_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")


def _split_md_row(line: str):
    """切一行 Markdown 表格行为单元格列表；非表格行返回 None"""
    s = line.strip()
    if not (s.startswith("|") and s.endswith("|") and s.count("|") >= 2):
        return None
    return [c.strip() for c in s.strip("|").split("|")]


def _pano_cell(raw: str) -> str:
    """单元格转义 + **加粗** 转 <b>（原始 HTML 块内不再走 Markdown 渲染）"""
    return _PANO_BOLD_RE.sub(r"<b>\1</b>", html.escape(raw, quote=False))


def _pano_sparkline(values: list) -> str:
    """收益率序列 → 内联 SVG 迷你折线（含开盘基线虚线 + 最高/最低标注）"""
    if len(values) < 2:
        return ""
    W, H, PAD = 660, 132, 10
    lo, hi = min(values), max(values)
    rng = (hi - lo) or 1e-9
    xs = [PAD + i * (W - 2 * PAD) / (len(values) - 1) for i in range(len(values))]
    ys = [H - PAD - (v - lo) / rng * (H - 2 * PAD) for v in values]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    area = f"{PAD},{H - PAD} " + pts + f" {W - PAD},{H - PAD}"
    y_base = H - PAD - (values[0] - lo) / rng * (H - 2 * PAD)
    return (
        f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;display:block;background:#fbfcfe;">'
        f'<polygon points="{area}" fill="rgba(27,108,193,0.10)"></polygon>'
        f'<line x1="{PAD}" y1="{y_base:.1f}" x2="{W - PAD}" y2="{y_base:.1f}" '
        f'stroke="#94a3b8" stroke-dasharray="4 3"></line>'
        f'<polyline points="{pts}" fill="none" stroke="#1b6dc1" stroke-width="2" '
        f'stroke-linejoin="round"></polyline>'
        f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="3.5" fill="#1b6dc1"></circle>'
        f'<text x="{W - PAD}" y="16" text-anchor="end" font-size="13" fill="{_RED}">高 {hi:.4f}</text>'
        f'<text x="{W - PAD}" y="{H - 4}" text-anchor="end" font-size="13" fill="{_GREEN}">低 {lo:.4f}</text>'
        f"</svg>"
    )


def _agent_store(agent):
    """取 Agent 的会话数据仓库（SessionStore）；无则返回 None（渲染回退折线）"""
    return getattr(agent, "_session_store", None)


def _load_pano_candles(store, text: str):
    """按报告内的债券代码+日期，从会话缓存取当日 5min OHLC DataFrame；取不到返回 None

    数据由工作流以别名 tag ``pano_candles:{债券代码}:{YYYYMMDD}`` 存入 SessionStore。
    命中即可用完整 5min 四价画真实逐根 K线；未命中（如缓存已清）返回 None 回退收盘折线。
    任何异常都吞掉并返回 None——图表增强永不拖垮报告显示。
    """
    if store is None:
        return None
    m_b = _PANO_BOND_RE.search(text or "")
    m_d = _PANO_DATE_RE.search(text or "")
    if not m_b or not m_d:
        return None
    tag = f"pano_candles:{m_b.group(1)}:{m_d.group(1)}{m_d.group(2)}{m_d.group(3)}"
    try:
        return store.get(tag) if store.exists(tag) else None
    except Exception:
        return None


def _pano_time_labels(df) -> list:
    """从 K线表选取 HH:MM 时间标签（优先 issue_time，与数据摘要口径一致）"""
    for col in ("issue_time", "time"):
        if col in df.columns:
            out = []
            for v in df[col].astype(str):
                m = re.search(r"(\d{2}:\d{2})", v)
                out.append(m.group(1) if m else "")
            return out
    return []


def _pano_table_window(rows: list, i_t: int, i_y: int, i_z: int, i_e: int):
    """全景表**真实行情行**覆盖的时间窗 `(lo, hi)`（HH:MM 归一化）；无可用行返回 None

    只统计真实行情行：跳过午盘休市/占位行（走势含 ⏸、关键事件含「休市」、
    数值列为「—」/空）。避免模板中的「12:00–13:00 午盘休市」占位把窗口撑到
    下午，导致上午生成的历史报告在下午仍吸纳新 K 线。
    """
    times = []
    for r in rows:
        if i_t >= len(r):
            continue
        y = r[i_y].strip() if i_y < len(r) else ""
        z = r[i_z].strip() if i_z < len(r) else ""
        e = r[i_e].strip() if i_e < len(r) else ""
        if "⏸" in z or "休市" in e or y in ("—", "-", ""):
            continue
        for h, m in _PANO_TIME_RE.findall(r[i_t]):
            hh, mm = int(h), int(m)
            if 0 <= hh < 24 and 0 <= mm < 60:
                times.append(f"{hh:02d}:{mm:02d}")
    if not times:
        return None
    return min(times), max(times)


def _slice_pano_candles(candle_df, rows: list, i_t: int, i_y: int, i_z: int, i_e: int):
    """把当日 5min K线裁剪到该报告表格覆盖的时段（方案 A：历史图表不漂移）

    缓存 tag 按「债券代码+交易日」固定，每轮日内分析都会把它覆盖为最新数据；
    若整段绘制，旧报告的图会随时间推移不断变长（9:30 的报告到 11:00 变成
    9:30–11:00 的图）。这里按**该报告表格实际出现的时间范围**裁剪，历史图表
    只反映报告生成时的行情窗口，与正文表格口径一致。

    无可用时段/时间列/裁剪后为空时返回 None：调用方回退用表内收盘价画折线，
    宁可用表格数据画简图，也不画窗口不符的 K 线。任何异常都不拖垮报告显示。
    """
    if candle_df is None or getattr(candle_df, "empty", True):
        return candle_df
    bounds = _pano_table_window(rows, i_t, i_y, i_z, i_e)
    if not bounds:
        return None
    lo, hi = bounds
    try:
        df = candle_df
        try:
            from bond_quant_agent.tools.data.data_loader import normalize_time_order
            df, _ = normalize_time_order(df)
        except Exception:
            pass
        tcol = next((c for c in ("issue_time", "time") if c in df.columns), None)
        if tcol is None:
            return None
        keys = []
        for v in df[tcol].astype(str):
            m = _PANO_TIME_RE.search(v)
            if not m:
                keys.append("")
                continue
            hh, mm = int(m.group(1)), int(m.group(2))
            keys.append(f"{hh:02d}:{mm:02d}" if 0 <= hh < 24 and 0 <= mm < 60 else "")
        mask = [bool(k) and lo <= k <= hi for k in keys]
        if not any(mask):
            return None
        return df.loc[mask].reset_index(drop=True)
    except Exception:
        return None


def _pano_candles_svg(df) -> str:
    """5min OHLC DataFrame → 内联 SVG 蜡烛图（真实逐根，含开盘基线虚线 + 高/低标注
    + 底部「开盘 / 午盘 / 收盘」时间刻度）

    实体=开↔收、影线=高↔低，红涨绿跌按「收 vs 开」；某一根含 NaN 时该根略过。
    四价列缺失或有效根数 <2 返回空串，由调用方回退收盘折线。
    绘制前做一次时序兜底排序：DM API 返回的 K线为降序（最新在前），源头虽已在
    fetch_kline 入缓存前排升序，命中修复前的旧缓存时仍需此处兜底，否则整图逆序。
    """
    try:
        # 防御性时序兜底（正常路径命中的已是升序缓存，此处仅覆盖旧缓存）
        try:
            from bond_quant_agent.tools.data.data_loader import normalize_time_order
            df, _ = normalize_time_order(df)
        except Exception:
            pass
        series = {}
        # 现券四价列为 {key}_yield，期货为 {key}_price（2026-10-23 补期货日内全景）
        for key, cands in (
            ("open", ("open_yield", "open_price", "open")),
            ("high", ("high_yield", "high_price", "high")),
            ("low", ("low_yield", "low_price", "low")),
            ("close", ("close_yield", "yield", "close_price", "close")),
        ):
            for c in cands:
                if c in df.columns:
                    series[key] = pd.to_numeric(df[c], errors="coerce")
                    break
        if len(series) < 4:
            return ""
        # 期货价格保留 3 位小数，现券收益率保留 4 位
        decimals = 4 if any(c in df.columns for c in ("close_yield", "yield")) else 3
        labels = _pano_time_labels(df)
        bars, times = [], []
        for i, (o, h, l, c) in enumerate(zip(series["open"], series["high"], series["low"], series["close"])):
            if pd.notna(o) and pd.notna(h) and pd.notna(l) and pd.notna(c) and h >= l:
                bars.append((float(o), float(h), float(l), float(c)))
                times.append(labels[i] if i < len(labels) else "")
        if len(bars) < 2:
            return ""
    except Exception:
        return ""

    W, H, PAD = 660, 176, 12
    TOP_STRIP, AXIS_H = 34, 24          # 上留白放高/低标注，下留白放时间刻度
    plot_top, plot_bottom = TOP_STRIP, H - AXIS_H
    lo = min(b[2] for b in bars)
    hi = max(b[1] for b in bars)
    rng = (hi - lo) or 1e-9
    n = len(bars)
    step = (W - 2 * PAD) / n
    bw = max(1.6, step * 0.62)

    def yv(v):
        return plot_bottom - (v - lo) / rng * (plot_bottom - plot_top)

    y_base = yv(bars[0][0])
    parts = [
        f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;display:block;background:#fbfcfe;">',
        f'<line x1="{PAD}" y1="{y_base:.1f}" x2="{W - PAD}" y2="{y_base:.1f}" '
        f'stroke="#94a3b8" stroke-dasharray="4 3"></line>',
    ]
    for i, (o, h, l, c) in enumerate(bars):
        x = PAD + step * (i + 0.5)
        col = _RED if c >= o else _GREEN
        y_hi, y_lo = yv(h), yv(l)
        y_o, y_c = yv(o), yv(c)
        body_top, body_bot = min(y_o, y_c), max(y_o, y_c)
        if body_bot - body_top < 1:      # 实体过薄时保底 1px，避免"一字"K线不可见
            body_bot = body_top + 1
        parts.append(
            f'<line x1="{x:.1f}" y1="{y_hi:.1f}" x2="{x:.1f}" y2="{y_lo:.1f}" '
            f'stroke="{col}" stroke-width="1.1"></line>'
        )
        parts.append(
            f'<rect x="{x - bw / 2:.1f}" y="{body_top:.1f}" width="{bw:.1f}" '
            f'height="{body_bot - body_top:.1f}" fill="{col}" rx="0.6"></rect>'
        )
    # 顶部：高/低标注
    parts.append(f'<text x="{W - PAD}" y="16" text-anchor="end" font-size="13" fill="{_RED}">高 {hi:.{decimals}f}</text>')
    parts.append(f'<text x="{W - PAD}" y="32" text-anchor="end" font-size="13" fill="{_GREEN}">低 {lo:.{decimals}f}</text>')
    # 底部：时间刻度（开盘 / 午盘 / 收盘；午盘锚点取上午最后一根，取不到则省略）
    parts.append(
        f'<line x1="{PAD}" y1="{plot_bottom:.1f}" x2="{W - PAD}" y2="{plot_bottom:.1f}" '
        f'stroke="#e2e8f0" stroke-width="1"></line>'
    )
    tick_y = plot_bottom + 16
    ticks = []
    if times[0]:
        ticks.append((PAD, "start", times[0]))
    if times[-1] and times[-1] != times[0]:
        ticks.append((W - PAD, "end", times[-1]))
    lunch_i = max((i for i, t in enumerate(times) if t and t <= "12:00"), default=None)
    if lunch_i is not None and lunch_i < n - 1:
        x_l = PAD + step * (lunch_i + 0.5)
        if x_l - PAD > 80 and (W - PAD) - x_l > 80:      # 与两端标签留足间距，避免撞字
            ticks.append((x_l, "middle", times[lunch_i]))
    for x, anchor, txt in ticks:
        parts.append(
            f'<text x="{x:.0f}" y="{tick_y:.0f}" text-anchor="{anchor}" '
            f'font-size="12" fill="{_GRAY}">{txt}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _pano_to_html(header: list, row_lines: list, candle_df=None) -> str:
    """全景表 → HTML（走势图 + 收益率较开盘红涨跌绿 + 表头吸顶）；失败返回空串

    candle_df 为缓存中的当日 5min OHLC DataFrame：命中则**按本表覆盖时段裁剪后**
    画真实逐根蜡烛图（历史报告不随缓存更新而变长，2026-10-27 方案 A），
    否则（无缓存/四价缺失/时段不可用）回退用表内收盘收益率画折线。
    """
    def col(prefix: str) -> int:
        return next((k for k, c in enumerate(header) if c.startswith(prefix)), -1)

    i_t, i_z, i_e = col("时间"), col("走势"), col("关键事件")
    # 数值列：现券为「收益率」，期货为「价格」（2026-10-23 期货日内适配）
    i_y = col("收益率")
    if i_y < 0:
        i_y = col("价格")
    if min(i_t, i_y, i_z, i_e) < 0:
        return ""
    rows = [r for r in (_split_md_row(l) for l in row_lines) if r]
    if not rows:
        return ""
    # 方案 A（2026-10-27）：缓存 K线按本报告表格覆盖时段裁剪，历史图表不随最新缓存漂移
    candle_df = _slice_pano_candles(candle_df, rows, i_t, i_y, i_z, i_e)
    yields = []
    for r in rows:
        raw = r[i_y].strip().rstrip("%")
        if "→" in raw:
            # 合并行"首→尾"：拆为段首/段尾两个端点，重度合并下仍保住全天形态
            parts = [p.strip().rstrip("%") for p in raw.split("→")]
            try:
                yields.extend(float(p) for p in parts)
                continue
            except ValueError:
                pass
        try:
            yields.append(float(raw))
        except ValueError:
            pass  # 休市行（—）等非数值收益率不参与折线
    base = yields[0] if yields else None
    n = len(header)
    aligns = []
    for k in range(n):
        aligns.append("center" if k == i_z else ("right" if k == i_y else "left"))
    thead = "".join(
        f'<th style="text-align:{aligns[k]};">{_pano_cell(c)}</th>' for k, c in enumerate(header)
    )
    body = []
    for r in rows:
        r = r + [""] * (n - len(r))
        flat = ("⏸" in r[i_z]) or ("休市" in r[i_e]) or (r[i_y].strip() in ("—", ""))
        tds = []
        for k in range(n):
            style = f"text-align:{aligns[k]};"
            if k == i_y:
                try:
                    v = float(r[k].rstrip("%"))
                    c = _GRAY if base is None else (_RED if v > base else (_GREEN if v < base else _GRAY))
                    tds.append(f'<td style="{style}"><span class="pano-num" style="color:{c};">{_pano_cell(r[k])}</span></td>')
                    continue
                except ValueError:
                    style += f"color:{_GRAY};"
            tds.append(f'<td style="{style}">{_pano_cell(r[k])}</td>')
        body.append('<tr class="pano-flat">' if flat else "<tr>")
        body.extend(tds)
        body.append("</tr>")
    svg = _pano_candles_svg(candle_df) if candle_df is not None else ""
    if not svg:                       # 无缓存数据/四价缺失 → 回退收盘折线（原行为）
        svg = _pano_sparkline(yields)
    return (
        '<div class="pano-wrap">'
        + svg
        + "<table><thead><tr>" + thead + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def _enhance_tables(text: str, store=None):
    """把报告中的全景表升级为 HTML 渲染（走势图 + 红涨绿跌 + 表头吸顶），
    其余文本原样保留。任何异常整体回退原文——增强失败永不影响报告显示。

    store 为 Agent 的会话数据仓库（SessionStore）：日内报告命中当日 5min 缓存时，
    全景表上方画真实逐根蜡烛图；未命中则回退表内收盘收益率折线。

    返回 (text, converted)；converted=True 时调用方需 unsafe_allow_html=True。
    仅在最终渲染（历史消息 / 流式结束后的完整正文）启用；流式直播期间表格
    尚在增长，半截表转换会造成闪断，故不转换。
    """
    try:
        candle_df = _load_pano_candles(store, text)   # 全景 K线数据源（按债券+日期定位缓存）
        lines = text.split("\n")
        out, i, hit = [], 0, False
        while i < len(lines):
            cells = _split_md_row(lines[i])
            if (cells and any(c.startswith("时间") for c in cells)
                    and (any(c.startswith("收益率") for c in cells)
                         or any(c.startswith("价格") for c in cells))
                    and any(c.startswith("走势") for c in cells)
                    and i + 1 < len(lines) and _PANO_SEP_RE.match(lines[i + 1])):
                j = i + 2
                rows = []
                while j < len(lines) and lines[j].lstrip().startswith("|"):
                    rows.append(lines[j])
                    j += 1
                table_html = _pano_to_html(cells, rows, candle_df)
                if table_html:
                    out.append(table_html)
                    hit = True
                    i = j
                    continue
            out.append(re.sub(r"<(?![a-zA-Z!/])", "&lt;", lines[i]))  # 裸 < 防误吞（如 "<0.5bp"）
            i += 1
        return "\n".join(out), hit
    except Exception:
        return text, False


def _render_message(msg: dict, agent=None, idx: int = 0) -> None:
    """渲染一条历史消息（图片在前、文本在后，与生成顺序一致；带角色头像）

    助手消息底部带「开始时间 · 耗时」一行；回复征求保存时挂
    「保存 / 暂不保存」确认按钮（点击保存＝用户手动确认，自动发送确认指令）。
    """
    avatar = "🧑‍💼" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        for img in msg.get("images", []):
            st.image(img)
        # 思考过程置于正文之前（2026-10-14 用户定标）：先看思考过程、再看报告正文，
        # 与执行期间面板内的上下顺序一致（思考过程在上、正文在下）。规划/思考正文
        # 默认展开，计算细节默认折叠。
        proc = msg.get("proc")
        if proc and msg["role"] == "assistant":
            st.markdown(_steps_to_html(_build_process_steps(proc, finalize=True)),
                        unsafe_allow_html=True)
        html_text, hit = _enhance_tables(_safe_markdown(msg["content"]), store=_agent_store(agent))
        st.markdown(html_text, unsafe_allow_html=hit)
        started = msg.get("started_at")
        if started and msg["role"] == "assistant":
            caption = f"🕐 {started}"
            if msg.get("elapsed") is not None:
                caption += f" · 耗时 {_fmt_dur(msg['elapsed'])}"
            st.caption(caption)
        # 保存确认按钮：回复征求「是否保存」时挂按钮，点击即用户手动确认
        confirm = msg.get("confirm")
        state = msg.get("confirm_state")
        if confirm and not state and msg["role"] == "assistant":
            label, canned = _CONFIRM_LABELS.get(confirm, _CONFIRM_LABELS["generic"])
            c_save, c_skip = st.columns(2)
            if c_save.button(label, key=f"confirm_save_{idx}",
                             disabled=st.session_state.running,
                             help="点击即代表你手动确认保存（保存动作一律经用户确认后执行）"):
                msg["confirm_state"] = "saved"
                # 正文随指令注入（防上下文滑窗裁掉正文致无法保存）；界面仍只显示简短确认语
                _start_task(agent, _confirm_input(msg, confirm, canned),
                            display=canned)  # 内部 st.rerun，本次渲染到此为止
            if c_skip.button("🚫 暂不保存", key=f"confirm_skip_{idx}",
                             disabled=st.session_state.running,
                             help="跳过保存，不产生 API 调用与费用"):
                msg["confirm_state"] = "skipped"
                st.rerun()
        elif state == "saved":
            st.caption("✅ 已点击保存按钮确认，保存指令已发送")
        elif state == "skipped":
            st.caption("🚫 已跳过保存")


def _nav_entry(msg):
    """右侧「对话导航」条目 (label, title)；非导航目标返回 None

    导航目标 = **用户轮**（role=user，标签取提问文本）与 **循环轮**（kind=loop，标签取
    触发摘要）。兼容旧数据：早期循环轮未打 kind 标记，按正文首行「🔁 **循环触发**…」兜底识别。
    """
    if msg.get("role") == "user":
        one = " ".join((msg.get("content") or "").split())
        return (one, one)
    if msg.get("kind") == "loop":
        t = msg.get("loop_trigger") or {}
        label = (msg.get("loop_label") or "").strip() or "循环触发"
        title = " ".join(x for x in (t.get("triggered_at"), t.get("channel"),
                                     t.get("workflow_label"), t.get("bond_code")) if x)
        return (label, title or label)
    first = (msg.get("content") or "").lstrip().split("\n", 1)[0]
    if first.startswith("🔁"):                       # 兜底：旧循环轮（无 kind 标记）
        return (" ".join(first.replace("**", "").split()), first)
    return None


def _render_turn_nav() -> None:
    """右侧「对话导航」：按轮次列出**用户提问 + 循环触发轮**，点击平滑跳转到该轮

    轮次锚点由 `_render_history` 在每条导航目标消息前埋入（id=round-{idx}），本导航用
    `<a href="#round-{idx}">` 触发浏览器原生锚点滚动。无导航目标时整块不渲染。
    """
    msgs = st.session_state.get("messages") or []
    entries = []
    for i, m in enumerate(msgs):
        e = _nav_entry(m)
        if e:
            entries.append((i, e))
    if not entries:
        return
    items = []
    for n, (idx, (label, title)) in enumerate(entries, 1):
        short = (label[:24] + "…") if len(label) > 24 else label
        if not short:
            short = f"第 {n} 轮"
        items.append(
            f'<a class="tn-item" href="#round-{idx}" '
            f'title="{html.escape(title[:160], quote=True)}">{html.escape(short)}</a>'
        )
    st.markdown(
        f'<div class="turn-nav"><div class="tn-title"><span>🧭 对话导航</span>'
        f'<span>{len(entries)} 轮</span></div>{"".join(items)}</div>',
        unsafe_allow_html=True,
    )


def _render_history(agent=None) -> None:
    for i, msg in enumerate(st.session_state.messages):
        if _nav_entry(msg):          # 导航目标（用户轮 / 循环轮）前埋零高锚点，供右侧导航跳转
            st.markdown(f'<span id="round-{i}" class="round-anchor"></span>',
                        unsafe_allow_html=True)
        _render_message(msg, agent=agent, idx=i)


# ---------------- 侧边栏固定栏目（工作流概览 / 因子组合概览 / 模型训练） ----------------

# 槽名 → 中文工作流名（展示用，未收录的槽回退原槽名）
_SLOT_LABELS = {
    "factor_analysis": "因子分析",
    "technical_analysis:daily": "技术分析·日K",
    "technical_analysis:30min": "技术分析·30分钟",
    "intraday_analysis": "日内走势分析",
    "futures_technical_analysis:daily": "期货技术分析·日K",
    "futures_technical_analysis:30min": "期货技术分析·30分钟",
    "futures_intraday_analysis": "期货日内分析",
    "model_training": "模型训练",
    "model_group": "模型组",
}

# 机器学习「数据来源」栏：本地数据文件的扫描目录（data_source="data_file" 的取值来源）
_LOCAL_DATA_DIR = Path(__file__).parent.parent.parent / "Database" / "raw"
_LOCAL_DATA_SUFFIXES = {".csv", ".xlsx", ".xls"}

# 组合状态 → 中文
_STATUS_LABELS = {
    "draft": "草稿",
    "active": "启用",
    "finalized": "已固化",
}


def _render_init_sections() -> None:
    """侧边栏固定栏目（常驻，不随对话消失）：

    1. 工作流概览：一工作流一行（结构化读 factor_combo_store，不解析文本；
       换绑组合后刷新页面即同步），可折叠展开
    2. 因子分析：一个大板块（可折叠展开），下设两个子板块——
       · 分析参数：**实时读取分析参数暂存**（factor_combinations.json 的 fa_params 键）——
         run_factor_analysis 成功后自动同步（✅ 最近用参）；逐项展示「当前参数 / 可选参数」
         （数据来源 / 时间范围 / 分析因子组合 / 评价指标组合）
       · 因子组合概览：全部组合一行一条（ID / 名称 / 因子数 / 状态），可折叠展开
    3. 数据来源：顶级栏目（两条真实源清单：① 本地文件扫 Database/raw ② DM API）——
       2026-10-10 由「模型训练」子板块独立为同级栏目
    4. 模型训练：一个大板块（可折叠展开），下设两个子板块——
       · 训练参数（置顶）：**实时读取训练参数暂存**（model_groups.json 的 train_params 键）——
         Agent 呈现参数确认清单时为「📌 待确认」，run_ml 训练成功后转为「✅ 最近用参」；
         标题栏带状态徽标，逐项展示「当前参数 / 可选参数」
       · 模型组概览：每个模型组一行（组 ID + 成员模型名，读 model_group_store）
    """
    # 工作流概览 + 因子组合概览（共用一次存储读取）
    try:
        from bond_quant_agent.tools.factor import factor_combo_store as combo_store
        slots = combo_store.list_slots()
        combos = combo_store.list_combos()
        combo_map = {c.get("combo_id"): c for c in combos}
    except Exception as e:  # noqa: BLE001 - 展示层兜底：读取失败不阻塞聊天
        st.caption(f"组合存储读取失败：{e}")
        return

    st.divider()
    with st.expander("🔗 工作流概览", expanded=False):
        for slot in sorted(slots):
            combo_id = slots[slot]
            label = _SLOT_LABELS.get(slot, slot)
            if combo_id:
                n = len(combo_map.get(combo_id, {}).get("roster", []))
                st.markdown(f"{label} → `{combo_id}`（{n} 因子）")
            else:
                st.markdown(f"{label} → 未绑定（回退全部注册因子）")

    st.divider()
    # ② 因子分析：一个大板块（可折叠展开），下设「🧪 分析参数」「📦 因子组合概览」两个子板块
    try:
        _fa = combo_store.get_fa_params()
    except Exception:  # noqa: BLE001 - 展示层兜底：读取失败不阻塞聊天
        _fa = None
    _fa_vals = (_fa or {}).get("params") or {}
    _fa_badge = ""
    if _fa:
        _fa_ts = str(_fa.get("updated_at") or "")[5:16]  # MM-DD HH:MM
        _fa_badge = f"（✅ 最近用参 {_fa_ts}）"
    _fa_combo = (slots.get("factor_analysis") or "").strip()
    # 各频率默认范围明细（从常量表动态生成：如 5min=当日开盘至最新｜30min=近30天｜…）
    try:
        from bond_quant_agent.workflows.constants import (
            FACTOR_ANALYSIS_RANGES as _FA_RANGES,
            describe_range_table as _describe_ranges,
        )
        _fa_default_range = f"按频率默认（{_describe_ranges(_FA_RANGES)}）"
    except Exception:  # noqa: BLE001 - 展示层兜底
        _fa_default_range = "按频率默认"
    with st.expander("🧮 因子分析", expanded=False):
        # 子板块 1：分析参数（实时读取「分析参数暂存」：run_factor_analysis 成功后自动同步）
        with st.expander(f"🧪 分析参数{_fa_badge}", expanded=False):
            if not _fa:
                st.caption("尚未记录——跑一次因子分析后自动同步")
            _fa_items = [
                ("数据来源", "可选：DM API / 本地文件", "DM API（默认）"),
                ("时间范围", "可选：按频率默认 / 指定起止", _fa_default_range),
                ("分析因子组合", "可选：见「因子组合概览」（未绑定时回退全部注册因子）",
                 f"`{_fa_combo}`（槽绑定）" if _fa_combo else "未绑定（回退全部注册因子）"),
                ("评价指标组合", "固定四项（暂不可切换）", "IC / Rank IC / 多空收益 / 分布统计"),
            ]
            for _fl, _fh, _fd in _fa_items:
                _fc = _fa_vals.get(_fl) or _fd
                st.markdown(f"**{_fl}**")
                st.caption(f"当前：{_fc}　｜　{_fh}")

        # 子板块 2：因子组合概览（原顶层栏目移入；默认折叠，点击展开省侧边栏纵向空间）
        bound = {cid for cid in slots.values() if cid}
        with st.expander("📦 因子组合概览", expanded=False):
            for c in sorted(combos, key=lambda x: x.get("combo_id", "")):
                cid = c.get("combo_id", "?")
                name = c.get("name", "")
                n = len(c.get("roster", []))
                status = _STATUS_LABELS.get(c.get("status"), c.get("status", ""))
                mark = " 🔗" if cid in bound else ""
                st.markdown(f"`{cid}` {name}（{n} 因子 · {status}）{mark}")

    # ④ 模型训练：结构化读 model_group_store 的槽绑定与模型组清单（不解析文本）
    try:
        from bond_quant_agent.tools.model import model_group_store as mg_store
        mg_slots = mg_store.list_slots()
        mg_groups = mg_store.list_groups()
    except Exception as e:  # noqa: BLE001 - 展示层兜底：读取失败不阻塞聊天
        st.caption(f"模型组存储读取失败：{e}")
        return

    # ④ 模型训练（一个大板块，下设模型组概览 / 数据来源 / 训练参数三个子板块；默认折叠）
    bound_gid = (mg_slots.get("model_group") or "").strip()
    train_combo = (slots.get("model_training") or "").strip()
    avail_groups = " / ".join(f"`{g.get('group_id', '')}`" for g in mg_groups) or "（无）"
    local_files = (
        sorted(
            p.name for p in _LOCAL_DATA_DIR.iterdir()
            if p.suffix.lower() in _LOCAL_DATA_SUFFIXES
            and not p.name.startswith(("_", "~$"))  # 跳过 __repro 之类的临时/半成品文件
        )
        if _LOCAL_DATA_DIR.is_dir() else []
    )

    st.divider()
    # ③ 数据来源（顶级栏目，2026-10-10 由「模型训练」子板块独立为同级；两条真实源清单）
    with st.expander("🧭 数据来源", expanded=False):
        st.markdown('**① 本地文件**（`data_source="data_file"`）')
        st.caption("目录：`Database/raw/`")
        if local_files:
            for _name in local_files[:12]:
                st.caption(f"`{_name}`")
            if len(local_files) > 12:
                st.caption(f"　…… 另有 {len(local_files) - 12} 个")
        else:
            st.caption("暂无 —— 该目录下没有 CSV / Excel 文件")
        st.markdown('**② DM API**（`data_source="bond_code"`）')
        st.caption("债券代码 + 频率（daily / 30min / 5min）+ 起止日期")

    # ④ 模型训练（可折叠大板块，下设「训练参数[置顶] · 模型组概览」两个子板块；默认折叠）
    st.divider()
    with st.expander("🤖 模型训练", expanded=False):
        # 子板块 1：训练参数（置顶；实时读取「训练参数暂存」：Agent 指定参数时为待确认，
        #            run_ml 训练成功后自动转为「最近用参」——2026-10-10）
        try:
            _tp = mg_store.get_train_params()
        except Exception:  # noqa: BLE001 - 展示层兜底：读取失败不阻塞聊天
            _tp = None
        _tp_vals = (_tp or {}).get("params") or {}
        _tp_badge = ""
        if _tp:
            _ts = str(_tp.get("updated_at") or "")[5:16]  # MM-DD HH:MM
            _tp_badge = (
                f"（✅ 最近用参 {_ts}）" if _tp.get("status") == "used"
                else f"（📌 待确认 {_ts}）"
            )
        with st.expander(f"🧪 训练参数{_tp_badge}", expanded=False):
            if not _tp:
                st.caption("尚未记录——对话中指定参数后自动同步（训练成功后转为「最近用参」）")
            _items = [
                ("数据来源", "可选：本地文件 / DM API", "待指定"),
                ("时间范围", "可选：起止日期 / 文件内全部", "待指定"),
                ("目标列", "可选：涨跌方向 / 收益率数值", "待指定"),
                ("模型组", f"可选：{avail_groups}",
                 f"`{bound_gid}`（槽绑定）" if bound_gid else "未绑定"),
                ("特征来源", "因子组合优先；槽为空时由你指定缓存特征列",
                 f"`{train_combo}`（槽绑定组合）" if train_combo else "未绑定"),
                ("超参搜索", "可选：`grid_search` / `random_search`", "`grid_search`（默认）"),
                ("评价指标", "可选：`accuracy` / `roc_auc` / `f1`", "`accuracy`（默认）"),
            ]
            for _label, _hint, _default in _items:
                _cur = _tp_vals.get(_label) or _default
                st.markdown(f"**{_label}**")
                st.caption(f"当前：{_cur}　｜　{_hint}")

        # 子板块 2：模型组概览（每个模型组一行，只留组 ID 与成员模型名）
        with st.expander("📚 模型组概览", expanded=False):
            for g in sorted(mg_groups, key=lambda x: x.get("group_id", "")):
                gid = g.get("group_id", "?")
                members = [r.get("name", "") for r in g.get("roster", [])]
                st.markdown(f"**{gid}**　成员：{'、'.join(members) or '（空）'}")


# ---------------- 侧边栏「🔁 循环模块」（2026-10-15 新增） ----------------

_LOOP_STATUS_BADGES = {
    "active": "✅ 生效中",
    "inactive": "⏸ 已暂停",
}


def _render_loop_section() -> None:
    """侧边栏「🔁 循环模块」顶级栏目（排在「🤖 模型训练」之后），自上而下：

    1. 一键开关（循环状态）：st.toggle 即时切换开启/关闭，写回 loop_config.json
    2. 循环参数看板（参数模式）：实时读取 loop_params，带状态徽标（📌 待确认 / ✅ 生效中 / ⏸ 已暂停）
    3. 循环工作流（槽模式）：展示 slots.loop_workflow 当前指向
    4. 最近触发记录（只读）：最近 N 次触发的时间 / 通路 / 债券 / 执行结果
    """
    try:
        from bond_quant_agent.tools.infra import loop_store
    except Exception as e:  # noqa: BLE001 - 展示层兜底：读取失败不阻塞聊天
        st.caption(f"循环模块加载失败：{e}")
        return

    lp = loop_store.get_loop_params()
    rules = lp.get("rules") or loop_store.DEFAULT_RULES
    disp = lp.get("params") or {}
    slots = loop_store.list_slots()
    wf = slots.get("loop_workflow", "intraday_analysis")
    active = lp.get("status") == "active"
    pending = bool(lp.get("params_pending"))

    st.divider()
    with st.expander("🔁 循环模块", expanded=False):
        # ① 一键开关（循环状态）
        # 循环状态真源 = loop_config.json；对话内 manage_loop set_state 也能改它。而 Streamlit
        # 控件的 session 状态一旦建立即优先于 value 参数——若不同步，对话里「开启循环」后页面
        # 重跑会用陈旧的控件值再把状态改回去（实测：控件返回 False 而配置为 active）。故每次
        # 渲染先按配置真值校准控件状态（仅在不一致时，故不会覆盖用户刚点的开关）。
        if st.session_state.get("loop_toggle_seen") != active:
            st.session_state["loop_toggle"] = active
            st.session_state["loop_toggle_seen"] = active
        new_state = st.toggle(
            "循环状态（一键开关）",
            key="loop_toggle",
            help="开启后：按循环周期（整点/半点）或循环条件（现券收益率 bp / 期货价格点）自动执行循环工作流",
        )
        if new_state != active:
            if new_state:
                # 开启前置校验：目标标的须与循环工作流匹配（否则条件监测取错接口、整条循环空转）
                from bond_quant_agent.workflows.constants import is_futures_code
                _t = loop_store.WORKFLOW_INSTRUMENT.get(wf, "bond")
                if (_t == "futures") != is_futures_code(str(rules.get("bond_code", ""))):
                    st.session_state["loop_toggle"] = False
                    st.session_state["loop_toggle_seen"] = False
                    st.error("目标标的与当前循环工作流不匹配，已阻止开启；请在对话中调整后再试")
                    st.rerun()
            lp = loop_store.set_loop_state(new_state)
            active = new_state
            # 循环状态变更写会话日志（文件 + 终端镜像）；终端/日志属旁路视图，任何异常都不得拖垮页面
            try:
                _chat_log(st.session_state.session_id, "system", "process",
                          text=f"[LOOP] 🔁 循环状态已{'开启' if new_state else '关闭'}（Web 侧边栏一键开关）")
            except Exception:  # noqa: BLE001 - 旁路视图兜底
                pass
            st.rerun()

        # ② 循环参数看板（参数模式，实时读取）
        badge = "📌 待确认" if pending else _LOOP_STATUS_BADGES.get(lp.get("status"), "")
        with st.expander(f"🧪 循环参数（{badge}）", expanded=False):
            _items = [
                ("循环周期", "可选：整点触发 / 每半小时 / 关闭（对话中可调）"),
                ("循环条件", "可选：5min 收盘较前一根变动 ≥ 阈值（现券 bp / 期货 点）/ 关闭"),
                ("目标标的", "现券纯数字（如 2600004）/ 国债期货 T/TF/TS/TL+数字（如 T2612）"),
                ("监控频率", "监控点间隔（同时是心跳频率）"),
                ("触发冷却", "两次自动执行的最小间隔"),
                ("交易时段", "时段外休眠，不取数不判定"),
                ("单日触发上限", "费用护栏，超出即暂停并提示"),
            ]
            for _label, _hint in _items:
                _cur = disp.get(_label) or "—"
                st.markdown(f"**{_label}**")
                st.caption(f"当前：{_cur}　｜　{_hint}")

        # ③ 循环工作流（槽模式）
        wf_label = loop_store.ALLOWED_WORKFLOWS.get(wf, wf)
        st.markdown(f"**循环工作流（槽）**：{wf_label}（`{wf}`）")
        st.caption("触发后执行的工作流；对话中可切换")
        # 标的匹配提示：工作流与目标标的错配时条件监测会取错接口，开启前须纠正
        try:
            from bond_quant_agent.workflows.constants import is_futures_code
            _target = loop_store.WORKFLOW_INSTRUMENT.get(wf, "bond")
            _code = str(rules.get("bond_code", ""))
            if (_target == "futures") != is_futures_code(_code):
                st.warning(
                    f"目标标的「{_code}」与当前工作流「{wf_label}」不匹配，"
                    "请在对话中调整后再开启循环"
                )
        except Exception:  # noqa: BLE001 - 展示旁路兜底
            pass

        # ④ 最近触发记录（只读）
        with st.expander("🕘 最近触发", expanded=False):
            logs = loop_store.read_recent_logs(n=5)
            if not logs:
                st.caption("今日暂无循环触发记录")
            for r in logs:
                st.markdown(
                    f"`{(r.get('ts') or '')[11:19]}`　{r.get('channel', '')}　"
                    f"{r.get('bond_code', '')}　{r.get('result', '')}"
                )
                if r.get("cond_desc"):
                    st.caption(f"　{r['cond_desc']}")


# ---------------- 右上角「💬 历史会话」弹层（2026-10-20 新增，2026-10-26 移至右上角） ----------------

# 历史会话分组顺序（group_bucket 的取值）
_SESSION_BUCKET_ORDER = ["今天", "昨天", "本周内", "更早"]


def _persist_current_session(agent) -> None:
    """把当前会话要素落盘（无消息则跳过档案，仅缓存仍保存）

    会话要素由会话管理模块统一保存：会话档案（会话状态 + 展示消息）落
    `Sessionbase/sessions/<sid>.json`，缓存资源落 `Sessionbase/cache/<sid>/`，
    历史上下文由 checkpointer 按 thread_id 自动持久化。
    """
    try:
        msgs = st.session_state.get("messages") or []
        if not msgs:
            agent.save_session()          # 无展示消息：仍保存缓存资源
            return
        agent.save_session(msgs)
    except Exception as e:  # noqa: BLE001 - 落盘失败不得阻断对话，但必须留痕
        print(f"[WARN] 会话保存失败：{e}")
        try:
            _chat_log(
                st.session_state.get("session_id", "unknown"),
                "system",
                "session_save_error",
                error=str(e),
            )
        except Exception:
            pass
        try:
            st.warning(f"会话保存失败：{e}。本轮结果可能未完整落盘，请检查磁盘空间或权限。")
        except Exception:
            pass


def _open_history_session(agent, sid: str) -> None:
    """进入历史会话：先存当前会话 → 切换会话空间（载入记忆与缓存）→ 载入消息

    切换后 Agent 的 checkpointer 按目标 thread_id 载入历史，后续提问是**真续上下文**；
    缓存资源由会话管理模块从 `Sessionbase/cache/<sid>/` 原地覆盖恢复。
    """
    if not hasattr(agent, "switch_session"):
        st.warning("当前 Agent 实例为旧版本，请点击右上角「重启 Agent」后重试")
        return
    if _session_ops_busy():
        st.warning("任务执行中，暂不能切换会话（请等待本轮结束）")
        return
    try:
        from bond_quant_agent.session import element_store
        rec = element_store.load_profile(sid)
    except Exception as e:  # noqa: BLE001 - 展示层兜底
        st.warning(f"读取历史会话失败：{e}")
        return
    if not rec:
        st.warning("该历史会话已不存在")
        return
    _persist_current_session(agent)                       # 先把当前会话存档，避免丢失
    try:
        space = agent.switch_session(sid)                 # 切会话空间（记忆 + 缓存）
    except Exception as e:  # noqa: BLE001 - 展示层兜底
        st.warning(f"切换历史会话失败：{e}")
        return
    st.session_state.messages = rec.get("messages") or []
    st.session_state.session_id = space.sid
    st.rerun()


def _render_history_sessions_body(agent) -> None:
    """右上角「历史会话」弹层内容体：按 今天/昨天/本周内/更早 分组列出，点击进入继续

    每会话一个档案（`Sessionbase/sessions/<sid>.json`）；进入即切会话空间，
    实现「真续上下文 + 缓存恢复」。执行中（running）禁用进入/删除，避免与进行中的任务抢占同一 Agent。
    """
    try:
        from bond_quant_agent.session import element_store
    except Exception as e:  # noqa: BLE001 - 展示层兜底：读取失败不阻塞聊天
        st.caption(f"历史会话加载失败：{e}")
        return

    sessions = element_store.list_profiles()
    busy = _session_ops_busy()
    current_sid = st.session_state.get("session_id")

    st.markdown(f"**历史会话（{len(sessions)}）**")
    st.button("💾 存档当前对话", use_container_width=True, disabled=busy,
              key="hist_save_current",
              on_click=lambda: _persist_current_session(agent),
              help="把当前对话立即写入历史会话列表（每轮结束也会自动存档）")
    st.caption("新对话点右上角「＋」开启；点击下方任一条即可进入该会话继续")

    if not sessions:
        st.caption("暂无历史会话——发一条消息后自动存档")
        return

    grouped: Dict[str, list] = {b: [] for b in _SESSION_BUCKET_ORDER}
    for rec in sessions:
        grouped[element_store.group_bucket(rec.get("updated_at"))].append(rec)
    for bucket in _SESSION_BUCKET_ORDER:
        items = grouped.get(bucket) or []
        if not items:
            continue
        st.markdown(f"**{bucket}**（{len(items)}）")
        for rec in items:
            sid = rec.get("sid") or ""
            is_current = sid == current_sid
            title = rec.get("title") or "（空会话）"
            ts = str(rec.get("updated_at") or "")[5:16]     # MM-DD HH:MM
            # 无 thread_id 的旧会话（记忆持久化上线前存的）：只能回看，续接不了上下文
            _mem = "记忆可续接" if rec.get("thread_id") else "仅回看（无记忆）"
            c_open, c_del = st.columns([0.82, 0.18])
            if c_open.button(
                f"{'▶ ' if is_current else ''}{title}",
                key=f"hist_open_{sid}", use_container_width=True, disabled=busy,
                help=f"进入该会话继续（{rec.get('message_count', 0)} 条消息 · {ts} · {_mem}）",
            ):
                _open_history_session(agent, sid)
            if c_del.button("🗑", key=f"hist_del_{sid}",
                            use_container_width=True, disabled=busy or is_current,
                            help="删除该历史会话（档案 + 缓存 + 记忆）" if not is_current
                                 else "当前会话不可删除"):
                ok = agent.delete_session(sid)
                if not ok:
                    st.error("删除未完成：会话记忆删除失败，档案与缓存已保留，请重试。")
                else:
                    st.rerun()


def _start_new_session(agent) -> None:
    """新会话：先存档当前会话要素 → 新建会话空间 → 清空页面消息（长期记忆保留）"""
    if _session_ops_busy():
        st.warning("任务执行中，暂不能新建会话（请等待本轮结束）")
        return
    _persist_current_session(agent)
    space = agent.new_session()
    st.session_state.messages = []
    st.session_state.session_id = space.sid
    _chat_log(st.session_state.session_id, "system", "lifecycle", event="session_start")
    st.rerun()


def _restart_agent(agent, loop_sched) -> None:
    """重启 Agent：存当前会话要素 → 清 DM API 缓存 → 停循环线程 → 重建实例 → 页面历史清空"""
    if _session_ops_busy():
        st.warning("任务执行中，暂不能重启 Agent（请等待本轮结束）")
        return
    _chat_log(st.session_state.session_id, "system", "lifecycle", event="agent_restart")
    _persist_current_session(agent)          # 先保存会话要素，避免重启丢失缓存
    try:
        from agent_main import _clear_cache_on_startup  # 复用启动行为：清 DM API 缓存
        _clear_cache_on_startup()
    except Exception as e:  # noqa: BLE001 - 旁路兜底，不得阻塞重启
        print(f"[WARN] 重启 Agent 时清理 DM API 缓存失败：{e}")
    st.session_state.messages = []
    # 置空会话 id：重建后的新 Agent 会创建新会话空间，由页面初始化时绑定
    st.session_state.session_id = None
    # 先停掉循环调度线程：st.cache_resource.clear() 会连 _get_loop_scheduler 一起清掉，
    # 若不停旧线程，它会成为孤儿后台线程继续按旧配置判定、并把自动轮次派发给已被销毁的
    # 旧 Agent 实例（与新建调度器并存 → 重复触发）。stop() 置停止信号，线程在下次唤醒即退出。
    try:
        if loop_sched is not None:
            loop_sched.stop()
    except Exception:  # noqa: BLE001 - 旁路兜底，不得阻塞重启
        pass
    st.cache_resource.clear()  # 销毁缓存的 Agent 实例 → 下次脚本运行自动重建
    st.rerun()


def _render_top_actions(agent, loop_sched) -> None:
    """右上角固定图标栏：历史会话（弹层）/ 新会话 / 重启 Agent

    图标式入口（Material Symbols）：历史会话点开为分组列表弹层，进入任一条即切线程
    续接记忆；新会话与重启在执行中禁用，避免与进行中的任务抢占同一个 Agent。
    """
    busy = _session_ops_busy()
    with st.container(key="top_actions"):
        c_hist, c_new, c_restart = st.columns(3)
        with c_hist:
            with st.popover("历史会话", icon=":material/history:", type="tertiary",
                            help="历史会话：按 今天/昨天/本周内/更早 分组回看，点击任一条进入继续"):
                _render_history_sessions_body(agent)
        with c_new:
            if st.button("新会话", icon=":material/add:", type="tertiary",
                         key="top_new_session", disabled=busy,
                         help="新会话：存档当前对话后开启全新会话（长期记忆保留，费用累计不清零）"):
                _start_new_session(agent)
        with c_restart:
            if st.button("重启 Agent", icon=":material/refresh:", type="tertiary",
                         key="top_restart_agent", disabled=busy,
                         help="重启 Agent：销毁并重建实例（工具与短期记忆重置、当前会话重开，费用与轮次清零，"
                              "清理 DM API 缓存；历史会话已保存，可从「💬 历史会话」找回；"
                              "模型/API Key 等启动级配置仍需 Ctrl+C 重启 web_main）"):
                _restart_agent(agent, loop_sched)


# ---------------- 页面 ----------------


def _running_under_streamlit() -> bool:
    # 是否处于真实 Streamlit 脚本运行上下文；被普通脚本 import（裸模式）时为 False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


def _render_page() -> None:
    # Streamlit 页面体：仅在真实 Streamlit 运行时执行；被 import 时不跑、无副作用

    try:
        agent = build_agent()
    except RuntimeError as e:
        st.error(f"❌ {e}")
        st.stop()

    # 循环模块：装配调度器（服务内单例，心跳常驻）+ 消费自动轮次的待呈消息
    # （须在会话状态初始化之后注入消息）
    try:
        loop_sched = _get_loop_scheduler()
    except Exception as e:  # noqa: BLE001 - 调度器故障不阻塞聊天
        loop_sched = None
        print(f"[WARN] 循环调度器装配失败：{e}")

    # 会话状态初始化（messages 历史消息 / running 任务执行中 / task 当前任务）
    # 会话 id 由会话管理模块的当前会话空间提供（Agent 实例创建时已新建首个会话空间）
    if not st.session_state.get("session_id"):
        space = getattr(agent, "current_session", None)
        st.session_state.session_id = space.sid if space else f"sess_{datetime.now():%Y%m%d_%H%M%S_%f}"
        _chat_log(st.session_state.session_id, "system", "lifecycle", event="session_start")
    if "messages" not in st.session_state:
        st.session_state.messages = []  # [{"role", "content", "images": []}]
    if "running" not in st.session_state:
        st.session_state.running = False
    if "task" not in st.session_state:
        st.session_state.task = None  # {"thread": Thread, "holder": dict}

    # 自动轮次的待呈消息注入会话历史（页面每次运行消费一次）
    _inject_pending_loop_messages(agent)
    # 手动任务互斥标志：用户任务执行中、或停止后仍有孤轮在后台收尾时，循环触发跳过
    # （避免同一 Agent 并发对话）
    if loop_sched is not None:
        loop_sched.manual_busy = bool(st.session_state.running) or _has_live_orphans()

    # ---- 主区右上角：会话操作图标栏（历史会话 / 新会话 / 重启 Agent）----
    _render_top_actions(agent, loop_sched)

    # ---- 侧边栏：状态区 ----
    with st.sidebar:
        st.markdown(
            '<div class="bq-brand">'
            '<div class="bq-brand-mark">BQ</div>'
            '<div><div class="bq-brand-title">债券量化分析 Agent</div>'
            '<div class="bq-brand-sub">BOND QUANT RESEARCH</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="bq-model-chip"><span class="bq-dot"></span>'
            f'模型 · {html.escape(str(agent.model))}</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="bq-mini-label">会话状态</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        cost_slot = c1.empty()
        round_slot = c2.empty()
        cost_slot.metric("累计 API 费用", f"¥{agent.total_cost:.4f}")
        round_slot.metric("对话轮次", agent.round_count)
        if _has_live_orphans():
            st.caption("⏳ 上一轮已停止，后台仍在收尾：新一轮指令会自动排队，待其结束后执行")
        st.divider()
        # 固定栏目（🔗 工作流概览 / 📦 因子组合概览 / 🤖 模型训练
        #          [内含 📚 模型组概览 · 🧭 数据来源 · 🧪 训练参数] / 🔁 循环模块，
        #          均可折叠展开）
        _render_init_sections()
        _render_loop_section()
        st.divider()
        st.caption("CLI 通道并行可用：`python agent_main.py`\n\n停止本服务：启动窗口按 Ctrl+C")

    # ---- 主区：历史消息 ----
    if not st.session_state.messages:
        # 欢迎英雄区 + 示例指令一键开始（点击即提交，无需打字）
        st.markdown(
            '<div class="bq-hero">'
            '<div class="bq-hero-head">'
            '<span class="bq-hero-mark">BQ</span>'
            '<span class="bq-hero-kicker">BOND QUANT RESEARCH ASSISTANT</span>'
            '</div>'
            '<div class="bq-hero-title">用一句话，完成一次完整的<em>债券研究</em></div>'
            '<div class="bq-hero-sub">日内走势、技术面、因子评估、模型训练与策略回测，'
            '交给 Agent 自动编排执行。</div>'
            '<div class="bq-hero-chips"><span>日内走势</span><span>技术分析</span>'
            '<span>因子评估</span><span>模型训练</span><span>策略回测</span></div>'
            '</div>'
            '<div class="bq-example-label">选择一条示例开始'
            '<span>或直接在下方输入自然语言指令</span></div>',
            unsafe_allow_html=True,
        )
        _examples = [
            "分析 2600004 今天日内走势",
            "生成 2600004 的技术分析报告",
            "跑一遍 2600004 的因子分析",
            "查看当前因子组合绑定情况",
        ]
        _example_icons = [
            ":material/show_chart:",
            ":material/description:",
            ":material/functions:",
            ":material/link:",
        ]
        with st.container(key="example_cards"):
            ex_cols = st.columns(2)
            for _i, _ex in enumerate(_examples):
                with ex_cols[_i % 2]:
                    if st.button(_ex, key=f"example_{_i}", icon=_example_icons[_i],
                                 use_container_width=True,
                                 disabled=st.session_state.running):
                        _start_task(agent, _ex)
    _render_history(agent)
    _render_turn_nav()  # 右侧「对话导航」：按轮次跳转（固定浮层，随页面每次运行刷新）
    # 无人值守探针：定时探测循环待呈消息，有新报告就整页重跑让它自动进会话
    _watch_pending_loop_messages()

    # ---- 任务执行中：思考过程实时输出 + 正文实时直播（片段级每秒自动刷新） ----
    if st.session_state.task is not None:
        _render_live_panel(agent)

    # ---- 输入框（任务执行中禁用，防任务叠加） ----
    prompt = st.chat_input(
        "输入自然语言指令，例如：分析 2600004.IB 今天的技术面",
        disabled=st.session_state.running,
    )
    if prompt and not st.session_state.running:
        _start_task(agent, prompt)

if _running_under_streamlit():
    _render_page()
