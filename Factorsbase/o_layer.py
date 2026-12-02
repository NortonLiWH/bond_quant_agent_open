# -*- coding: utf-8 -*-
"""
O 层（基础层）— 原始因子定义字典
================================

O 层是整个量化因子库的底座：C/F 因子用到的每一个原始字段，都必须在此声明并落盘。
本文件只保存「定义」，不承载行为；数据落盘与检验由 tools/data/o_layer_store.py 负责。

字段命名：o_ 前缀。C/F 表达式沿用 close/open/high/low/volume 价格别名，
由 O 适配层从 o_* 统一映射，兼容历史因子与测试。
"""

O_CONTRACT_VERSION = 'o-1.0'

# aliases_by_price_type：不同价格口径下的源列名候选（按顺序取第一个存在的列）
O_FIELDS = {
    'o_time': {
        'label': '时间戳', 'dtype': 'datetime', 'required': True,
        'aliases': ['transact_time', 'datetime', 'issue_date'],
    },
    'o_code': {
        'label': '证券代码', 'dtype': 'str', 'required': True,
        'aliases': ['code'],
    },
    'o_period': {
        'label': '周期', 'dtype': 'str', 'required': True,
        'aliases': ['frequency', 'kline_type'],
    },
    'o_open': {
        'label': '开盘价', 'dtype': 'float', 'required': True,
        'aliases_by_price_type': {
            'net_price': ['open_net_price', 'open'],
            'yield': ['open_yield', 'open'],
            'price': ['open_price', 'open'],
        },
    },
    'o_high': {
        'label': '最高价', 'dtype': 'float', 'required': True,
        'aliases_by_price_type': {
            'net_price': ['high_net_price', 'high'],
            'yield': ['high_yield', 'high'],
            'price': ['high_price', 'high'],
        },
    },
    'o_low': {
        'label': '最低价', 'dtype': 'float', 'required': True,
        'aliases_by_price_type': {
            'net_price': ['low_net_price', 'low'],
            'yield': ['low_yield', 'low'],
            'price': ['low_price', 'low'],
        },
    },
    'o_close': {
        'label': '收盘价', 'dtype': 'float', 'required': True,
        'aliases_by_price_type': {
            'net_price': ['close_net_price', 'close'],
            'yield': ['close_yield', 'close'],
            'price': ['close_price', 'close'],
        },
    },
    'o_volume': {
        'label': '成交量', 'dtype': 'float', 'required': False,
        'aliases': ['volume'],
        'fallback': ['trade_num'],  # 债券 OTC 无成交量时用成交笔数代理
    },
    'o_trade_num': {
        'label': '成交笔数', 'dtype': 'float', 'required': False,
        'aliases': ['trade_num'],
    },
    'o_gvn_trade_num': {
        'label': 'Gvn 方向成交笔数', 'dtype': 'float', 'required': False,
        'aliases': ['gvn_trade_num'],
    },
    'o_tkn_trade_num': {
        'label': 'Tkn 方向成交笔数', 'dtype': 'float', 'required': False,
        'aliases': ['tkn_trade_num'],
    },
    'o_trade_method': {
        'label': '成交方式', 'dtype': 'str', 'required': False,
        'aliases': ['trade_method'],
    },
    'o_amount': {
        'label': '成交金额', 'dtype': 'float', 'required': False,
        'aliases': ['amount', 'money'],
    },
    'o_open_interest': {
        'label': '持仓量', 'dtype': 'float', 'required': False,
        'aliases': ['open_interest'],
    },
    'o_oi_change': {
        'label': '持仓变化', 'dtype': 'float', 'required': False,
        'aliases': ['oi_change'],
    },
    'o_volume_change': {
        'label': '成交量变化', 'dtype': 'float', 'required': False,
        'aliases': ['volume_change'],
    },
    'o_settlement_price': {
        'label': '结算价', 'dtype': 'float', 'required': False,
        'aliases': ['settlement_price'],
    },
}

# 价格别名（供 C/F 表达式兼容使用）
PRICE_ALIASES = {
    'o_open': 'open', 'o_high': 'high', 'o_low': 'low', 'o_close': 'close',
    'o_volume': 'volume', 'o_trade_num': 'trade_num',
    'o_gvn_trade_num': 'gvn_trade_num', 'o_tkn_trade_num': 'tkn_trade_num',
}

# 核心必填字段（其它字段按组合需求条件必填）
CORE_REQUIRED = ['o_time', 'o_code', 'o_period', 'o_open', 'o_high', 'o_low', 'o_close']
