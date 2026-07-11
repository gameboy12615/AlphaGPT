"""[DEPRECATED] 旧版数据清洗处理器。

本模块未被主流程引用。数据清洗逻辑现由 model_core/factors.py 的
FeatureEngineer 在张量层面完成，不再需要 DataFrame 级别的预处理。

保留此文件仅供参考，后续版本可能移除。
"""

import warnings
warnings.warn(
    "data_pipeline.processor is deprecated and not used in the main pipeline. "
    "Factor computation is handled by model_core/factors.py.",
    DeprecationWarning,
    stacklevel=2,
)

import pandas as pd
import numpy as np
from loguru import logger

class DataProcessor:
    @staticmethod
    def clean_ohlcv(df):
        if df.empty: return df

        df = df.drop_duplicates(subset=['time', 'address'], keep='last')
        
        df = df.sort_values('time')
        df['close'] = df['close'].ffill()
        df['open'] = df['open'].fillna(df['close'])
        df['high'] = df['high'].fillna(df['close'])
        df['low'] = df['low'].fillna(df['close'])
        df['volume'] = df['volume'].fillna(0)
        
        df = df[df['close'] > 1e-15]
        
        return df

    @staticmethod
    def add_basic_factors(df):
        # Log Returns
        df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
        
        # Realized Volatility
        df['volatility'] = df['log_ret'].rolling(window=20).std()
        
        # Volume Shock
        vol_ma = df['volume'].rolling(window=20).mean() + 1e-6
        df['vol_shock'] = df['volume'] / vol_ma
        
        # Price Trend
        ma_long = df['close'].rolling(window=60).mean()
        df['trend'] = np.where(df['close'] > ma_long, 1, -1)
        
        # Robust Normalization
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        return df