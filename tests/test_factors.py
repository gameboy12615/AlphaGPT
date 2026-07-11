"""特征工程单元测试。"""

import torch
import pytest
from model_core.factors import FeatureEngineer, AdvancedFactorEngineer, MemeIndicators
from model_core.vocab import FORMULA_VOCAB


@pytest.fixture
def raw_data():
    """构造合成原始数据: [Tokens=8, Time=120]"""
    torch.manual_seed(42)
    n_tokens, n_time = 8, 120
    close = torch.cumprod(1 + torch.randn(n_tokens, n_time) * 0.02, dim=1) + 1.0
    return {
        'open': close * (1 + torch.randn(n_tokens, n_time) * 0.005),
        'high': close * (1 + torch.abs(torch.randn(n_tokens, n_time)) * 0.01),
        'low': close * (1 - torch.abs(torch.randn(n_tokens, n_time)) * 0.01),
        'close': close,
        'volume': torch.abs(torch.randn(n_tokens, n_time)) * 1000 + 100,
        'liquidity': torch.abs(torch.randn(n_tokens, n_time)) * 500000 + 100000,
        'fdv': torch.abs(torch.randn(n_tokens, n_time)) * 10000000 + 5000000,
    }


class TestFeatureEngineer:
    """测试6维基础特征工程（legacy，主流程已切换至 AdvancedFactorEngineer）"""

    def test_output_shape(self, raw_data):
        """基础特征张量形状应为 [Tokens, 6, Time]"""
        features = FeatureEngineer.compute_features(raw_data)
        assert features.shape == (8, 6, 120)

    def test_vocab_feature_count(self):
        """vocab 特征数应为 12（含高级因子）"""
        assert FORMULA_VOCAB.feature_count == 12

    def test_no_nan(self, raw_data):
        """特征不应包含 NaN"""
        features = FeatureEngineer.compute_features(raw_data)
        assert not torch.isnan(features).any()

    def test_no_inf(self, raw_data):
        """特征不应包含 Inf"""
        features = FeatureEngineer.compute_features(raw_data)
        assert not torch.isinf(features).any()

    def test_robust_norm_clamp(self, raw_data):
        """MAD 归一化后值应在 [-5, 5] 范围内"""
        features = FeatureEngineer.compute_features(raw_data)
        # liq_score (index 1) 不做归一化，检查归一化后的因子
        for i in [0, 3, 4, 5]:  # ret, fomo, dev, log_vol
            assert features[:, i, :].min() >= -5.0
            assert features[:, i, :].max() <= 5.0


class TestAdvancedFactorEngineer:
    """测试12维高级特征工程"""

    def test_output_shape(self, raw_data):
        """高级特征张量形状应为 [Tokens, 12, Time]"""
        engineer = AdvancedFactorEngineer()
        features = engineer.compute_advanced_features(raw_data)
        assert features.shape == (8, 12, 120)

    def test_no_nan(self, raw_data):
        """高级特征不应包含 NaN"""
        engineer = AdvancedFactorEngineer()
        features = engineer.compute_advanced_features(raw_data)
        assert not torch.isnan(features).any()

    def test_no_inf(self, raw_data):
        """高级特征不应包含 Inf"""
        engineer = AdvancedFactorEngineer()
        features = engineer.compute_advanced_features(raw_data)
        assert not torch.isinf(features).any()


class TestMemeIndicators:
    """测试指标计算"""

    def test_liquidity_health_range(self, raw_data):
        """流动性健康度应在 [0, 1]"""
        score = MemeIndicators.liquidity_health(raw_data['liquidity'], raw_data['fdv'])
        assert score.min() >= 0.0
        assert score.max() <= 1.0

    def test_buy_sell_imbalance_range(self, raw_data):
        """买卖压力应在 [-1, 1]"""
        pressure = MemeIndicators.buy_sell_imbalance(
            raw_data['close'], raw_data['open'], raw_data['high'], raw_data['low']
        )
        assert pressure.min() >= -1.0
        assert pressure.max() <= 1.0

    def test_momentum_reversal_binary(self, raw_data):
        """动量反转应为 0 或 1"""
        rev = MemeIndicators.momentum_reversal(raw_data['close'])
        unique_vals = set(rev.unique().tolist())
        assert unique_vals.issubset({0.0, 1.0})

    def test_relative_strength_range(self, raw_data):
        """RSI 归一化后应在 [-1, 1]"""
        rs = MemeIndicators.relative_strength(
            raw_data['close'], raw_data['high'], raw_data['low']
        )
        assert rs.min() >= -1.0
        assert rs.max() <= 1.0
