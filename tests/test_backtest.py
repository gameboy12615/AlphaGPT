"""回测引擎单元测试。"""

import torch
import pytest
from model_core.backtest import MemeBacktest


@pytest.fixture
def backtest():
    return MemeBacktest()


@pytest.fixture
def raw_data():
    """构造合成原始数据: [Tokens=10, Time=100]"""
    torch.manual_seed(42)
    n_tokens, n_time = 10, 100
    close = torch.cumprod(1 + torch.randn(n_tokens, n_time) * 0.02, dim=1) + 1.0
    return {
        'open': close,
        'high': close * 1.01,
        'low': close * 0.99,
        'close': close,
        'volume': torch.abs(torch.randn(n_tokens, n_time)) * 1000 + 100,
        'liquidity': torch.ones(n_tokens, n_time) * 1000000,  # 高于 min_liq=500000
        'fdv': torch.ones(n_tokens, n_time) * 50000000,
    }


@pytest.fixture
def target_ret(raw_data):
    """构造目标收益: open[t+1] 到 open[t+2] 的对数收益"""
    op = raw_data['open']
    t1 = torch.roll(op, -1, dims=1)
    t2 = torch.roll(op, -2, dims=1)
    ret = torch.log(t2 / (t1 + 1e-9))
    ret[:, -2:] = 0.0
    return ret


class TestMemeBacktest:
    """测试回测引擎"""

    def test_evaluate_returns_tuple(self, backtest, raw_data, target_ret):
        """evaluate 应返回 (score, cum_ret)"""
        factors = torch.randn(10, 100)
        score, cum_ret = backtest.evaluate(factors, raw_data, target_ret)
        assert isinstance(score, torch.Tensor)
        assert isinstance(cum_ret, float)

    def test_evaluate_score_is_scalar(self, backtest, raw_data, target_ret):
        """score 应为标量张量（中位数）"""
        factors = torch.randn(10, 100)
        score, _ = backtest.evaluate(factors, raw_data, target_ret)
        assert score.dim() == 0

    def test_low_activity_penalty(self, backtest, raw_data, target_ret):
        """交易次数太少应得 -10 分"""
        # 全零因子 -> sigmoid=0.5 -> 不超过 0.85 阈值 -> 无仓位 -> 活跃度=0
        factors = torch.zeros(10, 100)
        score, _ = backtest.evaluate(factors, raw_data, target_ret)
        assert score.item() == -10.0

    def test_high_signal_more_trades(self, backtest, raw_data, target_ret):
        """高信号因子应比零信号因子得分更高（或至少不是 -10）"""
        # 高正值因子 -> sigmoid 接近 1 -> 超过 0.85 阈值 -> 有仓位
        factors = torch.ones(10, 100) * 10.0
        score, _ = backtest.evaluate(factors, raw_data, target_ret)
        assert score.item() != -10.0

    def test_low_liquidity_blocks_trading(self, backtest, target_ret):
        """流动性不足时应无仓位"""
        raw_low_liq = {
            'open': torch.ones(10, 100),
            'high': torch.ones(10, 100),
            'low': torch.ones(10, 100),
            'close': torch.ones(10, 100),
            'volume': torch.zeros(10, 100),
            'liquidity': torch.ones(10, 100) * 100,  # 远低于 min_liq=500000
            'fdv': torch.ones(10, 100) * 1000,
        }
        factors = torch.ones(10, 100) * 10.0
        score, _ = backtest.evaluate(factors, raw_low_liq, target_ret)
        assert score.item() == -10.0  # 无仓位 -> 活跃度=0 -> -10
