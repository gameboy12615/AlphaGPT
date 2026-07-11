"""持仓管理单元测试。"""

import json
import os
import time
import pytest
from strategy_manager.portfolio import PortfolioManager, Position


@pytest.fixture
def tmp_state_file(tmp_path):
    """使用 pytest 的 tmp_path 创建临时状态文件"""
    return str(tmp_path / "test_portfolio_state.json")


@pytest.fixture
def manager(tmp_state_file):
    return PortfolioManager(state_file=tmp_state_file)


class TestPortfolioManager:
    """测试持仓管理"""

    def test_empty_on_init(self, manager):
        """新初始化时应无持仓"""
        assert manager.get_open_count() == 0
        assert len(manager.positions) == 0

    def test_add_position(self, manager):
        """添加持仓后计数应增加"""
        manager.add_position(
            token="TokenA",
            symbol="AAA",
            price=0.001,
            amount=1000,
            cost_sol=2.0,
        )
        assert manager.get_open_count() == 1
        assert "TokenA" in manager.positions

    def test_add_position_fields(self, manager):
        """添加的持仓应包含完整字段"""
        manager.add_position(
            token="TokenB",
            symbol="BBB",
            price=0.05,
            amount=500,
            cost_sol=2.0,
        )
        pos = manager.positions["TokenB"]
        assert pos.symbol == "BBB"
        assert pos.entry_price == 0.05
        assert pos.amount_held == 500
        assert pos.initial_cost_sol == 2.0
        assert pos.highest_price == 0.05
        assert pos.is_moonbag is False

    def test_close_position(self, manager):
        """关闭持仓后应移除"""
        manager.add_position("TokenC", "CCC", 0.01, 100, 1.0)
        assert manager.get_open_count() == 1
        manager.close_position("TokenC")
        assert manager.get_open_count() == 0
        assert "TokenC" not in manager.positions

    def test_update_price(self, manager):
        """更新价格时应记录最高价"""
        manager.add_position("TokenD", "DDD", 1.0, 100, 2.0)
        manager.update_price("TokenD", 1.5)
        assert manager.positions["TokenD"].highest_price == 1.5
        # 价格下跌不更新最高价
        manager.update_price("TokenD", 1.2)
        assert manager.positions["TokenD"].highest_price == 1.5

    def test_update_holding(self, manager):
        """更新持有量应修改 amount_held"""
        manager.add_position("TokenE", "EEE", 1.0, 100, 2.0)
        manager.update_holding("TokenE", 50)
        assert manager.positions["TokenE"].amount_held == 50

    def test_update_holding_to_zero_removes(self, manager):
        """持有量归零后应移除持仓"""
        manager.add_position("TokenF", "FFF", 1.0, 100, 2.0)
        manager.update_holding("TokenF", 0)
        assert "TokenF" not in manager.positions

    def test_save_and_load(self, tmp_state_file):
        """保存后重新加载应恢复持仓"""
        mgr1 = PortfolioManager(state_file=tmp_state_file)
        mgr1.add_position("TokenG", "GGG", 0.5, 200, 2.0)
        mgr1.update_price("TokenG", 0.8)

        # 重新加载
        mgr2 = PortfolioManager(state_file=tmp_state_file)
        assert mgr2.get_open_count() == 1
        assert "TokenG" in mgr2.positions
        assert mgr2.positions["TokenG"].highest_price == 0.8

    def test_moonbag_flag(self, manager):
        """is_moonbag 默认应为 False"""
        manager.add_position("TokenH", "HHH", 1.0, 100, 2.0)
        assert manager.positions["TokenH"].is_moonbag is False
