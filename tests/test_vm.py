"""StackVM 栈式虚拟机单元测试。"""

import torch
import pytest
from model_core.vm import StackVM
from model_core.vocab import FORMULA_VOCAB


@pytest.fixture
def feat_tensor():
    """构造合成特征张量: [Tokens=4, Features=12, Time=100]"""
    return torch.randn(4, FORMULA_VOCAB.feature_count, 100)


@pytest.fixture
def vm():
    return StackVM()


class TestStackVMExecute:
    """测试公式执行"""

    def test_simple_feature(self, vm, feat_tensor):
        """单特征公式应返回该特征张量"""
        formula = [0]  # RET
        result = vm.execute(formula, feat_tensor)
        assert result is not None
        assert result.shape == (4, 100)

    def test_binary_op(self, vm, feat_tensor):
        """二元算子公式: [RET, PRESSURE, MUL]"""
        formula = [0, 2, 8]  # RET, PRESSURE, MUL
        result = vm.execute(formula, feat_tensor)
        assert result is not None
        assert result.shape == (4, 100)

    def test_unary_op(self, vm, feat_tensor):
        """一元算子公式: [RET, NEG]"""
        formula = [0, 10]  # RET, NEG
        result = vm.execute(formula, feat_tensor)
        assert result is not None
        expected = -feat_tensor[:, 0, :]
        assert torch.allclose(result, expected)

    def test_ternary_op(self, vm, feat_tensor):
        """三元算子公式: [RET, PRESSURE, DEV, GATE]"""
        formula = [0, 2, 4, 14]  # RET, PRESSURE, DEV, GATE
        result = vm.execute(formula, feat_tensor)
        assert result is not None
        assert result.shape == (4, 100)

    def test_chained_ops(self, vm, feat_tensor):
        """链式算子: [RET, PRESSURE, MUL, DECAY]"""
        formula = [0, 2, 8, 15]  # RET, PRESSURE, MUL, DECAY
        result = vm.execute(formula, feat_tensor)
        assert result is not None
        assert result.shape == (4, 100)

    def test_no_nan_inf(self, vm, feat_tensor):
        """结果不应包含 NaN 或 Inf"""
        formula = [0, 1, 9]  # RET, LIQ_SCORE, DIV
        result = vm.execute(formula, feat_tensor)
        assert result is not None
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()


class TestStackVMErrors:
    """测试容错机制"""

    def test_insufficient_operands(self, vm, feat_tensor):
        """操作数不足应返回 None"""
        formula = [8]  # MUL without operands
        result = vm.execute(formula, feat_tensor)
        assert result is None

    def test_stack_not_one(self, vm, feat_tensor):
        """栈中不止1个元素应返回 None"""
        formula = [0, 2]  # 两个特征，没有算子合并
        result = vm.execute(formula, feat_tensor)
        assert result is None

    def test_feature_out_of_range(self, vm, feat_tensor):
        """特征 token 超出范围应返回 None"""
        formula = [99]  # 不存在的 token
        result = vm.execute(formula, feat_tensor)
        assert result is None

    def test_empty_formula(self, vm, feat_tensor):
        """空公式应返回 None"""
        result = vm.execute([], feat_tensor)
        assert result is None

    def test_single_op_no_operand(self, vm, feat_tensor):
        """单算子无操作数应返回 None"""
        formula = [10]  # NEG without operand
        result = vm.execute(formula, feat_tensor)
        assert result is None
