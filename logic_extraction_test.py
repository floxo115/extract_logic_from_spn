import pytest
import torch

from spflow.modules.leaves import Bernoulli
from spflow.modules.products import Product
from spflow.modules.sums import Sum
from utils import get_logic


@pytest.mark.parametrize("test_p,expected",
                         [(0.1, "~x0"),
                          (0.3, "~x0"),
                          (0.4, "~x0"),
                          (0.1, "~x0"),
                          (0.5, "~x0"),
                          (0.6, "x0"),
                          (0.7, "x0"),
                          (0.9, "x0")])
def test_single_bernoulli_node(test_p, expected):
    node = Bernoulli(scope=0, out_channels=1, probs=torch.tensor([[[test_p]]]))
    logic = get_logic(node)
    assert logic[0] == expected


def test_product_with_one_channel():
    leafes_p1 = [Bernoulli(scope=i, out_channels=1, probs=torch.tensor([[[1.0]]])) for i in range(2)]
    leafes_p0 = [Bernoulli(scope=i, out_channels=1, probs=torch.tensor([[[0.0]]])) for i in range(2, 4)]

    prod = Product(inputs=[leafes_p1[0], leafes_p1[1], leafes_p0[0], leafes_p0[1]])

    logic = get_logic(prod)
    assert logic[0] == ("(x0) & (x1) & (~x2) & (~x3)")


def test_product_with_2_channel():
    leafes_p_1_0 = [Bernoulli(scope=i, out_channels=2, probs=torch.tensor([[[1.0], [0.0]]])) for i in range(2)]
    leafes_p_0_1 = [Bernoulli(scope=i, out_channels=2, probs=torch.tensor([[[0.0], [1.0]]])) for i in range(2, 4)]

    prod = Product(inputs=[leafes_p_1_0[0], leafes_p_1_0[1], leafes_p_0_1[0], leafes_p_0_1[1]])

    logic = get_logic(prod, channel=0)
    assert logic[0] == "(x0) & (x1) & (~x2) & (~x3)"
    logic = get_logic(prod, channel=1)
    assert logic[0] == "(~x0) & (~x1) & (x2) & (x3)"


@pytest.mark.parametrize("weights, min_prob, expected",
                         [
                             ([0.4, 0.4, 0.1, 0.1], 0.5, "((x0) | (~x0))"), # c1, c2, c1, c2 from B1, B2
                             ([0.4, 0.1, 0.4, 0.1], 0.5, "((x0) | (x0))"),
                             ([0.1, 0.4, 0.1, 0.4], 0.5, "((~x0) | (~x0))"),
                             ([0.1, 0.4, 0.1, 0.4], 1, "((~x0) | (~x0) | (x0) | (x0))"),
                             ([0.1, 0.1, 0.4, 0.4], 0.5, "((x0) | (~x0))"),
                             ([0.1, 0.1, 0.4, 0.4], 0.1, "((x0))"),
                         ])
def test_sum_with_one_out_channel(weights, min_prob, expected):
    leafes = [Bernoulli(scope=0, out_channels=2, probs=torch.tensor([[[1.0], [0.0]]])) for i in range(2)]

    sum = Sum(inputs=[leafes[0], leafes[1]], weights=torch.tensor(weights))

    logic = get_logic(sum, channel=0, min_prob=min_prob)
    assert logic[0] == expected


@pytest.mark.parametrize("weights, min_prob, expected",
                         [
                             ([[0.4, 0.1], [0.4, 0.1], [0.1, 0.4], [0.1, 0.4]], 0.5, # B1[[out_1, out_1], [...]]] B2...
                                ["((x0) | (~x0))", "((x0) | (~x0))"]),
                             ([[0.1, 0.1], [0.4, 0.4], [0.4, 0.4], [0.1, 0.1]], 0.5,
                                ["((~x0) | (x0))", "((~x0) | (x0))"]),
                         ])
def test_sum_with_two_out_channel(weights, min_prob, expected):
    leafes = [Bernoulli(scope=0, out_channels=2, probs=torch.tensor([[[1.0], [0.0]]])) for i in range(2)]

    sum = Sum(inputs=[leafes[0], leafes[1]], weights=torch.tensor(weights))

    logic = get_logic(sum, channel=0, min_prob=min_prob)
    assert logic[0] == expected[0]

    logic = get_logic(sum, channel=1, min_prob=min_prob)
    assert logic[0] == expected[1]
