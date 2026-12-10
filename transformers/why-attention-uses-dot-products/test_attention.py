import torch
from torch.nn import functional as F

from attention import scaled_dot_product_attention


def test_attention_shapes_and_row_sums() -> None:
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    keys = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    values = torch.tensor([[10.0], [20.0]])

    output, weights = scaled_dot_product_attention(queries, keys, values)

    assert output.shape == (2, 1)
    assert weights.shape == (2, 2)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))


def test_identical_scores_are_uniform() -> None:
    queries = torch.tensor([[1.0, 0.0]])
    keys = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    values = torch.tensor([[10.0], [20.0]])

    _, weights = scaled_dot_product_attention(queries, keys, values)

    torch.testing.assert_close(weights, torch.tensor([[0.5, 0.5]]))


def test_weighted_value_aggregation() -> None:
    queries = torch.tensor([[1.0, 0.0]])
    keys = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    values = torch.tensor([[10.0], [20.0]])
    output, weights = scaled_dot_product_attention(queries, keys, values)

    torch.testing.assert_close(output, torch.tensor([[15.0]]))
    torch.testing.assert_close(output, weights @ values)


def test_matches_pytorch_attention() -> None:
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    keys = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    values = torch.tensor([[10.0], [20.0]])
    output, weights = scaled_dot_product_attention(queries, keys, values)
    builtin_output = F.scaled_dot_product_attention(
        queries.unsqueeze(0),
        keys.unsqueeze(0),
        values.unsqueeze(0),
    ).squeeze(0)

    torch.testing.assert_close(output, builtin_output)
    torch.testing.assert_close(weights, torch.softmax(queries @ keys.T / 2**0.5, dim=-1))

