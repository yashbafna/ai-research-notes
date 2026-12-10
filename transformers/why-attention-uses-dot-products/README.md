# Why attention uses dot products

This note studies scaled dot-product attention from first principles:

1. compare query-key similarity with a dot product;
2. inspect how scaling controls score magnitude;
3. apply softmax to obtain attention weights;
4. combine values with those weights.

The implementation is intentionally small and uses PyTorch and Matplotlib so the tensor operations,
autograd behavior, and figures are easy to inspect.

## Experiments

### 1. Dot product versus cosine similarity

For q = [1, 0], a = [1, 0], and b = [10, 10], the measured values are:

- q dot a = 1.0; q dot b = 10.0
- cosine(q, a) = 1.0; cosine(q, b) = 0.7071

Multiplying b by 1, 2, 4, 8, and 16 changes the dot products to
10, 20, 40, 80, and 160. The cosine similarity stays at approximately
0.7071 because scaling a vector does not change its direction.

### 2. Why scaling matters

With 10,000 independent standard-normal query-key pairs per dimension, the
measured standard deviations were:

| dimension | unscaled | divide by sqrt(d) | divide by d |
|---:|---:|---:|---:|
| 4 | 1.9924 | 0.9962 | 0.4981 |
| 16 | 3.9917 | 0.9979 | 0.2495 |
| 64 | 7.9654 | 0.9957 | 0.1245 |
| 128 | 11.3242 | 1.0009 | 0.0885 |
| 256 | 15.8944 | 0.9934 | 0.0621 |
| 512 | 22.6321 | 1.0002 | 0.0442 |
| 1024 | 31.9213 | 0.9975 | 0.0312 |

For independent zero-mean unit-variance components, the dot-product variance
is approximately d. Dividing by sqrt(d) keeps the standard deviation near 1;
dividing by d makes it shrink as the dimension grows.

### 3. Softmax saturation and gradients

For [1, 2, 3] multiplied by [1, 2, 4, 8, 16, 32], the gradient norms of the
largest softmax weight were:

    [0.28228577, 0.15445942, 0.02519410, 0.00047418,
     0.0000001591, 0.0000000000000179]

The weights become increasingly concentrated on the largest score, while the
gradient becomes very small. Adding a constant preserves softmax exactly:
softmax([1, 2, 3]) equals softmax([101, 102, 103]) up to floating-point
precision. This experiment measures softmax sensitivity, not complete
Transformer training performance.

## Run

From this directory:

    .venv/bin/python transformers/why-attention-uses-dot-products/attention.py
    .venv/bin/python -m pytest transformers/why-attention-uses-dot-products/test_attention.py
    .venv/bin/jupyter notebook

The script writes plots to the local figures directory.

## Assumptions and limits

The scaling experiment assumes independent standard-normal query and key
components and uses paired vectors rather than a full attention matrix.
The attention function handles one unbatched set of vectors. It intentionally
does not implement masking, batching, multi-head attention, training, or a
complete Transformer.

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [PyTorch scaled dot-product attention](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [PyTorch autograd](https://pytorch.org/docs/stable/notes/autograd.html)

