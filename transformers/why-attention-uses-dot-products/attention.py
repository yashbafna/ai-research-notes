"""Small, readable experiments for the article about dot-product attention."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F


FIGURES = Path(__file__).parent / "figures"


def scaled_dot_product_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    scale: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute attention for two-dimensional query, key, and value tensors."""
    depth = keys.shape[-1]
    scores = queries @ keys.T
    if scale:
        scores = scores / torch.sqrt(torch.tensor(depth, dtype=scores.dtype))
    weights = torch.softmax(scores, dim=-1)
    return weights @ values, weights


def project_inputs(
    inputs: torch.Tensor,
    query_projection: torch.Tensor,
    key_projection: torch.Tensor,
    value_projection: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create Q, K, and V with simple matrix projections."""
    return (
        inputs @ query_projection,
        inputs @ key_projection,
        inputs @ value_projection,
    )


def dot_product_vs_cosine() -> dict[str, torch.Tensor]:
    """Compare magnitude-sensitive dot products with cosine similarity."""
    q = torch.tensor([1.0, 0.0])
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([10.0, 10.0])
    magnitudes = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0])
    scaled_b = torch.stack([magnitude * b for magnitude in magnitudes])
    dot_products = torch.stack([q @ vector for vector in scaled_b])
    cosine_similarities = torch.stack(
        [F.cosine_similarity(q, vector, dim=0) for vector in scaled_b]
    )
    return {
        "q_dot_a": q @ a,
        "q_dot_b": q @ b,
        "q_cos_a": F.cosine_similarity(q, a, dim=0),
        "q_cos_b": F.cosine_similarity(q, b, dim=0),
        "magnitudes": magnitudes,
        "dot_products": dot_products,
        "cosine_similarities": cosine_similarities,
    }


def plot_dot_product_vs_cosine(results: dict[str, torch.Tensor]) -> None:
    """Plot the different responses to increasing vector magnitude."""
    FIGURES.mkdir(exist_ok=True)
    _, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    magnitudes = results["magnitudes"].numpy()
    axes[0].plot(magnitudes, results["dot_products"].numpy(), marker="o")
    axes[0].set(xlabel="Multiplier for B", ylabel="Dot product", title="Dot product")
    axes[1].plot(magnitudes, results["cosine_similarities"].numpy(), marker="o")
    axes[1].set(
        xlabel="Multiplier for B",
        ylabel="Cosine similarity",
        title="Cosine similarity",
    )
    plt.tight_layout()
    plt.savefig(FIGURES / "dot-product-vs-cosine.png", dpi=150)
    plt.close()


def scaling_experiment(
    dimensions: list[int],
    samples: int = 10_000,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Measure score spread before and after the two common scalings."""
    torch.manual_seed(seed)
    results = {"dimensions": dimensions, "unscaled": [], "sqrt_scaled": [], "linear_scaled": []}
    for dimension in dimensions:
        queries = torch.randn(samples, dimension)
        keys = torch.randn(samples, dimension)
        scores = (queries * keys).sum(dim=1)
        results["unscaled"].append(scores.std().item())
        results["sqrt_scaled"].append((scores / dimension**0.5).std().item())
        results["linear_scaled"].append((scores / dimension).std().item())
    return results


def plot_scaling_experiment(results: dict[str, list[float]]) -> None:
    """Plot score standard deviations for each scaling rule."""
    FIGURES.mkdir(exist_ok=True)
    dimensions = results["dimensions"]
    plt.figure(figsize=(6, 4))
    plt.plot(dimensions, results["unscaled"], marker="o", label="unscaled")
    plt.plot(dimensions, results["sqrt_scaled"], marker="o", label="divide by sqrt(d)")
    plt.plot(dimensions, results["linear_scaled"], marker="o", label="divide by d")
    plt.xlabel("Key/query dimension")
    plt.ylabel("Score standard deviation")
    plt.title("Why divide attention scores by sqrt(d)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "scaling-matters.png", dpi=150)
    plt.close()


def softmax_saturation_experiment() -> dict[str, torch.Tensor]:
    """Measure the gradient of the largest softmax weight as scores separate."""
    base_scores = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    multipliers = torch.tensor([1, 2, 4, 8, 16, 32], dtype=torch.float64)
    weights = []
    gradient_norms = []
    for multiplier in multipliers:
        scores = (base_scores * multiplier).clone().requires_grad_()
        probabilities = torch.softmax(scores, dim=0)
        probabilities[-1].backward()
        weights.append(probabilities.detach())
        gradient_norms.append(scores.grad.norm())
    return {
        "multipliers": multipliers,
        "weights": torch.stack(weights),
        "gradient_norms": torch.stack(gradient_norms),
        "shift_invariance": torch.softmax(base_scores, dim=0),
        "shifted_scores": torch.softmax(base_scores + 100.0, dim=0),
    }


def plot_softmax_saturation(results: dict[str, torch.Tensor]) -> None:
    """Plot how the selected softmax gradient changes with score separation."""
    FIGURES.mkdir(exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.plot(
        results["multipliers"].numpy(),
        results["gradient_norms"].numpy(),
        marker="o",
    )
    plt.xlabel("Score multiplier")
    plt.ylabel("Gradient norm")
    plt.title("Softmax saturation")
    plt.tight_layout()
    plt.savefig(FIGURES / "softmax-saturation.png", dpi=150)
    plt.close()


def run_all_experiments() -> None:
    """Print measured results and write the three article figures."""
    inputs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    identity = torch.eye(2)
    queries, keys, values = project_inputs(inputs, identity, identity, identity)
    projected_output, projected_weights = scaled_dot_product_attention(
        queries, keys, values
    )
    print("projected attention output:", projected_output)
    print("projected attention weights:", projected_weights)

    similarity = dot_product_vs_cosine()
    print("q dot a:", similarity["q_dot_a"].item())
    print("q dot b:", similarity["q_dot_b"].item())
    print("q cosine a:", similarity["q_cos_a"].item())
    print("q cosine b:", similarity["q_cos_b"].item())
    print("scaled dot products:", similarity["dot_products"].tolist())
    print("scaled cosine similarities:", similarity["cosine_similarities"].tolist())
    plot_dot_product_vs_cosine(similarity)

    scaling = scaling_experiment([4, 16, 64, 128, 256, 512, 1024])
    print("unscaled standard deviations:", scaling["unscaled"])
    print("sqrt-scaled standard deviations:", scaling["sqrt_scaled"])
    print("linearly scaled standard deviations:", scaling["linear_scaled"])
    plot_scaling_experiment(scaling)

    saturation = softmax_saturation_experiment()
    print("softmax weights:", saturation["weights"])
    print("gradient norms:", saturation["gradient_norms"].tolist())
    print("shift invariance:", torch.equal(saturation["shift_invariance"], saturation["shifted_scores"]))
    plot_softmax_saturation(saturation)


if __name__ == "__main__":
    run_all_experiments()

