import torch

@torch.no_grad()
def ref_vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a + b

@torch.no_grad()
def ref_row_softmax(a: torch.Tensor) -> torch.Tensor:
    x = a.float()
    max_element, _ = torch.max(x, dim=-1, keepdim=True)
    x = x - max_element
    exps = torch.exp(x)
    exps_sum = torch.sum(exps, dim=-1, keepdim=True)
    return (exps / exps_sum).to(a.dtype)

@torch.no_grad()
def ref_silu_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    x = a.float()
    y = b.float()
    sigmoid = 1 / (1 + torch.exp(-x))
    silu = x * sigmoid
    return (silu * y).to(a.dtype)

@torch.no_grad()
def ref_rmsnorm(a: torch.Tensor, gamma: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    x = a.float()
    w = gamma.float()
    mean_sq = (x * x).mean(dim=-1, keepdim=True)
    out = x * torch.rsqrt(mean_sq + epsilon) * w
    return out.to(a.dtype)