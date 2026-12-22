import torch
import torch.nn.functional as F

@torch.no_grad()
def ref_matmul(a: torch.Tensor, b: torch.Tensor):
    return torch.matmul(a.float(), b.float()).to(a.dtype)

@torch.no_grad()
def ref_matmul_swiglu(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor):
    x_new = x.float()
    w_gate_new = w_gate.float()
    w_up_new = w_up.float()
    return (F.silu(x_new @ w_gate_new) * (x_new @ w_up_new)).to(x.dtype)