import torch, triton
import triton.language as tl
import torch.functional as F


# MxN -> MxK @ KxN
# X_ptr: M,K
# Wgate_ptr: K, N
# Wup_ptr: K, N
@triton.jit
def triton_swiglu(X_ptr, Wgate_ptr, Wup_ptr, out_ptr, M, K, N, BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid_M = tl.program_id(axis=0)
    pid_N = tl.program_id(axis=1)

    offset_M = pid_M * BM + tl.arange(0, BM)[:, None]
    offset_N = pid_N * BN + tl.arange(0, BN)[None, :]

    mask_M = offset_M < M
    mask_N = offset_N < N

    o_gate = tl.zeros(M, N)
    o_up = tl.zeros(M, N)

    for k in range(0, K, BK):
        offset_k = k + tl.arange(0, BK)
        mask_k = offset_k < K

        range_x = offset_M * K + offset_k[None, :]
        x = tl.load(X_ptr + range_x, mask=mask_M & mask_k[None, :],  other=0.)

        range_w = offset_k[:, None] * N + offset_N
        wgt = tl.load(Wgate_ptr + range_w, mask = mask_k[:, None] & mask_N, other=0.)
        wup = tl.load(Wup_ptr+ range_w, mask = mask_k[:, None] & mask_N, other=0.)

        o_gate = tl.dot(x, wgt, acc=o_gate)
        up_proj = tl.dot(x, wup, acc=o_up)

    
    exps = tl.exp(-o_gate)
    silu_gate = o_gate / (1 + exps)
    out = silu_gate * up_proj

    range_out = offset_M * N + offset_N
    tl.store(out_ptr + range_out, out.to(out_ptr.dtype.element_ty), mask=mask_M & mask_N)




def triton_swiglu_func(X, Wgate, Wup):
    M, K = X.shape
    K, N = Wgate.shape
    BM, BK, BN = 2, 2, 2
    grid = lambda meta: (triton.cdiv(M, BM), triton.cdiv(N, BN))
    out = torch.empty((M,N))
    triton_swiglu[grid](X, Wgate, Wup, out, M, K, N, BM, BK, BN)
    return out

if __name__ == "__main__":
    M, D, D_FF = 2, 2, 2
    # M, K, N
    X = torch.randn((M,D))
    Wgate = torch.randn((D,D_FF))
    Wup= torch.randn((D,D_FF))
    triton_out = triton_swiglu_func(X, Wgate, Wup)
    torch_out = F.silu(X @ Wgate) * (X @ Wup)
    print((triton_out - torch_out).abs().max())