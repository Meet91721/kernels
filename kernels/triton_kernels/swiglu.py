import torch, triton
import triton.language as tl
import torch.nn.functional as F


# MxN -> MxK @ KxN
# X_ptr: M,K
# Wgate_ptr: K, N
# Wup_ptr: K, N
@triton.jit
def triton_swiglu(X_ptr, Wgate_ptr, Wup_ptr, out_ptr, M, K, N,
                  stride_xm, stride_xk, stride_wgk, stride_wgn,
                  stride_wuk, stride_wun, stride_oum, stride_oun,
                  BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid_M = tl.program_id(axis=0)
    pid_N = tl.program_id(axis=1)

    offset_M = pid_M * BM + tl.arange(0, BM)[:, None]
    offset_N = pid_N * BN + tl.arange(0, BN)[None, :]

    mask_M = offset_M < M
    mask_N = offset_N < N

    o_gate = tl.zeros((BM, BN), dtype=tl.float32)
    o_up = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(0, K, BK):
        offset_k = k + tl.arange(0, BK)
        mask_k = offset_k < K

        range_x = offset_M * stride_xm + offset_k[None, :] * stride_xk
        x = tl.load(X_ptr + range_x, mask=mask_M & mask_k[None, :],  other=0.)

        range_wgt = offset_k[:, None] * stride_wgk + offset_N * stride_wgn
        range_wup = offset_k[:, None] * stride_wuk + offset_N * stride_wun
        wgt = tl.load(Wgate_ptr + range_wgt, mask = mask_k[:, None] & mask_N, other=0.)
        wup = tl.load(Wup_ptr+ range_wup, mask = mask_k[:, None] & mask_N, other=0.)

        o_gate = tl.dot(x, wgt, acc=o_gate)
        o_up = tl.dot(x, wup, acc=o_up)

    
    exps = tl.exp(-o_gate)
    silu_gate = o_gate / (1 + exps)
    out = silu_gate * o_up

    range_out = offset_M * stride_oum + offset_N * stride_oun
    tl.store(out_ptr + range_out, out.to(out_ptr.dtype.element_ty), mask=mask_M & mask_N)


def triton_swiglu_func(X:torch.Tensor, Wgate:torch.Tensor, Wup:torch.Tensor):
    M, K = X.shape
    K, N = Wgate.shape
    BM, BK, BN = 64, 64, 32
    grid = lambda meta: (triton.cdiv(M, BM), triton.cdiv(N, BN))
    out = torch.empty((M,N), device=X.device, dtype=X.dtype)
    triton_swiglu[grid](X, Wgate, Wup, out, M, K, N,
                        X.stride(0), X.stride(1), Wgate.stride(0), Wgate.stride(1),
                        Wup.stride(0), Wup.stride(1), out.stride(0), out.stride(1),
                        BM, BK, BN)
    return out

if __name__ == "__main__":
    M, D, D_FF = 2, 2, 2
    # M, K, N
    X = torch.randn((M,D), device="cuda")
    Wgate = torch.randn((D,D_FF), device="cuda")
    Wup= torch.randn((D,D_FF), device="cuda")
    triton_out = triton_swiglu_func(X, Wgate, Wup)
    torch_out = F.silu(X @ Wgate) * (X @ Wup)
    print((triton_out - torch_out).abs().max())
