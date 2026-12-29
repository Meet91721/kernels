import torch, triton
import triton.language as tl
import torch.nn.functional as F
from kernels.helpers.bench import do_bench_gemm, get_gpu_mem_specs
from kernels.pytorch_kernels.w03_refs import ref_matmul_swiglu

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

        o_gate = tl.dot(x, wgt, acc=o_gate, input_precision='ieee')
        o_up = tl.dot(x, wup, acc=o_up, input_precision='ieee')

    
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
    gpu_info = get_gpu_mem_specs()
    peak_tflops_map = gpu_info["peak_tflops"]
    shapes = [
        # K = 2048, N = 6144 (LFM3 / 3x FFN)
        (1, 2048, 6144),
        (16, 2048, 6144),
        (512, 2048, 6144),
        (2048, 2048, 6144),
        # K = 2048, N = 8192 (4x FFN)
        (1, 2048, 8192),
        (16, 2048, 8192),
        (512, 2048, 8192),
        (2048, 2048, 8192),
    ]
    dtypes = [torch.float32, torch.float16, torch.bfloat16]
    header = f"{'Shape':<18} | {'Kernel':<15} | {'ms':>8} | {'TFLOPS':>8} | {'GB/s':>8} | {'Roof %':>7} | {'% Torch':>7} | {'Regime':<7}"
    sep = "-" * len(header)
    for dtype in dtypes:
        peak_tflops = peak_tflops_map[dtype]
        print(f"\n=== {dtype} ({gpu_info['name']}, Peak: {peak_tflops} TFLOPS, {gpu_info['peak_bw_gbps']:.1f} GB/s, L2: {gpu_info['l2_mb']:.1f} MB) ===")
        print(header)
        print(sep)
        for shape in shapes:
            # M, K, N
            M, D, D_FF = shape
            X = torch.randn((M,D), device="cuda", dtype=dtype)
            scale = D ** (-0.5)
            Wgate = torch.randn((D,D_FF), device="cuda", dtype=dtype) * scale
            Wup= torch.randn((D,D_FF), device="cuda", dtype=dtype) * scale
            flops = 4 * D * M * D_FF + 4 * M * D_FF
            total_bytes = (M * D + 2 * D * D_FF + M * D_FF) * X.element_size()
            rows = []
            for name, fn in [
                ("naive.swiglu", lambda: ref_matmul_swiglu(X, Wgate, Wup)),
                ("torch.swiglu", lambda: F.silu(X @ Wgate) * (X @ Wup)),
                ("triton_swiglu", lambda: triton_swiglu_func(X, Wgate, Wup)),
            ]:
                ms, tflops, gbps, pct_roofline, regime = do_bench_gemm(fn, flops, total_bytes, gpu_info["peak_bw_gbps"], peak_tflops)
                rows.append((name, ms, tflops, gbps, pct_roofline, regime))
            torch_ms = next(r[1] for r in rows if r[0] == "torch.swiglu")
            for name, ms, tflops, gbps, pct_roofline, regime in rows:
                pct_torch = (torch_ms / ms) * 100.0
                print(f"{str(shape):<18} | {name:<15} | {ms:8.4f} | {tflops:8.4f} | {gbps:8.2f} | {pct_roofline:6.1f}% | {pct_torch:6.1f}% | {regime:<7}")
            print(sep)

            triton_out = triton_swiglu_func(X, Wgate, Wup)
            torch_out = F.silu(X @ Wgate) * (X @ Wup)
            print((triton_out - torch_out).abs().max())